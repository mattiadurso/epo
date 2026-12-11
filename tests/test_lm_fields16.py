"""Biased int16 oriented-field storage and FP32 sampling on CPU."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from epo.lm_helpers import mutual, oriented
from epo.lm_helpers.layout import (
    DT_EMPTY_DIST,
    DT_PACK_BIAS,
    DT_PACK_EMPTY_I16,
    DT_PACK_SAT,
    DT_PACK_SAT_I16,
)
from epo.lm_helpers.residuals import decode_dt, pack_dt, sample_dt_with_grad
from epo.lm_helpers.rows import build_rows
from epo.losses.dt_loss import compute_distance_field

_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _packed_box_fixture():
    """Single-edge binned field (h=26, w=264, padded +1) plus exact sq/FP32 refs."""
    h, w = 26, 264
    edges = torch.zeros(h, w, dtype=torch.bool)
    edges[1, 1] = True
    packed = oriented._binned_fields(
        torch.full((h, w), 0.1), edges, 2, False, 1.0, (h + 1, w + 1)
    ).unsqueeze(1)
    sq = (torch.arange(h + 1).clamp(max=h - 1)[:, None] - 1).square()
    sq = sq + (torch.arange(w + 1).clamp(max=w - 1) - 1).square()
    fields = torch.stack(
        [sq.float().sqrt(), torch.full_like(sq, DT_EMPTY_DIST).float()]
    )[:, None]
    return packed, sq, fields


def _mutual_cpu_scene(h=16):
    """Minimal 2-image CPU scene for testing mutual check sentinels."""
    edges = torch.tensor(
        [[[4.0, 4.0], [8.0, 8.0], [12.0, 12.0]]] * 2, dtype=torch.float32
    )
    params = {
        "q": torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        "t": torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
        "alpha": torch.zeros(1),
        "a": torch.zeros(2, 3),
    }
    rows = build_rows(torch.tensor([[0, 1, 0, 0]]), 2, 1, torch.device("cpu"))
    geo = {
        "k_params": torch.tensor([[50.0, 8.0, 8.0]], dtype=torch.float32),
        "edges": edges,
        "depth": torch.full((2, 3), 2.0),
        "pad": torch.ones(2, 3, dtype=torch.bool),
        "hw": torch.tensor([[h, h], [h, h]], dtype=torch.int32),
        "dt_bins": torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.uint8),
        "dt_k": 3,
    }
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(h), indexing="ij")
    sq0 = ((xx - 8) ** 2 + (yy - 8) ** 2).float()
    d_maps = [torch.full((h, h), 2.0), torch.full((h, h), 2.0)]
    return params, rows, geo, sq0, d_maps


def test_compute_distance_field_squared_cpu():
    """CPU squared EDT returns exact integer squares and finite empty values."""
    h, w = 20, 260
    e0 = torch.zeros(h, w)
    e0[2, 3] = 1.0
    e1 = torch.zeros(h, w)
    sq = compute_distance_field(torch.stack([e0, e1]), device="cpu", squared=True)
    yy = (torch.arange(h)[:, None] - 2).square()
    xx = (torch.arange(w)[None, :] - 3).square()
    assert torch.equal(sq[0], (yy + xx).float())
    assert torch.equal(sq[1], torch.full((h, w), float(h * h + w * w)))
    assert torch.equal(compute_distance_field(e0, device="cpu", squared=True), sq[0])


def test_packed_field_storage_and_bounds():
    """Exact storage through sq=65533, distinct saturated 65534 and empty 65535."""
    packed, sq, _ = _packed_box_fixture()
    exact = sq < DT_PACK_SAT
    assert packed.dtype == torch.int16
    assert torch.equal(
        packed[0, 0][exact].to(torch.int32) + DT_PACK_BIAS, sq[exact].to(torch.int32)
    )
    assert bool((packed[0, 0][~exact] == DT_PACK_SAT_I16).all())
    assert bool((packed[1, 0] == DT_PACK_EMPTY_I16).all())
    assert torch.equal(packed[..., -1, :], packed[..., -2, :])
    assert torch.equal(packed[..., -1], packed[..., -2])
    p_edge = pack_dt(torch.tensor([[65533.0, 65534.0, 1e6]]))
    assert p_edge.tolist() == [[DT_PACK_SAT_I16 - 1, DT_PACK_SAT_I16, DT_PACK_SAT_I16]]
    assert torch.equal(decode_dt(p_edge[:, :1]), torch.tensor([[65533.0]]).sqrt())


def test_packed_field_sampling():
    """Packed sampling matches FP32 bit-for-bit through sq<=65533 and flags sat."""
    packed, _, fields = _packed_box_fixture()
    # Near edges, mid-range, boundary sq<=65533 (dx=255, dy=22 -> 65509), saturated
    # (dx=256 -> 65536), and empty bin.
    idx = torch.tensor([[0, 0, 0, 0, 1]])
    x = torch.tensor([[1.25, 4.5, 255.5, 257.5, 4.5]])
    y = torch.tensor([[2.25, 2.25, 22.5, 2.25, 2.25]])
    val, gx, gy, sat = sample_dt_with_grad(packed, idx, x, y, return_sat=True)
    ref = sample_dt_with_grad(fields, idx, x, y)
    for got, want in zip((val, gx, gy), ref, strict=True):
        assert got.dtype == torch.float32 and torch.isfinite(got).all()
        assert torch.equal(got[:, :3], want[:, :3])
    assert sat.tolist() == [[False, False, False, True, False]]
    assert val[0, -1] == DT_EMPTY_DIST and gx[0, -1] == gy[0, -1] == 0


def test_1d_isotropic_fields_not_decoded():
    """1D row indices keep isotropic fields undecoded regardless of 16-bit dtype."""
    for dtype in (torch.int16, torch.float16):
        raw = torch.tensor([[[[1, 3], [5, 7]]]], dtype=dtype)
        idx = torch.tensor([0])
        x = torch.tensor([[0.5, 0.25]])
        y = torch.tensor([[0.5, 0.75]])
        val, gx, gy, sat = sample_dt_with_grad(raw, idx, x, y, return_sat=True)
        want = sample_dt_with_grad(raw.float(), idx, x, y)
        for got, exp in zip((val, gx, gy), want, strict=True):
            torch.testing.assert_close(got, exp, atol=1e-6, rtol=0)
        assert not bool(sat.any())


def test_mutual_distinguishes_saturated_from_empty_cpu():
    """Saturated (65534) hard-fails mutual check; empty (65535) matches FP32 1e4."""
    params, rows, geo, sq0, d_maps = _mutual_cpu_scene(16)
    b0 = pack_dt(sq0)
    b1 = torch.full_like(b0, DT_PACK_SAT_I16)
    b2 = torch.full_like(b0, DT_PACK_EMPTY_I16)
    geo_p = {**geo, "dt_fields": torch.stack([b0, b1, b2, b0, b1, b2])[:, None]}
    drop = mutual.mutual_drop(params, geo_p, rows, d_maps, 1e-3)
    weights = mutual.mutual_weights(params, geo_p, rows, d_maps, 1e-3)
    assert bool(drop[:, 1].all()) and bool((weights[:, 1] == 0).all())
    f0 = sq0.sqrt()
    f2 = torch.full_like(f0, DT_EMPTY_DIST)
    geo_f = {**geo, "dt_fields": torch.stack([f0, f0, f2, f0, f0, f2])[:, None]}
    drop_f = mutual.mutual_drop(params, geo_f, rows, d_maps, 1e-3)
    weights_f = mutual.mutual_weights(params, geo_f, rows, d_maps, 1e-3)
    assert torch.equal(drop[:, [0, 2]], drop_f[:, [0, 2]])
    assert torch.equal(weights[:, [0, 2]], weights_f[:, [0, 2]])
    assert not bool(drop[:, 2].any()) and bool((weights[:, 2] == 1).all())


def test_image_and_level_fields_share_storage(monkeypatch):
    """Image-major fields follow the image index, and levels concatenate."""
    monkeypatch.setattr(oriented, "edge_orientation", lambda im, *_: im[0])
    image = torch.full((1, 3, 5), 0.2)
    edges_a = torch.zeros(3, 5)
    edges_a[1, 1] = 1
    edges_b = edges_a.flip(-1)
    images = {
        name: {
            "image": image,
            "edges_map": edges,
            "edges_padded": torch.tensor([[1, 1]]),
        }
        for name, edges in (("a.jpg", edges_a), ("b.jpg", edges_b))
    }
    epo = SimpleNamespace(
        images=images,
        image_id_map={"a.jpg": 1, "b.jpg": 0},
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    args = (2, False, 1.0, 1.0, 5, (4, 6))
    fields, normals = oriented.oriented_fields(epo, *args)
    level = oriented.oriented_level_fields([(image[None], edges_a)], *args)
    joined = torch.cat([fields, level])
    assert joined.dtype == torch.int16 and joined.shape == (6, 1, 4, 6)
    assert normals.dtype == torch.float32
    assert fields[0, 0, 1, 3] == fields[2, 0, 1, 1] == -DT_PACK_BIAS
    assert torch.equal(fields[2:], level)


def test_triton_dev_standalone_imports():
    """Fresh standalone imports of triton_dev.lm_helpers never cycle through lm_helpers."""
    pp = os.pathsep.join(p for p in (_SRC, os.environ.get("PYTHONPATH", "")) if p)
    env = {**os.environ, "PYTHONPATH": pp}
    modules = ["epo.triton_dev.lm_helpers.pack"]
    if importlib.util.find_spec("triton") is not None:
        modules += [
            "epo.triton_dev.lm_helpers.residuals",
            "epo.triton_dev.lm_helpers.mutual",
            "epo.triton_dev.lm_helpers.oriented",
            "epo.triton_dev.lm_helpers.dense_features",
            "epo.triton_dev.lm_helpers.system.common",
            "epo.triton_dev.lm_helpers.system.cost",
            "epo.triton_dev.lm_helpers.system.blocks",
            "epo.triton_dev.lm_helpers.system.photo",
        ]
    for mod in modules:
        extra = (
            "assert 'torch' not in sys.modules and 'triton' not in sys.modules"
            if mod.endswith(".pack")
            else "assert 'epo.lm_helpers' not in sys.modules"
        )
        code = f"import sys, {mod}; {extra}"
        proc = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True
        )
        assert proc.returncode == 0, f"{mod} failed:\n{proc.stderr}"
