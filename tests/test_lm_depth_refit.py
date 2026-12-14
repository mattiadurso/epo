"""Dense depth refit of the export (``lm_helpers.depth_refit``,
``to_colmap(depth_refit=...)``).

Synthetic images whose dense depth is off by a known factor: the solver
against a sparse direct solve, the robust fit against outliers, both modes
against the known answer, and the export's wiring on a bare object. No scene,
no GPU.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import spsolve

from epo.epo_modules.reconstruct import ReconstructModule
from epo.lm_helpers.depth_refit import (
    CONF,
    refit_depth_maps,
    robust_affine,
    solve_field,
)
from epo.modules.base_module import BaseModule
from epo.modules.depth import DepthModule

HW, SCALE = (48, 64), 1.5


def _item(n=600, seed=0, hw=HW):
    """An image whose refined edge depths are ``SCALE`` times its dense depth."""
    g = torch.Generator().manual_seed(seed)
    dense = 2 + 3 * torch.rand(hw, generator=g)
    x = torch.randint(hw[1], (n,), generator=g)
    y = torch.randint(hw[0], (n,), generator=g)
    return {
        "xy": torch.stack([x, y], 1),
        "t": SCALE * dense[y, x],
        "depth": dense,
        "confidence": None,
        "image": torch.full((3, *hw), 0.5),
    }


def _direct(cnt, rhs, wx, wy):
    """``(diag(cnt) + L) f = rhs`` of one image by a sparse direct solve."""
    h, w = cnt.shape
    idx = np.arange(h * w).reshape(h, w)
    i = np.concatenate([idx[:, :-1].ravel(), idx[:-1].ravel()])
    j = np.concatenate([idx[:, 1:].ravel(), idx[1:].ravel()])
    wgt = np.concatenate([wx.ravel(), wy.ravel()])
    rows, cols = np.r_[i, j, i, j], np.r_[i, j, j, i]
    lap = sp.coo_matrix((np.r_[wgt, wgt, -wgt, -wgt], (rows, cols)))
    return spsolve((sp.diags(cnt.ravel()) + lap).tocsc(), rhs.ravel()).reshape(h, w)


def test_field_solver_matches_a_direct_solve():
    g = torch.Generator().manual_seed(0)
    h, w = 12, 16
    cnt = (torch.rand(3, h, w, generator=g) < 0.2).double()
    cnt *= torch.randint(1, 4, (3, h, w), generator=g)
    cnt[2] = 0  # an image without data
    rhs = cnt * 0.1 * torch.randn(3, h, w, generator=g, dtype=torch.float64)
    wx = 0.1 + 30 * torch.rand(3, h, w - 1, generator=g, dtype=torch.float64)
    wy = 0.1 + 30 * torch.rand(3, h - 1, w, generator=g, dtype=torch.float64)
    f = solve_field(cnt, rhs, wx, wy, tol=1e-12)
    for b in range(2):
        ref = _direct(*(v[b].numpy() for v in (cnt, rhs, wx, wy)))
        assert np.abs(f[b].numpy() - ref).max() < 1e-8
    assert not f[2].any()


def test_robust_affine_ignores_outliers():
    g = torch.Generator().manual_seed(0)
    z = 1 + 4 * torch.rand(2000, generator=g, dtype=torch.float64)
    t = 1.2 * z + 0.3
    t[:50] *= 2.0
    t[50:100] *= 0.5
    a, b = robust_affine(z, t, torch.Generator().manual_seed(42))
    assert abs(a - 1.2) < 1e-9 and abs(b - 0.3) < 1e-9


@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_global_scale_is_recovered_despite_outlier_edges(mode):
    item = _item()
    item["t"][:12] *= 2.0  # 4 % of the edges are wrong, the field must gate them
    item["t"][12:24] *= 0.5
    (out,) = refit_depth_maps([item], mode)
    assert torch.allclose(out, SCALE * item["depth"], rtol=1e-4)


@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_subpixel_edges_are_read_at_their_own_pixel(mode):
    """EPO-LM's edges sit up to half a pixel off their pixel's centre."""
    item = _item()
    item["xy"] = item["xy"] - 0.3  # a truncation would read the pixel up-left
    (out,) = refit_depth_maps([item], mode)
    assert torch.allclose(out, SCALE * item["depth"], rtol=1e-4)


def test_field_follows_a_scale_that_varies_over_the_image():
    """A 2 % left-to-right drift of the scale: beyond one affine in depth."""
    item = _item(n=4000)
    x = item["xy"][:, 0].float()
    drift = 0.02 * (2 * x / (HW[1] - 1) - 1)
    item["t"] = item["t"] * torch.exp(drift)
    cols = torch.arange(HW[1]).float()
    truth = item["depth"] * SCALE * torch.exp(0.02 * (2 * cols / (HW[1] - 1) - 1))
    err = {
        mode: ((refit_depth_maps([item], mode)[0] - truth).abs() / truth).mean()
        for mode in ("lstsq", "field")
    }
    assert err["lstsq"] > 0.008  # the affine cannot follow it
    assert err["field"] < 0.25 * err["lstsq"]


@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_no_edges_keeps_the_dense_map_and_invalid_pixels_are_zero(mode):
    item = _item(n=0)
    item["depth"][:3] = float("nan")
    item["depth"][3:5] = -1.0
    item["confidence"] = torch.full(HW, CONF + 1)
    item["confidence"][:, :7] = CONF - 1
    (out,) = refit_depth_maps([item], mode)
    assert not out[:5].any() and not out[:, :7].any()
    assert torch.equal(out[5:, 7:], item["depth"][5:, 7:])


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        refit_depth_maps([_item()], "none")


class _Export(ReconstructModule):
    """What ``to_colmap(depth_refit=...)`` reads of an EPO object: two images
    of different heights, their depth maps padded to a common shape.
    """

    def __init__(self, shift=0.0):
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.depths_path, self.verbose = None, False
        items = {"1/a.jpg": _item(seed=1), "1/b.x.png": _item(seed=2, hw=(40, 64))}
        self.image_id_map = {n: i for i, n in enumerate(items)}
        self.images, n_max = {}, 640  # 40 padded edge slots per image
        edges = torch.zeros(len(items), n_max, 2)
        keep = torch.zeros(len(items), n_max, dtype=torch.bool)
        depth = torch.full((len(items), n_max), 1e3)  # padding: never read
        for i, (name, it) in enumerate(items.items()):
            n, (h, w) = it["t"].shape[0], it["depth"].shape
            edges[i, :n], keep[i, :n], depth[i, :n] = it["xy"] + shift, True, it["t"]
            padded = torch.full(HW, float("nan"))
            padded[:h, :w] = it["depth"]
            self.images[name] = {"depth": padded, "hw": (h, w), "image": it["image"]}
        ids = self.image_id_map
        self.edges_padded = BaseModule(ids, edges, "cpu")
        self.pad_masks = BaseModule(ids, keep, "cpu")
        self.sampled_depth = DepthModule(ids, depth, grad=False, device="cpu")


@pytest.mark.parametrize("shift", [0.0, -0.3])  # -0.3: sub-pixel edges (EPO-LM)
@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_export_entries(mode, shift):
    epo = _Export(shift)
    out = epo._dense_refit(mode)
    assert list(out) == ["1/a", "1/b.x"]
    for name, key in zip(epo.images, out, strict=True):
        h, w = epo.images[name]["hw"]
        dense = epo.images[name]["depth"][:h, :w]
        assert torch.allclose(out[key]["depth"], SCALE * dense, rtol=1e-4)


@pytest.mark.parametrize("shift", [0.0, 0.3, -0.3])  # a truncation fails -0.3
def test_edge_only_export_writes_each_depth_at_its_own_pixel(shift):
    epo = _Export(shift)
    out = epo._edge_depths()
    assert list(out) == ["1/a", "1/b.x"]
    for name, key in zip(epo.images, out, strict=True):
        i, (h, w) = epo.image_id_map[name], epo.images[name]["hw"]
        xy = epo.edges_padded.params[i][epo.pad_masks.params[i]] - shift
        x, y = xy.round().long().unbind(1)
        expected = torch.zeros(h, w)
        expected[y, x] = SCALE * epo.images[name]["depth"][y, x]
        assert torch.equal(out[key]["depth"], expected)


def test_dense_export_marks_the_edge_pixels():
    epo = _Export(-0.3)
    out, dense = epo._dense_export("field"), epo._dense_refit("field")
    for key, edges in epo._edge_depths().items():
        assert out[key]["edges"].dtype == torch.bool
        assert torch.equal(out[key]["edges"], edges["depth"] > 0)
        assert torch.equal(out[key]["depth"], dense[key]["depth"])
        assert "confidence" not in out[key]  # the input has none


def test_dense_export_keeps_the_input_confidence():
    epo = _Export()
    for d in epo.images.values():
        d["confidence"] = torch.full(d["hw"], CONF + 1)
    out = epo._dense_export("lstsq")
    for name, key in zip(epo.images, out, strict=True):
        assert torch.equal(out[key]["confidence"], epo.images[name]["confidence"])
        assert out[key]["confidence"].shape == out[key]["depth"].shape


def test_export_uses_the_confidence_the_object_holds():
    epo = _Export()
    for d in epo.images.values():
        d["confidence"] = torch.full(d["hw"], CONF + 1)
        d["confidence"][:, :9] = CONF - 1
    for entry in epo._dense_refit("lstsq").values():
        assert not entry["depth"][:, :9].any() and entry["depth"][:, 9:].all()


def test_export_reads_the_confidence_of_the_depth_file(tmp_path):
    epo = _Export()
    epo.images_size, epo.max_workers, epo.load_with_pad = 64, 2, False
    epo.depths_path = str(tmp_path / "depths.pth")
    entries = {}
    for name, d in epo.images.items():
        h, w = d["hw"]
        d["coords"] = torch.tensor([0, 0, w, h, w, h])
        half = torch.full((h // 2, w // 2), CONF + 1)
        half[:, :4] = CONF - 1  # the left 8 px of the working grid
        key = os.path.splitext(name)[0]
        entries[key] = {"depth": torch.ones(h // 2, w // 2), "confidence": half}
    torch.save(entries, epo.depths_path)
    confidence = epo._export_confidence()
    assert {n: tuple(c.shape) for n, c in confidence.items()} == {
        n: d["hw"] for n, d in epo.images.items()
    }
    for entry in epo._dense_refit("field").values():
        assert not entry["depth"][:, :7].any() and entry["depth"][:, 9:].all()
    torch.save({k: {"depth": v["depth"]} for k, v in entries.items()}, epo.depths_path)
    assert epo._export_confidence() == {}


@pytest.mark.parametrize(
    "kwargs", [{"depth_refit": "bogus", "save_depth": True}, {"depth_refit": "field"}]
)
def test_export_rejects_bad_options_before_clearing_the_folder(tmp_path, kwargs):
    (tmp_path / "keep.txt").write_text("previous export")
    with pytest.raises(ValueError, match="depth_refit"):
        _Export().to_colmap(str(tmp_path), **kwargs)
    assert (tmp_path / "keep.txt").exists()


def test_chunked_export_handles_missing_confidence(tmp_path, monkeypatch):
    """ChunkedSfM.export skips copying confidence when absent from ff entries."""
    from types import SimpleNamespace

    import epo.chunks as chunks_mod

    held = SimpleNamespace(
        images={"a.png": {}, "b.png": {}},
        lm_params={},
        _write_back_lens=lambda _p: None,
        to_colmap=lambda out, **kw: os.makedirs(out, exist_ok=True),
    )
    monkeypatch.setattr(chunks_mod.EPOLM, "from_ff", staticmethod(lambda *a, **k: held))

    sfm = object.__new__(chunks_mod.ChunkedSfM)
    sfm.device = "cpu"
    sfm.keys = ["a.png", "b.png"]
    sfm.entries = {
        "a.png": {"depth": torch.ones(4, 4)},
        "b.png": {"depth": torch.ones(4, 4), "confidence": torch.full((4, 4), 3.0)},
    }
    sfm.info = {}
    sfm.camera = None
    sfm.epo_kwargs = {}
    sfm.summary = lambda: {"timings": {"solve": 0.1}}

    out = tmp_path / "chunk_out"
    sfm.export(str(out))
    assert "confidence" not in held.images["a.png"]
    assert "confidence" in held.images["b.png"]
    assert (out / "large.json").is_file()


def test_benchmark_depth_handles_missing_confidence(tmp_path, monkeypatch):
    """_resize_pred and eval_scene_depth keep all valid pixels without confidence."""
    import importlib.util
    from types import SimpleNamespace

    bench_path = os.path.join(
        os.path.dirname(__file__), "..", "benchmark", "benchmark_depth.py"
    )
    spec = importlib.util.spec_from_file_location("benchmark_depth", bench_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    entry = {"depth": torch.full((8, 12), 2.0)}
    d, c = mod._resize_pred(entry, (16, 24))
    assert d.shape == (16, 24) and c is None

    entry_lb = {"depth": torch.full((12, 12), 2.0), "letterbox_box": [0, 2, 12, 8]}
    d_lb, c_lb = mod._resize_pred(entry_lb, (16, 24))
    assert d_lb.shape == (16, 24) and c_lb is None

    depths_pth = tmp_path / "depths.pth"
    torch.save({"frame0": entry}, depths_pth)
    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    np.save(gt_dir / "frame0.npy", np.full((16, 24), 4.0, dtype=np.float32))

    monkeypatch.setattr(mod, "scene_scale", lambda *a, **k: 2.0)
    monkeypatch.setattr(
        mod.pycolmap,
        "Reconstruction",
        lambda _p: SimpleNamespace(images={1: SimpleNamespace(name="frame0.png")}),
    )
    res = mod.eval_scene_depth(
        tmp_path / "pred", depths_pth, tmp_path / "gt_m", gt_dir, eval_long_side=0
    )
    assert res["cov"] == pytest.approx(100.0)
    assert res["abs_rel"] == pytest.approx(0.0)
    assert res["delta_105"] == pytest.approx(100.0)
    assert res["num_images"] == 1


def test_mixed_confidence_in_memory_export_preserves_present_maps():
    """One confidence-free image must not discard confidence on other images."""
    epo = _Export()
    # Image B has confidence 1.0 (< CONF=2.5); image A has no confidence.
    epo.images["1/b.x.png"]["confidence"] = torch.ones(40, 64)
    out = epo._dense_export("field")
    assert int(out["1/a"]["depth"].count_nonzero()) == 48 * 64
    assert int(out["1/b.x"]["depth"].count_nonzero()) == 0
    assert "confidence" not in out["1/a"]
    assert "confidence" in out["1/b.x"]
