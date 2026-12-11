"""The featuremetric term fused into the Triton row kernels vs the torch chain
(needs a GPU).

EPO-LM's feature stage (``EPOLM._feature_stage``) scores the feature points
alone (the pad is emptied) with the Tukey-weighted, whitened featuremetric
residual of ``lm_helpers.residuals._feature_terms``. With ``geo["feat"]`` the
kernels (``triton_dev.lm_helpers.system.common._sample_feat``) must assemble
the same cost, normal equations and landmark terms as ``lm_row_blocks``, in
every layout the stage runs in production: pinhole, radial ``k1`` / ``k2``
with the extended layout, anisotropic pixels, live bounds, half-precision
maps, and rows that sample a pyramid level (no map: masked).
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_lm_jacobian import ASPECT, CLAMP, DELTA, MIN_DEPTH
from test_lm_triton import _cuda_problem

from epo.lm_helpers import lm_system
from epo.lm_helpers.dense_features import normalized, sample_bicubic

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernels need a GPU"
)


@pytest.fixture(autouse=True)
def _full_fp32_matmul():
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(prev)


def _smooth_maps(g, n_img, H, W, channels):
    maps = torch.randn(n_img, H, W, channels, generator=g)
    maps = maps.cumsum(1).cumsum(2) / max(H, W)
    return maps - maps.mean(dim=(1, 2), keepdim=True) + 0.3


def _feature_problem(seed=5, channels=8, half=True, cutoff=1.0, **kw):
    """``_cuda_problem`` (per-pixel depth) with feature maps of ``1.5 x
    1.25`` the canvas measuring the pad's edges (the pad is emptied, as in
    the stage). ``half``: the maps in float16, as the stage stores them.
    """
    canvas = 64
    base, geo, rows, num_pairs = _cuda_problem(
        seed=seed, n_img=4, n_pts=1024, canvas=canvas, **kw
    )
    g = torch.Generator().manual_seed(seed + 100)
    n_img = base["q"].shape[0]
    sx, sy = 1.5, 1.25
    maps = _smooth_maps(g, n_img, int(canvas * sy), int(canvas * sx), channels)
    maps = maps.cuda()
    if half:
        maps = maps.half()
    scale = torch.tensor([[sx, sy]], device="cuda").expand(n_img, 2).contiguous()
    mask = geo["pad"].clone()
    geo["pad"] = torch.zeros_like(geo["pad"])
    xy = geo["edges"]
    ref = sample_bicubic(
        maps, torch.arange(n_img, device="cuda"), (xy[..., 0] + 0.5) * sx - 0.5,
        (xy[..., 1] + 0.5) * sy - 0.5, grad=False,
    )  # fmt: skip
    ref = ref + 0.2 * torch.randn(ref.shape, generator=g).cuda()  # not a match
    geo["feat"] = {
        "maps": maps, "mask": mask, "src": normalized(ref), "scale": scale,
        "cutoff": cutoff,
    }  # fmt: skip
    return base, geo, rows, num_pairs


def _both(base, geo, rows, num_pairs):
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    kw = {
        "clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH,
        "need_jac": True,
    }  # fmt: skip
    n_c = 6 * N + 5 * C
    ref = lm_system(base, geo, rows, n_c, num_pairs, backend="torch", **kw)
    out = lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)
    return ref, out


def _assert_close(ref, out, tol=1e-4):
    c0, H0, g0, l0 = ref
    c1, H1, g1, l1 = out
    assert float(c0) > 0 and H0.abs().max() > 0, "degenerate problem"
    assert abs(float(c1 - c0)) < tol * abs(float(c0))
    assert (H1 - H0).abs().max() < tol * H0.abs().max()
    assert (g1 - g0).abs().max() < tol * g0.abs().max()
    for k in ("h", "g", "V"):
        assert (l1[k] - l0[k]).abs().max() < tol * l0[k].abs().max(), k


@pytest.mark.parametrize("channels", [4, 8])
def test_pinhole_system_matches_torch(channels):
    """Cost, normal equations and landmark terms, with 4 and 8 channels."""
    prob = _feature_problem(channels=channels)
    _assert_close(*_both(*prob))


@pytest.mark.parametrize("half", [True, False])
def test_map_dtype(half):
    """Half and float maps give the torch chain's numbers either way."""
    prob = _feature_problem(seed=6, half=half)
    _assert_close(*_both(*prob))


@pytest.mark.parametrize("k2", [None, (-0.06, 0.04)])
def test_extended_radial_system_matches_torch(k2):
    """Radial ``k1`` (and ``k2``) with the extended layout: the production
    layout of the SIMPLE_RADIAL datasets."""
    base, geo, rows, num_pairs = _feature_problem(seed=7, rows_kw={"ext": True})
    base["k1"] = torch.tensor((0.05, -0.03), device="cuda")
    if k2 is not None:
        base["k2"] = torch.tensor(k2, device="cuda")
    _assert_close(*_both(base, geo, rows, num_pairs))


def test_aspect_and_live_match_torch():
    """Anisotropic pixels and per-image live bounds (edge blocks skipped)."""
    base, geo, rows, num_pairs = _feature_problem(seed=8, aspect=ASPECT)
    mask = geo["feat"]["mask"]
    idx = torch.arange(mask.shape[1], device="cuda") + 1
    geo["live"] = torch.where(mask, idx, 0).max(1).values.to(torch.int32)
    _assert_close(*_both(base, geo, rows, num_pairs))


def test_tukey_cutoff_matters():
    """Edges past the cutoff cost a constant and pull nothing on both
    backends: a smaller cutoff changes the system the same way."""
    base, geo, rows, num_pairs = _feature_problem(seed=9)
    ref, out = _both(base, geo, rows, num_pairs)
    geo["feat"]["cutoff"] = 0.5
    ref2, out2 = _both(base, geo, rows, num_pairs)
    _assert_close(ref2, out2)
    assert abs(float(ref2[0] - ref[0])) > 1e-3 * abs(float(ref[0]))
    assert abs(float(out2[0] - out[0])) > 1e-3 * abs(float(out[0]))


def test_level_rows_are_masked():
    """A row that samples a pyramid level (``rows["dt_idx"] != tgt``) has no
    feature map: its points count for nothing on both backends."""
    base, geo, rows, num_pairs = _feature_problem(seed=10)
    tgt = rows["tgt"]
    m = tgt.shape[0]
    rows = dict(rows)
    lvl = torch.zeros(m, device="cuda")
    dt_idx = tgt.clone()
    dt_idx[::3] = (tgt[::3] + 1) % base["q"].shape[0]  # every third row: a level
    rows.update(dt_idx=dt_idx, lvl=lvl, hw_t=geo["hw"][tgt])
    ref, out = _both(base, geo, rows, num_pairs)
    _assert_close(ref, out)
    plain = {**rows}
    for k in ("dt_idx", "lvl", "hw_t"):
        del plain[k]
    full = lm_system(
        base, geo, plain, 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0],
        num_pairs, backend="triton", clamp_max=CLAMP, huber_delta=DELTA,
        min_depth=MIN_DEPTH, need_jac=False,
    )[0]  # fmt: skip
    changed = abs(float(full - out[0])) > 1e-3 * abs(float(full))
    assert changed, "masking changed nothing"
