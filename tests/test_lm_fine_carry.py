"""Tests for carrying per-image affine depth into the fine stage."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_visible_edges import _synthetic_scene as _base_scene

from epo.epolm import _CARRY_SHRINK, EPOLM, SolverConfig
from epo.modules.base_module import BaseModule


def _shrink(pred, use):
    m2 = torch.where(use, pred.square(), 0.0).sum(dim=-1) / use.sum(dim=-1).clamp(min=1)
    return m2 / (m2 + _CARRY_SHRINK**2)


def _basis(xy, hw):
    h, w = float(hw[0]), float(hw[1])
    x, y = (xy[..., 0].double() / w - 0.5) * 2, (xy[..., 1].double() / h - 0.5) * 2
    return torch.stack([torch.ones_like(x), x, y], dim=-1)


def _shell(xy, pad, hw):
    """Minimal ``EPOLM`` for unit-testing fine-stage depth transfer."""
    lm = object.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    lm.device = torch.device("cpu")
    n = xy.shape[0]
    ids = {f"{i}.jpg": i for i in range(n)}
    lm.edges_padded = BaseModule(ids, xy, "cpu")
    lm.pad_masks = BaseModule(ids, pad, "cpu")
    lm.images_hw = BaseModule(ids, torch.tensor([hw] * n, dtype=torch.int32), "cpu")
    lm.sampled_depth = SimpleNamespace(depth=torch.ones_like(pad, dtype=torch.float32))
    lm.timings = {"lm_compile": 0.0, "total_loading": 0.0}
    lm.last_stage_info = {}
    lm._on_cfg = None
    lm._warm_up = lambda *args: None
    lm._last_stage = lambda params, step, *args, **kw: (params, step, 0.0)
    return lm


def _rand_edges(n_img, n_pts, hw, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n_img, n_pts, generator=g) * hw[1]
    y = torch.rand(n_img, n_pts, generator=g) * hw[0]
    return torch.stack([x, y], dim=-1)


def _swap_to(lm, xy_new, pad_new, hw_new):
    """Stub ``_prepare_fine_stage`` to replace edges at a new resolution."""
    n = xy_new.shape[0]
    ids = {f"{i}.jpg": i for i in range(n)}

    def prepare(params, detector_params, size):
        lm.edges_padded = BaseModule(ids, xy_new, "cpu")
        lm.pad_masks = BaseModule(ids, pad_new, "cpu")
        lm.images_hw = BaseModule(
            ids, torch.tensor([hw_new] * n, dtype=torch.int32), "cpu"
        )
        lm.sampled_depth = SimpleNamespace(
            depth=torch.ones_like(pad_new, dtype=torch.float32)
        )
        return params

    lm._prepare_fine_stage = prepare


def _run_fine(lm, h=None):
    """Invoke ``_fine_stage`` with minimal stubbed arguments."""
    opts = {"huber_delta": 0.5, "chunk_rows": 512}
    return lm._fine_stage(
        lm.lm_params, {}, 0, 5, (None, None, 5), opts, (3.0, 2, None), h=h
    )


def _synthetic_scene():
    """Small 3-view synthetic scene with depth error for end-to-end carry."""
    return _base_scene(occluder=False, max_edges=256)


def test_carry_depth_off_is_bit_for_bit_identical():
    """Default ``carry_depth=False`` matches omitting the flag bit for bit."""
    cfg = SolverConfig(
        clamp_max=(10.0, 3.0),
        fine_edges={"sigma": 1.33, "kernel_size": 7},
        fine_size=None,
        anneal=0,
        restart_last=0,
        oriented=None,
        tangent=None,
        photometric=False,
        max_num_iterations=8,
        max_coarse_iterations=4,
        max_total_iterations=16,
    )
    a, b = _synthetic_scene(), _synthetic_scene()
    a.forward(cfg)
    b.forward(cfg.replace(carry_depth=False))
    for k in ("q", "t", "alpha", "a"):
        assert torch.equal(a.lm_params[k], b.lm_params[k])
    assert a.loss_list == b.loss_list and a.lm_log == b.lm_log

    c, seen_a0 = _synthetic_scene(), []
    orig_last = c._last_stage

    def spy_last(params, step, iters, auc, opts, last, prefix=""):
        if prefix == "fine_":
            seen_a0.append(params["a"].clone())
        return orig_last(params, step, iters, auc, opts, last, prefix=prefix)

    c._last_stage = spy_last
    c.forward(cfg.replace(carry_depth=True))
    assert len(seen_a0) == 1 and bool((seen_a0[0] != 0).any())


def test_known_plane_recovers_at_another_image_size():
    """An affine plane transfers across image sizes and clamps to old range."""
    hw_old, hw_new = (48, 64), (96, 128)
    xy_old = _rand_edges(2, 400, hw_old, seed=1)
    pad_old = torch.ones(2, 400, dtype=torch.bool)
    pad_old[:, -20:] = False
    A_old = _basis(xy_old, hw_old)
    coef = torch.tensor([[0.10, 0.04, -0.03], [-0.08, -0.06, 0.04]], dtype=torch.double)
    la_old = (A_old @ coef[..., None])[..., 0]
    a_old = torch.expm1(la_old).float()
    a_old[:, -20:] = 9.0
    a_old[0, :10] = -0.85

    # Image 1 only observes the central strip; corners must clamp to its range.
    obs = pad_old.clone()
    obs[1] = pad_old[1] & (A_old[1, :, 1].abs() < 0.5) & (A_old[1, :, 2].abs() < 0.5)
    lm = _shell(xy_old, pad_old, hw_old)
    lm.lm_params = {"a": a_old.clone(), "q": torch.zeros(2, 4)}

    xy_new = _rand_edges(2, 500, hw_new, seed=2)
    pad_new = torch.ones(2, 500, dtype=torch.bool)
    pad_new[:, -30:] = False
    _swap_to(lm, xy_new, pad_new, hw_new)

    a_new = _run_fine(lm, obs.float())[0]["a"]
    assert a_new.shape == (2, 500)
    assert torch.equal(a_new[:, -30:], torch.zeros(2, 30))

    A_new = _basis(xy_new, hw_new)
    w = _shrink(la_old, obs)[:, None]
    lo = torch.where(obs, la_old, float("inf")).amin(1, keepdim=True) * w
    hi = torch.where(obs, la_old, float("-inf")).amax(1, keepdim=True) * w
    expected = ((A_new @ coef[..., None])[..., 0] * w).clamp(min=lo, max=hi)
    got = torch.log1p(a_new.double())
    assert float((got[pad_new] - expected[pad_new]).abs().max()) < 5e-4


def test_few_or_no_usable_edges_stay_zero():
    """Images with 0 or fewer than 50 usable edges stay at 0."""
    hw_old, hw_new = (64, 64), (80, 96)
    xy_old = _rand_edges(3, 200, hw_old, seed=3)
    pad_old = torch.ones(3, 200, dtype=torch.bool)
    A_old = _basis(xy_old, hw_old)
    coef0 = torch.tensor([0.12, 0.03, -0.02], dtype=torch.double)
    a_old = torch.zeros(3, 200)
    a_old[0] = torch.expm1(A_old[0] @ coef0).float()
    a_old[2, :49] = 0.8

    h = torch.zeros(3, 200)
    h[0], h[2, :49] = 1.0, 1.0
    lm = _shell(xy_old, pad_old, hw_old)
    lm.lm_params = {"a": a_old.clone(), "q": torch.zeros(3, 4)}

    xy_new = _rand_edges(3, 180, hw_new, seed=4)
    _swap_to(lm, xy_new, torch.ones(3, 180, dtype=torch.bool), hw_new)
    a_new = _run_fine(lm, h)[0]["a"]
    assert torch.equal(a_new[1], torch.zeros(180))
    assert torch.equal(a_new[2], torch.zeros(180))
    A_new = _basis(xy_new, hw_new)
    p0 = A_old[0] @ coef0
    w0 = _shrink(p0, torch.ones_like(p0, dtype=torch.bool))
    expect0 = (A_new[0] @ coef0 * w0).clamp(min=p0.min() * w0, max=p0.max() * w0)
    assert float((torch.log1p(a_new[0].double()) - expect0).abs().max()) < 1e-4


def test_unseen_lens_scale_edges_do_not_bias_carry():
    """Edges with ``h == 0`` but non-zero lens scale ``a`` are excluded."""
    hw = (64, 64)
    xy = _rand_edges(1, 400, hw, seed=5)
    pad = torch.ones(1, 400, dtype=torch.bool)
    A = _basis(xy, hw)
    coef = torch.tensor([0.05, 0.03, -0.02], dtype=torch.double)
    true_la = (A[0] @ coef).float()
    a_old = torch.expm1(true_la)[None].clone()
    unseen = A[0, :, 1] > 0.2
    a_old[0, unseen] = 0.25
    lm = _shell(xy, pad, hw)
    lm.lm_params = {"a": a_old, "q": torch.zeros(1, 4)}
    _swap_to(lm, xy.clone(), pad.clone(), hw)

    got = torch.log1p(_run_fine(lm, (~unseen)[None].float())[0]["a"][0].double())
    obs = ~unseen
    w = _shrink(true_la.double(), obs)
    assert float((got[obs] - true_la[obs].double() * w).abs().max()) < 1e-4


def test_carry_shrinkage_keeps_large_and_damps_small():
    """Large corrections carry almost fully; tiny ones shrink toward 0."""
    hw = (64, 64)
    xy = _rand_edges(2, 300, hw, seed=9)
    pad = torch.ones(2, 300, dtype=torch.bool)
    a_old = torch.stack(
        [torch.expm1(torch.full((300,), 0.10)), torch.expm1(torch.full((300,), 0.002))]
    )
    lm = _shell(xy, pad, hw)
    lm.lm_params = {"a": a_old, "q": torch.zeros(2, 4)}
    _swap_to(lm, xy.clone(), pad.clone(), hw)
    got = torch.log1p(_run_fine(lm, torch.ones(2, 300))[0]["a"].double())
    assert float(got[0].mean()) / 0.10 > 0.98
    assert float(got[1].mean()) / 0.002 < 0.05


def test_retest_drop_graphs_preserves_carry_h():
    """``retest_pairs`` dropping graphs at ``'last'`` does not wipe carried ``h``."""
    scene = _synthetic_scene()
    seen_h = []
    orig_retest = scene.retest_pairs
    orig_fit = scene._fit_fine_depth

    def retest_drop(params=None, magnification=True):
        scene._drop_graphs()
        return orig_retest(params, magnification)

    def spy_fit(params, h=None):
        seen_h.append(h)
        return orig_fit(params, h)

    scene.retest_pairs = retest_drop
    scene._fit_fine_depth = spy_fit
    scene.forward(
        SolverConfig(
            clamp_max=(10.0, 3.0),
            fine_edges={"sigma": 1.33, "kernel_size": 7},
            fine_size=None,
            anneal=0,
            restart_last=0,
            oriented=None,
            tangent=None,
            photometric=False,
            carry_depth=True,
            max_num_iterations=8,
            max_coarse_iterations=4,
            max_total_iterations=16,
        )
    )
    assert len(seen_h) == 1 and seen_h[0] is not None and bool((seen_h[0] > 0).any())
    assert scene._last_h is None
