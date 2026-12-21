"""Weighted, robust affine depth-field projection (``EPOLM._project_depth_field``).

Verifies that zero-information edges (``h == 0``) do not pull or tilt the fit,
that binary ``h > 0`` masking avoids ``1 / (z^2 (1+a)^4)`` and ``1 / n_valid``
biases, that extreme ``a`` outliers are rejected by Huber IRLS, that excluded
edges stay clamped to the observed support range, that real ``lm_system``
``land["h"]`` integrates cleanly, and that ``_run_stage`` / ``forward`` only
retain cloned ``h`` at ``k == 1`` without extra Jacobian passes or allocations.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

from epo.epolm import EPOLM
from epo.lm_helpers import build_rows, lm_system, rotmat_to_quat
from epo.modules.base_module import BaseModule

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HW = (480, 640)


def _shell(xy, pad, hw=HW, device="cpu"):
    """A bare ``EPOLM`` carrying only what ``_project_depth_field`` reads."""
    lm = object.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    n = xy.shape[0]
    ids = {f"{i}.jpg": i for i in range(n)}
    lm.edges_padded = BaseModule(ids, xy.to(device), device)
    lm.pad_masks = BaseModule(ids, pad.to(device), device)
    hws = torch.tensor([hw] * n, dtype=torch.int32, device=device)
    lm.images_hw = BaseModule(ids, hws, device)
    return lm


def _grid_edges(n_img, n_pts, seed=0, hw=HW):
    """Random edges across the image, plus their normalised ``(1, x, y)`` basis."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n_img, n_pts, generator=g) * hw[1]
    y = torch.rand(n_img, n_pts, generator=g) * hw[0]
    xy = torch.stack([x, y], -1)
    xn = (x / hw[1] - 0.5) * 2
    yn = (y / hw[0] - 0.5) * 2
    A = torch.stack([torch.ones_like(xn), xn, yn], -1)
    return xy, A


def test_zero_information_edges_do_not_bias_or_tilt_the_fit():
    """Spatially clustered ``h == 0`` edges at 0 (single-lens) or lens scale
    (multi-lens) must not pull ``c0`` or induce a spurious tilt."""
    xy, A = _grid_edges(2, 2000, seed=1)
    pad = torch.ones(2, 2000, dtype=torch.bool)
    coef = torch.tensor([[0.05, 0.03, -0.02], [0.18, -0.025, 0.035]])
    true_a = torch.expm1((A @ coef[..., None])[..., 0])

    g = torch.Generator().manual_seed(2)
    h = torch.exp(torch.randn(2, 2000, generator=g))
    # Right 35 % of both images has zero information: image 0 sits at 0
    # (single-lens), image 1 at the per-lens scale +0.15 (multi-lens).
    zero_mask = A[..., 1] > 0.3
    h[zero_mask] = 0.0
    a = true_a.clone()
    a[0, zero_mask[0]] = 0.0
    a[1, zero_mask[1]] = 0.15

    _shell(xy, pad)._project_depth_field(a, h)
    obs = ~zero_mask
    assert float((a[obs] - true_a[obs]).abs().max()) < 1e-4
    # Excluded edges stay bounded within the observed support range.
    for i in range(2):
        lo, hi = true_a[i, obs[i]].min(), true_a[i, obs[i]].max()
        assert float(a[i, zero_mask[i]].min()) >= float(lo) - 1e-4
        assert float(a[i, zero_mask[i]].max()) <= float(hi) + 1e-4


def test_h_magnitude_causes_no_foreground_or_negative_a_bias():
    """Binary ``h > 0`` masking is invariant to ``1 / (z^2 (1+a)^4)`` and
    ``1 / n_valid`` spikes in ``h``."""
    xy, A = _grid_edges(2, 3000, seed=3)
    pad = torch.ones(2, 3000, dtype=torch.bool)
    g = torch.Generator().manual_seed(4)
    # Image 0: symmetric noise around a=0 with h ~ 1 / (z^2 (1+a)^4).
    la0 = 0.08 * torch.randn(3000, generator=g)
    a0 = torch.expm1(la0)
    z = torch.exp(torch.rand(3000, generator=g) * 2.0)
    h0 = 1.0 / (z**2 * (1.0 + a0) ** 4)
    # Image 1: 25 corner edges have 1000x median h and a +0.15 bias.
    coef1 = torch.tensor([0.04, 0.025, -0.02])
    true_a1 = torch.expm1(A[1] @ coef1)
    a1 = true_a1.clone()
    h1 = torch.exp(0.8 * torch.randn(3000, generator=g))
    spike = ((A[1, :, 1] < -0.6) & (A[1, :, 2] < -0.6)).nonzero().squeeze(1)[:25]
    h1[spike] = 1000.0 * h1.median()
    a1[spike] = torch.expm1(torch.log1p(true_a1[spike]) + 0.15)

    a = torch.stack([a0, a1])
    _shell(xy, pad)._project_depth_field(a, torch.stack([h0, h1]))
    assert abs(float(torch.log1p(a[0]).mean())) < 3e-3
    assert float((a[1] - true_a1).abs().max()) < 2e-3


def test_huber_irls_rejects_extreme_corner_outliers():
    """Informative edges clamped near ``-0.9`` in one corner must not skew the
    affine field (with or without ``h``)."""
    xy, A = _grid_edges(2, 2000, seed=5)
    pad = torch.ones(2, 2000, dtype=torch.bool)
    coef = torch.tensor([[0.04, 0.03, -0.02], [-0.03, 0.02, 0.04]])
    true_la = (A @ coef[..., None])[..., 0]
    g = torch.Generator().manual_seed(6)
    a0 = torch.expm1(true_la + 0.01 * torch.randn(2, 2000, generator=g))
    corner = (A[..., 1] > 0.4) & (A[..., 2] > 0.4)
    for i in range(2):
        idx = corner[i].nonzero().squeeze(1)[:120]
        a0[i, idx] = -0.9 if i == 0 else 3.0
    h = torch.exp(torch.randn(2, 2000, generator=g))

    for h_arg in (h, None):
        a = a0.clone()
        _shell(xy, pad)._project_depth_field(a, h_arg)
        err = (torch.log1p(a) - true_la).pow(2).mean().sqrt()
        assert float(err) < 4e-3


def test_few_informative_edges_fall_back_to_all_valid_edges():
    """Images with fewer than 50 informative edges fall back to all valid edges."""
    xy, _ = _grid_edges(2, 600, seed=7)
    pad = torch.ones(2, 600, dtype=torch.bool)
    h = torch.zeros(2, 600)
    h[0, :15] = 1.0  # < 50 informative edges
    a = torch.zeros(2, 600)
    a[0, :15] = 0.5  # spurious small subset
    a[1] = 0.12  # 0 informative edges (e.g. frozen / lens scale)

    _shell(xy, pad)._project_depth_field(a, h)
    assert float(a[0].abs().max()) < 1e-2
    assert torch.allclose(a[1], torch.full((600,), 0.12), atol=1e-4)


def test_corner_cluster_extrapolation_is_clamped_to_observed_support():
    """Informative edges squeezed into one corner cannot extrapolate wildly."""
    xy, A = _grid_edges(1, 3000, seed=8)
    pad = torch.ones(1, 3000, dtype=torch.bool)
    in_corner = (A[0, :, 1] > 0.72) & (A[0, :, 2] > 0.72)
    assert int(in_corner.sum()) >= 50
    g = torch.Generator().manual_seed(9)
    h = torch.where(in_corner[None], torch.ones(1, 3000), torch.zeros(1, 3000))
    a = torch.zeros(1, 3000)
    n_c = int(in_corner.sum())
    a[0, in_corner] = torch.expm1(0.04 + 0.03 * torch.randn(n_c, generator=g))

    _shell(xy, pad)._project_depth_field(a, h)
    assert torch.isfinite(a).all()
    lo, hi = a[0, in_corner].min(), a[0, in_corner].max()
    assert float(a[0].min()) >= float(lo) - 1e-6
    assert float(a[0].max()) <= float(hi) + 1e-6
    assert float((torch.log1p(a) - 0.04).abs().max()) < 0.05


def test_edge_cases_scale_invariance_and_invalid_entries():
    """Scale invariance in ``h``, untouched padding/non-finite slots, empty
    edges, and dtype preservation."""
    xy, A = _grid_edges(2, 400, seed=10)
    pad = torch.ones(2, 400, dtype=torch.bool)
    pad[:, -20:] = False
    pad[1] = False  # image with zero valid edges
    g = torch.Generator().manual_seed(11)
    a_base = torch.expm1(0.03 + 0.02 * A[..., 1] - 0.01 * A[..., 2])
    a_base[0, -20:] = 7.0
    a_base[0, 0], a_base[0, 1], a_base[1] = float("nan"), float("-inf"), 0.25
    h = torch.exp(torch.randn(2, 400, generator=g))
    h[0, 2], h[0, 3], h[0, 4] = float("nan"), float("inf"), -5.0

    outs = []
    for scale in (1e-25, 1.0, 1e25):
        a = a_base.clone()
        _shell(xy, pad)._project_depth_field(a, h * scale)
        assert a.dtype == a_base.dtype
        assert torch.equal(a[0, -20:], a_base[0, -20:])
        assert torch.isnan(a[0, 0]) and torch.isneginf(a[0, 1])
        assert torch.equal(a[1], a_base[1])
        outs.append(a[0, 2:-20])
    assert torch.allclose(outs[0], outs[1], atol=1e-6)
    assert torch.allclose(outs[1], outs[2], atol=1e-6)

    empty_a = torch.empty(2, 0)
    _shell(
        torch.empty(2, 0, 2), torch.empty(2, 0, dtype=torch.bool)
    )._project_depth_field(empty_a, torch.empty(2, 0))
    assert empty_a.shape == (2, 0)


def test_real_lm_system_land_h_feeds_project_depth_field():
    """Real ``lm_system`` ``land['h']`` on CPU: out-of-FOV and clamped edges
    get ``h == 0`` and are excluded from ``_project_depth_field``."""
    hw = (64, 64)
    xy, _ = _grid_edges(2, 240, seed=20, hw=hw)
    # Left 160 edges stay in-FOV; right 80 project past W=64 under t_x=+0.4.
    xy[0, :160, 0] = xy[0, :160, 0] * 0.5 + 8.0
    xy[0, 160:, 0] = 60.0
    xn, yn = (xy[..., 0] / hw[1] - 0.5) * 2, (xy[..., 1] / hw[0] - 0.5) * 2
    pad = torch.ones(2, 240, dtype=torch.bool)
    # Ramp DT: non-zero gradient everywhere; columns >= 46 exceed clamp_max=3.
    dt = torch.linspace(0.0, 4.0, hw[1]).expand(2, 1, *hw).contiguous().double()
    params = {
        "q": rotmat_to_quat(torch.eye(3, dtype=torch.float64).expand(2, 3, 3)),
        "t": torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]], dtype=torch.float64),
        "alpha": torch.zeros(1, dtype=torch.float64),
        "a": torch.zeros(2, 240, dtype=torch.float64),
    }
    geo = {
        "k_params": torch.tensor([[50.0, 32.0, 32.0]], dtype=torch.float64),
        "edges": xy.double(),
        "depth": torch.full((2, 240), 2.0, dtype=torch.float64),
        "pad": pad,
        "hw": torch.tensor([hw, hw], dtype=torch.int32),
        "dt_fields": dt,
    }
    rows = build_rows(torch.tensor([[0, 1, 0, 0]]), 2, 1, torch.device("cpu"))
    _, _, _, land = lm_system(
        params, geo, rows, 6 * 2 + 5, 1, need_jac=True, clamp_max=3.0,
        huber_delta=0.5, landmarks=True, backend="torch",
    )  # fmt: skip
    h = land["h"]
    obs0, zero0 = h[0] > 0, h[0] == 0
    assert int(obs0.sum()) >= 50 and int(zero0.sum()) >= 80
    true_a = torch.expm1(0.05 + 0.03 * xn[0] - 0.02 * yn[0]).double()
    a = params["a"].clone()
    a[0, obs0], a[0, zero0] = true_a[obs0], 0.0
    _shell(xy, pad, hw=hw)._project_depth_field(a, h)
    assert float((a[0, obs0] - true_a[obs0]).abs().max()) < 1e-4


def _stage_mock(end_accepted):
    """Bare ``EPOLM`` recording landmark passes through ``_run_stage``."""
    lm = object.__new__(EPOLM)
    lm._depth_free, lm.depth_mode = True, "pixel"
    lm.loss_list, lm.lm_log = [], []
    lm._active_mask = lambda depth, fix_first_pose: torch.tensor([True, True])
    lm._scale_active = lambda depth_active: False
    lm._photo_stage = lambda params, clamp, chunk: None
    hs = [torch.tensor([[1.0, 2.0, 0.0]]), torch.tensor([[3.0, 4.0, 0.0]])]
    built = []

    def jacobian(params, landmarks, row_cost, cost_kw, reads=None, scale_only=False):
        if not landmarks:
            return torch.tensor(2.0), None, None, None
        h = hs[0] if not built else hs[1]
        built.append(h)
        return torch.tensor(1.0), None, None, {"h": h, "V": None}

    def lm_step(st, active, depth_active, cost_kw, opts):
        if not depth_active or end_accepted:
            st["H"] = st["g"] = st["land"] = None
            return True, 0.0
        st["lam"] = 1e9
        return False, 0.0

    def refresh(st, phase, build, switch, kw, keep_h=False):
        if build:
            st["cost"], st["H"], st["g"], st["land"] = jacobian(
                st["params"], phase == 1 or switch, None, kw
            )

    lm._jacobian, lm._lm_step, lm._refresh = jacobian, lm_step, refresh
    return lm, hs


@pytest.mark.parametrize("end_accepted", [True, False])
def test_run_stage_retains_cloned_last_h_only_when_requested(end_accepted):
    """``_run_stage`` clears ``_last_h`` on entry, leaves it ``None`` unless
    ``keep_h=True``, and stores a clone (no CUDA-graph pool aliasing)."""
    opts = {
        "huber_delta": 0.5, "chunk_rows": 64, "schedule": "pose_then_depth",
        "fix_first_pose": True, "lambda_init": 1e-1, "lambda_max": 1e5,
        "lambda_update": True, "rtol": 1e-4,
    }  # fmt: skip
    lm, _ = _stage_mock(end_accepted)
    lm._last_h = torch.zeros(1, 3)  # stale from an earlier stage: must clear
    lm._run_stage({"a": torch.zeros(1, 3)}, 1.5, 3, 0, 10, (None, None, 5), **opts)
    assert lm._last_h is None

    lm, hs = _stage_mock(end_accepted)
    lm._run_stage(
        {"a": torch.zeros(1, 3)}, 1.5, 3, 0, 10, (None, None, 5), keep_h=True, **opts
    )
    expect = hs[1] if end_accepted else hs[0]
    assert torch.equal(lm._last_h, expect) and lm._last_h is not expect
    lm._drop_graphs()
    assert lm._last_h is None


def _forward_shell():
    """Minimal ``EPOLM`` shell for testing ``forward``'s anneal-1 wiring."""
    xy, _ = _grid_edges(2, 80, seed=14)
    lm = _shell(xy, torch.ones(2, 80, dtype=torch.bool))
    lm.device, lm.dtype = torch.device("cpu"), torch.float32
    lm.intr_optim = {"f": True, "k1": False, "k2": False, "cx": False, "cy": False}
    lm.lm_params = {"a": torch.zeros(2, 80)}
    lm.fixed_mask = torch.zeros(2, dtype=torch.bool)
    lm.free_mask = torch.ones(2, dtype=torch.bool)
    lm.images_cams_ids = torch.tensor([[0, 0], [1, 0]])
    lm.timings, lm.num_pairs, lm.images_size = {}, 1, 512
    lm._top_up = lm._mag = lm._geometry_graph = None
    lm._rows = {}
    lm.poses = SimpleNamespace(_graphed_mlp=None)
    lm._warm_pending, lm._depth_free, lm.depth_mode = False, True, "pixel"
    lm._lens_groups = lambda: torch.zeros(1, dtype=torch.long)
    lm.set_fixed_images = lm._check_last_stage_options = lambda *a: None
    lm.set_depth_mode = lm.set_pairs = lm._warm_up = lambda *a: None
    lm._principal_point_prior = lm._check_tangent = lambda *a: None
    lm._tangent_setup = lm._oriented_rebin = lambda *a: None
    lm._run_coarse = lambda p, *a: (p, 0, 0.0)
    lm._last_stage = lambda p, s, *a: (p, s, 0.0)
    lm._refit_depth = lambda p, *a: p
    lm._sync = lm.compute_mre = lambda: None
    lm._write_back = lambda p: None
    lm.edge_extractor = SimpleNamespace()
    return lm


@pytest.mark.parametrize(
    "case", ["cached", "fallback", "pose_schedule", "frozen_depth"]
)
def test_forward_anneal1_h_wiring_and_fallback_guards(case):
    """``forward`` sets ``keep_h`` only on ``k == 1``, reuses ``_last_h`` when
    present, falls back to ``_jacobian`` when missing, and skips depth
    projection and refitting for ``schedule='pose'`` or frozen depth."""
    lm = _forward_shell()
    lm._depth_free = case != "frozen_depth"
    h_cached, h_fallback = torch.ones(2, 80), torch.full((2, 80), 2.0)
    jac_calls, seen_h, refit_calls, keep_flags = [], [], [], []

    def run_stage(p, clamp, stage, step, iters, auc, **o):
        keep_flags.append(bool(o.get("keep_h")))
        lm._last_h = h_cached if case == "cached" and o.get("keep_h") else None
        lm.loss_list.append(0.0)
        return p, step + 1, 0.0

    def jacobian(p, landmarks, row_cost, kw, reads=None):
        jac_calls.append((landmarks, kw))
        return torch.tensor(0.0), None, None, {"h": h_fallback}

    lm._run_stage, lm._jacobian = run_stage, jacobian
    lm._project_depth_field = lambda a, h=None: seen_h.append(h)
    lm._refit_depth = lambda p, *a: (refit_calls.append(a), p)[1]

    lm.forward(
        clamp_max=(3.0,), huber_delta=0.5, fine_edges=None, mutual_check=None,
        oriented=None, tangent=None, photometric=False, top_up_at=None,
        warm_start=False, multi_start=False, restart_last=0, anneal=2,
        depth_field="affine",
        schedule="pose" if case == "pose_schedule" else "depth_last",
    )  # fmt: skip
    assert lm._last_h is None
    if case == "cached":
        assert keep_flags == [True, False] and len(seen_h) == 1
        assert seen_h[0] is h_cached and jac_calls == [] and len(refit_calls) == 1
    elif case == "fallback":
        assert keep_flags == [True, False] and len(seen_h) == 1
        assert seen_h[0] is h_fallback and len(jac_calls) == 1
        assert jac_calls[0][0] is True and jac_calls[0][1]["clamp_max"] == 1.5
        assert len(refit_calls) == 1
    else:
        assert keep_flags == [False, False]
        assert seen_h == [] and jac_calls == [] and refit_calls == []


def test_project_depth_field_preserves_fixed_images():
    """Frozen images (``free_mask == False``) must not be modified in place."""
    xy, _ = _grid_edges(2, 80, seed=21)
    pad = torch.ones(2, 80, dtype=torch.bool)
    lm = _shell(xy, pad)
    lm.free_mask = torch.tensor([False, True])
    a = torch.zeros(2, 80)
    a[0, ::2] = 0.44
    a[1, ::2] = 0.44
    a0 = a.clone()
    lm._project_depth_field(a)
    assert torch.equal(a[0], a0[0])
    assert not torch.equal(a[1], a0[1])


@cuda
def test_cuda_parity_and_determinism():
    """CUDA and CPU match to float32 tolerance, and CUDA is bit-deterministic."""
    xy, A = _grid_edges(4, 2000, seed=12)
    pad = torch.ones(4, 2000, dtype=torch.bool)
    g = torch.Generator().manual_seed(13)
    coef = 0.05 * torch.randn(4, 3, generator=g)
    a0 = torch.expm1(
        (A @ coef[..., None])[..., 0] + 0.015 * torch.randn(4, 2000, generator=g)
    )
    a0[:, :100] = -0.9
    h = torch.exp(torch.randn(4, 2000, generator=g))
    h[:, -500:] = 0.0

    a_cpu = a0.clone()
    _shell(xy, pad, device="cpu")._project_depth_field(a_cpu, h)
    a_g1, a_g2 = a0.cuda(), a0.cuda()
    _shell(xy, pad, device="cuda")._project_depth_field(a_g1, h.cuda())
    _shell(xy, pad, device="cuda")._project_depth_field(a_g2, h.cuda())

    assert torch.equal(a_g1, a_g2)
    assert torch.allclose(a_g1.cpu(), a_cpu, atol=1e-6)
