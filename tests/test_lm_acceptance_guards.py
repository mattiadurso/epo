"""LM acceptance, empty-row ceiling, and physical feasibility guards.

Verifies that:
1. Emptying a camera's rows scores the stage saturation ceiling rather than
   ``0.0``, preventing camera disconnection in ``_line_search`` and ``_run_stage``
   while still allowing a genuine global improvement when a single fringe row
   empties.
2. Zero-weight rows (``rows["w"] == 0``) incur zero empty-row penalty.
3. Feature-stage empty-row penalties handle scalar cutoffs, per-row 1-D
   ``cutoff_buf`` tensors, and ``NaN`` cutoffs cleanly.
4. Non-positive focal lengths (``1 + alpha <= 0``) and majority non-positive
   corrected depths are rejected in ``_run_stage`` and ``_refit_depth``.
5. ``_line_search`` ignores ``NaN`` probes (preserving finite improvements and
   handoff state) and respects ``s_max``.
6. Torch ``lm_system`` populates ``row_cost["cnt"]`` for both cost and Jacobian
   passes, matching the Triton path.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epolm import EPOLM
from epo.lm_helpers import build_rows, lm_row_terms, lm_system, quat_to_rotmat
from epo.lm_helpers.system import _row_inputs
from epo.losses.dt_loss import compute_distance_field


def _three_cam_lm(col0, col12, opt_focal=False, device="cpu"):
    """Minimal 3-camera ``EPOLM`` on a 64x64 vertical-line scene."""
    dev = torch.device(device)
    H = W = 64
    ys = torch.arange(1, H - 1, dtype=torch.float32, device=dev)
    edges, dts = [], []
    for col in (col0, col12, col12):
        em = torch.zeros(H, W, dtype=torch.float32, device=dev)
        em[1 : H - 1, col] = 1.0
        dts.append(compute_distance_field(em, device=dev))
        edges.append(torch.stack([torch.full_like(ys, float(col)), ys], -1))
    E = torch.stack(edges)
    pad = torch.ones(3, len(ys), dtype=torch.bool, device=dev)
    lm = object.__new__(EPOLM)
    lm.device, lm.dtype = dev, torch.float32
    lm.num_images, lm._n_cam, lm.num_pairs = 3, 1, 3
    lm._n_pose, lm.n_cam_params = 18, 23
    lm.n_params = 23
    lm._lm_ext, lm._smooth_Q, lm._cam_scale = False, None, False
    lm._depth_free = True
    lm._on_cfg = lm._on = lm._on_cache = lm._fstage = None
    lm._prior_on, lm._pp_prior, lm.rx_info = False, None, {}
    lm._graph = lm._graph_key = lm._solve_graph = lm._last_h = None
    lm._graph_h = lm._graph_h_key = None
    lm._jac_graphs = {}
    lm.loss_list, lm.lm_log = [], []
    lm.free_mask = torch.ones(3, dtype=torch.bool, device=dev)
    lm.fixed_mask = torch.zeros(3, dtype=torch.bool, device=dev)
    lm.dropped_mask = torch.zeros(3, dtype=torch.bool, device=dev)
    lm._fixed_poses = False
    lm._intr_act = {
        "f": opt_focal,
        "k1": False,
        "k2": False,
        "cx": False,
        "cy": False,
    }
    ns = SimpleNamespace
    lm.intrinsics = ns(
        k_params=torch.tensor([[64.0, 31.5, 31.5]], device=dev),
        aspect=torch.ones(1, device=dev),
    )
    lm.edges_padded, lm.pad_masks = ns(params=E), ns(params=pad)
    lm.sampled_depth = ns(depth=torch.ones(3, len(ys), device=dev), min_depth=1e-3)
    lm.images_hw = ns(params=torch.tensor([[H, W]] * 3, dtype=torch.int32, device=dev))
    lm.dt_fields = ns(params=torch.stack(dts)[:, None])
    pairs = torch.tensor([[0, 1, 0, 0], [0, 2, 0, 0], [1, 2, 0, 0]], device=dev)
    lm._rows = build_rows(pairs, 3, 1, dev)
    lm._new_probe_graph()
    t = torch.tensor(
        [[0.0, 0.0, 0.0], [-0.8 / 64, 0.0, 0.0], [-0.8 / 64, 0.0, 0.0]], device=dev
    )
    params = {
        "q": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, device=dev),
        "t": t,
        "alpha": torch.zeros(1, device=dev),
        "a": torch.zeros(3, len(ys), device=dev),
    }
    return lm, params


def _row_counts(lm, params):
    args = _row_inputs(
        params,
        lm._geo(),
        lm._rows,
        slice(None),
        quat_to_rotmat(params["q"]),
        params["t"],
    )
    return lm_row_terms(*args, clamp_max=25.0, huber_delta=0.5)[1].tolist()


_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
def test_lm_rejects_empty_row_escape_via_ceiling(device):
    """Line search must not pick a disconnected 0-cost camera step."""
    lm, params = _three_cam_lm(42, 21, device=device)
    assert _row_counts(lm, params) == [62] * 6

    opts = {"huber_delta": 0.5, "chunk_rows": 64, "schedule": "pose"}
    out, _, _ = lm._run_stage(params, 25.0, 0, 0, 1, (None, None, 10), **opts)
    # Without the ceiling penalty, scale=8 drops 4 of 6 rows to 0 and scores 0.0.
    assert _row_counts(lm, out) == [62] * 6
    assert lm.lm_log[0][-1] == 4.0
    assert lm.loss_list[-1] > 0.0

    # Disconnecting camera 0 must score strictly higher than the full-support state.
    bad = {k: v.clone() for k, v in out.items()}
    bad["t"][0, 0] += 100.0
    assert _row_counts(lm, bad) == [0, 0, 62, 0, 0, 62]
    kw = {"clamp_max": 25.0, "huber_delta": 0.5, "chunk_rows": 64}
    rc_good, rc_bad = {}, {}
    c_good = float(lm._evaluate(out, False, row_cost=rc_good, **kw)[0])
    c_bad_raw = lm._evaluate(bad, False, row_cost=rc_bad, **kw)[0]
    base_active = lm._active_rows(rc_good)
    c_bad = float(lm._guard_candidate(bad, c_bad_raw, rc_bad, base_active, kw))
    assert c_bad > c_good


def test_empty_row_ceiling_allows_single_fringe_row_drop():
    """Dropping 1 fringe row must not hard-veto a genuine multi-row improvement."""
    lm = object.__new__(EPOLM)
    lm.num_pairs = 50
    lm._rows = {}
    lm._fstage = None
    kw = {"clamp_max": 3.0, "huber_delta": 0.5}
    # 100 rows: 1 drops to 0 (penalty ~1.375 / 50 = 0.0275), net cost falls by 0.5.
    cnt_old = torch.full((100,), 20, dtype=torch.int32)
    cnt_new = cnt_old.clone()
    cnt_new[0] = 0
    base_active = lm._active_rows({"cnt": cnt_old})
    pen_none = float(lm._empty_row_penalty(base_active & (cnt_old == 0), kw))
    pen_one = float(lm._empty_row_penalty(base_active & (cnt_new == 0), kw))
    assert pen_none == 0.0
    assert pen_one == pytest.approx(1.375 * (1.0 + 1e-5) / 50.0, rel=1e-6)
    # _infeasible must not hard-veto a 1-row drop when 99 rows remain active.
    cand = {"alpha": torch.zeros(1)}
    bad = lm._infeasible(cand, {"cnt": cnt_new}, base_active)
    assert not bool(bad.item())
    # Total support collapse (all 100 rows -> 0) IS rejected as infeasible.
    bad_all = lm._infeasible(cand, {"cnt": torch.zeros_like(cnt_old)}, base_active)
    assert bool(bad_all.item())


@pytest.mark.parametrize("device", _DEVICES)
def test_saturated_live_state_beats_emptied_camera(device):
    """Fp32 1/n rounding on saturated rows must not let an emptied camera win."""
    lm, live = _three_cam_lm(30, 20, device=device)
    live["t"][:, 0] = torch.tensor([0.0, 0.0, 10.0], device=device) / 64.0
    lm.pad_masks.params[:, 7:] = False
    blank = {k: v.clone() for k, v in live.items()}
    blank["t"][:, 0] = torch.tensor([0.0, 100.0, -100.0], device=device)
    kw = {"clamp_max": 3.0, "huber_delta": 0.5, "chunk_rows": 64}
    rc_live, rc_blank = {}, {}
    c_live = float(lm._evaluate(live, False, row_cost=rc_live, **kw)[0])
    c_blank_raw = lm._evaluate(blank, False, row_cost=rc_blank, **kw)[0]
    base_active = lm._active_rows(rc_live)
    c_blank = float(lm._guard_candidate(blank, c_blank_raw, rc_blank, base_active, kw))
    assert c_blank > c_live


@pytest.mark.parametrize("device", _DEVICES)
def test_joint_step_rejects_nonpositive_focal(device):
    """Joint LM must reject candidates with ``1 + alpha <= 0`` (negative f)."""
    lm, params = _three_cam_lm(31, 32, opt_focal=True, device=device)
    lm._active_mask = lambda: torch.tensor(
        [False] * 18 + [True, False, False, False, False], device=lm.device
    )
    opts = {"huber_delta": 0.5, "chunk_rows": 64, "schedule": "joint"}
    out, _, _ = lm._run_stage(params, 25.0, 0, 0, 1, (None, None, 10), **opts)
    assert float(1.0 + out["alpha"][0]) > 0.0
    assert _row_counts(lm, out) == [62] * 6


@pytest.mark.parametrize("device", _DEVICES)
def test_refit_depth_and_joint_step_reject_nonpositive_depth(device):
    """Both ``_refit_depth`` and joint LM reject negative corrected depths."""
    lm, p = _three_cam_lm(30, 28, device=device)
    p["t"][:, 0] = torch.tensor([0.0, -0.5, -0.5], device=device) / 64.0
    q = lm._refit_depth(p, 3.0, 0.5, 64, iters=3)
    assert float((1.0 + q["a"]).min()) > 0.0
    assert _row_counts(lm, q) == [62] * 6

    # One surviving edge cannot mask 61 negative depth corrections in joint LM.
    lm2, p2 = _three_cam_lm(30, 28, device=device)
    p2["t"][:, 0] = torch.tensor([0.0, -0.5, -0.5], device=device) / 64.0
    for i, col in enumerate((50, 49, 49)):
        lm2.edges_padded.params[i, -1, 0] = float(col)
        lm2.sampled_depth.depth[i, -1] = 0.5
        em = torch.zeros(64, 64, device=device)
        for pt in lm2.edges_padded.params[i]:
            em[int(pt[1]), int(pt[0])] = 1.0
        lm2.dt_fields.params[i, 0] = compute_distance_field(em, device=device)
    lm2._fixed_poses = True
    opts = {"huber_delta": 0.5, "chunk_rows": 64, "schedule": "joint"}
    out, _, _ = lm2._run_stage(p2, 3.0, 0, 0, 1, (None, None, 10), **opts)
    assert float((1.0 + out["a"]).min()) > 0.0


def test_zero_weight_row_does_not_penalize_or_veto():
    """Dropping a zero-weight top-up row must not add penalty or block LM."""
    lm, p = _three_cam_lm(31, 32)
    p["t"][:, 0] = torch.tensor([0.0, 0.0, -31.9999]) / 64.0
    lm.sampled_depth.depth[0] = 1.06
    lm.sampled_depth.depth[2] = 2.0
    lm._rows["w"] = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    lm.num_pairs = 2
    opts = {"huber_delta": 0.5, "chunk_rows": 64, "schedule": "pose"}
    _, _, _ = lm._run_stage(p, 3.0, 0, 0, 1, (None, None, 10), **opts)
    assert lm.loss_list[-1] < 1.74


def test_feature_stage_empty_row_penalty_scalar_tensor_and_nan():
    """Feature-stage empty-row penalty supports scalar, 1-D tensor, and NaN cutoffs."""
    lm = object.__new__(EPOLM)
    lm.num_pairs = 2
    lm._rows = {}
    kw = {"clamp_max": 3.0, "huber_delta": 0.5}
    base = torch.tensor([True, True, True, False])
    cnt = torch.tensor([10, 0, 10, 0], dtype=torch.int32)
    dropped = base & (cnt == 0)

    # Scalar cutoff: only row 1 dropped (row 3 was already empty -> skipped).
    lm._fstage = {"cutoff": 0.6}
    pen = float(lm._empty_row_penalty(dropped, kw))
    assert pen == pytest.approx((0.6**2 * (1.0 + 1e-5) / 6.0) / 2.0, rel=1e-6)

    # 1-D per-row cutoff_buf tensor (including NaN on a non-dropped row).
    lm._fstage = {
        "cutoff": 0.6,
        "cutoff_buf": torch.tensor([float("nan"), 0.9, 0.5, 0.8]),
    }
    pen_vec = float(lm._empty_row_penalty(dropped, kw))
    assert pen_vec == pytest.approx((0.9**2 * (1.0 + 1e-5) / 6.0) / 2.0, rel=1e-6)

    # Scalar or tensor NaN cutoff on a dropped row yields 0.0 (never NaN).
    lm._fstage = {"cutoff": float("nan")}
    assert float(lm._empty_row_penalty(dropped, kw)) == 0.0
    lm._fstage = {"cutoff_buf": torch.full((4,), float("nan"))}
    assert float(lm._empty_row_penalty(dropped, kw)) == 0.0


def test_line_search_ignores_nan_and_respects_s_max():
    """``_line_search`` keeps finite improvements over NaN and honours ``s_max``."""
    lm = object.__new__(EPOLM)
    lm._triton_rows = lambda: False

    # NaN on expansion does not overwrite finite improvement.
    lm._probe = lambda p, d, s, kw, g=None, **ex: (
        s,
        torch.tensor(5.0 - s if s < 2.0 else float("nan")),
        {},
    )
    cand, cost, scale, _, _ = lm._line_search(0.0, 1.0, torch.tensor(5.0), 1.0, {})
    assert cand == 1.0 and scale == 1.0 and float(cost) == 4.0

    # Feature-stage expansion with NaN preserves handoff generation from initial probe.
    lm._fstage = {
        "s_max": 4.0,
        "handoff": {"next_gen": 1, "buf_gen": -1, "acc_gen": -1, "pass_id": 0},
    }
    cand, cost, scale, _, _ = lm._line_search(0.0, 1.0, torch.tensor(5.0), 1.0, {})
    assert cand == 1.0 and scale == 1.0 and float(cost) == 4.0
    assert lm._fstage["handoff"]["_cand_gen"] == 1
    assert lm._fstage["handoff"]["buf_gen"] == 1
    lm._fstage = None

    # Non-power-of-two s_max is never exceeded by doubling or initial scale.
    lm._probe = lambda p, d, s, kw, g=None, **ex: (s, torch.tensor((4.0 - s) ** 2), {})
    cand, cost, scale, _, _ = lm._line_search(
        0.0, 1.0, torch.tensor(16.0), 1.0, {}, s_max=3.0
    )
    assert cand == 2.0 and scale == 2.0 and float(cost) == 4.0

    probed = []

    def _rec_probe(p, d, s, kw, g=None, **ex):
        probed.append(s)
        return s, torch.tensor(1.0), {}

    lm._probe = _rec_probe
    lm._line_search(0.0, 1.0, torch.tensor(5.0), 8.0, {}, s_max=2.0)
    assert max(probed) <= 2.0


def test_lm_system_populates_row_counts_torch():
    """Torch ``lm_system`` fills ``row_cost['cnt']`` for both cost and Jac passes."""
    lm, params = _three_cam_lm(42, 21)
    expected = _row_counts(lm, params)
    for need_jac in (False, True):
        rc = {}
        lm_system(
            params,
            lm._geo(),
            lm._rows,
            lm.n_params,
            lm.num_pairs,
            need_jac=need_jac,
            clamp_max=25.0,
            huber_delta=0.5,
            backend="torch",
            row_cost=rc,
        )
        assert rc["cnt"].tolist() == expected


def test_lm_system_populates_feature_counts_torch():
    """Torch ``lm_system`` counts valid feature points (including ``n_off``)."""
    lm, params = _three_cam_lm(42, 21)
    M = lm._rows["src"].shape[0]
    P = lm.edges_padded.params.shape[1]
    geo = lm._geo()
    geo["pad"] = torch.zeros_like(geo["pad"])
    geo["feat"] = {
        "maps": torch.ones(3, 16, 16, 4),
        "mask": lm.pad_masks.params,
        "src": torch.ones(3, P, 4),
        "scale": torch.full((3, 2), 16.0 / 64.0),
        "cutoff": 0.5,
    }
    rc = {}
    lm_system(
        params,
        geo,
        lm._rows,
        lm.n_params,
        lm.num_pairs,
        need_jac=False,
        clamp_max=25.0,
        huber_delta=0.5,
        backend="torch",
        row_cost=rc,
    )
    assert rc["cnt"].tolist() == [62] * M


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_jacobian_populates_caller_row_cost_dict():
    """``_jacobian`` fills a caller-provided empty ``row_cost`` dict on CUDA."""
    lm, params = _three_cam_lm(42, 21, device="cuda")
    rc = {}
    kw = {"clamp_max": 25.0, "huber_delta": 0.5, "chunk_rows": 64}
    lm._jacobian(params, False, rc, kw)
    assert "c" in rc and "cnt" in rc
    assert rc["cnt"].tolist() == [62] * 6
