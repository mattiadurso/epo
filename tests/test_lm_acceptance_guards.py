"""LM acceptance and feasibility guards (``EPOLM._line_search``, ``_lm_step``,
``_select_start``).

Verifies that:
1. A step that empties a previously active directed row (raw cost 0 from
   ``0 / clamp(0, min=1)``) is rejected by ``_line_search``, ``_lm_step`` and
   ``_select_start``.
2. A trial state with non-positive focal length (``1 + alpha <= 0``) is
   rejected under both ``line_search=False`` and ``line_search=True``.
3. ``_line_search`` never overwrites a finite improvement with ``NaN`` and
   never probes past ``s_max``, and ``_select_start`` skips ``NaN`` starts.
4. ``lm_system`` populates ``row_cost["cnt"]`` on the torch backend as well.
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
    lm.lm_backend = "triton" if dev.type == "cuda" else "torch"
    lm.lm_compiled, lm.depth_mode = False, "pixel"
    lm._lm_ext, lm._smooth_Q, lm._cam_scale = False, None, False
    lm._depth_free = True
    lm._on_cfg = lm._on = lm._on_cache = lm._fstage = None
    lm._prior_on, lm._pp_prior, lm.rx_info = False, None, {}
    lm._graph = lm._graph_key = lm._solve_graph = lm._last_h = None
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


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_lm_rejects_empty_row_escape_and_selects_full_support_start(device):
    """Line search and multi-start must not pick a 0-cost disconnected camera."""
    lm, params = _three_cam_lm(42, 21, device=device)
    assert _row_counts(lm, params) == [62] * 6

    opts = {
        "huber_delta": 0.5,
        "chunk_rows": 64,
        "schedule": "pose",
        "fix_first_pose": True,
        "lambda_init": 0.1,
        "lambda_max": 1e5,
        "lambda_min": 1e-6,
        "lambda_update": True,
        "line_search": True,
        "rtol": 1e-4,
    }
    out, _, _ = lm._run_stage(params, 25.0, 0, 0, 1, (None, None, 10), **opts)
    # Without the guard, scale=8 drops 4 of 6 rows to 0 and scores cost 0.0.
    assert _row_counts(lm, out) == [62] * 6
    assert lm.lm_log[0][-1] == 4.0
    assert lm.loss_list[-1] > 0.0

    # A candidate with camera 0 pushed far out of frame scores 0 raw cost on its
    # 4 emptied rows, yet _select_start must prefer the full-support candidate.
    bad = {k: v.clone() for k, v in out.items()}
    bad["t"][0, 0] += 100.0
    assert _row_counts(lm, bad) == [0, 0, 62, 0, 0, 62]
    kw = {"clamp_max": 25.0, "huber_delta": 0.5, "chunk_rows": 64}
    assert lm._select_start([bad, out], kw, mutual=None) is out


@pytest.mark.parametrize("line_search", [False, True])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_joint_step_rejects_nonpositive_focal(device, line_search):
    """Joint LM must reject candidates with ``1 + alpha <= 0`` (negative f)."""
    lm, params = _three_cam_lm(31, 32, opt_focal=True, device=device)
    lm._active_mask = lambda depth, fix_first_pose: torch.tensor(
        [False] * 18 + [True, False, False, False, False], device=lm.device
    )
    opts = {
        "huber_delta": 0.5,
        "chunk_rows": 64,
        "schedule": "joint",
        "fix_first_pose": True,
        "lambda_init": 0.1,
        "lambda_max": 1e5,
        "lambda_min": 1e-6,
        "lambda_update": True,
        "line_search": line_search,
        "rtol": 1e-4,
    }
    out, _, _ = lm._run_stage(params, 25.0, 0, 0, 1, (None, None, 10), **opts)
    assert float(1.0 + out["alpha"][0]) > 0.0
    assert _row_counts(lm, out) == [62] * 6


def test_line_search_ignores_nan_and_respects_s_max():
    """``_line_search`` keeps finite improvements over NaN and honours ``s_max``."""
    lm = object.__new__(EPOLM)
    lm._triton_rows = lambda: False

    lm._probe = lambda p, d, s, kw, g=None: (
        s,
        torch.tensor(5.0 - s if s < 2.0 else float("nan")),
        {},
    )
    cand, cost, scale, _, _ = lm._line_search(0.0, 1.0, torch.tensor(5.0), 1.0, {})
    assert cand == 1.0 and scale == 1.0 and float(cost) == 4.0

    lm._probe = lambda p, d, s, kw, g=None: (s, torch.tensor((4.0 - s) ** 2), {})
    cand, cost, scale, _, _ = lm._line_search(
        0.0, 1.0, torch.tensor(16.0), 1.0, {}, s_max=3.0
    )
    assert cand == 2.0 and scale == 2.0 and float(cost) == 4.0

    # _select_start skips a leading NaN candidate.
    lm._prepare_start_fields = lambda *a: None
    lm._evaluate = lambda p, *a, **kw: (torch.tensor(p["val"]), None, None, None)
    nan_cand = {"val": float("nan"), "alpha": torch.zeros(1)}
    ok_cand = {"val": 1.0, "alpha": torch.zeros(1)}
    assert lm._select_start([nan_cand, ok_cand], {}, mutual=None) is ok_cand

    # Empty rows are scored at huber(clamp_max) rather than lexicographically,
    # so 1 empty fringe row does not override a much lower cost on many pairs.
    lm.num_pairs = 100
    lm._rows = {}

    def _eval_with_cnt(p, *a, row_cost=None, **kw):
        if row_cost is not None:
            row_cost["cnt"] = p["cnt"]
        return torch.tensor(p["val"]), None, None, None

    lm._evaluate = _eval_with_cnt
    kw = {"clamp_max": 3.0, "huber_delta": 0.5}  # huber_max = 1.375 -> +0.01375
    fringe_better = {
        "val": 1.50,
        "cnt": torch.tensor([0] + [10] * 199),
        "alpha": torch.zeros(1),
    }
    full_worse = {
        "val": 1.60,
        "cnt": torch.tensor([10] * 200),
        "alpha": torch.zeros(1),
    }
    assert lm._select_start([full_worse, fringe_better], kw, mutual=None) is (
        fringe_better
    )
    # Conversely, if all rows empty out, the Huber ceiling penalty exceeds a
    # moderate live cost so the all-empty start cannot win at 0.0.
    all_empty = {"val": 0.0, "cnt": torch.zeros(200), "alpha": torch.zeros(1)}
    assert lm._select_start([all_empty, full_worse], kw, mutual=None) is full_worse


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


def test_zero_weight_row_does_not_veto_valid_step():
    """Dropping a zero-weight top-up row must not block a genuine LM improvement."""
    lm, p = _three_cam_lm(31, 32)
    p["t"][:, 0] = torch.tensor([0.0, 0.0, -31.9999]) / 64.0
    lm.sampled_depth.depth[0] = 1.06
    lm.sampled_depth.depth[2] = 2.0
    lm._rows["w"] = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    lm.num_pairs = 2
    opts = {
        "huber_delta": 0.5,
        "chunk_rows": 64,
        "schedule": "pose",
        "fix_first_pose": True,
        "lambda_init": 0.1,
        "lambda_max": 1e5,
        "lambda_min": 1e-6,
        "lambda_update": True,
        "line_search": True,
        "rtol": 1e-4,
    }
    _, _, _ = lm._run_stage(p, 3.0, 0, 0, 1, (None, None, 10), **opts)
    assert lm.loss_list[-1] < 1.74


def test_refit_depth_and_joint_step_reject_nonpositive_depth():
    """Both ``_refit_depth`` and joint LM reject negative corrected depths."""
    lm, p = _three_cam_lm(30, 28)
    p["t"][:, 0] = torch.tensor([0.0, -0.5, -0.5]) / 64.0
    q = lm._refit_depth(p, 3.0, 0.5, 64, iters=3)
    assert float((1.0 + q["a"]).min()) > 0.0
    assert _row_counts(lm, q) == [62] * 6

    # One surviving edge cannot mask 61 negative depth corrections in joint LM.
    lm2, p2 = _three_cam_lm(30, 28)
    p2["t"][:, 0] = torch.tensor([0.0, -0.5, -0.5]) / 64.0
    for i, col in enumerate((50, 49, 49)):
        lm2.edges_padded.params[i, -1, 0] = float(col)
        lm2.sampled_depth.depth[i, -1] = 0.5
        em = torch.zeros(64, 64)
        for pt in lm2.edges_padded.params[i]:
            em[int(pt[1]), int(pt[0])] = 1.0
        lm2.dt_fields.params[i, 0] = compute_distance_field(em, device="cpu")
    lm2._fixed_poses = True
    opts = {
        "huber_delta": 0.5,
        "chunk_rows": 64,
        "schedule": "joint",
        "fix_first_pose": True,
        "lambda_init": 0.1,
        "lambda_max": 1e5,
        "lambda_min": 1e-6,
        "lambda_update": True,
        "line_search": True,
        "rtol": 1e-4,
    }
    out, _, _ = lm2._run_stage(p2, 3.0, 0, 0, 1, (None, None, 10), **opts)
    assert float((1.0 + out["a"]).min()) > 0.0


def test_select_start_prefers_live_saturated_start_over_empty_start():
    """A saturated live start beats a completely empty start despite fp32 rounding."""
    lm, live = _three_cam_lm(30, 20)
    live["t"][:, 0] = torch.tensor([0.0, 0.0, 10.0]) / 64.0
    lm.pad_masks.params[:, 7:] = False
    blank = {k: v.clone() for k, v in live.items()}
    blank["t"][:, 0] = torch.tensor([0.0, 100.0, -100.0])
    kw = {"clamp_max": 3.0, "huber_delta": 0.5, "chunk_rows": 64}
    assert lm._select_start([blank, live], kw, mutual=None) is live
    assert lm._select_start([live, blank], kw, mutual=None) is live
