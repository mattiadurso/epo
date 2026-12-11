"""Damped solves (``lm_helpers.solve``): the float32-Cholesky path and its fallback.

Pure linear algebra on random systems; no scene, no GPU.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from epo.lm_helpers.solve import _cholesky_solve


def _spd(n, cond, seed=0):
    """Random SPD float64 matrix with condition number ``cond``."""
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g, dtype=torch.float64))
    eig = torch.logspace(0, -torch.log10(torch.tensor(cond)).item(), n)
    b = torch.randn(n, generator=g, dtype=torch.float64)
    return (Q * eig.to(torch.float64)) @ Q.T, b


def test_refined_float32_solve_reaches_float64_accuracy():
    A, b = _spd(300, 1e4)
    x = _cholesky_solve(A, b)
    ref = torch.linalg.solve(A, b)
    assert float((x - ref).norm() / ref.norm()) < 1e-8


def test_ill_conditioned_system_falls_back_to_float64():
    """Beyond float32's reach the refined residual is too large: float64 solves it."""
    A, b = _spd(300, 1e10)
    x = _cholesky_solve(A, b)
    assert float((A @ x - b).norm() / b.norm()) < 1e-6


def test_indefinite_system_is_reported():
    A, b = _spd(50, 10.0)
    A[0, 0] = -1.0
    assert _cholesky_solve(A, b) is None


def test_active_indices_give_the_mask_step():
    """``solve_damped`` with ``active``'s indices is the masked solve, bit for bit."""
    from epo.lm_helpers.solve import solve_damped

    A, b = _spd(60, 1e3)
    active = torch.rand(60, generator=torch.Generator().manual_seed(1)) > 0.3
    a = solve_damped(A, b, 1e-3, active)
    assert torch.equal(a, solve_damped(A, b, 1e-3, active.nonzero().squeeze(1)))


def _schur_problem(dtype=torch.float64):
    """Small sparse per-pixel LM system for Schur split tests."""
    from test_lm_jacobian import CLAMP, DELTA, MIN_DEPTH, _make_problem, _sparse_kw

    from epo.lm_helpers.system import lm_system

    base, geo, rows, num_pairs = _make_problem(
        seed=5, n_img=8, p_pair=0.6, per_pixel=True, rows_kw=_sparse_kw(8)
    )
    if dtype != torch.float64:
        base = {k: v.to(dtype) for k, v in base.items()}
        geo = {
            k: v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v
            for k, v in geo.items()
        }
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    active = torch.ones(n_c, dtype=torch.bool)
    active[:6] = False
    idx = active.nonzero().squeeze(1)
    _, H, g, land = lm_system(
        base, geo, rows, n_c, num_pairs, need_jac=True,
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
    )  # fmt: skip
    return H, g, land, rows, idx


def _v_transpose_dc(land, dc):
    """Direct ``V^T dc`` per edge from ``land``'s bucketed coupling matrix."""
    V, gidx, vs = land["V"], land["gidx"], land["v_scale"]
    dc_pad = torch.cat([dc.to(V.dtype), dc.new_zeros(1, dtype=V.dtype)])
    out = torch.zeros_like(land["h"])
    for bi, Db, off in land["buckets"]:
        nb = bi.shape[0]
        Vb = V[off : off + nb * Db].view(nb, Db, V.shape[1])
        gi = gidx[off : off + nb * Db].view(nb, Db)
        out[bi] = torch.bmm(dc_pad[gi][:, None, :], Vb)[:, 0] * vs
    return out


def test_solve_schur_split_matches_and_minimizes_model():
    """``split=True`` keeps ``(dc, dl)`` bit-identical and ``dl_own + s * dl_cpl``
    minimizes the damped quadratic model at camera step ``s * dc``.
    """
    from epo.lm_helpers.solve import check_ok, solve_schur, solve_schur_try

    H, g, land, rows, idx = _schur_problem()
    lam, floor_rel = 1e-2, 1e-5
    dc0, dl0 = solve_schur(H, g, land, lam, idx, floor_rel)
    dc1, dl1, dl_own = solve_schur(H, g, land, lam, idx, floor_rel, split=True)
    assert torch.equal(dc1, dc0) and torch.equal(dl1, dl0)

    dc_t, dl_t, own_t, chk = solve_schur_try(
        H, g, land, lam, idx, floor_rel, split=True
    )
    assert check_ok(chk)
    assert (
        torch.equal(dc_t, dc1) and torch.equal(dl_t, dl1) and torch.equal(own_t, dl_own)
    )

    free = torch.tensor(rows["free_depth"])
    assert bool((dl_own[~free] == 0).all())
    denom = land["h"] * (1 + lam) + floor_rel * land["h"].max().clamp(min=1e-30)
    assert torch.allclose(dl_own[free], -land["g"][free] / denom[free])

    s = 4.0
    vtdc = _v_transpose_dc(land, dc1)
    dl_s = s * dl1 + (1.0 - s) * dl_own
    grad = (denom * dl_s + land["g"] + s * vtdc)[free]
    assert float(grad.abs().max()) < 1e-10

    def q(d):
        return (0.5 * denom * d * d + (land["g"] + s * vtdc) * d)[free].sum()

    expected = 0.5 * (s - 1.0) ** 2 * (dl_own[free] * denom[free] * dl_own[free]).sum()
    assert float(expected) > 0 and torch.allclose(q(s * dl1) - q(dl_s), expected)


def test_solve_schur_try_float32_land_with_float64_lam_tensor():
    """0-d float64 ``lam_t`` on float32 ``land`` keeps float32 depth steps
    and matches eager ``solve_schur`` (as in ``EPOLM._solve``'s CUDA graph).
    """
    from epo.lm_helpers.solve import check_ok, solve_schur, solve_schur_try

    H, g, land, _, idx = _schur_problem(dtype=torch.float32)
    assert land["h"].dtype == torch.float32 and land["V"].dtype == torch.float32
    lam = 1e-2
    lam_t = torch.full((), lam, dtype=torch.float64)
    dc, dl, dl_own = solve_schur(H, g, land, lam, idx, split=True)
    dc_t, dl_t, own_t, chk = solve_schur_try(H, g, land, lam_t, idx, split=True)
    assert check_ok(chk)
    assert dl_t.dtype == torch.float32 and own_t.dtype == torch.float32
    assert (
        torch.equal(dc_t, dc) and torch.equal(dl_t, dl) and torch.equal(own_t, dl_own)
    )


def test_retract_caps_dl_own_above_unit_scale():
    """``_retract_torch`` is bit-identical for ``scale <= 1`` and caps ``d_own`` at 1."""
    from epo.epolm import _retract_torch

    gen = torch.Generator().manual_seed(7)
    N, C, P = 4, 2, 32
    q = torch.randn(N, 4, generator=gen)
    params = {
        "q": q / q.norm(dim=-1, keepdim=True),
        "t": torch.randn(N, 3, generator=gen),
        "alpha": torch.zeros(C),
        "a": 0.05 * torch.randn(N, P, generator=gen),
    }
    dc = 1e-3 * torch.randn(6 * N + 5 * C, dtype=torch.float64, generator=gen)
    dl_own = 0.02 * torch.randn(N, P, generator=gen)
    dl_cpl = 0.01 * torch.randn(N, P, generator=gen)
    dl = dl_own + dl_cpl

    for sc in (0.25, 0.5, 1.0, torch.tensor(0.5), torch.tensor(1.0)):
        ref = _retract_torch(params, dc, dl, sc, N, C)
        out = _retract_torch(params, dc, dl, sc, N, C, d_own=dl_own)
        assert torch.equal(out["a"], ref["a"])

    for sc in (2.0, 4.0, 8.0, torch.tensor(4.0)):
        out = _retract_torch(params, dc, dl, sc, N, C, d_own=dl_own)
        ref = _retract_torch(params, dc, dl, sc, N, C)
        s = float(sc)
        assert torch.equal(out["q"], ref["q"]) and torch.equal(out["t"], ref["t"])
        expected_a = params["a"] + (dl_own + s * dl_cpl)
        assert torch.allclose(out["a"], expected_a, atol=1e-6)
        assert not torch.allclose(out["a"], ref["a"], atol=1e-3)


def test_solve_splits_only_when_cameras_move():
    """Joint Schur solves return ``(dc, dl, dl_own)``; depth-only keeps ``(dc, dl)``."""
    from test_lm_jacobian import CLAMP, DELTA, MIN_DEPTH, _make_problem

    from epo.epolm import EPOLM
    from epo.lm_helpers.system import lm_system

    base, geo, rows, num_pairs = _make_problem(seed=9, n_img=4, per_pixel=True)
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    _, H, g, land = lm_system(
        base, geo, rows, n_c, num_pairs, need_jac=True,
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
    )  # fmt: skip
    lm = object.__new__(EPOLM)
    lm._jac_graphs, lm._solve_graph = {}, None
    lm.num_images, lm._n_cam, lm.dtype = N, C, base["a"].dtype

    state = {"H": H, "g": g, "land": land, "lam": 1e-2}
    active_idx = torch.arange(6, n_c, dtype=torch.long)
    joint = lm._solve(dict(state), active_idx, schur=True)
    assert len(joint) == 3
    cand_4 = lm._retract(base, joint, scale=4.0)
    cand_unsplit = lm._retract(base, joint[:2], scale=4.0)
    assert not torch.equal(cand_4["a"], cand_unsplit["a"])

    empty_idx = torch.zeros(0, dtype=torch.long)
    depth_only = lm._solve(dict(state), empty_idx, schur=True)
    assert len(depth_only) == 2
    assert bool((depth_only[0] == 0).all())
    cand_do = lm._retract(base, depth_only, scale=4.0)
    assert torch.allclose(cand_do["a"], base["a"] + 4.0 * depth_only[1])

    pose_only = lm._solve(dict(state), active_idx, schur=False)
    assert torch.is_tensor(pose_only)


def test_line_search_joint_step_avoids_depth_overshoot():
    """With ``(dc, dl, dl_own)``, ``_line_search`` extrapolates cameras to
    ``s > 1`` without overshooting depth, and matches ``(dc, dl)`` for ``s < 1``.
    """
    from epo.epolm import EPOLM

    lm = object.__new__(EPOLM)
    lm.num_images, lm._n_cam, lm.dtype = 2, 1, torch.float32
    lm._triton_rows = lambda: False
    params = {
        "q": torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        "t": torch.zeros(2, 3),
        "alpha": torch.zeros(1),
        "a": torch.zeros(2, 16),
    }
    dc = torch.zeros(6 * 2 + 5, dtype=torch.float64)
    dc[12] = 1.0  # d_alpha = 1
    dl_own = torch.ones(2, 16)
    dl = 2.0 * dl_own  # dl_own = 1, dl_cpl = 1

    # s > 1: camera optimum alpha = 4 (s = 4), depth optimum a = 1 + alpha.
    def eval_extrap(p, need_jac, row_cost=None, **kw):
        c_cam = (p["alpha"] - 4.0).pow(2).sum()
        c_dep = 10.0 * (p["a"] - (1.0 + p["alpha"][:, None])).pow(2).mean()
        return c_cam + c_dep, None, None, None

    lm._evaluate = eval_extrap
    c0 = eval_extrap(params, False)[0]
    _, c_split, s_split, _, _ = lm._line_search(params, (dc, dl, dl_own), c0, 1.0, {})
    _, c_plain, s_plain, _, _ = lm._line_search(params, (dc, dl), c0, 1.0, {})
    assert s_split == 4.0 and float(c_split) < 1e-12
    assert s_plain == 1.0 and float(c_plain) > float(c_split) + 5.0

    # s < 1 backtracking: s = 1 overshoots, s = 0.25 lands on the minimum.
    def eval_bt(p, need_jac, row_cost=None, **kw):
        c = (p["alpha"] - 0.25).pow(2).sum() + 10.0 * (p["a"] - 0.5).pow(2).mean()
        return c, None, None, None

    lm._evaluate = eval_bt
    c0_bt = eval_bt(params, False)[0]
    p_s, c_s, s_s, _, _ = lm._line_search(params, (dc, dl, dl_own), c0_bt, 1.0, {})
    p_p, c_p, s_p, _, _ = lm._line_search(params, (dc, dl), c0_bt, 1.0, {})
    assert (
        s_s == s_p == 0.25 and torch.equal(c_s, c_p) and torch.equal(p_s["a"], p_p["a"])
    )
