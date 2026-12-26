"""Damped solves (``lm_helpers.solve``): the float32-Cholesky path and its fallback.

Pure linear algebra on random systems; no scene, no GPU.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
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


def _principal_point_problem(f, n_img=6, n_pts=60):
    """Known points seen by cameras whose shared principal point is off.

    Returns ``(residuals, offset)``: the reprojection error in px as a function
    of ``(rotations, translations, cx, cy)``, the start at zero, and the
    ``(cx, cy)`` that solves it (all poses staying at zero).
    """
    from test_lm_jacobian import _skew

    g = torch.Generator().manual_seed(0)

    def rnd(*shape):
        return 2 * torch.rand(*shape, generator=g, dtype=torch.float64) - 1

    points = torch.cat([rnd(n_pts, 2), 4 + 0.5 * rnd(n_pts, 1)], 1)
    t0 = 0.2 * rnd(n_img, 3)

    def project(p):
        w, t = p[: 3 * n_img].view(n_img, 3), p[3 * n_img : -2].view(n_img, 3)
        x = points @ torch.linalg.matrix_exp(_skew(w)).mT + (t0 + t)[:, None]
        return f * x[..., :2] / x[..., 2:] + p[-2:]

    offset = torch.tensor([8.0, -5.0], dtype=torch.float64)
    seen = project(torch.cat([offset.new_zeros(6 * n_img), offset]))
    return (lambda p: (project(p) - seen).reshape(-1)), offset


@pytest.mark.parametrize("scaled", [False, True])
def test_floor_scale_frees_the_principal_point(scaled):
    """The damping floor has the unit of the rotations (rad): ``cx`` / ``cy`` (px)
    lie under it and stay near their start. ``1 / f^2`` gives them the floor of
    the angle they amount to, and they reach the solution."""
    from epo.lm_helpers.solve import solve_damped

    f = 500.0
    residuals, offset = _principal_point_problem(f)
    p = torch.zeros(6 * 6 + 2, dtype=torch.float64)
    active, scale = torch.ones_like(p, dtype=torch.bool), torch.ones_like(p)
    scale[-2:] = 1 / f**2
    for _ in range(12):
        J, r = torch.func.jacfwd(residuals)(p), residuals(p)
        p = p + solve_damped(
            J.T @ J, J.T @ r, 1e-7, active, floor_scale=scale if scaled else None
        )
    left = float((p[-2:] - offset).norm() / offset.norm())
    assert left < 1e-9 if scaled else left > 0.9


def test_schur_solves_scale_the_floor_of_the_dense_system():
    """``solve_schur`` with a ``floor_scale`` takes the step of the full system
    damped with the scaled floor, ``solve_schur_try`` the same one bit for bit,
    and a factor of 1 changes nothing."""
    from test_lm_jacobian import CLAMP, DELTA, MIN_DEPTH, _dense_system, _extended

    from epo.lm_helpers.solve import check_ok, solve_schur, solve_schur_try
    from epo.lm_helpers.system import lm_system

    base, geo, rows, num_pairs = _extended(True, seed=11)
    n_c, lam, rel = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0], 1e-9, 1e-3
    _, H, g, land = lm_system(
        base, geo, rows, n_c, num_pairs, need_jac=True,
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
    )  # fmt: skip
    idx, scale = torch.arange(6, n_c), torch.ones_like(g)
    scale[-4:] = torch.tensor([1e-2, 2e-2, 3e-2, 4e-2], dtype=g.dtype)
    dc, dl = solve_schur(H, g, land, lam, idx, rel, floor_scale=scale)

    Hf, gf = _dense_system(base, geo, rows, num_pairs, n_c)
    damp = lam * Hf.diagonal() + rel * land["h"].max()
    damp[:n_c] = (lam * H.diagonal()).clamp(min=rel * H.diagonal()[6:].max() * scale)
    ref = torch.linalg.solve((Hf + torch.diag(damp))[6:, 6:], -gf[6:])
    assert torch.allclose(dc[6:], ref[: n_c - 6], rtol=1e-7, atol=1e-12)
    assert torch.allclose(dl.reshape(-1), ref[n_c - 6 :], rtol=1e-7, atol=1e-12)

    *step, check = solve_schur_try(H, g, land, lam, idx, rel, floor_scale=scale)
    assert check_ok(check) and torch.equal(step[0], dc) and torch.equal(step[1], dl)
    plain = solve_schur(H, g, land, lam, idx, rel)[0]
    ones = solve_schur(H, g, land, lam, idx, rel, floor_scale=torch.ones_like(g))[0]
    assert torch.equal(ones, plain) and not torch.allclose(dc, plain, rtol=1e-3)


def test_floor_scale_is_set_for_a_free_principal_point_only():
    """``EPOLM._set_floor_scale``: ``1 / f^2`` on ``cx`` / ``cy`` when the option
    is on and they move, else ``None``: the solves then run as without it."""
    from types import SimpleNamespace

    from epo.epolm import EPOLM

    lm = object.__new__(EPOLM)
    lm._n_pose, lm._n_cam, lm.n_params = 6 * 3, 2, 6 * 3 + 5 * 2
    k_params = torch.tensor([[400.0, 256.0, 256.0], [1000.0, 256.0, 256.0]])
    lm.intrinsics = SimpleNamespace(k_params=k_params)
    params = {"alpha": torch.tensor([0.25, 0.0])}
    for scaled, free in ((False, True), (True, False)):
        lm._scaled_floor, lm._intr_act = scaled, {"cx": free, "cy": free}
        lm._set_floor_scale(params)
        assert lm._floor_scale is None

    lm._scaled_floor, lm._intr_act = True, {"cx": True, "cy": True}
    lm._set_floor_scale(params)
    scale = lm._floor_scale
    f = torch.tensor([500.0, 1000.0, 500.0, 1000.0], dtype=torch.float64)
    assert torch.equal(scale[:-4], torch.ones(24, dtype=torch.float64))
    assert torch.allclose(scale[-4:], 1 / f**2)
    # A later stage updates the same tensor: captured solves read it.
    lm._set_floor_scale({"alpha": torch.zeros(2)})
    assert lm._floor_scale is scale and float(scale[-4]) == 1 / 400**2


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


def test_solve_schur_triton_matches_torch_and_cuda_graph():
    """CUDA FP32 Triton Schur matches Torch in both IEEE and TF32 modes,
    respects ``live`` bounds (including ``live=0``) and zero-``h`` edges, and
    replays a single CUDA graph across multiple ``lam`` values identically.
    """
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from epo.lm_helpers import solve as smod
    from epo.lm_helpers.graph import ReplayGraph

    H, g, land, rows, idx = _schur_problem(dtype=torch.float32)
    dev = torch.device("cuda")
    H, g, idx = H.to(dev), g.to(dev), idx.to(dev)

    def _to_cuda(k, v):
        if torch.is_tensor(v):
            return v.to(dev)
        if k == "buckets":
            return [(bi.to(dev), Db, off) for bi, Db, off in v]
        if k == "plans":
            return {}
        return v

    land = {k: _to_cuda(k, v) for k, v in land.items()}
    land["triton"] = True  # _schur_problem builds on CPU (triton=False)
    P = land["V"].shape[1]
    prev_prec = torch.get_float32_matmul_precision()
    try:
        for prec, rtol, atol in (("highest", 1e-5, 1e-5), ("high", 3e-3, 1e-4)):
            torch.set_float32_matmul_precision(prec)
            # Torch reference via backend flag (also tests lm_backend="torch" bypass).
            land_torch = dict(land, plans={}, triton=False)
            dc_r, dl_r, own_r = smod.solve_schur(
                H, g, land_torch, 1e-2, idx, split=True
            )
            # Verify Triton path is genuinely invoked when triton=True and bypassed when False.
            called = {"red": 0, "bk": 0}
            orig_red, orig_bk = smod.schur_reduce_triton, smod.schur_back_triton

            def spy_red(*a, _c=called, _fn=orig_red, **k):
                _c["red"] += 1
                return _fn(*a, **k)

            def spy_bk(*a, _c=called, _fn=orig_bk, **k):
                _c["bk"] += 1
                return _fn(*a, **k)

            smod.schur_reduce_triton, smod.schur_back_triton = spy_red, spy_bk
            try:
                smod.solve_schur(H, g, land_torch, 1e-2, idx, split=True)
                assert called == {"red": 0, "bk": 0}
                dc_t, dl_t, own_t = smod.solve_schur(H, g, land, 1e-2, idx, split=True)
                assert called == {"red": 1, "bk": 1}
            finally:
                smod.schur_reduce_triton, smod.schur_back_triton = orig_red, orig_bk
            assert torch.allclose(dc_t, dc_r, rtol=rtol, atol=atol)
            assert torch.allclose(dl_t, dl_r, rtol=rtol, atol=atol)
            assert torch.allclose(own_t, own_r, rtol=1e-5, atol=1e-6)
            # Unsplit must match split dc/dl bit-for-bit.
            dc_u, dl_u = smod.solve_schur(H, g, land, 1e-2, idx, split=False)
            assert torch.equal(dc_u, dc_t) and torch.equal(dl_u, dl_t)

        # Single NaN in h must propagate NaN through the Schur solve (check_ok=False),
        # never silently zero the Schur correction.
        land_nan = dict(land, plans={}, h=land["h"].clone())
        land_nan["h"][0, 0] = float("nan")
        dc_n, dl_n, own_n, chk_n = smod.solve_schur_try(
            H, g, land_nan, 1e-2, idx, split=True
        )
        assert not smod.check_ok(chk_n)
        assert not torch.isfinite(dl_n).all()

        # Live=0 on a genuinely free image must stay finite and zero.
        free_img = next(i for i, f in enumerate(rows["free_depth"]) if f)
        land_live = dict(land, plans={})
        live = torch.full((land["h"].shape[0],), P, device=dev, dtype=torch.int32)
        live[free_img] = 0
        land_live["live"] = live
        land_live["h"] = land["h"].clone()
        land_live["g"] = land["g"].clone()
        land_live["h"][free_img] = 0.0
        land_live["g"][free_img] = 0.0
        dc_l, dl_l, own_l = smod.solve_schur(H, g, land_live, 1e-2, idx, split=True)
        assert torch.isfinite(dc_l).all() and torch.isfinite(dl_l).all()
        assert torch.isfinite(own_l).all()
        assert (
            float(dl_l[free_img].abs().max()) == 0.0
            and float(own_l[free_img].abs().max()) == 0.0
        )

        # Zero-h (and zero-V/g) system must stay finite.
        land_z = dict(
            land,
            plans={},
            h=torch.zeros_like(land["h"]),
            g=torch.zeros_like(land["g"]),
            V=torch.zeros_like(land["V"]),
        )
        dc_z, dl_z, own_z = smod.solve_schur(H, g, land_z, 1e-2, idx, split=True)
        assert (
            torch.isfinite(dc_z).all()
            and torch.isfinite(dl_z).all()
            and torch.isfinite(own_z).all()
        )

        # Empty landmark layout (e.g. all depths frozen) must match Torch cleanly.
        land_empty = dict(
            land,
            plans={},
            buckets=[],
            V=torch.empty(0, P, device=dev, dtype=torch.float32),
            gidx=torch.empty(0, device=dev, dtype=torch.long),
        )
        dc_em, dl_em, own_em = smod.solve_schur(H, g, land_empty, 1e-2, idx, split=True)
        dc_er, dl_er, own_er = smod.solve_schur(
            H, g, dict(land_empty, triton=False), 1e-2, idx, split=True
        )
        assert torch.allclose(dc_em, dc_er, rtol=1e-6, atol=1e-6)
        assert torch.equal(dl_em, dl_er) and torch.equal(own_em, own_er)

        # Single captured CUDA graph replayed across multiple lambdas matches eager
        # in both high (tf32x3) and highest (ieee) precisions.
        for prec in ("high", "highest"):
            torch.set_float32_matmul_precision(prec)
            lam_t = torch.full((), 1e-2, dtype=torch.float64, device=dev)
            smod.solve_schur(H, g, land, 1e-2, idx, split=True)  # prime plans/kernels
            graph = ReplayGraph(
                lambda lt: smod.solve_schur_try(H, g, land, lt, idx, split=True),
                [lam_t],
                warmup=0,
            )
            for lam in (1e-3, 1e-1, 10.0):
                lam_t.fill_(lam)
                dc_g, dl_g, own_g, chk = graph(lam_t)
                assert smod.check_ok(chk)
                dc_e, dl_e, own_e = smod.solve_schur(H, g, land, lam, idx, split=True)
                assert (
                    torch.equal(dc_g, dc_e)
                    and torch.equal(dl_g, dl_e)
                    and torch.equal(own_g, own_e)
                )
    finally:
        torch.set_float32_matmul_precision(prev_prec)


def test_schur_reduce_triton_multitile_symmetry_and_extremes():
    """Multi-tile (Di > 64), multi-bucket parity vs FP64, bitwise symmetry &
    numerical PSD of raw Gram tiles, and denominator extremes (4e-38, 0, +Inf).
    """
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    from epo.triton_dev.lm_helpers.solve import schur_back_triton, schur_reduce_triton

    dev = torch.device("cuda")
    torch.manual_seed(7)
    N, P = 6, 4096
    D_list = [33, 65, 83, 129, 0, 140]
    b0 = torch.tensor([0, 1, 2], device=dev, dtype=torch.long)
    b1 = torch.tensor([3, 4, 5], device=dev, dtype=torch.long)
    Db0, Db1 = 96, 160
    off0, off1 = 0, 3 * Db0
    n_vrows = off1 + 3 * Db1
    n_c = 180
    V = torch.randn(n_vrows, P, device=dev, dtype=torch.float32)
    gidx = torch.randint(0, n_c, (n_vrows,), device=dev, dtype=torch.long)
    live = torch.tensor([4096, 2049, 100, 3500, 0, 4096], device=dev, dtype=torch.int32)
    buckets = [(b0, Db0, off0), (b1, Db1, off1)]
    for b_idx, Db, off in buckets:
        for pos, img in enumerate(b_idx.tolist()):
            Di = D_list[img]
            V[off + pos * Db + Di : off + (pos + 1) * Db] = 0.0
            gidx[off + pos * Db + Di : off + (pos + 1) * Db] = n_c
            V[off + pos * Db : off + (pos + 1) * Db, int(live[img]) :] = 0.0
    denom = torch.rand(N, P, device=dev, dtype=torch.float32) * 50.0 + 1e-3
    gl = torch.randn(N, P, device=dev, dtype=torch.float32)
    for i in range(N):
        gl[i, int(live[i]) :] = 0.0
    land = {
        "V": V, "h": denom, "g": gl, "gidx": gidx, "n_c": n_c,
        "v_scale": 0.25, "D": D_list, "buckets": buckets, "live": live, "plans": {},
    }  # fmt: skip

    prev_prec = torch.get_float32_matmul_precision()
    try:
        for prec in ("high", "highest"):
            torch.set_float32_matmul_precision(prec)
            S_all, g_all, dl_own = schur_reduce_triton(land, denom, split=True)
            sbase = gbase = 0
            for b_idx, Db, off in buckets:
                for pos, img in enumerate(b_idx.tolist()):
                    Di = D_list[img]
                    L = int(live[img])
                    Si = S_all[
                        sbase + pos * Db * Db : sbase + (pos + 1) * Db * Db
                    ].view(Db, Db)
                    gi = g_all[gbase + pos * Db : gbase + (pos + 1) * Db]
                    # Off-diagonal mirroring + symmetric W @ W^T => exact symmetry
                    assert torch.equal(Si, Si.T)
                    if Di == 0 or L == 0:
                        assert float(Si.abs().max()) == 0.0
                        continue
                    Vi64 = V[off + pos * Db : off + pos * Db + Di, :L].double()
                    di64 = denom[img, :L].double()
                    gl64 = gl[img, :L].double()
                    S_ref = (Vi64 / di64[None, :]) @ Vi64.T
                    g_ref = Vi64 @ (gl64 / di64)
                    rel_S = (Si[:Di, :Di].double() - S_ref).norm() / S_ref.norm()
                    rel_g = (gi[:Di].double() - g_ref).norm() / g_ref.norm()
                    assert float(rel_S) < 5e-6
                    assert float(rel_g) < 5e-6
                    # Numerical PSD check (up to FP32 accumulation noise)
                    eigs = torch.linalg.eigvalsh(Si[:Di, :Di].double())
                    assert float(eigs.min()) >= -1e-6 * float(eigs.max().clamp(min=1.0))
                    assert torch.allclose(
                        dl_own[img, :L], (-gl64 / di64).float(), rtol=1e-5, atol=1e-6
                    )
                sbase += len(b_idx) * Db * Db
                gbase += len(b_idx) * Db

            # Back-sub parity on the same multi-bucket layout
            dc = torch.randn(n_c, device=dev, dtype=torch.float64)
            dl_k = schur_back_triton(dc, land, denom)
            dc_pad = torch.cat([dc.float(), dc.new_zeros(1, dtype=torch.float32)])
            dl_ref = torch.zeros_like(denom)
            for b_idx, Db, off in buckets:
                nb = b_idx.shape[0]
                Vb = V[off : off + nb * Db].view(nb, Db, P)
                gi_b = gidx[off : off + nb * Db].view(nb, Db)
                cpl = torch.bmm(dc_pad[gi_b][:, None, :], Vb)[:, 0] * 0.25
                dl_ref[b_idx] = -(gl[b_idx] + cpl) / denom[b_idx]
            assert torch.allclose(dl_k, dl_ref, rtol=1e-5, atol=1e-5)

        # Denominator extremes: tiny normal (4e-38), exact zero, +Inf.
        V_ex = torch.zeros(16, 32, device=dev, dtype=torch.float32)
        V_ex[0, 0] = 2e-19
        V_ex[0, 1] = 3.0
        V_ex[0, 2] = 5.0
        db_ex = torch.ones(1, 32, device=dev, dtype=torch.float32)
        db_ex[0, 0] = 4e-38
        db_ex[0, 1] = 0.0
        db_ex[0, 2] = float("inf")
        gl_ex = torch.zeros(1, 32, device=dev, dtype=torch.float32)
        gl_ex[0, 0] = 4e-38
        gl_ex[0, 1] = 7.0
        gl_ex[0, 2] = 9.0
        land_ex = {
            "V": V_ex, "h": db_ex, "g": gl_ex,
            "gidx": torch.arange(16, device=dev, dtype=torch.long),
            "n_c": 16, "v_scale": 1.0, "D": [16],
            "buckets": [(torch.tensor([0], device=dev), 16, 0)],
            "plans": {},
        }  # fmt: skip
        S_ex, g_ex, own_ex = schur_reduce_triton(land_ex, db_ex, split=True)
        # Lane 0: (2e-19)^2 / 4e-38 = 1.0, own = -1.0; lanes 1 (0) & 2 (Inf) -> 0.0
        assert abs(float(S_ex[0]) - 1.0) < 1e-4
        assert abs(float(own_ex[0, 0]) - (-1.0)) < 1e-5
        assert float(own_ex[0, 1]) == 0.0 and float(own_ex[0, 2]) == 0.0
    finally:
        torch.set_float32_matmul_precision(prev_prec)
