"""Damped linear solves: the dense system and the Schur complement.

Both add ``lambda`` times the diagonal (Marquardt) plus a relative floor and
solve to float64 accuracy (a float32 Cholesky refined in float64). With
per-pixel depth the landmark block is diagonal, so it is inverted
analytically and the cameras are reduced with one batched GEMM per bucket of
similarly sized images.
"""

import logging

import torch

from epo.lm_helpers.scatter import scatter_add, scatter_plan
from epo.triton_dev.dispatch import kernel, on_triton

schur_reduce_triton = kernel("epo.triton_dev.lm_helpers.solve", "schur_reduce_triton")
schur_back_triton = kernel("epo.triton_dev.lm_helpers.solve", "schur_back_triton")

logger = logging.getLogger(__name__)


def solve_damped(H, g, lam, active, floor_rel=1e-5, damp_diag=None, floor_scale=None):
    """Damped normal-equation step ``-(H + lam D)^-1 g`` on ``active``.

    ``active`` is a bool mask, or the indices of its ``True`` entries (which
    spares the device sync of finding them).

    ``D`` is ``diag(H)`` (or ``damp_diag``, the diagonal of the un-reduced
    matrix when ``H`` is a Schur complement). The damping of every parameter
    is at least ``floor_rel * max(D)``: the Gauss-Newton matrix is only PSD
    up to fp32 round-off (~1e-5 relative), so the gauge / near-collinear
    directions (global scale, an image whose edges share one depth) need an
    absolute floor to be factorisable when ``lam`` is tiny. If Cholesky still
    fails the floor is raised tenfold, twice, before falling back to
    ``lstsq``. ``floor_scale``, one factor per parameter, multiplies the floor:
    it has the unit of the largest entry (rotations, in rad), so a parameter in
    px sits under it whatever ``lam`` is.
    """
    # Solve on the active parameters only; frozen ones get an exact zero.
    idx = active if active.dtype == torch.long else active.nonzero().squeeze(1)
    if idx.numel() == 0:  # every camera held (forward's fixed_poses): depth only
        return torch.zeros_like(g)
    Ha, ga, diag, dmax = _active_system(H, g, idx, damp_diag)
    for attempt in range(3):
        floor = floor_rel * 10**attempt * dmax
        if floor_scale is not None:
            floor = floor * floor_scale[idx]
        Hd = Ha + torch.diag((lam * diag).clamp(min=floor))
        da = _cholesky_solve(Hd, -ga)
        if da is not None:
            break
    else:
        logger.warning("Cholesky failed three times; falling back to lstsq.")
        da = torch.linalg.lstsq(Hd, -ga[:, None]).solution[:, 0]
    delta = torch.zeros_like(g)
    delta[idx] = da
    return delta


def _active_system(H, g, idx, damp_diag):
    """``H``, ``g`` and the damping diagonal on the active indices ``idx``,
    and that diagonal's maximum (at least 1e-30).
    """
    Ha = H[idx][:, idx]
    ga = g[idx]
    diag = (H.diagonal() if damp_diag is None else damp_diag)[idx]
    return Ha, ga, diag, diag.max().clamp(min=1e-30)


def solve_damped_try(H, g, lam, idx, floor_rel=1e-5, damp_diag=None, floor_scale=None):
    """:func:`solve_damped`'s first attempt without its host check.

    Returns ``(delta, check)``: ``delta`` is :func:`solve_damped`'s result
    whenever :func:`check_ok` accepts ``check``; otherwise the caller runs
    :func:`solve_damped`. No device sync and no host branch, so it can be
    captured in a CUDA graph; ``lam`` may be a 0-d float64 device tensor (the
    same products as the Python float). ``idx``: the active indices.
    """
    Ha, ga, diag, dmax = _active_system(H, g, idx, damp_diag)
    floor = floor_rel * 10**0 * dmax
    if floor_scale is not None:
        floor = floor * floor_scale[idx]
    Hd = Ha + torch.diag((lam * diag).clamp(min=floor))
    x, check = _cholesky_try(Hd, -ga)
    delta = torch.zeros_like(g)
    delta[idx] = x[:, 0]
    return delta, check


def check_ok(check, rtol=1e-6):
    """Whether the float32 factorisation of :func:`_cholesky_try` holds
    (one host read of its ``check``), as :func:`_cholesky_solve` decides.
    ``check`` may also be its values, already read.
    """
    failed, r_norm, b_norm = check.tolist() if torch.is_tensor(check) else check
    return failed == 0 and r_norm <= rtol * b_norm


def _cholesky_try(A, b):
    """The float32 Cholesky solve refined in float64, and its ``check``
    (``info``, refined residual norm, ``|b|``), without reading it.
    """
    L, info = torch.linalg.cholesky_ex(A.float())
    # Solve before checking the factorisation, so the check and the residual
    # come back in one read (a failed factor's solve is discarded).
    x = torch.cholesky_solve(b[:, None].float(), L).double()
    x = x + torch.cholesky_solve((b[:, None] - A @ x).float(), L).double()
    check = torch.stack([info.double(), (b[:, None] - A @ x).norm(), b.norm()])
    return x, check


def _cholesky_solve(A, b, rtol=1e-6):
    """``A^-1 b`` for SPD float64 ``A``, or ``None`` if ``A`` is not factorisable.

    Why: float64 runs at 1/64 rate on consumer GPUs, and the camera system
    (~1k unknowns) is factored on every LM iteration: a float32 Cholesky is
    8x faster (0.4 vs 3.2 ms on an RTX 4090), and one refinement step in
    float64 brings its solution back to float64 accuracy while ``cond(A)``
    stays well below 1e7. When the float32 factorisation fails or the refined
    residual exceeds ``rtol``, the float64 factorisation is used.
    """
    x, check = _cholesky_try(A, b)
    if check_ok(check, rtol):
        return x[:, 0]
    L, info = torch.linalg.cholesky_ex(A)
    if int(info) != 0:
        return None
    return torch.cholesky_solve(b[:, None], L)[:, 0]


def solve_schur(H, g, land, lam, active, floor_rel=1e-5, split=False, floor_scale=None):
    """LM step with the per-pixel depths eliminated by Schur complement.

    Why: with per-pixel depth the system has one unknown per edge (~1-2M)
    against ``6N + 2C`` (~1k) camera unknowns. Each edge scale only enters its
    own residuals, so its block ``H_ll = diag(h)`` is diagonal, and the
    normal equations

        [H_cc  V   ] [dc]     [g_c]
        [V^T   H_ll] [dl] = - [g_l]

    reduce to the camera system ``S dc = -(g_c - V H_ll^-1 g_l)`` with
    ``S = H_cc - V H_ll^-1 V^T``; the depths follow as ``dl = -H_ll^-1 (g_l +
    V^T dc)``. ``H_ll`` gets the same damping as the cameras,
    ``h (1 + lam) + floor``. The ``V H_ll^-1 V^T`` product is one batched
    GEMM per bucket of images (:func:`lm_helpers.rows._buckets`); each bucket
    is a contiguous view of ``V``, so nothing is copied.

    The GEMMs follow the global matmul precision: EPO sets it to "high"
    (TF32), which puts ~2e-3 relative error on the camera step against
    float64 (6e-5 in full fp32) and makes the solve 1.7x faster. The line
    search only accepts steps that lower the exact cost, so the inexact step
    costs at most an extra iteration.

    Args:
        H: ``(n_c, n_c)`` float64 camera block ``H_cc``.
        g: ``(n_c,)`` float64 camera gradient ``g_c``.
        land: landmark storage of :func:`lm_helpers.system._new_landmarks`.
        lam: LM damping.
        active: ``(n_c,)`` bool, the camera parameters being optimised (or
            their indices, see :func:`solve_damped`).
        floor_rel: relative damping floor (see :func:`solve_damped`).
        floor_scale: per-camera-parameter factor of that floor, or None.
        split: if True, also return ``dl_own = -H_ll^-1 g_l`` (each edge's own
            damped Newton step, without the camera-coupling term), so the line
            search can scale the camera step and coupling by ``s > 1`` without
            overshooting each edge's own residual.

    Returns:
        ``(delta_c (n_c,), delta_l (N, P))`` in float64 / working dtype, or
        ``(delta_c, delta_l, dl_own)`` when ``split`` is True.
    """
    S, g_red, back = _schur_reduce(H, g, land, lam, floor_rel, split=split)
    delta_c = solve_damped(S, g_red, lam, active, floor_rel, H.diagonal(), floor_scale)
    dl = _schur_back(delta_c, *back)
    return (delta_c, *dl) if split else (delta_c, dl)


def solve_schur_try(
    H, g, land, lam, idx, floor_rel=1e-5, split=False, floor_scale=None
):
    """:func:`solve_schur` with :func:`solve_damped_try`'s camera solve:
    ``(delta_c, delta_l, check)`` (or ``(delta_c, delta_l, dl_own, check)``
    with ``split=True``), valid whenever :func:`check_ok` accepts ``check``
    (no device sync, so it can be captured in a CUDA graph).
    """
    S, g_red, back = _schur_reduce(H, g, land, lam, floor_rel, split=split)
    delta_c, check = solve_damped_try(
        S, g_red, lam, idx, floor_rel, H.diagonal(), floor_scale
    )
    dl = _schur_back(delta_c, *back)
    return (delta_c, *dl, check) if split else (delta_c, dl, check)


def _schur_scatter_plans(land, n_c):
    """Cached deterministic scatter plans for ``S_all`` and ``g_all``."""
    plans, key = land["plans"], ("schur", n_c)
    if key not in plans:
        gidx = land["gidx"]
        gis = [
            gidx[off : off + idx.shape[0] * Db].view(idx.shape[0], Db)
            for idx, Db, off in land["buckets"]
        ]
        if gis:
            flat = [
                (gi[:, :, None] * (n_c + 1) + gi[:, None, :]).reshape(-1) for gi in gis
            ]
            gflat = torch.cat([gi.reshape(-1) for gi in gis])
            plans[key] = (scatter_plan(torch.cat(flat)), scatter_plan(gflat))
        else:
            empty = torch.empty(0, device=gidx.device, dtype=torch.long)
            plans[key] = (scatter_plan(empty), scatter_plan(empty))
    return plans[key]


def _schur_reduce(H, g, land, lam, floor_rel, split=False):
    """The reduced camera system ``(S, g_red)`` of :func:`solve_schur`, and
    what its back-substitution needs.
    """
    V, gidx, n_c = land["V"], land["gidx"], land["n_c"]
    vs = land["v_scale"]  # V is stored unscaled (lm_helpers.system.lm_system)
    P = V.shape[1]
    floor = floor_rel * land["h"].max().clamp(min=1e-30)
    denom = land["h"] * (1 + lam) + floor  # (N, P) damped H_ll
    # The reduced system is assembled one row larger: index n_c is a dummy
    # parameter that V's padding rows map to, so their (zero) contributions
    # land there and are cut off below, with no masking in the hot loop.
    corr = torch.zeros(n_c + 1, n_c + 1, device=V.device, dtype=V.dtype)
    gcorr = torch.zeros(n_c + 1, device=V.device, dtype=V.dtype)
    live = land.get("live")
    live_ok = live is None or (
        live.device == V.device
        and live.dtype in (torch.int32, torch.int64)
        and live.is_contiguous()
    )
    use_triton = on_triton(
        V,
        when=land.get("triton", True)
        and V.dtype == torch.float32
        and land["h"].dtype == torch.float32
        and land["g"].dtype == torch.float32
        and denom.dtype == V.dtype
        and land["h"].device == V.device
        and land["g"].device == V.device
        and gidx.device == V.device
        and V.is_contiguous()
        and land["h"].is_contiguous()
        and land["g"].is_contiguous()
        and denom.is_contiguous()
        and gidx.is_contiguous()
        and live_ok,
    )
    if use_triton:
        S_cat, g_cat, dl_own = schur_reduce_triton(land, denom, split=split)
        blocks = None
    else:
        dl_own = torch.zeros_like(denom) if split else None
        blocks, S_all, g_all = [], [], []
        for idx, Db, off in land["buckets"]:
            # This bucket's images: V_b (n_b, D_b, P), the global parameter of
            # each of its rows, and each edge's damped diagonal and gradient.
            nb = idx.shape[0]
            Vb = V[off : off + nb * Db].view(nb, Db, P)
            gi = gidx[off : off + nb * Db].view(nb, Db)
            db, gl = denom[idx], land["g"][idx]
            # Per image: V_b H_ll^-1 V_b^T (D_b x D_b) and V_b H_ll^-1 g_l (D_b),
            # one batched GEMM each; then scattered into the camera system.
            gd = gl / db
            S_all.append(torch.bmm(Vb / db[:, None, :], Vb.transpose(1, 2)).reshape(-1))
            g_all.append(torch.bmm(Vb, gd[..., None]).reshape(-1))
            if dl_own is not None:
                dl_own[idx] = -gd
            blocks.append((idx, gi, Vb, db, gl))
        S_cat = (
            torch.cat(S_all)
            if S_all
            else torch.empty(0, device=V.device, dtype=V.dtype)
        )
        g_cat = (
            torch.cat(g_all)
            if g_all
            else torch.empty(0, device=V.device, dtype=V.dtype)
        )
    # One scatter for all buckets, through plans cached with the layout
    # (lm_helpers.scatter): deterministic, unlike index_add_'s atomics.
    p_s, p_g = _schur_scatter_plans(land, n_c)
    if S_cat.numel():
        scatter_add(corr.view(-1), p_s, S_cat * vs**2)
        scatter_add(gcorr, p_g, g_cat * vs)
    # Reduced camera system: S = H_cc - V H_ll^-1 V^T, symmetrised against
    # the fp32 round-off. Damped like the full system: the
    # Marquardt term uses the diagonal of the un-reduced H_cc.
    S = H - corr[:n_c, :n_c].double()
    S = 0.5 * (S + S.T)
    g_red = g - gcorr[:n_c].double()
    return S, g_red, (blocks, denom, vs, V, dl_own, land if use_triton else None)


def _schur_back(delta_c, blocks, denom, vs, V, dl_own=None, land=None):
    """Back-substitution of :func:`solve_schur`, edge by edge:
    ``dl = -H_ll^-1 (g_l + V^T dc)`` (plus ``dl_own`` when supplied).
    """
    if land is not None:
        delta_l = schur_back_triton(delta_c, land, denom)
        return (delta_l, dl_own) if dl_own is not None else delta_l
    # The trailing zero is the dummy parameter's step.
    dc = torch.cat([delta_c.to(V.dtype), delta_c.new_zeros(1, dtype=V.dtype)])
    delta_l = torch.zeros_like(denom)  # frozen depths stay put
    for idx, gi, Vb, db, gl in blocks:
        coupling = torch.bmm(dc[gi][:, None, :], Vb)[:, 0] * vs  # V^T dc
        delta_l[idx] = -(gl + coupling) / db
    return (delta_l, dl_own) if dl_own is not None else delta_l
