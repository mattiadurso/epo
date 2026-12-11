"""EPO-LM row Jacobian vs finite differences, with anisotropic pixels.

EPO's camera has ``f_x = f (1 + alpha)`` and ``f_y = f_x aspect``
(``modules/camera.py``). Here one row's residual is rebuilt from scratch in
float64, in EPO's GD conventions and with none of EPO-LM's geometry code:
lift with ``x_d = (u - c_x) / f_x``, ``y_d = (v - c_y) / f_y``, undistort on
normalised coordinates, project with ``c + (f_x, f_y) p (1 + k1 r^2 + k2
r^4)`` and sample the distance field with ``grid_sample``. Its central
differences w.r.t. every local column of :mod:`lm_helpers.layout` (both
poses, ``alpha``, ``k1``, ``k2``, the principal points and the depth) must
match the analytic Jacobian of the torch rows and the normal equations of the
Triton kernels. The aspects (0.997, 1.003) are those of a real 518 px resize;
the torch bound is far below their effect, which is asserted too.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_lm_jacobian import (
    CLAMP,
    DELTA,
    MIN_DEPTH,
    _extended,
    _make_problem,
    _skew,
)

from epo.helpers.reprojection import project_world_to_2D, unproject_2D_to_world
from epo.lm_helpers import lm_row_terms, lm_system, quat_to_rotmat
from epo.lm_helpers.residuals import _local_jacobian, _residual_terms
from epo.lm_helpers.system import (
    _row_aspect,
    _row_inputs,
    _row_k1,
    _triton_row_args,
    with_principal_point,
)

ASP = (0.997, 1.003)
EPS = 1e-6  # central-difference step
MARGIN = 1e-3  # px from a DT cell edge or the image border (bilinear kinks)
# Local columns of the intrinsics: (side, name).
_INTR = {
    6: ("s", "alpha"), 7: ("s", "k1"), 14: ("t", "alpha"), 15: ("t", "k1"),
    16: ("s", "k2"), 17: ("s", "cx"), 18: ("s", "cy"),
    19: ("t", "k2"), 20: ("t", "cx"), 21: ("t", "cy"),
}  # fmt: skip


def _scene(layout, per_pixel, n_pts=96):
    """Float64 CPU problem: ``k1`` only, or ``k1``, ``k2`` and a moved pp."""
    if layout == "ext":
        return _extended(per_pixel, n_pts=n_pts, aspect=ASP)[:3]
    base, geo, rows, _ = _make_problem(
        seed=10, per_pixel=per_pixel, n_pts=n_pts, aspect=ASP
    )
    base["k1"] = torch.tensor([0.08, -0.05], dtype=torch.float64)
    return base, geo, rows


def _camera(base, geo, rows, side):
    """Per-row camera of one side of the rows, ``(m,)`` float64 tensors."""
    cam = rows["cam_" + side].cpu()
    k = geo["k_params"].cpu().double()[cam]
    c = base["c"].cpu().double()[cam] if "c" in base else k[:, 1:3]
    zero = torch.zeros_like(k[:, 0])

    def get(key):
        return base[key].cpu().double()[cam] if key in base else zero

    return {
        "f": k[:, 0], "alpha": get("alpha"), "cx": c[:, 0], "cy": c[:, 1],
        "k1": get("k1"), "k2": get("k2"),
        "asp": geo["aspect"].cpu().double()[cam],
    }  # fmt: skip


def _state(base, geo, rows):
    """The rows' inputs, float64 on the CPU (from LM's ``q`` / ``t``)."""
    q, t = base["q"].cpu().double(), base["t"].cpu().double()
    R = quat_to_rotmat(q)
    src, tgt = rows["src"].cpu(), rows["tgt"].cpu()
    if "a" in base:
        a = base["a"].cpu().double()[src]
        b = torch.zeros_like(a[:, :1])
    else:
        ab = base["ab"].cpu().double()[src]
        a, b = ab[:, 0:1], ab[:, 1:2]
    return {
        "xy": geo["edges"].cpu().double()[src],
        "z": geo["depth"].cpu().double()[src], "a": a, "b": b,
        "R_s": R[src], "t_s": t[src], "R_t": R[tgt], "t_t": t[tgt],
        "s": _camera(base, geo, rows, "s"), "t": _camera(base, geo, rows, "t"),
        "dt": geo["dt_fields"].cpu().double()[tgt], "hw": geo["hw"].cpu()[tgt],
        "pad": geo["pad"].cpu()[src],
    }  # fmt: skip


def _undistort(xd, yd, k1, k2):
    """Undistorted ray: Newton on ``r_u (1 + k1 r_u^2 + k2 r_u^4) = r_d``."""
    rd = torch.sqrt(xd * xd + yd * yd)
    ru = rd.clone()
    for _ in range(50):
        ru2 = ru * ru
        ru = ru - (ru * (1 + k1 * ru2 + k2 * ru2 * ru2) - rd) / (
            1 + 3 * k1 * ru2 + 5 * k2 * ru2 * ru2
        )
    q = torch.where(rd > 0, ru / rd.clamp(min=1e-300), torch.ones_like(rd))
    return xd * q, yd * q


def _forward(st):
    """``(u, v, r, valid)`` of every edge of every row (GD's camera)."""
    cs, ct = st["s"], st["t"]
    fx_s = (cs["f"] * (1 + cs["alpha"]))[:, None]
    fy_s = fx_s * cs["asp"][:, None]
    xd = (st["xy"][..., 0] - cs["cx"][:, None]) / fx_s
    yd = (st["xy"][..., 1] - cs["cy"][:, None]) / fy_s
    xu, yu = _undistort(xd, yd, cs["k1"][:, None], cs["k2"][:, None])
    zc = (st["z"] * (1 + st["a"]) + st["b"]).clamp(min=MIN_DEPTH)
    X_s = zc[..., None] * torch.stack([xu, yu, torch.ones_like(xu)], -1)
    X_w = torch.einsum("mji,mpj->mpi", st["R_s"], X_s - st["t_s"][:, None])
    X_t = torch.einsum("mij,mpj->mpi", st["R_t"], X_w) + st["t_t"][:, None]
    Z = X_t[..., 2]
    px, py = X_t[..., 0] / Z, X_t[..., 1] / Z
    r2 = px * px + py * py
    k1, k2 = ct["k1"][:, None], ct["k2"][:, None]
    s = 1 + k1 * r2 + k2 * r2 * r2
    fx_t = (ct["f"] * (1 + ct["alpha"]))[:, None]
    u = ct["cx"][:, None] + fx_t * px * s
    v = ct["cy"][:, None] + fx_t * ct["asp"][:, None] * py * s
    H, W = st["hw"][:, 0:1].double(), st["hw"][:, 1:2].double()
    valid = st["pad"] & (Z > 0) & (1 + 3 * k1 * r2 + 5 * k2 * r2 * r2 > 0)
    valid = valid & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u0, v0 = torch.where(valid, u, 0.0), torch.where(valid, v, 0.0)
    Hc, Wc = st["dt"].shape[-2:]
    grid = torch.stack([2 * u0 / (Wc - 1) - 1, 2 * v0 / (Hc - 1) - 1], -1)
    r = F.grid_sample(
        st["dt"], grid[:, None], mode="bilinear", padding_mode="border",
        align_corners=True,
    )[:, 0, 0]  # fmt: skip
    return u, v, torch.where(valid, r, 0.0), valid


def _perturb(st, col, eps, n_cam):
    """``st`` with local column ``col`` moved by ``eps`` (left perturbation)."""
    st = {**st, "s": dict(st["s"]), "t": dict(st["t"])}
    if col < n_cam and col in _INTR:
        side, name = _INTR[col]
        st[side][name] = st[side][name] + eps
    elif col < 6 or 8 <= col < 14:
        side, k = ("s", col) if col < 6 else ("t", col - 8)
        d = torch.zeros(st["R_" + side].shape[0], 3, dtype=torch.float64)
        d[:, k % 3] = eps
        if k < 3:  # R <- exp(w) R, t <- exp(w) t
            Rd = torch.linalg.matrix_exp(_skew(d))
            st["R_" + side] = Rd @ st["R_" + side]
            st["t_" + side] = (Rd @ st["t_" + side][..., None])[..., 0]
        else:  # t <- t + dt
            st["t_" + side] = st["t_" + side] + d
    elif col == n_cam:
        st["a"] = st["a"] + eps
    else:
        assert col == n_cam + 1, col
        st["b"] = st["b"] + eps
    return st


def _fd(st, n_cam):
    """``(r, valid, J, trusted)``: residual and central-difference Jacobian.

    ``trusted`` marks the edges whose validity no perturbation flips and,
    when valid, that sit ``MARGIN`` px away from the bilinear field's cell
    edges and the image border, where the field is not differentiable.
    """
    u, v, r, valid = _forward(st)
    J = torch.zeros(*r.shape, n_cam + 2, dtype=torch.float64)
    trusted = torch.ones_like(valid)
    for col in range(n_cam + 2):
        up = _forward(_perturb(st, col, EPS, n_cam))
        dn = _forward(_perturb(st, col, -EPS, n_cam))
        J[..., col] = (up[2] - dn[2]) / (2 * EPS)
        trusted &= (up[3] == valid) & (dn[3] == valid)
    H, W = st["hw"][:, 0:1].double(), st["hw"][:, 1:2].double()

    def off_grid(x):
        return (x - x.round()).abs() > MARGIN

    away = off_grid(u) & off_grid(v) & (u < W - MARGIN) & (v < H - MARGIN)
    trusted &= ~valid | away
    return r, valid, J * valid[..., None], trusted


def _row_kw(base, geo, rows):
    """Radial terms and aspects of every row, as the row functions take them."""
    sl = slice(0, rows["src"].shape[0])
    kw = dict(zip(("k1_s", "k1_t"), _row_k1(base, rows, sl), strict=True))
    kw.update(zip(("k2_s", "k2_t"), _row_k1(base, rows, sl, "k2"), strict=True))
    kw.update(zip(("asp_s", "asp_t"), _row_aspect(geo, rows, sl), strict=True))
    return kw


def test_independent_model_is_gd_camera():
    """The finite-difference model projects as EPO's GD torch ops do
    (``unproject_2D_to_world`` -> ``project_world_to_2D``, ``K[1, 1] = f
    aspect``, SIMPLE_RADIAL), so it is EPO's camera, not EPO-LM's code."""
    base, geo, rows = _scene("k1", per_pixel=True)
    st = _state(base, geo, rows)
    u, v, _, valid = _forward(st)

    def K(cam):
        f = cam["f"] * (1 + cam["alpha"])
        out = torch.zeros(f.shape[0], 3, 3, dtype=torch.float64)
        out[:, 0, 0], out[:, 1, 1], out[:, 2, 2] = f, f * cam["asp"], 1.0
        out[:, 0, 2], out[:, 1, 2] = cam["cx"], cam["cy"]
        return out

    def P(side):
        out = torch.eye(4, dtype=torch.float64).repeat(st["R_s"].shape[0], 1, 1)
        out[:, :3, :3], out[:, :3, 3] = st["R_" + side], st["t_" + side]
        return out

    zc = (st["z"] * (1 + st["a"])).clamp(min=MIN_DEPTH)
    xyz = unproject_2D_to_world(st["xy"], K(st["s"]), zc, P("s"), k1=st["s"]["k1"])
    uv, bad = project_world_to_2D(xyz, P("t"), K(st["t"]), st["hw"], k1=st["t"]["k1"])
    ok = valid & ~bad
    assert ok.float().mean() > 0.3, "too few valid edges"
    assert torch.equal(valid, st["pad"] & ~bad)
    assert (uv[..., 0] - u)[ok].abs().max() < 1e-9
    assert (uv[..., 1] - v)[ok].abs().max() < 1e-9


@pytest.mark.parametrize("per_pixel", [False, True])
@pytest.mark.parametrize("layout", ["k1", "ext"])
def test_row_jacobian_matches_finite_differences(layout, per_pixel):
    """Torch rows: residual, validity and every Jacobian column match the
    independent model to float64 precision; the Jacobian with the aspect
    left out of the derivatives (the forward kept) misses by far more."""
    base, geo, rows = _scene(layout, per_pixel)
    ext = layout == "ext"
    n_cam = 22 if ext else 16
    r_fd, valid, J_fd, trusted = _fd(_state(base, geo, rows), n_cam)
    M = rows["src"].shape[0]
    R = quat_to_rotmat(base["q"])
    args = _row_inputs(
        base, with_principal_point(base, geo), rows, slice(0, M), R, base["t"]
    )
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    kw.update(_row_kw(base, geo, rows))
    _, n_valid, r, _, J = lm_row_terms(*args, need_jac=True, ext=ext, **kw)
    assert torch.equal(n_valid, valid.sum(1)), "validity differs"
    assert (r - r_fd).abs().max() < 1e-9, "residual differs"
    t = trusted & valid
    assert t.float().sum() > 0.25 * valid.float().sum(), "too few trusted edges"
    # The Jacobian with the aspect left out of the derivatives only.
    geom, _, _, ok, gx, gy, _, _, _ = _residual_terms(*args, **kw)
    sq = {**geom, "asp_t": torch.ones_like(geom["asp_t"]), "fy_s": geom["f_s"]}
    J_sq = _local_jacobian(sq, gx, gy, args[1], args[6], args[5], args[7], ext)
    J_sq = J_sq * ok[..., None]
    blind = {14} | ({20, 21} if ext else set())  # alpha_t, cx_t, cy_t
    for col in range(n_cam + 2):
        scale = J_fd[..., col][t].abs().max()
        assert scale > 0, f"column {col} degenerate"
        bound = 1e-7 * scale + 1e-9
        err = (J[..., col] - J_fd[..., col])[t].abs().max()
        assert err < bound, f"column {col}: {err:.2e} vs {scale:.2e}"
        err_sq = (J_sq[..., col] - J_fd[..., col])[t].abs().max()
        if col in blind:
            assert torch.equal(J_sq[..., col], J[..., col]), col
        else:
            assert err_sq > 10 * bound, f"column {col} blind to aspect"


def _cuda(tree):
    """float64 -> float32 tensors on the GPU."""
    return {
        k: (
            (v.float() if v.dtype == torch.float64 else v).cuda().contiguous()
            if torch.is_tensor(v)
            else v
        )
        for k, v in tree.items()
    }


def _fp64(tree):
    """The float32 values back in float64 on the CPU (FD at the same point)."""
    return {
        k: (
            (v.double() if v.dtype == torch.float32 else v).cpu()
            if torch.is_tensor(v)
            else v
        )
        for k, v in tree.items()
    }


def _normalised(H, g, ref_H, w, r):
    """``H`` / ``g`` scaled by the reference's ``sqrt(diag)`` and ``|sqrt(w) r|``."""
    d = ref_H.diagonal(dim1=1, dim2=2).clamp(min=1e-30).sqrt()
    rn = (w * r * r).sum(1).clamp(min=1e-30).sqrt()
    return H / (d[:, :, None] * d[:, None, :]), g / (d * rn[:, None])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton needs a GPU")
@pytest.mark.parametrize("layout", ["k1", "ext"])
def test_kernels_match_finite_differences(layout):
    """Triton kernels: valid counts, per-row ``J^T W J`` / ``J^T W r`` and the
    per-edge depth terms match the finite-difference Jacobian of the
    independent model, evaluated at the float32 inputs."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        _check_kernels(layout)
    finally:
        torch.set_float32_matmul_precision(prev)


def _check_kernels(layout):
    """Body of :func:`test_kernels_match_finite_differences`."""
    ext = layout == "ext"
    n_cam = 22 if ext else 16
    base, geo, rows = _scene(layout, per_pixel=True, n_pts=300)
    base, geo = _cuda(base), _cuda(geo)
    rows = {k: v.cuda() if torch.is_tensor(v) else v for k, v in rows.items()}
    b64, g64 = _fp64(base), _fp64(geo)
    r, valid, J, trusted = _fd(_state(b64, g64, rows), n_cam)
    # Keep the edges trusted in every row of their source.
    src = rows["src"].cpu()
    keep = torch.ones_like(g64["pad"])
    for i in range(keep.shape[0]):
        keep[i] = trusted[src == i].all(0)
    assert keep.float().mean() > 0.5, "too few trusted edges"
    geo["pad"] = geo["pad"] & keep.cuda()
    valid = valid & keep[src]
    J, r = J * valid[..., None], r * valid
    n = valid.sum(1)
    w = torch.where(r <= DELTA, 1.0, DELTA / r.clamp(min=1e-12))
    w = w * (valid & (r <= CLAMP)) / n.clamp(min=1)[:, None]
    Jc = J[..., :n_cam]
    H_ref = torch.einsum("mpi,mp,mpj->mij", Jc, w, Jc)
    g_ref = torch.einsum("mpi,mp,mp->mi", Jc, w, r)

    M = rows["src"].shape[0]
    R = quat_to_rotmat(base["q"])
    gpp = with_principal_point(base, geo)
    args = _triton_row_args(base, gpp, rows, slice(0, M), R, base["t"])
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    kw.update(_row_kw(base, geo, rows))
    from epo.triton_dev.lm_helpers.system.blocks import lm_rows_blocks_triton
    from epo.triton_dev.lm_helpers.system.cost import lm_rows_cost_triton

    _, cnt = lm_rows_cost_triton(*args, **kw)
    assert torch.equal(cnt.long().cpu(), n), "validity differs"
    Hb, gb = lm_rows_blocks_triton(*args, 1.0 / cnt.clamp(min=1).float(), ext=ext, **kw)
    Hn, gn = _normalised(Hb.double().cpu(), gb.double().cpu(), H_ref, w, r)
    Hn_ref, gn_ref = _normalised(H_ref, g_ref, H_ref, w, r)
    err_H, err_g = (Hn - Hn_ref).abs().max(), (gn - gn_ref).abs().max()
    assert err_H < 1e-4 and err_g < 1e-4, (err_H, err_g)
    # Per-edge depth terms (the Schur and lens-scale inputs) through lm_system.
    N, P = base["a"].shape
    n_c = 6 * N + 5 * base["alpha"].shape[0]
    land = lm_system(
        base, geo, rows, n_c, M // 2, need_jac=True, backend="triton",
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
    )[3]  # fmt: skip
    ca = J[..., n_cam]
    h_ref = torch.zeros(N, P, dtype=torch.float64).index_add_(0, src, w * ca * ca)
    ga_ref = torch.zeros(N, P, dtype=torch.float64).index_add_(0, src, w * ca * r)
    h, ga = land["h"].double().cpu() * (M // 2), land["g"].double().cpu() * (M // 2)
    assert (h - h_ref).abs().max() < 1e-4 * h_ref.abs().max()
    assert (ga - ga_ref).abs().max() < 1e-4 * ga_ref.abs().max()
