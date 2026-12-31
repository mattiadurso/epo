"""Per-row residual, cost, IRLS weights and analytic Jacobian.

One row is one ``(source image -> target image)`` pair of the viewgraph and
carries ``P`` edge pixels. The residual of an edge is the bilinearly sampled
distance-transform value of its reprojection into the target image; the
Jacobian w.r.t. the 16 local parameters of :mod:`lm_helpers.layout` is
analytic and uses the exact bilinear gradient of the field, so it matches
what autograd sees on EPO's ``torch`` backend.
"""

import torch

from epo.lm_helpers.dense_features import normalized, sample_bicubic
from epo.lm_helpers.features import whitened_tuples
from epo.lm_helpers.layout import (
    DT_EMPTY_DIST,
    DT_PACK_BIAS,
    DT_PACK_EMPTY_I16,
    DT_PACK_SAT,
    DT_PACK_SAT_I16,
    local_layout,
)
from epo.lm_helpers.rotations import relative_pose
from epo.lm_helpers.tangent import tangent_residual


def pack_dt(sq, empty=None):
    """Pack squared EDTs into biased ``int16`` (``k - 32768``).

    Integer squared distances through ``65533`` (``255.99 px``) are exact;
    larger values saturate at ``DT_PACK_SAT`` (``65534``), and slices marked
    ``empty`` (``(...,)`` bool over leading dims) take ``DT_PACK_EMPTY``
    (``65535``).
    """
    packed = sq.nan_to_num(nan=DT_PACK_SAT, posinf=DT_PACK_SAT).clamp(0, DT_PACK_SAT)
    packed = (packed.round().to(torch.int32) - DT_PACK_BIAS).to(torch.int16)
    if empty is None:
        return packed
    fill = torch.full((), DT_PACK_EMPTY_I16, device=packed.device, dtype=torch.int16)
    return torch.where(empty[..., None, None], fill, packed)


def decode_dt(d):
    """Decode biased ``int16`` squared distances to FP32 distances."""
    sq = (d.to(torch.int32) + DT_PACK_BIAS).to(torch.float32)
    return torch.where(d == DT_PACK_EMPTY_I16, DT_EMPTY_DIST, sq.sqrt())


def _dt_corners(dt_fields, img_idx, x, y):
    """Clamped bilinear corners ``(d00, d01, d10, d11)`` and fractions ``(wx, wy)``."""
    D = dt_fields[:, 0]
    Hc, Wc = D.shape[-2:]
    x0, y0 = torch.floor(x), torch.floor(y)
    x0i = x0.long().clamp(0, Wc - 1)
    y0i = y0.long().clamp(0, Hc - 1)
    x1i = (x0i + 1).clamp(max=Wc - 1)
    y1i = (y0i + 1).clamp(max=Hc - 1)
    idx = img_idx if img_idx.dim() == 2 else img_idx[:, None].expand_as(x0i)
    corners = (D[idx, y0i, x0i], D[idx, y0i, x1i], D[idx, y1i, x0i], D[idx, y1i, x1i])
    return corners, x - x0, y - y0


def _any_saturated(corners):
    """Whether any of the four packed ``int16`` corners is the saturated sentinel."""
    d00, d01, d10, d11 = corners
    return (
        (d00 == DT_PACK_SAT_I16)
        | (d01 == DT_PACK_SAT_I16)
        | (d10 == DT_PACK_SAT_I16)
        | (d11 == DT_PACK_SAT_I16)
    )


def _sample_dt_core(dt_fields, img_idx, x, y, return_sat=False):
    """Sample DT value, gradient, decoded corners and optional saturation mask."""
    corners, wx, wy = _dt_corners(dt_fields, img_idx, x, y)
    packed = img_idx.ndim == 2 and dt_fields.dtype == torch.int16
    sat = _any_saturated(corners) if (return_sat and packed) else None
    if packed:
        corners = tuple(decode_dt(d) for d in corners)
    d00, d01, d10, d11 = corners
    top = d00 + wx * (d01 - d00)
    bot = d10 + wx * (d11 - d10)
    val = top + wy * (bot - top)
    gx = (1 - wy) * (d01 - d00) + wy * (d11 - d10)
    gy = bot - top
    if return_sat and sat is None:
        sat = torch.zeros_like(val, dtype=torch.bool)
    return val, gx, gy, corners, sat


def sample_dt_with_corners(dt_fields, img_idx, x, y):
    """Bilinear DT sample, in-cell gradient and decoded four corner values.

    Mirrors ``F.grid_sample(mode="bilinear", align_corners=True,
    padding_mode="border")`` on the padded canvas: corner indices are clamped
    to the canvas, ``x``/``y`` are pixel coordinates, and packed ``int16``
    oriented fields (:func:`pack_dt`) are decoded before returning the corners
    in ``(x0, y0), (x1, y0), (x0, y1), (x1, y1)`` order.
    """
    val, gx, gy, corners, _ = _sample_dt_core(dt_fields, img_idx, x, y)
    return val, gx, gy, corners


def sample_dt_with_grad(dt_fields, img_idx, x, y, return_sat=False):
    """Bilinear DT sample and in-cell gradient (border-clamped, align_corners).

    ``dt_fields`` is ``(N_img, 1, Hc, Wc)`` (``int16`` oriented fields store
    biased squared distances, :func:`pack_dt`); ``img_idx`` is ``(m,)`` per row
    or ``(m, P)`` per edge; ``x``/``y`` are ``(m, P)`` finite pixel coords.
    With ``return_sat``, also returns a ``(m, P)`` bool mask of cells touching
    a saturated (non-empty ``>= 256 px``) packed corner.
    """
    val, gx, gy, _, sat = _sample_dt_core(
        dt_fields, img_idx, x, y, return_sat=return_sat
    )
    if return_sat:
        return val, gx, gy, sat
    return val, gx, gy


def _rotate(R, X, transpose=False):
    """``R X`` (or ``R^T X``) for ``(m, 3, 3)`` rotations and ``(m, P, 3)`` points.

    Written out instead of ``X @ R^T``: EPO sets the float32 matmul precision
    to ``"high"``, and a batched matmul then runs in TF32, which moves the
    reprojection by ~0.05 px (up to ~1 px in the tail). Nine multiply-adds
    per point stay in full fp32, as in the Triton kernels.
    """
    Rm = R.transpose(1, 2) if transpose else R
    x, y, z = X.unbind(-1)
    return torch.stack(
        [Rm[:, i, 0:1] * x + Rm[:, i, 1:2] * y + Rm[:, i, 2:3] * z for i in range(3)],
        -1,
    )


def _first_branch(t, k1, k2):
    """Whether ``r^2 = t`` lies on the first monotonic branch of ``r (1 + k1 r^2
    + k2 r^4)``: the slope ``g = 1 + 3 k1 t + 5 k2 t^2`` stays positive on
    ``[0, t]``. With ``k1 < 0 < k2`` it turns positive again past its second
    root (points far off-axis whose image folds back into view), so its
    minimum on ``[0, t]``, at ``min(t, vertex)``, is tested too.
    """
    cvx = (k1 < 0) & (k2 > 0)
    vertex = -3 * k1 / (10 * torch.where(cvx, k2, torch.ones_like(k2)))
    tm = torch.where(cvx, torch.minimum(t, vertex), t)
    return (1 + 3 * k1 * t + 5 * k2 * t * t > 0) & (
        1 + 3 * k1 * tm + 5 * k2 * tm * tm > 0
    )


def _undistort(xd, yd, k1, iters=4, k2=None, return_ok=False):
    """Invert ``x_d = x_u (1 + k1 r_u^2)`` (``+ k2 r_u^4`` with ``k2``).

    The scale ``s = 1 + k1 r_u^2`` solves ``s^3 - s^2 - k1 r_d^2 = 0``
    (``r_u = r_d / s``); Newton from ``1 + k1 r_d^2`` converges
    quadratically, to float64 precision in four steps for ``|k1| r^2 <=
    0.2``. With ``k2``, Newton runs on ``q = r_u / r_d`` (``q (1 + c_1 q^2
    + c_2 q^4) = 1``) for six steps, as the Triton kernels do. ``k1`` /
    ``k2`` broadcast against ``xd`` / ``yd``. ``return_ok`` (``k2`` only)
    also returns where the inverse exists: past the fold of the distortion a
    distorted radius has no preimage on the first branch and Newton wanders
    off; such rays come back as 0, never NaN.
    """
    if k2 is not None:
        rd2 = xd * xd + yd * yd
        c1, c2 = k1 * rd2, k2 * rd2 * rd2
        q = 1 / (1 + c1 + c2)
        for _ in range(6):
            q2 = q * q
            q = q - (q * (1 + c1 * q2 + c2 * q2 * q2) - 1) / (
                1 + 3 * c1 * q2 + 5 * c2 * q2 * q2
            )
        q2 = q * q
        ok = ((q * (1 + c1 * q2 + c2 * q2 * q2) - 1).abs() < 1e-4) & (q > 0)
        ok = ok & _first_branch(q2 * rd2, k1, k2)
        q = torch.where(ok, q, torch.zeros_like(q))
        return (xd * q, yd * q, ok) if return_ok else (xd * q, yd * q)
    c = k1 * (xd * xd + yd * yd)
    s = 1 + c
    for _ in range(iters):
        s = s - (s * s * s - s * s - c) / (3 * s * s - 2 * s)
    return xd / s, yd / s


def _reproject_rows(
    xy, z, a, b, k_s, alpha_s, k_t, alpha_t, R_s, t_s, R_t, t_t, zmin,
    k1_s=None, k1_t=None, k2_s=None, k2_t=None, asp_s=None, asp_t=None,
):  # fmt: skip
    """Source edges -> target camera; returns the geometry the Jacobian needs.

    Each camera has ``f_x = f``, ``f_y = f * aspect`` (``aspect`` the fixed
    anisotropy of the image resize, as EPO's ``CameraModule``; ``asp_s`` /
    ``asp_t``, ``None``: 1). ``z' = max(z (1 + a) + b, zmin)``, ``X_s = z'
    [x_u, y_u, 1]`` with ``(x_u, y_u)`` the undistorted normalised source
    ray (``x_d = (u - c_x) / f_x``, ``y_d = (v - c_y) / f_y``), ``X_t = R_ts
    X_s + t_ts``, ``(u, v) = c_t + (f_x, f_y)_t (x, y) (1 + k1_t r^2)`` with
    ``(x, y) = X_t / Z_t`` (one radial term, COLMAP's ``SIMPLE_RADIAL``).
    The dict holds ``X_s``/``X_t`` (source / target camera points), ``d_s``
    (source ray directions), ``dz`` (depth not clamped at ``zmin``),
    ``R_ts``, ``f_t`` (target ``f_x``), ``Zs`` (target depth, 1 where
    invalid), ``u``/``v`` (target pixels), ``valid`` (in front of the
    target camera, on the distortion's monotonic branch) and the radial
    terms ``s_s``/``r2_s`` (source) and ``s_t``/``r2_t``/``x_t``/``y_t``
    (target), with ``sp_s``/``sp_t`` the slopes ``ds/d(r^2)``, plus
    ``f_s``/``fy_s`` (source ``f_x``, ``f_y``) and ``asp_t``. A fixed second
    radial term ``k2`` (``s = 1 + k1 r^2 + k2 r^4``, COLMAP's ``RADIAL``) is
    applied when ``k2_s`` / ``k2_t`` are given.
    """
    src = _source_points(xy, z, a, b, k_s, alpha_s, zmin, k1_s, k2_s, asp_s)
    k2_t = None if k2_s is None else k2_t  # the second term needs both
    rel = relative_pose(R_s, t_s, R_t, t_t)
    return _reproject_from(src, *rel, k_t, alpha_t, k1_t, k2_t, asp_t)


def _reproject_from(src, R_ts, t_ts, k_t, alpha_t, k1_t=None, k2_t=None, asp_t=None):
    """:func:`_reproject_rows` from its source half ``src``
    (:func:`_source_points`, possibly gathered per row from per-image
    values) and the rows' relative poses.
    """
    tgt = _target_points(src["X_s"], R_ts, t_ts, k_t, alpha_t, k1_t, k2_t, asp_t)
    k1_s, r2_s, k1_t, r2_t = src["k1_s"], src["r2_s"], tgt["k1_t"], tgt["r2_t"]
    # With k1 < 0, r (1 + k1 r^2) folds back past r^2 = -1 / (3 k1): points
    # far outside the view would land inside the image. Keep the monotonic
    # branch only.
    if "k2_s" in src:
        k2_s, k2_t = src["k2_s"], tgt["k2_t"]
        valid = tgt["front"] & _first_branch(r2_t, k1_t, k2_t) & src["src_ok"]
        s_s = 1 + k1_s * r2_s + k2_s * r2_s * r2_s
        sp_s, sp_t = k1_s + 2 * k2_s * r2_s, k1_t + 2 * k2_t * r2_t
    else:
        valid = tgt["front"] & (1 + 3 * k1_t * r2_t > 0)
        s_s, sp_s, sp_t = 1 + k1_s * r2_s, k1_s, k1_t
    out = {k: src[k] for k in ("X_s", "d_s", "dz", "r2_s", "f_s", "fy_s", "zc")}
    out.update({k: tgt[k] for k in ("X_t", "f_t", "Zs", "u", "v", "s_t", "r2_t")})
    out.update(x_t=tgt["x"], y_t=tgt["y"], asp_t=tgt["asp_t"], R_ts=R_ts)
    out.update(valid=valid, s_s=s_s, sp_s=sp_s, sp_t=sp_t)
    return out


def _source_points(xy, z, a, b, k_s, alpha_s, zmin, k1_s=None, k2_s=None, asp_s=None):
    """The source half of :func:`_reproject_rows`: the source camera points.

    Returns ``X_s``, ``d_s``, ``dz``, ``zc``, ``r2_s``, ``f_s``, ``fy_s``,
    the ``(m, 1)`` columns ``k1_s`` / ``k2_s`` and, with ``k2_s``, ``src_ok``
    (see there). It reads the source side only, so the rows of one source
    image may share it, computed once with per-image arguments
    (:func:`lm_helpers.oriented.transported_bins`): elementwise ops on the
    same inputs, the same values.
    """
    k1_s = (torch.zeros_like(alpha_s) if k1_s is None else k1_s)[:, None]
    asp_s = (torch.ones_like(alpha_s) if asp_s is None else asp_s)[:, None]
    f_s = (k_s[:, 0] * (1 + alpha_s))[:, None]
    fy_s = f_s * asp_s
    zp = z * (1 + a) + b
    dz = zp > zmin
    zc = zp.clamp(min=zmin)
    xd = (xy[..., 0] - k_s[:, 1:2]) / f_s
    yd = (xy[..., 1] - k_s[:, 2:3]) / fy_s
    out = {"k1_s": k1_s, "f_s": f_s, "fy_s": fy_s, "dz": dz, "zc": zc}
    if k2_s is not None:
        out["k2_s"] = k2_s = k2_s[:, None]
        dx, dy, out["src_ok"] = _undistort(xd, yd, k1_s, k2=k2_s, return_ok=True)
    else:
        dx, dy = _undistort(xd, yd, k1_s)
    d_s = torch.stack([dx, dy, torch.ones_like(dx)], -1)
    out.update(r2_s=dx * dx + dy * dy, d_s=d_s, X_s=zc[..., None] * d_s)
    return out


def _target_points(X_s, R_ts, t_ts, k_t, alpha_t, k1_t=None, k2_t=None, asp_t=None):
    """The target half of :func:`_reproject_rows`: ``X_s`` (``(m, P, 3)``)
    into the target camera.

    Returns ``X_t``, ``front``, ``Zs``, ``f_t``, ``x`` / ``y`` (normalised),
    ``r2_t``, ``s_t``, the pixels ``u`` / ``v`` and the ``(m, 1)`` columns
    ``k1_t``, ``k2_t`` (with ``k2_t``) and ``asp_t``.
    """
    k1_t = (torch.zeros_like(alpha_t) if k1_t is None else k1_t)[:, None]
    asp_t = (torch.ones_like(alpha_t) if asp_t is None else asp_t)[:, None]
    X_t = _rotate(R_ts, X_s) + t_ts[:, None]
    Z = X_t[..., 2]
    front = Z > 0
    Zs = torch.where(front, Z, torch.ones_like(Z))
    f_t = (k_t[:, 0] * (1 + alpha_t))[:, None]
    x, y = X_t[..., 0] / Zs, X_t[..., 1] / Zs
    r2_t = x * x + y * y
    out = {"X_t": X_t, "front": front, "Zs": Zs, "f_t": f_t, "x": x, "y": y}
    out.update(r2_t=r2_t, k1_t=k1_t, asp_t=asp_t)
    if k2_t is not None:
        out["k2_t"] = k2_t = k2_t[:, None]
        s_t = 1 + k1_t * r2_t + k2_t * r2_t * r2_t
    else:
        s_t = 1 + k1_t * r2_t
    u = f_t * x * s_t + k_t[:, 1:2]
    v = f_t * asp_t * y * s_t + k_t[:, 2:3]
    out.update(s_t=s_t, u=u, v=v)
    return out


def _local_jacobian(geom, gx, gy, z, k_t, alpha_s, alpha_t, ext=False, pp_scale_t=None):
    """``(m, P, 18)`` d residual / d local params from the DT gradient.

    Columns: ``[dtheta_s(3), dt_s(3), alpha_s, k1_s, dtheta_t(3), dt_t(3),
    alpha_t, k1_t, a_s, b_s]`` for the left perturbations ``R <- exp(dtheta)
    R, t <- exp(dtheta) t + dt`` of source (``s``) and target (``t``). Chain
    rule through the target point: ``G = dr/dX_t``, ``G_s = R_ts^T G =
    dr/dX_s``. Perturbing the target moves ``X_t`` by ``dtheta x X_t + dt``;
    perturbing the source moves ``X_s`` by ``-(dtheta x X_s + dt)``. Hence
    ``dr/dtheta_t = X_t x G``, ``dr/dt_t = G``, ``dr/dtheta_s = G_s x X_s``,
    ``dr/dt_s = -G_s``.

    Radial terms: with ``p = (x, y)`` the normalised target point and ``s =
    1 + k1 r^2``, the pixel moves by ``f (s I + 2 k1 p p^T) dp``, so the DT
    gradient ``g`` enters ``G`` as ``h = s g + 2 k1 (g . p) p``, and
    ``dr/dk1_t = f r^2 (g . p)``. On the source, ``x_d = x_u s`` fixed gives
    ``dp_u = -(s I + 2 k1 p_u p_u^T)^-1 (p_u r^2 dk1 + p_d dalpha / (1 +
    alpha))``; ``p_d`` is parallel to ``p_u``, so both reduce to the scalar
    ``1 / (s + 2 k1 r^2)``. With a fixed ``k2``, ``k1`` in these
    derivatives becomes the slope ``s' = ds/d(r^2) = k1 + 2 k2 r^2``.

    With ``ext`` (``(m, P, 24)``) six columns follow the first 16:
    ``[k2_s, cx_s, cy_s, k2_t, cx_t, cy_t]`` (:mod:`lm_helpers.layout`).
    ``dr/dk2 = r^2 dr/dk1`` on both sides. The target principal point moves
    the pixel itself: ``dr/dc_t = g``. A source principal point moves the
    distorted ray by ``-dc / f`` in any direction, not only radially, so the
    full inverse ``(s I + 2 s' p p^T)^-1 = (I - a p p^T) / s``, ``a = 2 s' /
    (s + 2 s' r^2)``, maps it to the undistorted ray: ``dr/dcx_s = -(z' G_x
    - a x_u (G . X_s)) / (s f_s)`` with ``G = G_s``, likewise for ``y`` with
    ``f_y``.

    Anisotropic pixels (``f_y = f aspect``): the pixel is ``f diag(1,
    aspect)`` times the distorted point, so every derivative through the
    projection sees ``g`` as ``(g_x, aspect g_y)`` in units of ``f``; the
    formulas above take that ``g`` and ``f = f_x``, except ``dr/dc_t = g``
    (raw) and ``dr/dalpha_t``, whose ``(u - c_x, v - c_y)`` already carry
    ``f_y``. On the source, ``(1 + alpha)`` scales ``x_d`` and ``y_d`` alike
    and only ``dr/dcy_s`` reads ``f_y``.
    """
    X_s, X_t, Zs, f_t = geom["X_s"], geom["X_t"], geom["Zs"], geom["f_t"]
    x, y, s_t, sp_t = geom["x_t"], geom["y_t"], geom["s_t"], geom["sp_t"]
    gya = gy * geom["asp_t"]  # dr/dv in units of f_x (anisotropic pixels)
    gp = gx * x + gya * y
    hx = s_t * gx + 2 * sp_t * gp * x
    hy = s_t * gya + 2 * sp_t * gp * y
    fz = f_t / Zs
    G = torch.stack(
        [hx * fz, hy * fz, -fz * (hx * X_t[..., 0] + hy * X_t[..., 1]) / Zs], -1
    )
    G_s = _rotate(geom["R_ts"], G, transpose=True)
    dr_dz = (G_s * geom["d_s"]).sum(-1) * geom["dz"]
    gxs = G_s[..., 0] * X_s[..., 0] + G_s[..., 1] * X_s[..., 1]
    inv = 1 / (geom["s_s"] + 2 * geom["sp_s"] * geom["r2_s"])
    d_alpha_s = -gxs * geom["s_s"] * inv
    d_alpha_t = gx * (geom["u"] - k_t[:, 1:2]) + gy * (geom["v"] - k_t[:, 2:3])
    cols = [
        torch.cross(G_s, X_s, dim=-1),  # dtheta_s
        -G_s,  # dt_s
        (d_alpha_s / (1 + alpha_s)[:, None])[..., None],  # alpha_s
        (-gxs * geom["r2_s"] * inv)[..., None],  # k1_s
        torch.cross(X_t, G, dim=-1),  # dtheta_t
        G,  # dt_t
        (d_alpha_t / (1 + alpha_t)[:, None])[..., None],  # alpha_t
        (f_t * geom["r2_t"] * gp)[..., None],  # k1_t
    ]
    if ext:
        r2_s, d_s, zc = geom["r2_s"], geom["d_s"], geom["zc"]
        a = 2 * geom["sp_s"] * inv
        c = -1 / (geom["s_s"] * geom["f_s"])
        cy = -1 / (geom["s_s"] * geom["fy_s"])
        pps = 1.0 if pp_scale_t is None else pp_scale_t[:, None]
        cols += [
            (-gxs * r2_s * r2_s * inv)[..., None],  # k2_s
            (c * (zc * G_s[..., 0] - a * d_s[..., 0] * gxs))[..., None],  # cx_s
            (cy * (zc * G_s[..., 1] - a * d_s[..., 1] * gxs))[..., None],  # cy_s
            (f_t * geom["r2_t"] * geom["r2_t"] * gp)[..., None],  # k2_t
            (gx * pps)[..., None],  # cx_t
            (gy * pps)[..., None],  # cy_t
        ]
    cols += [(dr_dz * z)[..., None], dr_dz[..., None]]  # a_s, b_s
    return torch.cat(cols, -1)


def _residual_terms(
    xy, z, a, b, k_s, alpha_s, k_t, alpha_t, R_s, t_s, R_t, t_t, dt_fields,
    tgt_idx, hw_t, pad, clamp_max, huber_delta, min_depth, k1_s=None, k1_t=None,
    k2_s=None, k2_t=None, asp_s=None, asp_t=None, site=None, site_idx=None,
    feat=None, need_jac=True, ph=None, pw=None, ew=None,
):  # fmt: skip
    """Reprojection geometry, residual, per-row cost and IRLS weights.

    EPO's loss per row is ``mean_valid rho(min(r, clamp))``. Its gradient is
    ``sum w J^T r`` with the IRLS weight ``w = rho'(r) / r / n_valid``, which
    is how the Huber and the clamp enter the Gauss-Newton system. Shared by
    :func:`lm_row_terms` (which returns the Jacobian) and
    :func:`lm_row_blocks` (which reduces it in place); see ``lm_row_terms``
    for the arguments.

    Returns:
        ``(geom, r, w, valid, gx, gy, cost_rows, n_valid, extra)``. ``w``
        already carries the ``1 / n_valid`` row normaliser and is zero where
        the residual is clamped or the edge invalid. ``extra`` lists further
        ``(gx, gy, r, valid)`` field samples of unit weight to reduce like
        the distance field's: the featuremetric term's two per point
        (:func:`_feature_terms`), none without ``feat``; its cost is already
        in ``cost_rows``.
    """
    geom = _reproject_rows(
        xy, z, a, b, k_s, alpha_s, k_t, alpha_t, R_s, t_s, R_t, t_t, min_depth,
        k1_s, k1_t, k2_s, k2_t, asp_s, asp_t,
    )  # fmt: skip
    u, v = geom["u"], geom["v"]
    H_t, W_t = hw_t[:, 0:1].to(u.dtype), hw_t[:, 1:2].to(u.dtype)
    inside = (u >= 0) & (u < W_t) & (v >= 0) & (v < H_t)
    ok = geom["valid"] & inside & torch.isfinite(u) & torch.isfinite(v)
    valid = pad & ok
    keep = valid if feat is None else valid | (feat["mask"] & ok)
    u = torch.where(keep, u, torch.zeros_like(u))
    v = torch.where(keep, v, torch.zeros_like(v))
    extra, n_feat = [], None
    if feat is not None:  # the feature points' term (edges have mask False)
        cost_f, extra, n_feat = _feature_terms(feat, u, v, feat["mask"] & ok, need_jac)

    if site is not None:  # sub-pixel point-to-tangent (lm_helpers.tangent)
        r, gx, gy, corners = sample_dt_with_corners(dt_fields, tgt_idx, u, v)
        r, gx, gy = tangent_residual(
            site, site_idx, u, v, r, gx, gy, clamp_max, ph, corners
        )
    else:
        r, gx, gy = sample_dt_with_grad(dt_fields, tgt_idx, u, v)
    r = torch.where(valid, r, torch.zeros_like(r))
    n_valid = valid.sum(1)
    inv_n = 1.0 / n_valid.clamp(min=1).to(r.dtype)

    rc = r.clamp(max=clamp_max)
    rho = torch.where(
        rc <= huber_delta, 0.5 * rc * rc, huber_delta * (rc - 0.5 * huber_delta)
    )
    rho = torch.where(valid, rho, torch.zeros_like(rho))
    if ew is not None:  # the soft mutual check's per-edge weight
        rho = rho * ew
    if pw is not None:  # per-lane cost weight (photometric or visibility)
        rho = rho * pw
    cost_rows = rho.sum(1) * inv_n

    # IRLS weights: rho'(r)/r = 1 (quadratic), delta/r (linear), 0 (clamped).
    w = torch.where(
        r <= huber_delta, torch.ones_like(r), huber_delta / r.clamp(min=1e-12)
    )
    w = torch.where((r > clamp_max) | ~valid, torch.zeros_like(w), w)
    w = w * inv_n[:, None]
    if ew is not None:
        w = w * ew
    if pw is not None:
        w = w * pw
    if feat is not None:
        cost_rows = cost_rows + cost_f
        n_valid = n_valid + n_feat
    geom["u"], geom["v"] = u, v
    return geom, r, w, valid, gx, gy, cost_rows, n_valid, extra


def _feature_terms(feat, u, v, valid, grad=True):
    """Per-row cost and the two reduced field samples of the featuremetric
    term (:mod:`lm_helpers.dense_features`).

    The residual of an edge is ``f_t(u', v') - f_s``: the target's dense
    feature map sampled (bicubic, then L2-normalised) at the reprojection
    moved to the map's frame, ``u' = (u + 0.5) s_x - 0.5`` (pixel centres,
    per-axis scale ``s`` of the target map over the working frame), minus
    the edge's fixed reference feature ``f_s``. Its norm ``n`` takes
    Tukey's biweight of cutoff ``c`` (``rho = c^2 / 6 (1 - (1 - n^2 /
    c^2)^3)``, ``c^2 / 6`` past ``c``), so the row cost is ``mean_valid
    rho`` and the IRLS weight ``(1 - n^2 / c^2)^2 / n_valid``, zero past
    ``c``: unlike Pixel-Perfect SfM's Cauchy loss, a far edge pulls nothing
    (the Cauchy loss let ETH3D scenes rotate as blocks). The vector
    residual's Gauss-Newton terms then collapse into two scalar samples
    (:func:`lm_helpers.features.whitened_tuples`). A list in
    ``feat["record"]`` collects the valid edges' ``n``.

    Args:
        feat: dict ``maps (N, Hf, Wf, C)``, ``tgt (m,)`` target map per row,
            ``scale (m, 2)`` its ``(s_x, s_y)``, ``mask (m, P)``, ``src (m,
            P, C)`` reference features, the float ``cutoff`` and
            optionally ``record``, ``listed`` (``(m, P)`` bool, the rows'
            edge lists of ``lm_helpers.system.edge_lists``: the other edges
            are not sampled) with ``n_off`` (``(m,)``, unlisted edges
            counted as past the cutoff), and ``record_full``.
        u: ``(m, P)`` target columns (finite), working frame.
        v: ``(m, P)`` target rows (finite), working frame.
        valid: ``(m, P)`` bool, edges with a valid reprojection.
        grad: also the samples (``False``: a cost-only pass, list empty).

    Returns:
        ``cost_rows (m,)``, the list of two ``(gx, gy, r, valid)`` and
        ``n_feat (m,)``.
    """
    sx, sy = feat["scale"][:, 0:1], feat["scale"][:, 1:2]
    out = sample_bicubic(
        feat["maps"], feat["tgt"], (u + 0.5) * sx - 0.5, (v + 0.5) * sy - 0.5, grad
    )
    if grad:
        val, gx, gy = normalized(*out)
        gx, gy = gx * sx[..., None], gy * sy[..., None]  # d/du of the working frame
    else:
        val = normalized(out)
    r = val - feat["src"]
    n_off = feat.get("n_off")
    if n_off is not None:  # edge lists: only the listed edges are sampled
        valid = valid & feat["listed"]
    fin_r = torch.isfinite(r).all(dim=-1)
    if grad:
        fin_r = fin_r & torch.isfinite(gx).all(dim=-1) & torch.isfinite(gy).all(dim=-1)
    valid = valid & fin_r
    n2 = torch.where(valid, (r * r).sum(-1), torch.zeros_like(u))
    n_feat = valid.sum(1) if n_off is None else valid.sum(1) + n_off
    inv_n = 1.0 / n_feat.clamp(min=1).to(n2.dtype)
    if feat.get("record") is not None:  # the stage's scale pass
        feat["record"].append(n2[valid].sqrt())
    if feat.get("record_full") is not None:  # and every row's norms
        feat["record_full"].append((n2.sqrt(), valid))
    cut = feat["cutoff"]
    if torch.is_tensor(cut):
        if cut.ndim == 0:
            c2 = cut.to(n2.dtype).square()
            c2_6 = (cut.double().square() / 6.0).to(n2.dtype)
        elif cut.ndim == 1 and cut.shape[0] == n2.shape[0]:
            c2 = cut.to(n2.dtype).square()[:, None]
            c2_6 = (cut.double().square() / 6.0).to(n2.dtype)
        else:
            raise ValueError(
                f"feat['cutoff'] tensor must be 0-D or ({n2.shape[0]},), "
                f"got {tuple(cut.shape)}"
            )
    else:
        cf = float(cut)
        c2 = cf * cf
        c2_6 = c2 / 6.0
    zero = torch.zeros_like(n2)
    inside = valid & (n2 < c2)
    t = 1.0 - n2 / c2
    rho = torch.where(inside, c2 / 6 * (1 - t**3), torch.where(valid, c2 / 6, zero))
    w = torch.where(inside, t * t, zero)
    if n_off is None:
        cost_rows = rho.sum(1) * inv_n
    else:  # the unlisted edges, past the cutoff
        rsum = rho.sum(1)
        off_cost = torch.where(
            n_off > 0, n_off.to(rsum.dtype) * c2_6, torch.zeros_like(rsum)
        )
        cost_rows = (rsum + off_cost) * inv_n
    if not grad:
        return cost_rows, [], n_feat
    w = w * inv_n[:, None]
    fin3 = fin_r[..., None]
    z3 = torch.zeros_like(r)
    r = torch.where(fin3, r, z3)
    gx = torch.where(fin3, gx, z3)
    gy = torch.where(fin3, gy, z3)
    t1, t2 = whitened_tuples(gx, gy, r, w)
    return cost_rows, [(*t1, valid), (*t2, valid)], n_feat


def lm_row_terms(
    xy, z, a, b, k_s, alpha_s, k_t, alpha_t, R_s, t_s, R_t, t_t, dt_fields,
    tgt_idx, hw_t, pad, clamp_max=10.0, huber_delta=1.0, min_depth=1e-3,
    need_jac=True, k1_s=None, k1_t=None, k2_s=None, k2_t=None, ext=False,
    asp_s=None, asp_t=None, site=None, site_idx=None, feat=None, ph=None,
    pw=None, ew=None, pp_scale_t=None,
):  # fmt: skip
    """Residuals, IRLS weights and local Jacobians for ``m`` rows of ``P`` edges.

    A row is one direction of a viewgraph pair: the source image's edges are
    unprojected with the source pose/intrinsics/depth and reprojected into
    the target image, where the DT field is sampled. This is the reference
    form, used by the tests and by the cost-only passes;
    :func:`lm_row_blocks` computes the same quantities but reduces the
    Jacobian without materialising it.

    Args:
        xy: ``(m, P, 2)`` source edge pixel coordinates.
        z: ``(m, P)`` raw source depth at the edges.
        a: ``(m, 1)`` per-image or ``(m, P)`` per-pixel depth scale.
        b: ``(m, 1)`` or ``(m, P)`` depth shift (``z' = z(1+a)+b``).
        k_s: ``(m, 3)`` base ``[f, cx, cy]`` of the source camera.
        alpha_s: ``(m,)`` focal scale of the source camera.
        k_t: ``(m, 3)`` base ``[f, cx, cy]`` of the target camera.
        alpha_t: ``(m,)`` focal scale of the target camera.
        R_s: ``(m, 3, 3)`` world-to-camera rotation of the source.
        t_s: ``(m, 3)`` world-to-camera translation of the source.
        R_t: ``(m, 3, 3)`` world-to-camera rotation of the target.
        t_t: ``(m, 3)`` world-to-camera translation of the target.
        dt_fields: ``(N_img, 1, Hc, Wc)`` distance fields.
        tgt_idx: ``(m,)`` target image index into ``dt_fields``.
        hw_t: ``(m, 2)`` real ``(H, W)`` of the target image.
        pad: ``(m, P)`` bool, valid (non-padding, valid-depth) source edges.
        clamp_max: Residual clamp in px (no gradient above it), as EPO.
        huber_delta: Huber threshold in px, as EPO.
        min_depth: Lower clamp of the corrected depth, as ``DepthModule``.
        need_jac: when ``False`` only the per-row cost and count are returned.
        k1_s: ``(m,)`` radial distortion of the source camera (``None``: 0).
        k1_t: ``(m,)`` radial distortion of the target camera (``None``: 0).
        k2_s: ``(m,)`` fixed second radial term of the source camera
            (``None``: one-term model).
        k2_t: ``(m,)`` same for the target camera; given with ``k2_s``.
        ext: also the ``k2`` / principal-point columns (extended layout).
        asp_s: ``(m,)`` fixed ``f_y / f_x`` of the source camera, the image
            resize's anisotropy (``None``: 1).
        asp_t: ``(m,)`` same for the target camera.
        site: ``(N_img, Hc, Wc, 3)`` maps of :func:`lm_helpers.tangent.site_maps`
            (``None``: the field residual).
        site_idx: ``(m,)`` field slot (target image) of each row, with ``site``.
        feat: the featuremetric term's inputs (:func:`_feature_terms`;
            ``None``: no such term). Its points are the rows' slots with
            ``feat["mask"]``, which ``pad`` excludes. Cost only here: its
            Jacobian is reduced by :func:`lm_row_blocks`.
        ph: ``(m, P)`` per-lane photometric shift of the tangent residual
            (:mod:`lm_helpers.photo`; ``None``: none).
        pw: ``(m, P)`` per-lane weight of the Huber cost from the
            photometric match (:mod:`lm_helpers.photo`; ``None``: 1).
        ew: ``(m, P)`` per-edge weight of the Huber cost from the soft mutual
            check (:func:`lm_helpers.mutual.mutual_weights`, each row's
            source image's; ``None``: 1).
        pp_scale_t: ``(m,)`` per-row target principal-point Jacobian scale
            (``2^-k`` for a target pyramid level ``k``; ``None``: 1).

    Returns:
        ``cost_rows (m,)``, ``n_valid (m,)`` and, if ``need_jac``, ``r (m, P)``,
        ``w (m, P)`` and ``J (m, P, 18 | 24)`` (see :func:`_local_jacobian`).
    """
    geom, r, w, valid, gx, gy, cost_rows, n_valid, extra = _residual_terms(
        xy, z, a, b, k_s, alpha_s, k_t, alpha_t, R_s, t_s, R_t, t_t, dt_fields,
        tgt_idx, hw_t, pad, clamp_max, huber_delta, min_depth, k1_s, k1_t,
        k2_s, k2_t, asp_s, asp_t, site, site_idx, feat, need_jac, ph, pw, ew,
    )  # fmt: skip
    if not need_jac:
        return cost_rows, n_valid
    if extra:
        raise NotImplementedError("the feature term's Jacobian: lm_row_blocks")
    J = _local_jacobian(geom, gx, gy, z, k_t, alpha_s, alpha_t, ext, pp_scale_t)
    # A select, not a product: an invalid edge just in front of the target
    # (Z ~ 1e-7) has an infinite Jacobian, and inf * 0 = NaN would poison its
    # row's blocks (the Triton kernels skip such lanes).
    J = torch.where(valid[..., None], J, torch.zeros_like(J))
    return cost_rows, n_valid, r, w, J


def lm_row_blocks(
    xy, z, a, b, k_s, alpha_s, k_t, alpha_t, R_s, t_s, R_t, t_t, dt_fields,
    tgt_idx, hw_t, pad, clamp_max=10.0, huber_delta=1.0, min_depth=1e-3,
    need_land=True, k1_s=None, k1_t=None, k2_s=None, k2_t=None, ext=False,
    asp_s=None, asp_t=None, site=None, site_idx=None, feat=None, ph=None,
    pw=None, ew=None, pp_scale_t=None,
):  # fmt: skip
    """:func:`lm_row_terms` with the normal equations reduced in place.

    Why: the ``(m, P, 16)`` Jacobian is 2 GB on a 150-image scene; reducing
    it to per-row ``16 x 16`` blocks inside the same compiled region avoids
    writing it out. This is the reference for the Triton kernels, which do
    the same in registers. Arguments are those of :func:`lm_row_terms`,
    plus ``need_land``, which also returns the per-pixel depth terms. With
    ``feat`` the featuremetric term's two samples per point are reduced
    after the distance field's and summed into the same blocks.

    Returns:
        ``cost_rows (m,)``, ``n_valid (m,)``, ``Hb (m, n, n)``,
        ``gb (m, n)`` (``n = n_cam + 2``) and, if ``need_land``, the per-edge
        depth diagonal ``h (m, P)``, gradient ``ga (m, P)`` and camera
        coupling ``V (m, n_cam, P)``; otherwise three ``None``.
    """
    geom, r, w, valid, gx, gy, cost_rows, n_valid, extra = _residual_terms(
        xy, z, a, b, k_s, alpha_s, k_t, alpha_t, R_s, t_s, R_t, t_t, dt_fields,
        tgt_idx, hw_t, pad, clamp_max, huber_delta, min_depth, k1_s, k1_t,
        k2_s, k2_t, asp_s, asp_t, site, site_idx, feat, True, ph, pw, ew,
    )  # fmt: skip
    one = torch.ones_like(w)
    out = None
    # Features alone (the pad is empty) leave the field sample all zero
    # weight: skipped, and the blocks take a batched product.
    field = feat is None
    samples = [(gx, gy, r, w, valid)] if field else []
    for gx_k, gy_k, r_k, w_k, ok_k in [
        *samples,
        *((*e[:3], one, e[3]) for e in extra),
    ]:
        terms = _reduce_sample(
            geom, gx_k, gy_k, r_k, w_k, ok_k, z, k_t, alpha_s, alpha_t, ext, need_land,
            bmm=not field, pp_scale_t=pp_scale_t,
        )  # fmt: skip
        out = terms if out is None else [x + y for x, y in zip(out, terms, strict=True)]
    if not need_land:
        return cost_rows, n_valid, *out, None, None, None
    return cost_rows, n_valid, *out


def _reduce_sample(
    geom, gx, gy, r, w, valid, z, k_t, alpha_s, alpha_t, ext, need_land, bmm=False,
    pp_scale_t=None,
):  # fmt: skip
    """The Gauss-Newton terms of one field sample per edge: ``Hb``, ``gb``
    and, with ``need_land``, the depth terms ``h``, ``ga``, ``V`` of
    :func:`lm_row_blocks`. ``bmm``: ``Hb`` as a batched product (the
    featuremetric stage, uncompiled) instead of the broadcast outer product.
    """
    J = _local_jacobian(geom, gx, gy, z, k_t, alpha_s, alpha_t, ext, pp_scale_t)
    # A select, not a product: an invalid edge just in front of the target
    # (Z ~ 1e-7) has an infinite Jacobian, and inf * 0 = NaN would poison its
    # row's blocks (the Triton kernels skip such lanes).
    J = torch.where(valid[..., None], J, torch.zeros_like(J))
    wJ = w[..., None] * J
    # Broadcast outer product reduced over the edge axis: an einsum would call
    # into BLAS, which needs the Jacobian materialised.
    if bmm:
        Hb = torch.bmm(J.transpose(1, 2), wJ)
    else:
        Hb = (J.unsqueeze(-1) * wJ.unsqueeze(-2)).sum(1)
    gb = (wJ * r[..., None]).sum(1)
    if not need_land:
        return [Hb, gb]
    n_cam = local_layout(ext)[0]
    Ja = J[..., n_cam]
    wJa = w * Ja
    V = (J[..., :n_cam] * wJa[..., None]).permute(0, 2, 1)
    return [Hb, gb, wJa * Ja, wJa * r, V]
