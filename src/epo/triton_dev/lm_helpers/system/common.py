"""What the row-pass kernels share: the projection of a row's edges into
its target, the distance-field sample and tangent residual (device
functions), and the packing of their pointer arguments (host).
"""

import torch
import triton
import triton.language as tl

from epo.triton_dev.lm_helpers.residuals import _PACK_BIAS, _decode_dt


@triton.jit
def _first_branch(t, k1, k2):
    """Whether ``r^2 = t`` lies on the first monotonic branch of ``r (1 + k1 r^2
    + k2 r^4)``: its slope ``g = 1 + 3 k1 t + 5 k2 t^2`` stays positive on
    ``[0, t]``. With ``k1 < 0 < k2`` the slope turns positive again past its
    second root, so its minimum on ``[0, t]`` (at ``min(t, vertex)``) is
    tested, not only ``g(t)`` (``lm_helpers.residuals._first_branch``).
    """
    cvx = (k1 < 0.0) & (k2 > 0.0)
    tm = tl.where(cvx, tl.minimum(t, -3.0 * k1 / (10.0 * tl.where(cvx, k2, 1.0))), t)
    return (1.0 + 3.0 * k1 * t + 5.0 * k2 * t * t > 0.0) & (
        1.0 + 3.0 * k1 * tm + 5.0 * k2 * tm * tm > 0.0
    )


@triton.jit
def _lift_source(  # noqa: PLR0913
    p, src,
    edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
    fs, fsy, cxs, cys, min_depth, k1s, k2s, HAS_K2: tl.constexpr,
):  # fmt: skip
    """Load and undistort a block of source edges (invariant across rows with
    the same source image).

    Returns ``(src_valid, dx, dy, zc, dz, z, r2s)`` where ``src_valid`` folds
    ``p < P``, ``pad``, and (with ``HAS_K2``) Newton preimage convergence on
    the first monotonic branch, ``(dx, dy)`` is the undistorted source ray,
    ``zc`` is the clamped depth ``max(z (1 + a), min_depth)``, ``dz`` marks
    unclamped edges, ``z`` is raw depth, and ``r2s = dx^2 + dy^2``.
    """
    # 1. This block's edge pixels of the source image (flat (N, P) index).
    mask = p < P
    base = src * P + p
    x = tl.load(edges_ptr + 2 * base, mask=mask, other=0.0)
    y = tl.load(edges_ptr + 2 * base + 1, mask=mask, other=0.0)
    z = tl.load(depth_ptr + base, mask=mask, other=1.0)
    a = tl.load(a_ptr + base, mask=mask, other=0.0)
    pad = tl.load(pad_ptr + base, mask=mask, other=0).to(tl.int1)

    # 2. Corrected depth z' = z (1 + a), floored at min_depth. ``dz`` records
    #    whether the floor is inactive: only then does the depth have a
    #    derivative.
    zp = z * (1.0 + a)
    dz = zp > min_depth
    zc = tl.where(dz, zp, min_depth)
    # 3. Pixel -> normalised (distorted) source ray.
    xd = (x - cxs) / fs
    yd = (y - cys) / fsy
    # 4. Undistort: s = 1 + k1 r_u^2 solves s^3 - s^2 - k1 r_d^2 = 0 (Newton).
    #    Two terms: Newton on q = r_u / r_d, q (1 + c1 q^2 + c2 q^4) = 1.
    if HAS_K2:
        rd2 = xd * xd + yd * yd
        c1 = k1s * rd2
        c2 = k2s * rd2 * rd2
        q = 1.0 / (1.0 + c1 + c2)
        for _ in tl.static_range(6):
            q2 = q * q
            q = q - (q * (1.0 + c1 * q2 + c2 * q2 * q2) - 1.0) / (
                1.0 + 3.0 * c1 * q2 + 5.0 * c2 * q2 * q2
            )
        # Past the fold of r (1 + k1 r^2 + k2 r^4) a distorted radius has no
        # preimage on the first branch and Newton wanders off: such edges are
        # invalid, and their ray is zeroed so no NaN reaches the Jacobian
        # (masks multiply, and NaN * 0 is NaN).
        q2 = q * q
        src_ok = (
            (tl.abs(q * (1.0 + c1 * q2 + c2 * q2 * q2) - 1.0) < 1e-4)
            & (q > 0.0)
            & _first_branch(q2 * rd2, k1s, k2s)
        )
        q = tl.where(src_ok, q, 0.0)
        dx = xd * q
        dy = yd * q
        src_valid = mask & pad & src_ok
    else:
        cr = k1s * (xd * xd + yd * yd)
        sc = 1.0 + cr
        for _ in tl.static_range(4):
            sc = sc - (sc * sc * sc - sc * sc - cr) / (3.0 * sc * sc - 2.0 * sc)
        dx = xd / sc
        dy = yd / sc
        src_valid = mask & pad
    r2s = dx * dx + dy * dy
    return src_valid, dx, dy, zc, dz, z, r2s


@triton.jit
def _project_target(  # noqa: PLR0913
    src_valid, dx, dy, zc,
    ft, fty, cxt, cyt,
    r00, r01, r02, r10, r11, r12, r20, r21, r22, tx, ty, tz,
    Ht, Wt, k1t, k2t, HAS_K2: tl.constexpr,
):  # fmt: skip
    """Project lifted source rays into one target camera."""
    # 5. Lift to the source camera frame: X_s = z' (dx, dy, 1).
    xs0 = zc * dx
    xs1 = zc * dy
    xs2 = zc
    # 6. Into the target camera: X_t = R_ts X_s + t_ts (fp32 FMAs, no TF32).
    xt0 = r00 * xs0 + r01 * xs1 + r02 * xs2 + tx
    xt1 = r10 * xs0 + r11 * xs1 + r12 * xs2 + ty
    xt2 = r20 * xs0 + r21 * xs1 + r22 * xs2 + tz
    # 7. Perspective division; points behind the camera get a dummy depth 1
    #    (they are masked out below) so nothing divides by zero.
    front = xt2 > 0.0
    Zs = tl.where(front, xt2, 1.0)
    xn = xt0 / Zs
    yn = xt1 / Zs
    # 8. Distort with the target's k1 and map to pixels.
    r2t = xn * xn + yn * yn
    if HAS_K2:
        st = 1.0 + k1t * r2t + k2t * r2t * r2t
        mono = _first_branch(r2t, k1t, k2t)
    else:
        st = 1.0 + k1t * r2t
        mono = 1.0 + 3.0 * k1t * r2t > 0.0  # distortion's monotonic branch
    u = ft * xn * st + cxt
    v = fty * yn * st + cyt
    # 9. An edge counts only if it is real (not padding), lands in front of
    #    and inside the target image, and is finite.
    finite = (u == u) & (v == v) & (tl.abs(u) < 1e30) & (tl.abs(v) < 1e30)
    inside = (u >= 0.0) & (u < Wt) & (v >= 0.0) & (v < Ht)
    valid = src_valid & front & inside & finite & mono
    u = tl.where(valid, u, 0.0)
    v = tl.where(valid, v, 0.0)
    return valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, xn, yn, st, r2t


@triton.jit
def _project(  # noqa: PLR0913
    p, src,
    edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
    fs, fsy, cxs, cys, ft, fty, cxt, cyt,
    r00, r01, r02, r10, r11, r12, r20, r21, r22, tx, ty, tz,
    Ht, Wt, min_depth, k1s, k1t, k2s, k2t, HAS_K2: tl.constexpr,
):  # fmt: skip
    """Unproject the source edges and project them into the target camera.

    ``fs`` / ``ft`` are the x focals, ``fsy`` / ``fty`` the y focals (``f
    aspect``, the image resize's anisotropy, as EPO's ``CameraModule``).

    With ``HAS_K2`` a fixed second radial term joins (COLMAP's ``RADIAL``:
    ``x_d = x_u (1 + k1 r^2 + k2 r^4)``); without it the code is the
    one-term model's.

    One radial term per camera (``x_d = x_u (1 + k1 r^2)``, as in
    ``lm_helpers.residuals._reproject_rows``): the source ray is undistorted
    by Newton iteration, the target point distorted. Returns ``(valid,
    u, v, X_s0, X_s1, X_s2, X_t0, X_t1, Zs, dx, dy, dz, z, r2s, x, y, st,
    r2t)`` where ``(dx, dy)`` is the undistorted source ray, ``dz`` marks
    edges whose corrected depth was not clamped, ``z`` is the raw
    (uncorrected) depth, ``r2s`` the source ray's squared radius and ``(x,
    y)``, ``st = 1 + k1t r2t`` the normalised target point and its scale.
    """
    src_valid, dx, dy, zc, dz, z, r2s = _lift_source(
        p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
        fs, fsy, cxs, cys, min_depth, k1s, k2s, HAS_K2,
    )  # fmt: skip
    valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, xn, yn, st, r2t = _project_target(
        src_valid, dx, dy, zc, ft, fty, cxt, cyt,
        r00, r01, r02, r10, r11, r12, r20, r21, r22, tx, ty, tz,
        Ht, Wt, k1t, k2t, HAS_K2,
    )  # fmt: skip
    return valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy, dz, z, r2s, xn, yn, st, r2t


@triton.jit
def _precompute_source_rays_kernel(  # noqa: PLR0913
    edges_ptr, pad_ptr, k_ptr, alpha_ptr, asp_ptr, k1_ptr, k2_ptr,
    ray_x_ptr, ray_y_ptr, ray_v_ptr, P,
    BLOCK_P: tl.constexpr, HAS_K2: tl.constexpr,
):  # fmt: skip
    """Precompute stage-wide SoA undistorted source rays ``(ray_x, ray_y)`` and
    complete validity mask ``ray_valid = pad & src_ok & finite``.

    Uses the exact same Newton undistortion arithmetic as :func:`_lift_source`
    so fixed-intrinsics stages (e.g. ``feature_stage``) match bit-for-bit
    without modifying ``_project`` or DT/SLAM paths.
    """
    blk = tl.program_id(0)
    src = tl.program_id(1)
    p = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = p < P
    base = src.to(tl.int64) * P + p
    x = tl.load(edges_ptr + 2 * base, mask=mask, other=0.0)
    y = tl.load(edges_ptr + 2 * base + 1, mask=mask, other=0.0)
    pad = tl.load(pad_ptr + base, mask=mask, other=0).to(tl.int1)

    alpha_s = tl.load(alpha_ptr + src)
    fs = tl.load(k_ptr + 3 * src) * (1.0 + alpha_s)
    cxs = tl.load(k_ptr + 3 * src + 1)
    cys = tl.load(k_ptr + 3 * src + 2)
    fsy = fs * tl.load(asp_ptr + src)
    k1s = tl.load(k1_ptr + src)
    k2s = tl.load(k2_ptr + src) if HAS_K2 else 0.0

    xd = (x - cxs) / fs
    yd = (y - cys) / fsy
    if HAS_K2:
        rd2 = xd * xd + yd * yd
        c1 = k1s * rd2
        c2 = k2s * rd2 * rd2
        q = 1.0 / (1.0 + c1 + c2)
        for _ in tl.static_range(6):
            q2 = q * q
            q = q - (q * (1.0 + c1 * q2 + c2 * q2 * q2) - 1.0) / (
                1.0 + 3.0 * c1 * q2 + 5.0 * c2 * q2 * q2
            )
        q2 = q * q
        src_ok = (
            (tl.abs(q * (1.0 + c1 * q2 + c2 * q2 * q2) - 1.0) < 1e-4)
            & (q > 0.0)
            & _first_branch(q2 * rd2, k1s, k2s)
        )
        q = tl.where(src_ok, q, 0.0)
        dx = xd * q
        dy = yd * q
        src_valid = mask & pad & src_ok
    else:
        cr = k1s * (xd * xd + yd * yd)
        sc = 1.0 + cr
        for _ in tl.static_range(4):
            sc = sc - (sc * sc * sc - sc * sc - cr) / (3.0 * sc * sc - 2.0 * sc)
        dx = xd / sc
        dy = yd / sc
        src_valid = mask & pad
    fin = (dx == dx) & (dy == dy) & (tl.abs(dx) < 1e30) & (tl.abs(dy) < 1e30)
    rv = src_valid & fin
    tl.store(ray_x_ptr + base, tl.where(rv, dx, 0.0), mask=mask)
    tl.store(ray_y_ptr + base, tl.where(rv, dy, 0.0), mask=mask)
    tl.store(ray_v_ptr + base, rv, mask=mask)


def precompute_source_rays_triton(
    edges, pad, k_img, alpha_img, asp_img=None, k1_img=None, k2_img=None,
):  # fmt: skip
    """Precompute ``(ray_x, ray_y, ray_valid)`` of shape ``(N, P)`` for fixed
    per-image camera intrinsics. Allocates a fresh ``ray_valid`` mask tensor
    without mutating ``pad``.
    """
    N, P = pad.shape
    dev = edges.device
    ray_x = torch.empty(N, P, device=dev, dtype=torch.float32)
    ray_y = torch.empty(N, P, device=dev, dtype=torch.float32)
    ray_v = torch.empty(N, P, device=dev, dtype=torch.bool)
    if N == 0 or P == 0:
        return ray_x, ray_y, ray_v
    edges_c = edges.contiguous()
    pad_c = pad.contiguous()
    al_c = alpha_img.contiguous().to(torch.float32)
    k_c = k_img.contiguous().to(torch.float32)
    asp_c = _aspect(asp_img, al_c).to(torch.float32)
    k1_c = _k1(k1_img, al_c).to(torch.float32)
    k2_c = al_c if k2_img is None else k2_img.contiguous().to(torch.float32)
    with torch.cuda.device(dev):
        for src0 in range(0, N, 65535):
            ns = min(65535, N - src0)
            sl = slice(src0, src0 + ns)
            _precompute_source_rays_kernel[(triton.cdiv(P, 256), ns)](
                edges_c[sl], pad_c[sl], k_c[sl], al_c[sl], asp_c[sl], k1_c[sl],
                k2_c[sl], ray_x[sl], ray_y[sl], ray_v[sl], P, BLOCK_P=256,
                HAS_K2=k2_img is not None, num_warps=4,
            )  # fmt: skip
    return ray_x, ray_y, ray_v


@triton.jit
def _project_cached_ray(  # noqa: PLR0913
    p, src, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr, a_ptr, P,
    ft, fty, cxt, cyt,
    r00, r01, r02, r10, r11, r12, r20, r21, r22, tx, ty, tz,
    Ht, Wt, min_depth, k1t, k2t, HAS_K2: tl.constexpr,
):  # fmt: skip
    """Project precomputed SoA undistorted source rays into one target camera.

    Drop-in replacement for :func:`_project` on fixed-intrinsics feature passes;
    eliminates per-row/per-probe Newton undistortion without touching
    :func:`_project` or DT/SLAM code paths.
    """
    mask = p < P
    base = src.to(tl.int64) * P + p
    dx = tl.load(ray_x_ptr + base, mask=mask, other=0.0)
    dy = tl.load(ray_y_ptr + base, mask=mask, other=0.0)
    src_valid = mask & tl.load(ray_v_ptr + base, mask=mask, other=0).to(tl.int1)
    z = tl.load(depth_ptr + base, mask=mask, other=1.0)
    a = tl.load(a_ptr + base, mask=mask, other=0.0)
    zp = z * (1.0 + a)
    dz = zp > min_depth
    zc = tl.where(dz, zp, min_depth)
    valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, xn, yn, st, r2t = _project_target(
        src_valid, dx, dy, zc, ft, fty, cxt, cyt,
        r00, r01, r02, r10, r11, r12, r20, r21, r22, tx, ty, tz,
        Ht, Wt, k1t, k2t, HAS_K2,
    )  # fmt: skip
    r2s = dx * dx + dy * dy
    return valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy, dz, z, r2s, xn, yn, st, r2t


@triton.jit
def _sample_dt(
    dt_ptr, tgt, u, v, Hc, Wc, valid,
    ZMASK: tl.constexpr = False, BINNED: tl.constexpr = False,
):  # fmt: skip
    """Bilinear distance-field sample and its in-cell gradient.

    Mirrors ``grid_sample(mode="bilinear", align_corners=True,
    padding_mode="border")``: the four corner indices are clamped. With
    ``ZMASK`` also returns a 4-bit mask of zero corners (bits 0..3 for
    ``00, 01, 10, 11``); with ``BINNED`` decodes biased ``int16`` oriented
    fields before interpolation and the zero-corner test.
    """
    x0 = tl.floor(u)
    y0 = tl.floor(v)
    wx = u - x0
    wy = v - y0
    x0i = tl.minimum(tl.maximum(x0.to(tl.int32), 0), Wc - 1)
    y0i = tl.minimum(tl.maximum(y0.to(tl.int32), 0), Hc - 1)
    x1i = tl.minimum(x0i + 1, Wc - 1)
    y1i = tl.minimum(y0i + 1, Hc - 1)
    img = tgt * Hc * Wc
    PACKED: tl.constexpr = BINNED and (dt_ptr.dtype.element_ty == tl.int16)
    other: tl.constexpr = -_PACK_BIAS if PACKED else 0.0
    d00 = tl.load(dt_ptr + img + y0i * Wc + x0i, mask=valid, other=other)
    d01 = tl.load(dt_ptr + img + y0i * Wc + x1i, mask=valid, other=other)
    d10 = tl.load(dt_ptr + img + y1i * Wc + x0i, mask=valid, other=other)
    d11 = tl.load(dt_ptr + img + y1i * Wc + x1i, mask=valid, other=other)
    d00 = _decode_dt(d00, BINNED)
    d01 = _decode_dt(d01, BINNED)
    d10 = _decode_dt(d10, BINNED)
    d11 = _decode_dt(d11, BINNED)
    top = d00 + wx * (d01 - d00)
    bot = d10 + wx * (d11 - d10)
    val = top + wy * (bot - top)
    gx = (1.0 - wy) * (d01 - d00) + wy * (d11 - d10)
    gy = bot - top
    if ZMASK:
        zmask = (
            (d00 == 0.0).to(tl.int32)
            | ((d01 == 0.0).to(tl.int32) << 1)
            | ((d10 == 0.0).to(tl.int32) << 2)
            | ((d11 == 0.0).to(tl.int32) << 3)
        )
        return val, gx, gy, zmask
    else:
        return val, gx, gy


@triton.jit
def _site_corner(  # noqa: PLR0913
    site_ptr, tgt, Hc, Wc, u, v, cx, cy, m, best_d2, sx, sy, nx, ny, o, has
):
    """Test one zero corner ``(cx, cy)`` for :func:`_corner_fallback`."""
    cxf = cx.to(tl.float32)
    cyf = cy.to(tl.float32)
    du = u - cxf
    dv = v - cyf
    d2 = du * du + dv * dv
    cand = m & (~has | (d2 < best_d2))
    cb = 3 * ((tgt * Hc + cy) * Wc + cx)
    cnx = tl.load(site_ptr + cb, mask=cand, other=0.0)
    cny = tl.load(site_ptr + cb + 1, mask=cand, other=0.0)
    co = tl.load(site_ptr + cb + 2, mask=cand, other=0.0)
    take = cand & (cnx * cnx + cny * cny > 0.5)
    best_d2 = tl.where(take, d2, best_d2)
    sx = tl.where(take, cxf, sx)
    sy = tl.where(take, cyf, sy)
    nx = tl.where(take, cnx, nx)
    ny = tl.where(take, cny, ny)
    o = tl.where(take, co, o)
    return best_d2, sx, sy, nx, ny, o, has | take


@triton.jit
def _corner_fallback(  # noqa: PLR0913
    site_ptr, tgt, Hc, Wc, u, v, zmask, sx, sy, nx, ny, o, has
):
    """Nearest zero corner with a site entry (tie order ``00, 01, 10, 11``)."""
    x0i = tl.minimum(tl.maximum(tl.floor(u).to(tl.int32), 0), Wc - 1)
    y0i = tl.minimum(tl.maximum(tl.floor(v).to(tl.int32), 0), Hc - 1)
    x1i = tl.minimum(x0i + 1, Wc - 1)
    y1i = tl.minimum(y0i + 1, Hc - 1)
    best_d2 = sx * 0.0
    best_d2, sx, sy, nx, ny, o, has = _site_corner(
        site_ptr, tgt, Hc, Wc, u, v, x0i, y0i, (zmask & 1) != 0,
        best_d2, sx, sy, nx, ny, o, has,
    )  # fmt: skip
    best_d2, sx, sy, nx, ny, o, has = _site_corner(
        site_ptr, tgt, Hc, Wc, u, v, x1i, y0i, (zmask & 2) != 0,
        best_d2, sx, sy, nx, ny, o, has,
    )  # fmt: skip
    best_d2, sx, sy, nx, ny, o, has = _site_corner(
        site_ptr, tgt, Hc, Wc, u, v, x0i, y1i, (zmask & 4) != 0,
        best_d2, sx, sy, nx, ny, o, has,
    )  # fmt: skip
    _, sx, sy, nx, ny, o, has = _site_corner(
        site_ptr, tgt, Hc, Wc, u, v, x1i, y1i, (zmask & 8) != 0,
        best_d2, sx, sy, nx, ny, o, has,
    )  # fmt: skip
    return has, sx, sy, nx, ny, o


@triton.jit
def _site_lookup(  # noqa: PLR0913
    site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy, clamp_max, zmask
):
    """Nearest edge site ``(has, sx, sy, nx, ny, o)`` for ``(u, v)``.

    First steps along the field gradient ``round(u - val grad / |grad|)``.
    When that misses (or ``|grad| <= 1e-6``) in a cell with a zero corner
    (e.g. a saddle cell of an oblique edge), falls back to the nearest zero
    corner with a site entry (tie order ``00, 01, 10, 11``). Mirrors
    ``lm_helpers.tangent.lookup_site``.
    """
    gn = tl.sqrt_rn(gx * gx + gy * gy)
    in_range = valid & (val <= clamp_max) & (tgt < n_site)
    ok = in_range & (gn > 1e-6)
    gn = tl.where(ok, gn, 1.0)
    sx = tl.floor(u - val * tl.div_rn(gx, gn) + 0.5)
    sy = tl.floor(v - val * tl.div_rn(gy, gn) + 0.5)
    sx = tl.minimum(tl.maximum(sx, 0.0), (Wc - 1).to(tl.float32))
    sy = tl.minimum(tl.maximum(sy, 0.0), (Hc - 1).to(tl.float32))
    # channels last: the three values of a site share one memory sector
    base = 3 * ((tgt * Hc + sy.to(tl.int32)) * Wc + sx.to(tl.int32))
    nx = tl.load(site_ptr + base, mask=ok, other=0.0)
    ny = tl.load(site_ptr + base + 1, mask=ok, other=0.0)
    o = tl.load(site_ptr + base + 2, mask=ok, other=0.0)
    has = ok & (nx * nx + ny * ny > 0.5)
    zmask = tl.where(in_range & ~has, zmask, 0)
    return _corner_fallback(site_ptr, tgt, Hc, Wc, u, v, zmask, sx, sy, nx, ny, o, has)


@triton.jit
def _tangent(  # noqa: PLR0913
    site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy, clamp_max, sh, zmask
):
    """Sub-pixel point-to-tangent residual (``lm_helpers.tangent``).

    The point-to-tangent residual is inspired by Canny-VO (Zhou, Li, Kneip,
    IEEE T-RO 2019, eq. 6) and PL-ICP (Censi, ICRA 2008); the sub-pixel site
    offset by Devernay (INRIA RR-2724, 1995). The site ``s`` comes from
    :func:`_site_lookup` (gradient step with zero-corner fallback on bilinear
    saddles); ``site`` holds ``(n_x, n_y, delta)`` per image pixel, channels
    last (zeros off the edges). Where ``val`` is within the clamp and a site
    is found, ``e = n . (u - s) - delta`` and ``(|e|, sign(e) n)`` replace
    ``(val, grad)``. Mirrors ``lm_helpers.tangent.tangent_residual`` (same
    operation order: the site rounding must agree between the backends).
    ``sh`` is the lane's photometric shift along ``n`` (``lm_helpers.photo``;
    0.0 without it): ``e - sh``.
    """
    has, sx, sy, nx, ny, o = _site_lookup(
        site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy, clamp_max, zmask
    )
    e = nx * (u - sx) + ny * (v - sy) - o - sh
    sgn = tl.where(e >= 0.0, 1.0, -1.0)
    return (
        tl.where(has, tl.abs(e), val),
        tl.where(has, sgn * nx, gx),
        tl.where(has, sgn * ny, gy),
    )


@triton.jit
def _dr_dz(  # noqa: PLR0913
    gx, gy, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
    r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz,
    HAS_K1: tl.constexpr, HAS_K2: tl.constexpr, EXT: tl.constexpr,
):  # fmt: skip
    """Depth-only derivative ``dr/dz'`` (matches :func:`_columns` bit-for-bit)."""
    gya = gy * aspt
    gp = gx * xn + gya * yn
    if HAS_K2:
        spt = k1t + 2.0 * k2t * r2t
    else:
        spt = k1t
    hx = st * gx + 2.0 * spt * gp * xn
    hy = st * gya + 2.0 * spt * gp * yn
    fz = ft / Zs
    g0 = hx * fz
    g1 = hy * fz
    g2 = -fz * (hx * xt0 + hy * xt1) / Zs
    s0 = r00 * g0 + r10 * g1 + r20 * g2
    s1 = r01 * g0 + r11 * g1 + r21 * g2
    s2 = r02 * g0 + r12 * g1 + r22 * g2
    dr_dz = tl.where(dz, s0 * dx + s1 * dy + s2, 0.0)
    if EXT or HAS_K1 or HAS_K2:
        dr_dz = tl.where(keep != 0.0, dr_dz, 0.0)
    return dr_dz


@triton.jit
def _columns_pose(  # noqa: PLR0913
    gx, gy, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
    r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz, xs0, xs1, xs2,
    HAS_K2: tl.constexpr, SANITIZE: tl.constexpr, GX_ZERO: tl.constexpr,
):  # fmt: skip
    """Pose-only Jacobian columns ``c0..c5, c8..c13`` and ``dr_dz``.

    Used when ``_hold_intr=True`` (intrinsics frozen: skips source undistortion
    intrinsic derivatives and all ``alpha/k1/k2/cx/cy`` columns while keeping
    full radial projection geometry and invalid-lane NaN sanitization).
    """
    gya = gy * aspt
    gp = gya * yn if GX_ZERO else gx * xn + gya * yn
    if HAS_K2:
        spt = k1t + 2.0 * k2t * r2t
    else:
        spt = k1t
    # Note: even when gx == 0, the radial cross-term in hx is non-zero!
    hx = 2.0 * spt * gp * xn if GX_ZERO else st * gx + 2.0 * spt * gp * xn
    hy = st * gya + 2.0 * spt * gp * yn
    fz = ft / Zs
    g0 = hx * fz
    g1 = hy * fz
    g2 = -fz * (hx * xt0 + hy * xt1) / Zs
    s0 = r00 * g0 + r10 * g1 + r20 * g2
    s1 = r01 * g0 + r11 * g1 + r21 * g2
    s2 = r02 * g0 + r12 * g1 + r22 * g2
    dr_dz = tl.where(dz, s0 * dx + s1 * dy + s2, 0.0)
    c0 = (s1 * xs2 - s2 * xs1) * keep
    c1 = (s2 * xs0 - s0 * xs2) * keep
    c2 = (s0 * xs1 - s1 * xs0) * keep
    c3 = -s0 * keep
    c4 = -s1 * keep
    c5 = -s2 * keep
    c8 = (xt1 * g2 - Zs * g1) * keep
    c9 = (Zs * g0 - xt0 * g2) * keep
    c10 = (xt0 * g1 - xt1 * g0) * keep
    c11 = g0 * keep
    c12 = g1 * keep
    c13 = g2 * keep
    if SANITIZE:
        ok = keep != 0.0
        dr_dz = tl.where(ok, dr_dz, 0.0)
        c0 = tl.where(ok, c0, 0.0)
        c1 = tl.where(ok, c1, 0.0)
        c2 = tl.where(ok, c2, 0.0)
        c3 = tl.where(ok, c3, 0.0)
        c4 = tl.where(ok, c4, 0.0)
        c5 = tl.where(ok, c5, 0.0)
        c8 = tl.where(ok, c8, 0.0)
        c9 = tl.where(ok, c9, 0.0)
        c10 = tl.where(ok, c10, 0.0)
        c11 = tl.where(ok, c11, 0.0)
        c12 = tl.where(ok, c12, 0.0)
        c13 = tl.where(ok, c13, 0.0)
    return c0, c1, c2, c3, c4, c5, c8, c9, c10, c11, c12, c13, dr_dz


@triton.jit
def _columns_pose_tgt(  # noqa: PLR0913
    gx, gy, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
    r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz,
    HAS_K2: tl.constexpr, SANITIZE: tl.constexpr, GX_ZERO: tl.constexpr,
):  # fmt: skip
    """Target-pose Jacobian columns ``c8..c13`` and ``dr_dz``.

    The source-pose columns ``c0..c5`` are exact linear combinations of
    ``c8..c13`` via the camera-frame relative-pose adjoint and are
    reconstructed outside the per-edge inner loop (with a-posteriori
    conditioning certification and direct fallback on ill-conditioned rows).
    """
    gya = gy * aspt
    gp = gya * yn if GX_ZERO else gx * xn + gya * yn
    if HAS_K2:
        spt = k1t + 2.0 * k2t * r2t
    else:
        spt = k1t
    hx = 2.0 * spt * gp * xn if GX_ZERO else st * gx + 2.0 * spt * gp * xn
    hy = st * gya + 2.0 * spt * gp * yn
    fz = ft / Zs
    g0 = hx * fz
    g1 = hy * fz
    g2 = -fz * (hx * xt0 + hy * xt1) / Zs
    s0 = r00 * g0 + r10 * g1 + r20 * g2
    s1 = r01 * g0 + r11 * g1 + r21 * g2
    s2 = r02 * g0 + r12 * g1 + r22 * g2
    dr_dz = tl.where(dz, s0 * dx + s1 * dy + s2, 0.0)
    c8 = (xt1 * g2 - Zs * g1) * keep
    c9 = (Zs * g0 - xt0 * g2) * keep
    c10 = (xt0 * g1 - xt1 * g0) * keep
    c11 = g0 * keep
    c12 = g1 * keep
    c13 = g2 * keep
    if SANITIZE:
        ok = keep != 0.0
        dr_dz = tl.where(ok, dr_dz, 0.0)
        c8 = tl.where(ok, c8, 0.0)
        c9 = tl.where(ok, c9, 0.0)
        c10 = tl.where(ok, c10, 0.0)
        c11 = tl.where(ok, c11, 0.0)
        c12 = tl.where(ok, c12, 0.0)
        c13 = tl.where(ok, c13, 0.0)
    return c8, c9, c10, c11, c12, c13, dr_dz


@triton.jit
def _columns(  # noqa: PLR0913
    gx, gy, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
    r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz, xs0, xs1, xs2,
    r2s, k1s, k2s, alpha_s, alpha_t, cxt, cyt, fs, fsy,
    HAS_K1: tl.constexpr, HAS_K2: tl.constexpr, EXT: tl.constexpr,
    ppt=1.0,
):  # fmt: skip
    """The Jacobian columns of one field sample ``(gx, gy)`` (its pixel
    gradient ``dr/d(u, v)``) at the geometry of :func:`_project`.

    In the order of ``lm_helpers.layout``; the derivation is in
    ``lm_helpers.residuals._local_jacobian``. G = dr/dX_t, G_s = dr/dX_s;
    the distortion enters G through h = st g + 2 k1t (g . p) p. With
    anisotropic pixels (fy = ft aspect) g is (gx, aspect gy) in units of ft;
    the target principal-point column keeps the raw gy. Returns the 16
    camera columns ``c0..c15``, the depth derivative ``dr/dz'`` (``dz``
    marks a live depth) and the six extended columns ``e0..e5`` (zeros
    without ``EXT``), each ``* keep`` (with ``EXT``: and zero where ``keep``
    is, whatever the product gave):
      c0-c2  source rotation     G_s x X_s
      c3-c5  source translation  -G_s  (moving the source camera moves the
                                        point the opposite way in its frame)
      c6-c7  source focal scale, source k1
      c8-c10 target rotation     X_t x G
      c11-13 target translation  G
      c14-15 target focal scale, target k1
    """
    gya = gy * aspt
    gp = gx * xn + gya * yn
    if HAS_K2:
        # ds/d(r^2) = k1 + 2 k2 r^2 replaces k1 in the radial derivative.
        spt = k1t + 2.0 * k2t * r2t
    else:
        spt = k1t
    hx = st * gx + 2.0 * spt * gp * xn
    hy = st * gya + 2.0 * spt * gp * yn
    # G: chain the pixel gradient h through the projection (x/Z, y/Z).
    fz = ft / Zs
    g0 = hx * fz
    g1 = hy * fz
    g2 = -fz * (hx * xt0 + hy * xt1) / Zs
    # G_s = G R_ts (row vector times matrix), i.e. R_ts^T G.
    s0 = r00 * g0 + r10 * g1 + r20 * g2
    s1 = r01 * g0 + r11 * g1 + r21 * g2
    s2 = r02 * g0 + r12 * g1 + r22 * g2
    # dr/dz': moving the depth slides X_s along its ray (dx, dy, 1).
    dr_dz = tl.where(dz, s0 * dx + s1 * dy + s2, 0.0)
    # Intrinsics. A larger source focal (or k1) shrinks the source ray, which
    # moves X_s radially; ``inv`` undoes the undistortion's scaling. A larger
    # target focal (or k1) pushes the pixel radially from the principal point.
    gxs = s0 * xs0 + s1 * xs1
    if HAS_K2:
        sps = k1s + 2.0 * k2s * r2s  # ds/d(r^2) at the source ray
        ss = 1.0 + k1s * r2s + k2s * r2s * r2s
        inv = 1.0 / (ss + 2.0 * sps * r2s)
    else:
        sps = k1s
        ss = 1.0 + k1s * r2s
        inv = 1.0 / (ss + 2.0 * k1s * r2s)
    da_s = -gxs * ss * inv / (1.0 + alpha_s)
    dk_s = -gxs * r2s * inv
    da_t = (gx * (u - cxt) + gy * (v - cyt)) / (1.0 + alpha_t)
    dk_t = ft * r2t * gp
    # The 16 camera columns (left perturbation R <- exp(w) R, t <- exp(w) t +
    # dt of each camera; invalid edges get all-zero rows).
    c0 = (s1 * xs2 - s2 * xs1) * keep
    c1 = (s2 * xs0 - s0 * xs2) * keep
    c2 = (s0 * xs1 - s1 * xs0) * keep
    c3 = -s0 * keep
    c4 = -s1 * keep
    c5 = -s2 * keep
    c6 = da_s * keep
    c7 = dk_s * keep
    c8 = (xt1 * g2 - Zs * g1) * keep  # cross(X_t, G); X_t2 == Zs where valid
    c9 = (Zs * g0 - xt0 * g2) * keep
    c10 = (xt0 * g1 - xt1 * g0) * keep
    c11 = g0 * keep
    c12 = g1 * keep
    c13 = g2 * keep
    c14 = da_t * keep
    c15 = dk_t * keep
    if EXT or HAS_K1:
        # A select after the products: an invalid edge near the target's centre
        # plane (EXT) or at a radial fold where 1 + k1 * r_d^2 == 0 (HAS_K1)
        # can produce infinite/NaN terms, and inf * 0 = NaN would poison its
        # row's block (lm_helpers.residuals selects too). Gated out when both
        # EXT and HAS_K1 are False so the SIMPLE_PINHOLE kernel stays
        # bit-identical (its sums move at round-off with any code change).
        ok = keep != 0.0
        dr_dz = tl.where(ok, dr_dz, 0.0)
        c0 = tl.where(ok, c0, 0.0)
        c1 = tl.where(ok, c1, 0.0)
        c2 = tl.where(ok, c2, 0.0)
        c3 = tl.where(ok, c3, 0.0)
        c4 = tl.where(ok, c4, 0.0)
        c5 = tl.where(ok, c5, 0.0)
        c6 = tl.where(ok, c6, 0.0)
        c7 = tl.where(ok, c7, 0.0)
        c8 = tl.where(ok, c8, 0.0)
        c9 = tl.where(ok, c9, 0.0)
        c10 = tl.where(ok, c10, 0.0)
        c11 = tl.where(ok, c11, 0.0)
        c12 = tl.where(ok, c12, 0.0)
        c13 = tl.where(ok, c13, 0.0)
        c14 = tl.where(ok, c14, 0.0)
        c15 = tl.where(ok, c15, 0.0)
    if EXT:
        # k2 columns are r^2 times the k1 ones. The source principal point
        # moves the distorted ray by -(dcx / fs, dcy / fsy), mapped to the
        # undistorted ray by (I - a p p^T) / ss, a = 2 s' / (ss + 2 s'
        # r^2); the target's moves the pixel itself (lm_helpers.residuals).
        a_s = 2.0 * sps * inv
        cpp = -1.0 / (ss * fs)
        cpy = -1.0 / (ss * fsy)
        e0 = tl.where(ok, -gxs * r2s * r2s * inv * keep, 0.0)
        e1 = tl.where(ok, cpp * (xs2 * s0 - a_s * dx * gxs) * keep, 0.0)
        e2 = tl.where(ok, cpy * (xs2 * s1 - a_s * dy * gxs) * keep, 0.0)
        e3 = tl.where(ok, ft * r2t * r2t * gp * keep, 0.0)
        e4 = tl.where(ok, gx * ppt * keep, 0.0)
        e5 = tl.where(ok, gy * ppt * keep, 0.0)
    else:
        e0 = keep * 0.0
        e1 = e0
        e2 = e0
        e3 = e0
        e4 = e0
        e5 = e0
    return (
        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15,
        dr_dz, e0, e1, e2, e3, e4, e5,
    )  # fmt: skip


@triton.jit
def _columns_dt_tgt(  # noqa: PLR0913
    gx, gy, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
    r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz, xs0, xs1, xs2,
    r2s, k1s, k2s, alpha_s, alpha_t, cxt, cyt, fs, fsy,
    HAS_K2: tl.constexpr, EXT: tl.constexpr, ppt=1.0,
):  # fmt: skip
    """Reduced DT Jacobian columns (target pose + intrinsics [+ ext]) and ``dr_dz``.

    Returns ``(c8..c13, c6, c7, c14, c15, e0..e5, dr_dz)`` (10 non-zero columns
    without ``EXT`` or 16 with ``EXT``, fitting a single ``16 x 16`` tile).
    Source-pose columns ``c0..c5`` are reconstructed outside the per-edge loop
    via the exact relative-pose adjoint (with a-posteriori conditioning
    certification and direct fallback on ill-conditioned rows).
    """
    gya = gy * aspt
    gp = gx * xn + gya * yn
    if HAS_K2:
        spt = k1t + 2.0 * k2t * r2t
    else:
        spt = k1t
    hx = st * gx + 2.0 * spt * gp * xn
    hy = st * gya + 2.0 * spt * gp * yn
    fz = ft / Zs
    g0 = hx * fz
    g1 = hy * fz
    g2 = -fz * (hx * xt0 + hy * xt1) / Zs
    s0 = r00 * g0 + r10 * g1 + r20 * g2
    s1 = r01 * g0 + r11 * g1 + r21 * g2
    s2 = r02 * g0 + r12 * g1 + r22 * g2
    dr_dz = tl.where(dz, s0 * dx + s1 * dy + s2, 0.0)
    gxs = s0 * xs0 + s1 * xs1
    if HAS_K2:
        sps = k1s + 2.0 * k2s * r2s
        ss = 1.0 + k1s * r2s + k2s * r2s * r2s
        inv = 1.0 / (ss + 2.0 * sps * r2s)
    else:
        sps = k1s
        ss = 1.0 + k1s * r2s
        inv = 1.0 / (ss + 2.0 * k1s * r2s)
    ok = keep != 0.0
    dr_dz = tl.where(ok, dr_dz, 0.0)
    c8 = tl.where(ok, (xt1 * g2 - Zs * g1) * keep, 0.0)
    c9 = tl.where(ok, (Zs * g0 - xt0 * g2) * keep, 0.0)
    c10 = tl.where(ok, (xt0 * g1 - xt1 * g0) * keep, 0.0)
    c11 = tl.where(ok, g0 * keep, 0.0)
    c12 = tl.where(ok, g1 * keep, 0.0)
    c13 = tl.where(ok, g2 * keep, 0.0)
    c6 = tl.where(ok, -gxs * ss * inv / (1.0 + alpha_s) * keep, 0.0)
    c7 = tl.where(ok, -gxs * r2s * inv * keep, 0.0)
    c14 = tl.where(ok, (gx * (u - cxt) + gy * (v - cyt)) / (1.0 + alpha_t) * keep, 0.0)
    c15 = tl.where(ok, ft * r2t * gp * keep, 0.0)
    if EXT:
        a_s = 2.0 * sps * inv
        cpp = -1.0 / (ss * fs)
        cpy = -1.0 / (ss * fsy)
        e0 = tl.where(ok, -gxs * r2s * r2s * inv * keep, 0.0)
        e1 = tl.where(ok, cpp * (xs2 * s0 - a_s * dx * gxs) * keep, 0.0)
        e2 = tl.where(ok, cpy * (xs2 * s1 - a_s * dy * gxs) * keep, 0.0)
        e3 = tl.where(ok, ft * r2t * r2t * gp * keep, 0.0)
        e4 = tl.where(ok, gx * ppt * keep, 0.0)
        e5 = tl.where(ok, gy * ppt * keep, 0.0)
    else:
        e0 = keep * 0.0
        e1 = e0
        e2 = e0
        e3 = e0
        e4 = e0
        e5 = e0
    return (
        c8, c9, c10, c11, c12, c13, c6, c7, c14, c15,
        e0, e1, e2, e3, e4, e5, dr_dz,
    )  # fmt: skip


@triton.jit
def _tile16_pose(  # noqa: PLR0913
    c0, c1, c2, c3, c4, c5, c8, c9, c10, c11, c12, c13, BLOCK_P: tl.constexpr,
):  # fmt: skip
    """Pack the 12 pose columns into a ``(BLOCK_P, 16)`` tile (zeros at 6, 7, 14, 15)."""
    cols = tl.arange(0, 16)
    zero = tl.zeros([BLOCK_P, 16], dtype=tl.float32)
    tile = tl.where(cols[None, :] == 0, c0[:, None], zero)
    tile += tl.where(cols[None, :] == 1, c1[:, None], zero)
    tile += tl.where(cols[None, :] == 2, c2[:, None], zero)
    tile += tl.where(cols[None, :] == 3, c3[:, None], zero)
    tile += tl.where(cols[None, :] == 4, c4[:, None], zero)
    tile += tl.where(cols[None, :] == 5, c5[:, None], zero)
    tile += tl.where(cols[None, :] == 8, c8[:, None], zero)
    tile += tl.where(cols[None, :] == 9, c9[:, None], zero)
    tile += tl.where(cols[None, :] == 10, c10[:, None], zero)
    tile += tl.where(cols[None, :] == 11, c11[:, None], zero)
    tile += tl.where(cols[None, :] == 12, c12[:, None], zero)
    tile += tl.where(cols[None, :] == 13, c13[:, None], zero)
    return tile


@triton.jit
def _tile16(  # noqa: PLR0913
    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15,
    BLOCK_P: tl.constexpr,
):  # fmt: skip
    """The ``(BLOCK_P, 16)`` Jacobian tile of 16 columns.

    Triton has no per-column assignment, so the tile is built as a sum of
    one-hot masked columns (a tl.join tree keeps all 16 columns live at once:
    the kernel then spills and runs 0.67x).
    """
    cols = tl.arange(0, 16)
    zero = tl.zeros([BLOCK_P, 16], dtype=tl.float32)
    tile = tl.where(cols[None, :] == 0, c0[:, None], zero)
    tile += tl.where(cols[None, :] == 1, c1[:, None], zero)
    tile += tl.where(cols[None, :] == 2, c2[:, None], zero)
    tile += tl.where(cols[None, :] == 3, c3[:, None], zero)
    tile += tl.where(cols[None, :] == 4, c4[:, None], zero)
    tile += tl.where(cols[None, :] == 5, c5[:, None], zero)
    tile += tl.where(cols[None, :] == 6, c6[:, None], zero)
    tile += tl.where(cols[None, :] == 7, c7[:, None], zero)
    tile += tl.where(cols[None, :] == 8, c8[:, None], zero)
    tile += tl.where(cols[None, :] == 9, c9[:, None], zero)
    tile += tl.where(cols[None, :] == 10, c10[:, None], zero)
    tile += tl.where(cols[None, :] == 11, c11[:, None], zero)
    tile += tl.where(cols[None, :] == 12, c12[:, None], zero)
    tile += tl.where(cols[None, :] == 13, c13[:, None], zero)
    tile += tl.where(cols[None, :] == 14, c14[:, None], zero)
    tile += tl.where(cols[None, :] == 15, c15[:, None], zero)
    return tile


@triton.jit
def _tile10(  # noqa: PLR0913
    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, BLOCK_P: tl.constexpr,
):  # fmt: skip
    """The ``(BLOCK_P, 16)`` tile of ten reduced columns (six unused for ``tl.dot``)."""
    cols = tl.arange(0, 16)
    zero = tl.zeros([BLOCK_P, 16], dtype=tl.float32)
    tile = tl.where(cols[None, :] == 0, c0[:, None], zero)
    tile += tl.where(cols[None, :] == 1, c1[:, None], zero)
    tile += tl.where(cols[None, :] == 2, c2[:, None], zero)
    tile += tl.where(cols[None, :] == 3, c3[:, None], zero)
    tile += tl.where(cols[None, :] == 4, c4[:, None], zero)
    tile += tl.where(cols[None, :] == 5, c5[:, None], zero)
    tile += tl.where(cols[None, :] == 6, c6[:, None], zero)
    tile += tl.where(cols[None, :] == 7, c7[:, None], zero)
    tile += tl.where(cols[None, :] == 8, c8[:, None], zero)
    tile += tl.where(cols[None, :] == 9, c9[:, None], zero)
    return tile


@triton.jit
def _tile6(e0, e1, e2, e3, e4, e5, BLOCK_P: tl.constexpr):
    """The ``(BLOCK_P, 16)`` tile of the six extended columns (ten unused:
    ``tl.dot`` needs 16-wide operands).
    """
    cols = tl.arange(0, 16)
    zero = tl.zeros([BLOCK_P, 16], dtype=tl.float32)
    xt = tl.where(cols[None, :] == 0, e0[:, None], zero)
    xt += tl.where(cols[None, :] == 1, e1[:, None], zero)
    xt += tl.where(cols[None, :] == 2, e2[:, None], zero)
    xt += tl.where(cols[None, :] == 3, e3[:, None], zero)
    xt += tl.where(cols[None, :] == 4, e4[:, None], zero)
    xt += tl.where(cols[None, :] == 5, e5[:, None], zero)
    return xt


@triton.jit
def _cr(t, i: tl.constexpr):
    """Catmull-Rom tap ``i`` (at ``i - 1``) weight and derivative: cubic
    Hermite spline with central-difference tangents, as Ceres'
    ``CubicInterpolator`` (``lm_helpers.dense_features._catmull_rom``).
    """
    t2 = t * t
    t3 = t2 * t
    if i == 0:
        return 0.5 * (-t3 + 2 * t2 - t), 0.5 * (-3 * t2 + 4 * t - 1)
    elif i == 1:
        return 0.5 * (3 * t3 - 5 * t2 + 2), 0.5 * (9 * t2 - 10 * t)
    elif i == 2:
        return 0.5 * (-3 * t3 + 4 * t2 + t), 0.5 * (-9 * t2 + 8 * t + 1)
    else:
        return 0.5 * (t3 - t2), 0.5 * (3 * t2 - 2 * t)


@triton.jit
def _list_edges(idx_ptr, row, blk, K, P, BLOCK_P: tl.constexpr):
    """Edge indices of slots ``blk * BLOCK_P ..`` of row ``row``'s edge list
    (``idx (m, K)``, padded with ``P``; ``P`` past ``K``): the kernels' ``p``.
    """
    s = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    return tl.load(idx_ptr + row.to(tl.int64) * K + s, mask=s < K, other=P)


@triton.jit
def _sample_feat(  # noqa: PLR0913
    maps_ptr, srcf_ptr, ftgt, sx, sy, cutoff, inv_n, src, p, P, u, v, valid,
    Hf, Wf, C: tl.constexpr, BLOCK_P: tl.constexpr,
):  # fmt: skip
    """The featuremetric term of one row's edges as two whitened scalar
    field samples (``lm_helpers.residuals._feature_terms``).

    The target's ``C``-channel map (``(N, Hf, Wf, C)``, channels last, any
    float type) is sampled bicubically at the reprojection moved to the
    map's frame, ``((u + 0.5) sx - 0.5, (v + 0.5) sy - 0.5)`` (16
    Catmull-Rom taps, clamped to the canvas, as
    ``lm_helpers.dense_features.sample_bicubic``), L2-normalised with its
    gradient (``d(f/|f|) = (I - f^ f^T) df / |f|``), and compared with the
    edge's fixed reference ``srcf[src, p]``. The residual norm takes Tukey's
    biweight of cutoff ``c``: ``rho = c^2 / 6 (1 - (1 - n^2 / c^2)^3)``
    (``c^2 / 6`` past ``c``), IRLS weight ``w = (1 - n^2 / c^2)^2 inv_n``
    (zero past ``c``). The vector residual's Gauss-Newton terms collapse
    into the Cholesky factor of ``G = w sum_c g_c g_c^T`` and ``L^-1 b``
    (``lm_helpers.features.whitened_tuples``): two samples ``(l11, l21,
    r1)`` and ``(0, l22, r2)`` of unit weight. A row without a map (``ftgt
    < 0``, e.g. one sampling a pyramid level) has no valid edge.

    Returns ``(ok, rho, l11, l21, r1, l22, r2)``.
    """
    ok = valid & (ftgt >= 0)
    x = (u + 0.5) * sx - 0.5
    y = (v + 0.5) * sy - 0.5
    x0 = tl.floor(x)
    y0 = tl.floor(y)
    tx = x - x0
    ty = y - y0
    im = tl.where(ftgt >= 0, ftgt, 0).to(tl.int64)  # int64: maps pass 2^31 elements
    img_ptr = maps_ptr + im * Hf * Wf * C
    xi = tl.minimum(tl.maximum(x0, -2.0), Wf + 1.0).to(tl.int32)
    yi = tl.minimum(tl.maximum(y0, -2.0), Hf + 1.0).to(tl.int32)
    c = tl.arange(0, C)
    acc = tl.zeros([BLOCK_P, C], dtype=tl.float32)
    acc_x = tl.zeros([BLOCK_P, C], dtype=tl.float32)
    acc_y = tl.zeros([BLOCK_P, C], dtype=tl.float32)
    for i in tl.static_range(4):
        wy, dy = _cr(ty, i)
        y_off = tl.minimum(tl.maximum(yi + (i - 1), 0), Hf - 1) * (Wf * C)
        for j in tl.static_range(4):
            wx, dx = _cr(tx, j)
            x_off = tl.minimum(tl.maximum(xi + (j - 1), 0), Wf - 1) * C
            t = tl.load(
                img_ptr + (y_off + x_off)[:, None] + c[None, :],
                mask=ok[:, None],
                other=0.0,
            )
            t = t.to(tl.float32)
            acc += (wy * wx)[:, None] * t
            acc_x += (wy * dx)[:, None] * t
            acc_y += (dy * wx)[:, None] * t
    # L2 normalisation, gradients projected and brought to the working frame.
    n = tl.maximum(tl.sqrt(tl.sum(acc * acc, axis=1)), 1e-8)
    f = acc / n[:, None]
    gx = (acc_x - f * tl.sum(f * acc_x, axis=1)[:, None]) / n[:, None] * sx
    gy = (acc_y - f * tl.sum(f * acc_y, axis=1)[:, None]) / n[:, None] * sy
    sbase = (src.to(tl.int64) * P + p.to(tl.int64)) * C
    ref = tl.load(srcf_ptr + sbase[:, None] + c[None, :], mask=ok[:, None], other=0.0)
    ref = ref.to(tl.float32)
    r = f - ref
    fin_r = (
        tl.sum(
            (
                (r != r)
                | (tl.abs(r) >= float("inf"))
                | (gx != gx)
                | (tl.abs(gx) >= float("inf"))
                | (gy != gy)
                | (tl.abs(gy) >= float("inf"))
            ).to(tl.int32),
            axis=1,
        )
        == 0
    )
    ok = ok & fin_r
    r = tl.where(ok[:, None], r, 0.0)
    gx = tl.where(ok[:, None], gx, 0.0)
    gy = tl.where(ok[:, None], gy, 0.0)
    n2 = tl.where(ok, tl.sum(r * r, axis=1), 0.0)
    c2 = cutoff * cutoff
    inside = ok & (n2 < c2)
    tk = 1.0 - n2 / c2
    rho = tl.where(inside, c2 / 6 * (1.0 - tk * tk * tk), tl.where(ok, c2 / 6, 0.0))
    w = tl.where(inside, tk * tk, 0.0) * inv_n
    # Whitening: the Cholesky factor of G = w sum g g^T and L^-1 b.
    G11 = w * tl.sum(gx * gx, axis=1)
    G12 = w * tl.sum(gx * gy, axis=1)
    G22 = w * tl.sum(gy * gy, axis=1)
    b1 = w * tl.sum(gx * r, axis=1)
    b2 = w * tl.sum(gy * r, axis=1)
    fin_g = (
        (G11 == G11)
        & (tl.abs(G11) < float("inf"))
        & (G12 == G12)
        & (tl.abs(G12) < float("inf"))
        & (G22 == G22)
        & (tl.abs(G22) < float("inf"))
        & (b1 == b1)
        & (tl.abs(b1) < float("inf"))
        & (b2 == b2)
        & (tl.abs(b2) < float("inf"))
    )
    l11 = tl.sqrt(tl.maximum(G11, 0.0))
    ok1 = ok & fin_g & (l11 > 1e-12)
    l11s = tl.where(ok1, l11, 1.0)
    l11 = tl.where(ok1, l11, 0.0)
    l21 = tl.where(ok1, G12 / l11s, 0.0)
    r1 = tl.where(ok1, b1 / l11s, 0.0)
    l22 = tl.sqrt(tl.maximum(G22 - l21 * l21, 0.0))
    ok2 = ok1 & (l22 > 1e-12 * tl.maximum(l11, 1.0))
    l22s = tl.where(ok2, l22, 1.0)
    r2 = tl.where(ok2, (b2 - l21 * r1) / l22s, 0.0)
    l22 = tl.where(ok2, l22, 0.0)
    return ok, rho, l11, l21, r1, l22, r2


@triton.jit
def _sample_feat_n2(  # noqa: PLR0913
    maps_ptr, srcf_ptr, ftgt, sx, sy, src, p, P, u, v, valid,
    Hf, Wf, C: tl.constexpr, BLOCK_P: tl.constexpr,
):  # fmt: skip
    """Value-only squared featuremetric residual norm ``|f - ref|^2``.

    Matches :func:`_sample_feat`'s bicubic sampling, L2 normalisation and
    residual difference bit-for-bit, omitting spatial gradients, Cholesky
    whitening and Tukey weighting.
    """
    ok = valid & (ftgt >= 0)
    x = (u + 0.5) * sx - 0.5
    y = (v + 0.5) * sy - 0.5
    x0 = tl.floor(x)
    y0 = tl.floor(y)
    tx = x - x0
    ty = y - y0
    im = tl.where(ftgt >= 0, ftgt, 0).to(tl.int64)
    img_ptr = maps_ptr + im * Hf * Wf * C
    xi = tl.minimum(tl.maximum(x0, -2.0), Wf + 1.0).to(tl.int32)
    yi = tl.minimum(tl.maximum(y0, -2.0), Hf + 1.0).to(tl.int32)
    c = tl.arange(0, C)
    acc = tl.zeros([BLOCK_P, C], dtype=tl.float32)
    for i in tl.static_range(4):
        wy, _ = _cr(ty, i)
        y_off = tl.minimum(tl.maximum(yi + (i - 1), 0), Hf - 1) * (Wf * C)
        for j in tl.static_range(4):
            wx, _ = _cr(tx, j)
            x_off = tl.minimum(tl.maximum(xi + (j - 1), 0), Wf - 1) * C
            t = tl.load(
                img_ptr + (y_off + x_off)[:, None] + c[None, :],
                mask=ok[:, None],
                other=0.0,
            ).to(tl.float32)
            acc += (wy * wx)[:, None] * t
    n = tl.maximum(tl.sqrt(tl.sum(acc * acc, axis=1)), 1e-8)
    f = acc / n[:, None]
    sbase = (src.to(tl.int64) * P + p.to(tl.int64)) * C
    ref = tl.load(srcf_ptr + sbase[:, None] + c[None, :], mask=ok[:, None], other=0.0)
    ref = ref.to(tl.float32)
    r = f - ref
    fin_r = tl.sum(((r != r) | (tl.abs(r) >= float("inf"))).to(tl.int32), axis=1) == 0
    ok = ok & fin_r
    r = tl.where(ok[:, None], r, 0.0)
    n2 = tl.where(ok, tl.sum(r * r, axis=1), 0.0)
    return ok, n2


@triton.jit
def _sample_feat_norm(  # noqa: PLR0913
    maps_ptr, srcf_ptr, ftgt, sx, sy, src, p, P, u, v, valid,
    Hf, Wf, C: tl.constexpr, BLOCK_P: tl.constexpr,
):  # fmt: skip
    """Value-only featuremetric residual norm for :func:`_feat_norms_kernel`."""
    ok, n2 = _sample_feat_n2(
        maps_ptr, srcf_ptr, ftgt, sx, sy, src, p, P, u, v, valid,
        Hf, Wf, C, BLOCK_P,
    )  # fmt: skip
    return ok, tl.where(ok, tl.sqrt(n2), 0.0)


def _common(edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
            R_ts, t_ts, hw_t, dt):  # fmt: skip
    """Pointer arguments shared by both kernels, in their declared order.

    The kernels index with dense strides, so every tensor is made contiguous
    (a no-op for the gathered per-row tensors).
    """
    args = (
        edges, depth, a, pad, src, tgt, k_s, k_t, alpha_s, alpha_t,
        R_ts, t_ts, hw_t, dt,
    )  # fmt: skip
    return tuple(x.contiguous() for x in args)


def _k1(k1, alpha):
    """Per-row radial distortion, zeros when ``None``."""
    return torch.zeros_like(alpha) if k1 is None else k1.contiguous()


def _k2(k2_s, k2_t, alpha):
    """Per-row second radial terms; without them, unread placeholders."""
    if k2_s is None:
        return alpha, alpha
    return k2_s.contiguous(), k2_t.contiguous()


def _aspect(asp, alpha):
    """Per-row ``f_y / f_x``, ones when ``None`` (square pixels)."""
    return torch.ones_like(alpha) if asp is None else asp.contiguous()


def _feat_args(feat, alpha):
    """Pointer and scalar arguments of the featuremetric term, in their
    declared order (``maps, srcf, ftgt, fscale, fidx, fnidx, K, fcut, Hf,
    Wf``); without it, unread placeholders. ``feat``: dict ``maps (N, Hf,
    Wf, C)``, ``src (N, P, C)`` (or ``(M, P, C)`` with ``row_src=True``)
    reference features, ``tgt (m,)`` int32 map
    per row (``-1``: none), ``scale (m, 2)`` map over working frame, the
    Tukey ``cutoff`` (float scalar or 1-D ``(m,)`` float32 device buffer) and
    ``list`` (``None``: every edge; else the rows' edge lists ``idx (m, K)``
    / ``nidx (m,)`` of :func:`lm_helpers.system.edge_lists`).
    """
    if feat is None:
        return alpha, alpha, alpha, alpha, alpha, alpha, 1, alpha, 1, 1
    maps, lst = feat["maps"], feat.get("list")
    if maps.shape[1] * maps.shape[2] * maps.shape[3] >= (1 << 31):
        raise ValueError(
            f"per-image feature map exceeds int32 offset range: {tuple(maps.shape[1:])}"
        )
    idx = alpha if (lst is None or lst.get("idx") is None) else lst["idx"]
    nidx = alpha if lst is None else lst["nidx"]
    K = 1 if (lst is None or lst.get("idx") is None) else idx.shape[1]
    cut = feat["cutoff"]
    if torch.is_tensor(cut):
        if cut.ndim == 0:
            fcut = (
                cut.to(device=alpha.device, dtype=torch.float32)
                .expand(alpha.shape[0])
                .contiguous()
            )
        elif cut.ndim == 1 and cut.shape[0] == alpha.shape[0]:
            fcut = cut.to(device=alpha.device, dtype=torch.float32).contiguous()
        else:
            raise ValueError(
                f"feat['cutoff'] tensor must be 0-D or ({alpha.shape[0]},), "
                f"got {tuple(cut.shape)}"
            )
    else:
        fcut = alpha.new_full((alpha.shape[0],), float(cut), dtype=torch.float32)
    return (
        maps.contiguous(), feat["src"].contiguous(), feat["tgt"].contiguous(),
        feat["scale"].contiguous(), idx, nidx, K,
        fcut, maps.shape[1], maps.shape[2],
    )  # fmt: skip


def _ray_args(feat, edges, pad):
    """Cached source ray arguments ``(ray_x, ray_y, ray_valid, has_ray)``."""
    if feat is not None and feat.get("ray_x") is not None:
        return (
            feat["ray_x"].contiguous(),
            feat["ray_y"].contiguous(),
            feat["ray_valid"].contiguous(),
            True,
        )
    return edges, edges, pad, False


def _feat_list(feat):
    """Whether the kernels walk per-row edge lists (``feat["list"]``)."""
    return feat is not None and feat.get("list") is not None


def _feat_channels(feat):
    """``C`` of the feature maps (a power of two), 1 without the term."""
    if feat is None:
        return 1
    C = feat["maps"].shape[-1]
    if C & (C - 1):
        raise ValueError(f"feature maps need a power-of-two channel count, got {C}")
    return C
