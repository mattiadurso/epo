"""Triton replicas of :mod:`lm_helpers.residuals`' device-side helpers.

Each evaluates its PyTorch original's expressions in the same order, so with
``enable_fp_fusion=False`` the kernels that inline them
(:mod:`triton_dev.lm_helpers.mutual`, :mod:`triton_dev.lm_helpers.oriented`)
return the torch path's values bit for bit (the rules in :mod:`triton_dev`).
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from epo.triton_dev.lm_helpers.pack import (
    DT_EMPTY_DIST,
    DT_PACK_BIAS,
    DT_PACK_EMPTY_I16,
    DT_PACK_SAT_I16,
)

_PACK_BIAS = tl.constexpr(DT_PACK_BIAS)
_PACK_SAT_I16 = tl.constexpr(DT_PACK_SAT_I16)
_PACK_EMPTY_I16 = tl.constexpr(DT_PACK_EMPTY_I16)
_EMPTY_SQ = tl.constexpr(float(DT_EMPTY_DIST * DT_EMPTY_DIST))


@triton.jit
def _first_branch(t, k1, k2):
    """``lm_helpers.residuals._first_branch``."""
    cvx = (k1 < 0.0) & (k2 > 0.0)
    vertex = libdevice.div_rn(-3.0 * k1, 10.0 * tl.where(cvx, k2, 1.0))
    tm = tl.where(cvx, tl.minimum(t, vertex, propagate_nan=tl.PropagateNan.ALL), t)
    return (1.0 + 3.0 * k1 * t + 5.0 * k2 * t * t > 0.0) & (
        1.0 + 3.0 * k1 * tm + 5.0 * k2 * tm * tm > 0.0
    )


@triton.jit
def _target_point(
    X0, X1, X2, R_ptr, T_ptr, row, f, cx, cy, asp, k1, k2, HAS_K2: tl.constexpr
):
    """``_target_points`` of row ``row`` (pose ``R``, ``t`` at ``R_ptr`` /
    ``T_ptr``) and the validity of ``_reproject_from`` without the source's
    ``src_ok``: ``(u, v, valid)``.
    """
    r = R_ptr + 9 * row
    t = T_ptr + 3 * row
    Y0 = (
        tl.load(r + 0) * X0 + tl.load(r + 1) * X1 + tl.load(r + 2) * X2 + tl.load(t + 0)
    )
    Y1 = (
        tl.load(r + 3) * X0 + tl.load(r + 4) * X1 + tl.load(r + 5) * X2 + tl.load(t + 1)
    )
    Z = tl.load(r + 6) * X0 + tl.load(r + 7) * X1 + tl.load(r + 8) * X2 + tl.load(t + 2)
    front = Z > 0.0
    Zs = tl.where(front, Z, 1.0)
    x = libdevice.div_rn(Y0, Zs)
    y = libdevice.div_rn(Y1, Zs)
    r2 = x * x + y * y
    if HAS_K2:
        s = 1.0 + k1 * r2 + k2 * r2 * r2
        valid = front & _first_branch(r2, k1, k2)
    else:
        s = 1.0 + k1 * r2
        valid = front & (1.0 + 3.0 * k1 * r2 > 0.0)
    u = f * x * s + cx
    v = f * asp * y * s + cy
    return u, v, valid


@triton.jit
def _undistort_k1(xd, yd, k1):
    """``lm_helpers.residuals._undistort`` with one radial term (four
    Newton steps on the scale).
    """
    c = k1 * (xd * xd + yd * yd)
    s = 1.0 + c
    for _ in tl.static_range(4):
        s = s - libdevice.div_rn(s * s * s - s * s - c, 3.0 * s * s - 2.0 * s)
    return libdevice.div_rn(xd, s), libdevice.div_rn(yd, s)


@triton.jit
def _undistort_k2(xd, yd, k1, k2):
    """``lm_helpers.residuals._undistort`` with two radial terms (six Newton
    steps on ``q = r_u / r_d``): ``(x_u, y_u, ok)``.
    """
    rd2 = xd * xd + yd * yd
    c1 = k1 * rd2
    c2 = k2 * rd2 * rd2
    q = libdevice.div_rn(1.0, 1.0 + c1 + c2)
    for _ in tl.static_range(6):
        q2 = q * q
        q = q - libdevice.div_rn(
            q * (1.0 + c1 * q2 + c2 * q2 * q2) - 1.0,
            1.0 + 3.0 * c1 * q2 + 5.0 * c2 * q2 * q2,
        )
    q2 = q * q
    ok = (tl.abs(q * (1.0 + c1 * q2 + c2 * q2 * q2) - 1.0) < 1e-4) & (q > 0.0)
    ok = ok & _first_branch(q2 * rd2, k1, k2)
    q = tl.where(ok, q, 0.0)
    return xd * q, yd * q, ok


@triton.jit
def _clamp_idx(x, n):
    """``x.long().clamp(0, n - 1)`` of a floored coordinate."""
    return tl.minimum(tl.maximum(x.to(tl.int32), 0), n - 1)


@triton.jit
def _decode_dt(value, BINNED: tl.constexpr):
    """Decode a biased ``int16`` oriented-field corner to FP32 distance."""
    if BINNED and value.dtype == tl.int16:
        k = value.to(tl.int32) + _PACK_BIAS
        sq = tl.where(value == _PACK_EMPTY_I16, _EMPTY_SQ, k.to(tl.float32))
        value = tl.sqrt_rn(sq)
    return value


@triton.jit
def _bilinear_sat(ptr, fld, u, v, Hc, Wc, m, BINNED: tl.constexpr = False):
    """``sample_dt_with_grad(..., return_sat=True)`` of field ``fld`` at
    ``(u, v)`` on the ``(Hc, Wc)`` canvas: ``(value, d/du, d/dv, sat)``;
    lanes outside ``m`` read nothing (zeros, ``sat`` False).
    """
    x0 = tl.floor(u)
    y0 = tl.floor(v)
    wx = u - x0
    wy = v - y0
    x0i = _clamp_idx(x0, Wc)
    y0i = _clamp_idx(y0, Hc)
    x1i = tl.minimum(x0i + 1, Wc - 1)
    y1i = tl.minimum(y0i + 1, Hc - 1)
    img = ptr + fld * Hc * Wc
    PACKED: tl.constexpr = BINNED and (ptr.dtype.element_ty == tl.int16)
    other: tl.constexpr = -_PACK_BIAS if PACKED else 0.0
    r00 = tl.load(img + y0i * Wc + x0i, mask=m, other=other)
    r01 = tl.load(img + y0i * Wc + x1i, mask=m, other=other)
    r10 = tl.load(img + y1i * Wc + x0i, mask=m, other=other)
    r11 = tl.load(img + y1i * Wc + x1i, mask=m, other=other)
    if PACKED:
        sat = (
            (r00 == _PACK_SAT_I16)
            | (r01 == _PACK_SAT_I16)
            | (r10 == _PACK_SAT_I16)
            | (r11 == _PACK_SAT_I16)
        )
    else:
        sat = False
    d00 = _decode_dt(r00, BINNED)
    d01 = _decode_dt(r01, BINNED)
    d10 = _decode_dt(r10, BINNED)
    d11 = _decode_dt(r11, BINNED)
    top = d00 + wx * (d01 - d00)
    bot = d10 + wx * (d11 - d10)
    val = top + wy * (bot - top)
    gx = (1.0 - wy) * (d01 - d00) + wy * (d11 - d10)
    gy = bot - top
    return val, gx, gy, sat


@triton.jit
def _bilinear(ptr, fld, u, v, Hc, Wc, m, BINNED: tl.constexpr = False):
    """``sample_dt_with_grad`` of field ``fld`` (per lane or per program) at
    ``(u, v)`` on the ``(Hc, Wc)`` canvas: ``(value, d/du, d/dv)``; the
    lanes outside ``m`` read nothing (zeros).
    """
    val, gx, gy, _ = _bilinear_sat(ptr, fld, u, v, Hc, Wc, m, BINNED)
    return val, gx, gy
