"""The per-edge part of the mutual nearest-edge check in one kernel.

Used by :func:`lm_helpers.mutual.mutual_drop`: for a batch of rows, the
chain of ``_chunk_votes`` from the projection into the target to the return
distance, bit-identical to its PyTorch ops (the rules in :mod:`triton_dev`;
the projections are :mod:`triton_dev.lm_helpers.residuals`'). The rows'
relative poses, the return distance's ``hypot``, the median depth and the
threshold stay in PyTorch.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from epo.triton_dev.lm_helpers.residuals import (
    _bilinear_sat,
    _clamp_idx,
    _target_point,
    _undistort_k1,
    _undistort_k2,
)

_BLOCK = 256


@triton.jit
def _mutual_kernel(  # noqa: PLR0913
    X_ptr, zc_ptr, sok_ptr, pad_ptr, xy_ptr, src_ptr, tgt_ptr, fld_ptr, bin_ptr,
    Rf_ptr, Tf_ptr, Rb_ptr, Tb_ptr, ks_ptr, kt_ptr, cs_ptr, ct_ptr, hw_ptr, zs_ptr,
    dt_ptr, dm_ptr, code_ptr, du_ptr, dv_ptr, zcm_ptr, P, n_k, Hc, Wc, Hm, Wm, zmin,
    HAS_K2: tl.constexpr, BINS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """One row (program axis 1) by ``BLOCK`` edges: ``code`` (0 not checked,
    1 failed, 2 decided by the return distance), the return point minus the
    edge (``du``, ``dv``) and the source depth where checked (NaN elsewhere),
    for the median of ``tau``.

    Per-camera row columns: ``ks`` / ``kt`` = ``(f, cx, cy)`` of the source /
    target, ``cs`` / ``ct`` = ``(alpha, k1, k2, aspect)``.
    """
    row = tl.program_id(1).to(tl.int64)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = e < P
    s_img = tl.load(src_ptr + row)
    t_img = tl.load(tgt_ptr + row)
    se = s_img * P + e
    # Forward: the source edge (its per-image source half) into the target.
    al_t = tl.load(ct_ptr + 4 * row)
    k1_t = tl.load(ct_ptr + 4 * row + 1)
    k2_t = tl.load(ct_ptr + 4 * row + 2)
    asp_t = tl.load(ct_ptr + 4 * row + 3)
    f_t = tl.load(kt_ptr + 3 * row) * (1.0 + al_t)
    cx_t = tl.load(kt_ptr + 3 * row + 1)
    cy_t = tl.load(kt_ptr + 3 * row + 2)
    X0 = tl.load(X_ptr + 3 * se, mask=m, other=0.0)
    X1 = tl.load(X_ptr + 3 * se + 1, mask=m, other=0.0)
    X2 = tl.load(X_ptr + 3 * se + 2, mask=m, other=0.0)
    u, v, valid = _target_point(
        X0, X1, X2, Rf_ptr, Tf_ptr, row, f_t, cx_t, cy_t, asp_t, k1_t, k2_t, HAS_K2
    )
    if HAS_K2:
        valid = valid & (tl.load(sok_ptr + se, mask=m, other=0) != 0)
    Ht = tl.load(hw_ptr + 2 * row).to(tl.float32)
    Wt = tl.load(hw_ptr + 2 * row + 1).to(tl.float32)
    inside = (u >= 0.0) & (u < Wt) & (v >= 0.0) & (v < Ht)
    finite = (tl.abs(u) < float("inf")) & (tl.abs(v) < float("inf"))
    pad = tl.load(pad_ptr + se, mask=m, other=0) != 0
    ok = m & pad & valid & finite & inside
    u0 = tl.where(ok, u, 0.0)
    v0 = tl.where(ok, v, 0.0)
    # sample_dt_with_grad: bilinear sample of the target's field.
    fld = tl.load(fld_ptr + row)
    if BINS:
        fld = fld * n_k + tl.load(bin_ptr + row * P + e, mask=m, other=0).to(tl.int64)
    r, gx, gy, sat = _bilinear_sat(dt_ptr, fld, u0, v0, Hc, Wc, ok, BINS)
    gn = tl.maximum(
        tl.sqrt_rn(gx * gx + gy * gy), 1e-6, propagate_nan=tl.PropagateNan.ALL
    )
    su = u0 - libdevice.div_rn(r * gx, gn)
    sv = v0 - libdevice.div_rn(r * gy, gn)
    # _target_depth: the target's corrected 3DFM depth at the nearest pixel.
    ui = _clamp_idx(tl.floor(su + 0.5), Wm)
    vi = _clamp_idx(tl.floor(sv + 0.5), Hm)
    zt = tl.load(dm_ptr + (t_img * Hm + vi) * Wm + ui, mask=ok, other=1.0)
    zt = zt * tl.load(zs_ptr + row)
    zok = (tl.abs(zt) < float("inf")) & (zt > 0.0)
    zt = tl.where(zok, zt, 1.0)
    # Back into the source (_reproject_rows, every argument swapped), with
    # the target as the source camera. Its depth correction is zero, so
    # ``z (1 + a) + b`` is ``zt`` itself (finite and positive).
    zc = tl.maximum(zt, zmin)
    xd = libdevice.div_rn(su - cx_t, f_t)
    yd = libdevice.div_rn(sv - cy_t, f_t * asp_t)
    if HAS_K2:
        dx, dy, ok_u = _undistort_k2(xd, yd, k1_t, k2_t)
    else:
        dx, dy = _undistort_k1(xd, yd, k1_t)
    al_s = tl.load(cs_ptr + 4 * row)
    f_s = tl.load(ks_ptr + 3 * row) * (1.0 + al_s)
    ub, vb, valid_b = _target_point(
        zc * dx, zc * dy, zc, Rb_ptr, Tb_ptr, row, f_s,
        tl.load(ks_ptr + 3 * row + 1), tl.load(ks_ptr + 3 * row + 2),
        tl.load(cs_ptr + 4 * row + 3), tl.load(cs_ptr + 4 * row + 1),
        tl.load(cs_ptr + 4 * row + 2), HAS_K2,
    )  # fmt: skip
    if HAS_K2:
        valid_b = valid_b & ok_u
    ex = tl.load(xy_ptr + 2 * se, mask=m, other=0.0)
    ey = tl.load(xy_ptr + 2 * se + 1, mask=m, other=0.0)
    code = tl.where(ok, tl.where(~zok | ~valid_b | sat, 1, 2), 0).to(tl.int8)
    out = row * P + e
    tl.store(code_ptr + out, code, mask=m)
    tl.store(du_ptr + out, ub - ex, mask=m)
    tl.store(dv_ptr + out, vb - ey, mask=m)
    zsrc = tl.load(zc_ptr + se, mask=m, other=0.0)
    tl.store(zcm_ptr + out, tl.where(ok, zsrc, float("nan")), mask=m)


def mutual_codes_triton(src_img, geo, rows_c, rel_f, rel_b, Dm, zmin):
    """The kernel's ``(code, du, dv, zc_masked)`` for one batch of rows.

    Args:
        src_img: per-image source half (``lm_helpers.system._image_sources``):
            ``X_s``, ``zc`` and, with ``k2``, ``src_ok``.
        geo: the fixed inputs (``edges``, ``pad``, ``dt_fields``; with
            oriented fields ``dt_k``).
        rows_c: the batch's per-row tensors: ``src``, ``tgt``, ``fld``
            (field index), ``bins`` (``(m, P)`` uint8 or ``None``), ``k_s`` /
            ``k_t`` (``(m, 3)``), ``c_s`` / ``c_t`` (``(m, 4)``), ``hw_t``,
            ``zscale`` (the target depth's ``1 + a_med``), ``has_k2``.
        rel_f: the rows' ``(R_ts, t_ts)``.
        rel_b: the rows' ``(R_st, t_st)``.
        Dm: ``(N, Hm, Wm)`` NaN-padded 3DFM depth maps.
        zmin: lower clamp of the corrected depth.
    """
    m = rows_c["src"].shape[0]
    P = geo["pad"].shape[1]
    dt = geo["dt_fields"]
    Hc, Wc = dt.shape[-2:]
    Hm, Wm = Dm.shape[1:]
    dev = Dm.device
    code = torch.empty(m, P, device=dev, dtype=torch.int8)
    du, dv, zcm = torch.empty(3, m, P, device=dev, dtype=torch.float32)
    bins = rows_c["bins"]
    sok = src_img.get("src_ok", geo["pad"])
    grid = (triton.cdiv(P, _BLOCK), m)
    _mutual_kernel[grid](
        src_img["X_s"].contiguous(), src_img["zc"].contiguous(), sok, geo["pad"],
        geo["edges"].contiguous(), rows_c["src"], rows_c["tgt"], rows_c["fld"],
        code if bins is None else bins, rel_f[0], rel_f[1], rel_b[0], rel_b[1],
        rows_c["k_s"], rows_c["k_t"], rows_c["c_s"], rows_c["c_t"], rows_c["hw_t"],
        rows_c["zscale"], dt, Dm, code, du, dv, zcm, P, geo.get("dt_k", 1), Hc, Wc,
        Hm, Wm, zmin, HAS_K2=rows_c["has_k2"], BINS=bins is not None,
        BLOCK=_BLOCK, enable_fp_fusion=False,
    )  # fmt: skip
    return code, du, dv, zcm
