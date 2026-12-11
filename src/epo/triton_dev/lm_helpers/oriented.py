"""The per-edge parts of :mod:`lm_helpers.oriented`, one kernel each.

* :func:`transported_normals_triton` (``transported_bins``): the three target
  projections of ``_transported_angle`` (``p``, ``p + eps t``, ``p + eps n``)
  and the sign-corrected normal of ``_normal_angle``; its ``atan2`` stays in
  PyTorch.
* :func:`association_terms_triton` (``association_diag``): the projection
  and the two field samples of each edge; the sums stay in PyTorch.

Both bit-identical to the PyTorch ops (the rules in :mod:`triton_dev`; the
projections and samples are :mod:`triton_dev.lm_helpers.residuals`').
"""

import torch
import triton
import triton.language as tl

from epo.triton_dev.lm_helpers.residuals import _bilinear, _target_point

_BLOCK = 256


@triton.jit
def _project(
    X_ptr, se, m, R_ptr, T_ptr, row, f, cx, cy, asp, k1, k2, HAS_K2: tl.constexpr
):
    """Target pixel of the source camera point ``X[se]``."""
    X0 = tl.load(X_ptr + 3 * se, mask=m, other=0.0)
    X1 = tl.load(X_ptr + 3 * se + 1, mask=m, other=0.0)
    X2 = tl.load(X_ptr + 3 * se + 2, mask=m, other=0.0)
    u, v, _ = _target_point(
        X0, X1, X2, R_ptr, T_ptr, row, f, cx, cy, asp, k1, k2, HAS_K2
    )
    return u, v


@triton.jit
def _normal_kernel(  # noqa: PLR0913
    X0_ptr, Xt_ptr, Xn_ptr, src_ptr, R_ptr, T_ptr, kt_ptr, ct_ptr, y_ptr, x_ptr, P,
    HAS_K2: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """One row (program axis 1) by ``BLOCK`` edges: the normal ``(x, y)``
    whose ``atan2(y, x)`` is ``_normal_angle``'s angle.
    """
    row = tl.program_id(1).to(tl.int64)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = e < P
    se = tl.load(src_ptr + row) * P + e
    al = tl.load(ct_ptr + 4 * row)
    k1 = tl.load(ct_ptr + 4 * row + 1)
    k2 = tl.load(ct_ptr + 4 * row + 2)
    asp = tl.load(ct_ptr + 4 * row + 3)
    f = tl.load(kt_ptr + 3 * row) * (1.0 + al)
    cx = tl.load(kt_ptr + 3 * row + 1)
    cy = tl.load(kt_ptr + 3 * row + 2)
    u0, v0 = _project(X0_ptr, se, m, R_ptr, T_ptr, row, f, cx, cy, asp, k1, k2, HAS_K2)
    ut, vt = _project(Xt_ptr, se, m, R_ptr, T_ptr, row, f, cx, cy, asp, k1, k2, HAS_K2)
    un, vn = _project(Xn_ptr, se, m, R_ptr, T_ptr, row, f, cx, cy, asp, k1, k2, HAS_K2)
    nx = (vt - v0) * -1.0  # torch's neg: -(+0) is -0 (Triton's -x is 0 - x)
    ny = ut - u0
    # torch.sign is 0 at 0 and NaN, which _normal_angle turns into 1.
    sg = tl.where(nx * (un - u0) + ny * (vn - v0) < 0.0, -1.0, 1.0)
    out = row * P + e
    tl.store(y_ptr + out, ny * sg, mask=m)
    tl.store(x_ptr + out, nx * sg, mask=m)


def transported_normals_triton(X_s, src, rel, k_t, c_t, has_k2):
    """``(y, x)``, ``(m, P)``: the transported normal of every edge of the
    rows (source images ``src``, relative poses ``rel``, target cameras
    ``k_t`` / ``c_t`` of :func:`lm_helpers.system.row_cameras`), for
    ``X_s``, the source camera points of ``p``, ``p + eps t``, ``p + eps n``.
    """
    m, P = src.shape[0], X_s[0].shape[1]
    y, x = torch.empty(2, m, P, device=src.device, dtype=X_s[0].dtype)
    _normal_kernel[(triton.cdiv(P, _BLOCK), m)](
        *(X.contiguous() for X in X_s), src, rel[0], rel[1], k_t, c_t, y, x, P,
        HAS_K2=has_k2, BLOCK=_BLOCK, enable_fp_fusion=False,
    )  # fmt: skip
    return y, x


@triton.jit
def _association_kernel(  # noqa: PLR0913
    X_ptr, sok_ptr, pad_ptr, src_ptr, fld_ptr, bin_ptr, R_ptr, T_ptr, kt_ptr, ct_ptr,
    hw_ptr, dt_ptr, f_ptr, ok_ptr, mv_ptr, nw_ptr, dres_ptr, P, n_k, Hc, Wc, clamp,
    HAS_K2: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """One row (program axis 1) by ``BLOCK`` edges: ``ok`` (the edge is
    scored), ``moved`` / ``newly`` (``association_diag``'s tests) and the
    residual change ``dres`` between the isotropic field ``dt`` and the
    oriented one ``f`` (field ``fld n_k + bin``).
    """
    row = tl.program_id(1).to(tl.int64)
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = e < P
    se = tl.load(src_ptr + row) * P + e
    al = tl.load(ct_ptr + 4 * row)
    k1 = tl.load(ct_ptr + 4 * row + 1)
    k2 = tl.load(ct_ptr + 4 * row + 2)
    asp = tl.load(ct_ptr + 4 * row + 3)
    f = tl.load(kt_ptr + 3 * row) * (1.0 + al)
    cx = tl.load(kt_ptr + 3 * row + 1)
    cy = tl.load(kt_ptr + 3 * row + 2)
    X0 = tl.load(X_ptr + 3 * se, mask=m, other=0.0)
    X1 = tl.load(X_ptr + 3 * se + 1, mask=m, other=0.0)
    X2 = tl.load(X_ptr + 3 * se + 2, mask=m, other=0.0)
    u, v, valid = _target_point(
        X0, X1, X2, R_ptr, T_ptr, row, f, cx, cy, asp, k1, k2, HAS_K2
    )
    if HAS_K2:
        valid = valid & (tl.load(sok_ptr + se, mask=m, other=0) != 0)
    Ht = tl.load(hw_ptr + 2 * row).to(tl.float32)
    Wt = tl.load(hw_ptr + 2 * row + 1).to(tl.float32)
    pad = tl.load(pad_ptr + se, mask=m, other=0) != 0
    finite = (tl.abs(u) < float("inf")) & (tl.abs(v) < float("inf"))
    inside = (u >= 0.0) & (u < Wt) & (v >= 0.0) & (v < Ht)
    ok = m & pad & valid & finite & inside
    u0 = tl.where(ok, u, 0.0)
    v0 = tl.where(ok, v, 0.0)
    fld = tl.load(fld_ptr + row)
    r0, _, _ = _bilinear(dt_ptr, fld, u0, v0, Hc, Wc, ok)
    bins = tl.load(bin_ptr + row * P + e, mask=m, other=0).to(tl.int64)
    r1, _, _ = _bilinear(f_ptr, fld * n_k + bins, u0, v0, Hc, Wc, ok, True)
    dres = r1 - r0
    out = row * P + e
    tl.store(ok_ptr + out, ok.to(tl.int8), mask=m)
    tl.store(mv_ptr + out, (ok & (tl.abs(dres) > 0.5)).to(tl.int8), mask=m)
    tl.store(nw_ptr + out, (ok & (r1 >= clamp) & (r0 < clamp)).to(tl.int8), mask=m)
    tl.store(dres_ptr + out, dres, mask=m)


def association_terms_triton(src_img, geo, rows_c, rel, bins, fields, n_k, clamp):
    """``(ok, moved, newly, dres)``, ``(m, P)`` bool / float32, of one batch
    of rows: ``association_diag``'s per-edge terms.

    Args:
        src_img: per-image source half (``lm_helpers.system._image_sources``).
        geo: the fixed inputs (``pad``, ``dt_fields``).
        rows_c: the batch's ``src``, ``fld`` (isotropic field index), ``k_t``
            / ``c_t`` (:func:`lm_helpers.system.row_cameras`), ``hw_t``,
            ``has_k2``.
        rel: the rows' ``(R_ts, t_ts)``.
        bins: ``(m, P)`` uint8 bin of every edge in its target.
        fields: ``(N n_k, 1, Hc, Wc)`` oriented fields.
        n_k: bins per image.
        clamp: the stage clamp (px).
    """
    m = rows_c["src"].shape[0]
    P = geo["pad"].shape[1]
    dt = geo["dt_fields"]
    Hc, Wc = dt.shape[-2:]
    flags = torch.empty(3, m, P, device=dt.device, dtype=torch.bool)
    dres = torch.empty(m, P, device=dt.device, dtype=torch.float32)
    _association_kernel[(triton.cdiv(P, _BLOCK), m)](
        src_img["X_s"].contiguous(), src_img.get("src_ok", geo["pad"]), geo["pad"],
        rows_c["src"], rows_c["fld"], bins.contiguous(), rel[0], rel[1], rows_c["k_t"],
        rows_c["c_t"], rows_c["hw_t"], dt, fields.contiguous(), flags[0], flags[1],
        flags[2], dres, P, n_k, Hc, Wc, clamp, HAS_K2=rows_c["has_k2"], BLOCK=_BLOCK,
        enable_fp_fusion=False,
    )  # fmt: skip
    return flags[0], flags[1], flags[2], dres
