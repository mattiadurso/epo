"""The photometric shift kernel: one pass over all rows computing every lane's
shift ``s*`` of :mod:`lm_helpers.photo` (projection, site, tangent foot point
and the NCC search along the site normal) in registers.

Mirrors :func:`lm_helpers.photo.photo_shifts` (the torch reference): the same
lanes, the same 1-D profiles and parabolic refinement. Float rounding may move
a near-tie of the search; ``tests/test_lm_photo.py`` bounds the disagreement.
"""

import torch
import triton
import triton.language as tl

from epo.triton_dev.lm_helpers.system.common import (
    _aspect,
    _common,
    _k1,
    _k2,
    _project,
    _sample_dt,
    _site_lookup,
)


@triton.jit
def _grey(grey_ptr, tgt, x, y, Hc, Wc, m):
    """Bilinear grey of image ``tgt`` at ``(x, y)``, border-clamped as
    ``lm_helpers.photo._bilinear``.
    """
    x = tl.minimum(tl.maximum(x, 0.0), Wc.to(tl.float32) - 1.001)
    y = tl.minimum(tl.maximum(y, 0.0), Hc.to(tl.float32) - 1.001)
    x0 = tl.floor(x)
    y0 = tl.floor(y)
    wx = x - x0
    wy = y - y0
    i = (tgt * Hc + y0.to(tl.int32)) * Wc + x0.to(tl.int32)
    d00 = tl.load(grey_ptr + i, mask=m, other=0.0)
    d01 = tl.load(grey_ptr + i + 1, mask=m, other=0.0)
    d10 = tl.load(grey_ptr + i + Wc, mask=m, other=0.0)
    d11 = tl.load(grey_ptr + i + Wc + 1, mask=m, other=0.0)
    top = d00 + wx * (d01 - d00)
    bot = d10 + wx * (d11 - d10)
    return top + wy * (bot - top)


@triton.jit
def _lane(  # noqa: PLR0913
    p, mask, row, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, bin_ptr,
    site_ptr, n_site, pok_ptr, P, Hc, Wc, clamp_max, min_depth,
    HAS_K2: tl.constexpr, HAS_BIN: tl.constexpr, KF: tl.constexpr,
):  # fmt: skip
    """The lanes' projection, site and tangent foot point: ``(has, cu, cv, nx,
    ny, mag, tgt)``. ``row`` is one row (the mark pass) or one per lane (the
    search pass); either way every lane computes the same values.
    """
    tgt = tl.load(tgt_ptr + row)
    fs = tl.load(ks_ptr + 3 * row) * (1.0 + tl.load(als_ptr + row))
    cxs = tl.load(ks_ptr + 3 * row + 1)
    cys = tl.load(ks_ptr + 3 * row + 2)
    ft = tl.load(kt_ptr + 3 * row) * (1.0 + tl.load(alt_ptr + row))
    cxt = tl.load(kt_ptr + 3 * row + 1)
    cyt = tl.load(kt_ptr + 3 * row + 2)
    fsy = fs * tl.load(asps_ptr + row)
    fty = ft * tl.load(aspt_ptr + row)
    r = rts_ptr + 9 * row
    valid, u, v, _, _, xs2, _, _, Zs, _, _, _, _, _, _, _, _, _ = _project(
        p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
        fs, fsy, cxs, cys, ft, fty, cxt, cyt,
        tl.load(r), tl.load(r + 1), tl.load(r + 2),
        tl.load(r + 3), tl.load(r + 4), tl.load(r + 5),
        tl.load(r + 6), tl.load(r + 7), tl.load(r + 8),
        tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
        tl.load(tts_ptr + 3 * row + 2),
        tl.load(hw_ptr + 2 * row).to(tl.float32),
        tl.load(hw_ptr + 2 * row + 1).to(tl.float32), min_depth,
        tl.load(k1s_ptr + row), tl.load(k1t_ptr + row),
        tl.load(k2s_ptr + row) if HAS_K2 else 0.0,
        tl.load(k2t_ptr + row) if HAS_K2 else 0.0, HAS_K2,
    )  # fmt: skip
    u = tl.where(valid, u, 0.0)
    v = tl.where(valid, v, 0.0)
    if HAS_BIN:
        fld = tgt * KF + tl.load(bin_ptr + row * P + p, mask=valid, other=0).to(
            tl.int32
        )
        val, gx, gy, zmask = _sample_dt(dt_ptr, fld, u, v, Hc, Wc, valid, True, HAS_BIN)
    else:
        val, gx, gy, zmask = _sample_dt(dt_ptr, tgt, u, v, Hc, Wc, valid, True, False)
    # The site of the point-to-tangent residual (common._site_lookup).
    has, sx, sy, nx, ny, o = _site_lookup(
        site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy, clamp_max, zmask
    )
    pok = tl.load(pok_ptr + src * P + p, mask=mask, other=0).to(tl.int1)
    has = has & pok
    e = nx * (u - sx) + ny * (v - sy) - o
    cu = u - e * nx  # the tangent foot point
    cv = v - e * ny
    mag = tl.minimum(tl.maximum(ft * xs2 / (fs * Zs), 0.5), 2.0)
    return has, cu, cv, nx, ny, mag, tgt


@triton.jit
def _photo_mark_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, bin_ptr,
    site_ptr, n_site, pok_ptr, out_ptr, w_ptr, live_ptr, idx_ptr, cnt_ptr,
    order_ptr, P, Hc, Wc, clamp_max, min_depth,
    BLOCK_P: tl.constexpr, HAS_K2: tl.constexpr, HAS_BIN: tl.constexpr,
    KF: tl.constexpr, WEIGHT: tl.constexpr, HAS_LIVE: tl.constexpr,
    HAS_ORDER: tl.constexpr,
):  # fmt: skip
    """Grid ``(ceil(P / BLOCK_P), rows)``: store the lanes without a site
    (shift 0, weight 1) and append the others' ``p`` to the row's ``idx[row]``
    (``cnt[row]`` counts them) for :func:`_photo_search_kernel`.

    With ``HAS_LIVE``, a block past ``live[src]`` (no valid edge there) has no
    site on any lane.
    """
    blk = tl.program_id(0)
    row = tl.load(order_ptr + tl.program_id(1)) if HAS_ORDER else tl.program_id(1)
    p = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = p < P
    src = tl.load(src_ptr + row)
    if HAS_LIVE:
        if blk * BLOCK_P >= tl.load(live_ptr + src):
            tl.store(out_ptr + row * P + p, tl.zeros([BLOCK_P], tl.float32), mask=mask)
            if WEIGHT:
                tl.store(
                    w_ptr + row * P + p, tl.full([BLOCK_P], 1.0, tl.float32), mask=mask
                )
            return
    has, _, _, _, _, _, _ = _lane(
        p, mask, row, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, tgt_ptr,
        ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
        k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, bin_ptr,
        site_ptr, n_site, pok_ptr, P, Hc, Wc, clamp_max, min_depth,
        HAS_K2, HAS_BIN, KF,
    )  # fmt: skip
    has = has & mask
    rest = mask & ~has
    tl.store(out_ptr + row * P + p, tl.zeros([BLOCK_P], tl.float32), mask=rest)
    if WEIGHT:
        tl.store(w_ptr + row * P + p, tl.full([BLOCK_P], 1.0, tl.float32), mask=rest)
    hi = has.to(tl.int32)
    at = tl.atomic_add(cnt_ptr + row, tl.sum(hi, axis=0)) + tl.cumsum(hi, axis=0) - hi
    tl.store(idx_ptr + row * P + at, p, mask=has)


@triton.jit
def _photo_search_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, bin_ptr,
    site_ptr, n_site, prof_ptr, pok_ptr, grey_ptr, out_ptr, w_ptr, idx_ptr, cnt_ptr,
    order_ptr, P, Hc, Wc, clamp_max, min_depth, search, step, ncc_min, w_floor,
    BLOCK_P: tl.constexpr, T: tl.constexpr, TP: tl.constexpr, NS: tl.constexpr,
    HAS_K2: tl.constexpr, HAS_BIN: tl.constexpr, KF: tl.constexpr,
    WEIGHT: tl.constexpr, W_POW: tl.constexpr, HAS_ORDER: tl.constexpr,
):  # fmt: skip
    """Grid ``(ceil(P / BLOCK_P), rows)``: ``BLOCK_P`` of the row's ``cnt[row]``
    lanes in ``idx[row]``, the NCC search along the site normal and the lanes'
    shift (and weight). Rows stay whole, so the row's camera stays per program.
    """
    blk = tl.program_id(0)
    row = tl.load(order_ptr + tl.program_id(1)) if HAS_ORDER else tl.program_id(1)
    n = tl.load(cnt_ptr + row)
    if blk * BLOCK_P < n:
        q = blk * BLOCK_P + tl.arange(0, BLOCK_P)
        mq = q < n
        p = tl.load(idx_ptr + row * P + q, mask=mq, other=0)
        lane = row * P + p
        src = tl.load(src_ptr + row)
        has, cu, cv, nx, ny, mag, tgt = _lane(
            p, mq, row, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, tgt_ptr,
            ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
            k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, bin_ptr,
            site_ptr, n_site, pok_ptr, P, Hc, Wc, clamp_max, min_depth,
            HAS_K2, HAS_BIN, KF,
        )  # fmt: skip
        # The source profile and its mirror, (BLOCK_P, TP), taps past T masked.
        j = tl.arange(0, TP)
        jm = j < T
        m2 = has[:, None] & jm[None, :]
        lp = (src * P + p)[:, None] * T
        pr = tl.load(prof_ptr + lp + j[None, :], mask=m2, other=0.0)
        prf = tl.load(prof_ptr + lp + (T - 1 - j)[None, :], mask=m2, other=0.0)
        off0 = ((j - (T - 1) // 2).to(tl.float32) * 0.5)[None, :] * mag[:, None]
        best = tl.full([BLOCK_P], -3.0, tl.float32)
        prev = tl.full([BLOCK_P], -3.0, tl.float32)
        sm = tl.zeros([BLOCK_P], dtype=tl.float32)
        sp = tl.zeros([BLOCK_P], dtype=tl.float32)
        kb = tl.zeros([BLOCK_P], dtype=tl.int32)
        for k in tl.static_range(NS):
            off = off0 + (k * step - search)
            g = _grey(grey_ptr, tgt, cu[:, None] + off * nx[:, None],
                      cv[:, None] + off * ny[:, None], Hc, Wc, m2)  # fmt: skip
            mean = tl.sum(tl.where(jm[None, :], g, 0.0), axis=1) / T
            d = tl.where(jm[None, :], g - mean[:, None], 0.0)
            sd = tl.sqrt(tl.sum(d * d, axis=1) / (T - 1))
            qn = d / (sd[:, None] + 1e-6)
            sc = tl.maximum(tl.sum(pr * qn, axis=1) / T, tl.sum(prf * qn, axis=1) / T)
            sp = tl.where(kb + 1 == k, sc, sp)  # the right neighbour of the best so far
            newb = sc > best
            sm = tl.where(newb, prev, sm)
            sp = tl.where(newb, 0.0, sp)
            kb = tl.where(newb, k, kb)
            best = tl.where(newb, sc, best)
            prev = sc
        inner = (kb > 0) & (kb < NS - 1)
        den = sm - 2.0 * best + sp
        neg = inner & (den < 0.0)
        dd = tl.where(neg, 0.5 * (sm - sp) / tl.where(neg, den, -1.0), 0.0)
        dd = tl.minimum(tl.maximum(dd, -0.5), 0.5)
        shift = (kb.to(tl.float32) * step - search) + dd * step
        use = has & inner & (best >= ncc_min)
        tl.store(out_ptr + lane, tl.where(use, shift, 0.0), mask=mq)
        if WEIGHT:  # the lane's cost weight (lm_helpers.photo.photo_shifts)
            pk = tl.maximum(best, 0.0)
            wu = pk * pk if W_POW == 2 else (pk if W_POW == 1 else pk * 0.0 + 1.0)
            w = tl.where(use, wu, tl.where(has, w_floor, 1.0))
            tl.store(w_ptr + lane, w, mask=mq)


def photo_shifts_triton(  # noqa: PLR0913
    edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t, R_ts, t_ts,
    hw_t, dt, prof, pok, grey, site, out, clamp_max, min_depth, cfg,
    k1_s=None, k1_t=None, k2_s=None, k2_t=None, asp_s=None, asp_t=None,
    bins=None, n_fields=1, block_p=64, wout=None, live=None, order=None, **_,
):  # fmt: skip
    """Fill ``out`` (``(m, P)`` float32) with the shift of every lane of the ``m`` rows.

    The row arguments are those of :func:`lm_helpers.system._kernel_args` (the
    row kernels'); ``prof`` ``(N, P, T)`` / ``pok`` ``(N, P)`` the source profiles
    and their mask, ``grey`` ``(N, Hc, Wc)`` the canvas grey, ``site`` the
    tangent maps, ``cfg`` :data:`lm_helpers.photo.PHOTOMETRIC`; ``wout``
    (optional, ``(m, P)``) the lanes' cost weights; ``live`` (optional,
    ``(N,)`` int32) bounds each image's valid edges as in the row kernels.
    """
    from epo.lm_helpers.photo import weight_form

    m, P = src.shape[0], depth.shape[1]
    T = prof.shape[-1]
    w_pow, w_floor = weight_form(cfg["weight"]) if wout is not None else (0, 1.0)
    ns = int(round(2 * cfg["search"] / cfg["step"])) + 1
    assert m * P < 2**31, "lane index overflows int32"
    common = _common(edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
                     R_ts, t_ts, hw_t, dt)  # fmt: skip
    row_args = (
        _k1(k1_s, alpha_s), _k1(k1_t, alpha_t), *_k2(k2_s, k2_t, alpha_s),
        _aspect(asp_s, alpha_s), _aspect(asp_t, alpha_t),
        alpha_s if bins is None else bins.contiguous(),
        site.contiguous(), site.shape[0],
    )  # fmt: skip
    wptr = out if wout is None else wout
    flags = dict(HAS_K2=k2_s is not None, HAS_BIN=bins is not None, KF=n_fields,
                 WEIGHT=wout is not None, HAS_ORDER=order is not None)  # fmt: skip
    ord_ptr = src if order is None else order.contiguous()
    idx = torch.empty(m * P, dtype=torch.int32, device=out.device)
    cnt = torch.zeros(m, dtype=torch.int32, device=out.device)
    with torch.cuda.device(out.device):
        _photo_mark_kernel[(triton.cdiv(P, block_p), m)](
            *common, *row_args, pok.contiguous(), out, wptr,
            src if live is None else live, idx, cnt, ord_ptr,
            P, dt.shape[-2], dt.shape[-1], float(clamp_max), min_depth,
            BLOCK_P=block_p, HAS_LIVE=live is not None, num_warps=4, **flags,
        )  # fmt: skip
        _photo_search_kernel[(triton.cdiv(P, block_p), m)](
            *common, *row_args, prof.contiguous(), pok.contiguous(), grey.contiguous(),
            out, wptr, idx, cnt, ord_ptr,
            P, dt.shape[-2], dt.shape[-1], float(clamp_max), min_depth,
            float(cfg["search"]), float(cfg["step"]), float(cfg["ncc_min"]), float(w_floor),
            BLOCK_P=block_p, T=T, TP=triton.next_power_of_2(T), NS=ns, W_POW=w_pow,
            num_warps=4, **flags,
        )  # fmt: skip
    return out
