"""The Jacobian row kernel: residual, analytic Jacobian, each row's
Gauss-Newton block and the per-edge depth terms.
"""

import torch
import triton
import triton.language as tl

from epo.triton_dev.lm_helpers.system.common import (
    _aspect,
    _columns,
    _common,
    _feat_args,
    _feat_channels,
    _feat_list,
    _k1,
    _k2,
    _list_edges,
    _project,
    _sample_dt,
    _sample_feat,
    _tangent,
    _tile6,
    _tile16,
)


@triton.jit
def _dead_block(  # noqa: PLR0913
    Hb_ptr, gb_ptr, Hx_ptr, Hxx_ptr, gx_ptr, h_ptr, ga_ptr, V_ptr, vown_ptr,
    vdst_ptr, src, r0, r1, blk, nblk, p, mask, P,
    BLOCK_P: tl.constexpr, NEED_LAND: tl.constexpr, EXT: tl.constexpr,
    VW: tl.constexpr,
):  # fmt: skip
    """What :func:`_blocks_kernel` stores for an edge block without a valid
    edge, without the walk: every row's zero partial blocks and, with
    ``NEED_LAND``, zero depth terms (each row's target ``V`` rows, the
    source's ``VW`` own rows, ``h`` and ``g``).
    """
    cols = tl.arange(0, 16)
    z = tl.zeros([BLOCK_P], dtype=tl.float32)
    z16 = tl.zeros([16, 16], dtype=tl.float32)
    for row in range(r0, r1):
        slot = row * nblk + blk
        tl.store(Hb_ptr + slot * 256 + cols[:, None] * 16 + cols[None, :], z16)
        tl.store(gb_ptr + slot * 16 + cols, tl.zeros([16], dtype=tl.float32))
        if EXT:
            r6 = cols[:, None] < 6
            tl.store(
                Hx_ptr + slot * 96 + cols[:, None] * 16 + cols[None, :], z16, mask=r6
            )
            tl.store(
                Hxx_ptr + slot * 36 + cols[:, None] * 6 + cols[None, :], z16,
                mask=r6 & (cols[None, :] < 6),
            )  # fmt: skip
            z6 = tl.zeros([16], dtype=tl.float32)
            tl.store(gx_ptr + slot * 6 + cols, z6, mask=cols < 6)
        if NEED_LAND:
            vd = vdst_ptr + VW * row
            for k in tl.static_range(6):
                tl.store(V_ptr + tl.load(vd + k) * P + p, z, mask=mask)
            if tl.load(vd + 6) >= 0:  # else the own columns hold them
                for k in tl.static_range(6, VW):
                    tl.store(V_ptr + tl.load(vd + k) * P + p, z, mask=mask)
    if NEED_LAND:
        tl.store(h_ptr + src * P + p, z, mask=mask)
        tl.store(ga_ptr + src * P + p, z, mask=mask)
        own = V_ptr + tl.load(vown_ptr + src) * P + p
        for k in tl.static_range(VW):  # 8 own columns, 11 with EXT
            tl.store(own + k * P, z, mask=mask)


@triton.jit
def _blocks_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr, seg_ptr,
    Hb_ptr, gb_ptr, h_ptr, ga_ptr, V_ptr, vown_ptr, vdst_ptr, Hx_ptr, Hxx_ptr, gx_ptr,
    bin_ptr, live_ptr, site_ptr, n_site, maps_ptr, srcf_ptr, ftgt_ptr, fsc_ptr,
    fidx_ptr, fnidx_ptr, K, cutoff, Hf, Wf, P, Hc, Wc, clamp_max, huber_delta,
    min_depth, obuf_ptr, ew_ptr, ph_ptr, pw_ptr,
    BLOCK_P: tl.constexpr, NEED_LAND: tl.constexpr, HAS_K1: tl.constexpr,
    HAS_K2: tl.constexpr, EXT: tl.constexpr, VW: tl.constexpr, HAS_BIN: tl.constexpr,
    KF: tl.constexpr,
    HAS_LIVE: tl.constexpr, SITE: tl.constexpr, FEAT: tl.constexpr, C: tl.constexpr,
    HAS_LIST: tl.constexpr, HAS_EW: tl.constexpr, PHOTO: tl.constexpr, PHOTO_W: tl.constexpr,
):  # fmt: skip
    """Per-row ``J^T W J`` / ``J^T W r`` blocks and the per-edge depth terms.

    Grid ``(ceil(P / BLOCK_P), segments)``: a segment is a run of rows with
    the same source image (``seg_ptr`` holds the run boundaries), and one
    program walks its rows in order over one block of the source's edges.
    The edge block is the fast grid axis, so a source's programs run side by
    side and sample each target's fields together, from L2 (grouped program
    ordering for cache reuse, as in Triton's matmul tutorial, "L2 cache
    optimizations").
    Nothing is accumulated with float atomics, whose order changes from run
    to run, so the result is bit-for-bit repeatable.

    The 16 camera Jacobian columns never leave registers: they are assembled
    into a ``(BLOCK_P, 16)`` tile, contracted with ``tl.dot`` and stored as
    the row's partial block for this edge block in ``Hb[row, block]`` (the
    host sums the blocks). The per-edge depth scale column is written out
    per edge instead, straight into the landmark storage: the source image's
    own eight camera columns (``V`` rows from ``vown``) are shared by all its
    rows and summed over the walk, each row's eight target columns go to
    their own ``V`` rows ``vdst`` (but for a target with the source's camera,
    whose intrinsic columns are summed into the own ones). With
    ``NEED_LAND`` every row of a source
    must be in one segment (rows are sorted by source and groups hold whole
    sources), since the walk overwrites the source's depth terms.

    The geometry is the cost kernel's, in the source-to-target relative pose
    ``(R_ts, t_ts)``: world coordinates never appear.

    With ``EXT`` (the extended layout of ``lm_helpers.layout``) six more
    columns ``[k2_s, cx_s, cy_s, k2_t, cx_t, cy_t]`` are built: a second
    ``(BLOCK_P, 16)`` tile (six used) whose products with the main tile and
    with itself go to ``Hx`` (``6 x 16``) and ``Hxx`` (``6 x 6``), its
    gradient to ``gx``; the 16-column path is untouched. The landmark
    coupling then has 11 columns per image (``V`` rows ``vown + 8..10`` and
    ``vdst[:, 8:11]``, ``VW = 11`` the row stride of ``vdst``).

    With ``HAS_LIVE`` (``live`` as in :func:`_cost_kernel`) a block past the
    source's last valid edge stores its zeros (:func:`_dead_block`) and
    skips the walk.

    With ``FEAT`` the featuremetric term replaces the field's (EPO-LM's
    feature stage; ``pad`` is then the feature points' mask): each edge
    gives the two whitened samples of :func:`_sample_feat`, of unit weight
    (the Tukey weight and ``1 / n_valid`` are inside them), each run through
    the same column chain; their two blocks, gradients and depth terms are
    summed before the store. ``C`` is the maps' channel count.

    With ``HAS_LIST`` (``FEAT`` only) a segment is one row and the edge block
    walks that row's edge list (``fidx (m, K)``, ``fnidx (m,)``; a block
    past it stores zeros). Its source's own depth terms (``h``, ``g`` and
    the ``VW`` own ``V`` columns) are then this row's alone: they go to
    ``obuf (VW + 2, m, K)`` by list slot, and the host sums them over the
    source's rows (:func:`_reduce_lists`, a fixed order).
    """
    blk = tl.program_id(0)
    nblk = tl.num_programs(0)
    cols = tl.arange(0, 16)
    r0 = tl.load(seg_ptr + tl.program_id(1))
    r1 = tl.load(seg_ptr + tl.program_id(1) + 1)
    src = tl.load(src_ptr + r0)
    if HAS_LIST:
        p = _list_edges(fidx_ptr, r0, blk, K, P, BLOCK_P)
    else:
        p = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = p < P
    if HAS_LIST:  # past the list every p is P: only the zero blocks are stored
        if blk * BLOCK_P >= tl.load(fnidx_ptr + r0):
            _dead_block(
                Hb_ptr, gb_ptr, Hx_ptr, Hxx_ptr, gx_ptr, h_ptr, ga_ptr, V_ptr,
                vown_ptr, vdst_ptr, src, r0, r1, blk, nblk, p, mask, P,
                BLOCK_P, False, EXT, VW,
            )  # fmt: skip
            return
    if HAS_LIVE:
        if blk * BLOCK_P >= tl.load(live_ptr + src):
            _dead_block(
                Hb_ptr, gb_ptr, Hx_ptr, Hxx_ptr, gx_ptr, h_ptr, ga_ptr, V_ptr,
                vown_ptr, vdst_ptr, src, r0, r1, blk, nblk, p, mask, P,
                BLOCK_P, NEED_LAND, EXT, VW,
            )  # fmt: skip
            return
    h_acc = tl.zeros([BLOCK_P], dtype=tl.float32)
    ga_acc = tl.zeros([BLOCK_P], dtype=tl.float32)
    o0 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o1 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o2 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o3 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o4 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o5 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o6 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o7 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o8 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o9 = tl.zeros([BLOCK_P], dtype=tl.float32)
    o10 = tl.zeros([BLOCK_P], dtype=tl.float32)
    for row in range(r0, r1):
        tgt = tl.load(tgt_ptr + row)
        alpha_s = tl.load(als_ptr + row)
        alpha_t = tl.load(alt_ptr + row)
        fs = tl.load(ks_ptr + 3 * row) * (1.0 + alpha_s)
        cxs = tl.load(ks_ptr + 3 * row + 1)
        cys = tl.load(ks_ptr + 3 * row + 2)
        ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
        cxt = tl.load(kt_ptr + 3 * row + 1)
        cyt = tl.load(kt_ptr + 3 * row + 2)
        aspt = tl.load(aspt_ptr + row)
        fsy = fs * tl.load(asps_ptr + row)
        fty = ft * aspt
        k1s = tl.load(k1s_ptr + row)
        k1t = tl.load(k1t_ptr + row)
        k2s = tl.load(k2s_ptr + row) if HAS_K2 else 0.0
        k2t = tl.load(k2t_ptr + row) if HAS_K2 else 0.0
        rp = rts_ptr + 9 * row
        r00 = tl.load(rp)
        r01 = tl.load(rp + 1)
        r02 = tl.load(rp + 2)
        r10 = tl.load(rp + 3)
        r11 = tl.load(rp + 4)
        r12 = tl.load(rp + 5)
        r20 = tl.load(rp + 6)
        r21 = tl.load(rp + 7)
        r22 = tl.load(rp + 8)
        (
            valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy, dz, z, r2s,
            xn, yn, st, r2t,
        ) = _project(
            p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
            fs, fsy, cxs, cys, ft, fty, cxt, cyt,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
            tl.load(tts_ptr + 3 * row + 2),
            tl.load(hw_ptr + 2 * row).to(tl.float32),
            tl.load(hw_ptr + 2 * row + 1).to(tl.float32), min_depth, k1s, k1t,
            k2s, k2t, HAS_K2,
        )  # fmt: skip
        if FEAT:
            # Two whitened samples of unit weight; the chain runs on each and
            # the terms are summed (lm_helpers.residuals.lm_row_blocks).
            fok, _, g1x, g1y, res1, g2y, res2 = _sample_feat(
                maps_ptr, srcf_ptr, tl.load(ftgt_ptr + row),
                tl.load(fsc_ptr + 2 * row), tl.load(fsc_ptr + 2 * row + 1),
                cutoff, tl.load(invn_ptr + row), src, p, P, u, v, valid,
                Hf, Wf, C, BLOCK_P,
            )  # fmt: skip
            keep = fok.to(tl.float32)
            (
                c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13,
                c14, c15, dr_dz, e0, e1, e2, e3, e4, e5,
            ) = _columns(
                g1x, g1y, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy,
                dz, xs0, xs1, xs2, r2s, k1s, k2s, alpha_s, alpha_t, cxt, cyt,
                fs, fsy, HAS_K1, HAS_K2, EXT,
            )  # fmt: skip
            (
                d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13,
                d14, d15, dr_dz2, f0, f1, f2, f3, f4, f5,
            ) = _columns(
                g1x * 0.0, g2y, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft,
                Zs, xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22, dx,
                dy, dz, xs0, xs1, xs2, r2s, k1s, k2s, alpha_s, alpha_t, cxt,
                cyt, fs, fsy, HAS_K1, HAS_K2, EXT,
            )  # fmt: skip
            ca = dr_dz * z * keep
            ca2 = dr_dz2 * z * keep
            tile = _tile16(
                c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13,
                c14, c15, BLOCK_P,
            )  # fmt: skip
            tile2 = _tile16(
                d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13,
                d14, d15, BLOCK_P,
            )  # fmt: skip
            acc = tl.dot(tl.trans(tile), tile, allow_tf32=False) + tl.dot(
                tl.trans(tile2), tile2, allow_tf32=False
            )
            gvec = tl.sum(tile * res1[:, None], axis=0) + tl.sum(
                tile2 * res2[:, None], axis=0
            )
            if EXT:
                xt = _tile6(e0, e1, e2, e3, e4, e5, BLOCK_P)
                xt2 = _tile6(f0, f1, f2, f3, f4, f5, BLOCK_P)
                hx = tl.dot(tl.trans(xt), tile, allow_tf32=False) + tl.dot(
                    tl.trans(xt2), tile2, allow_tf32=False
                )
                hxx = tl.dot(tl.trans(xt), xt, allow_tf32=False) + tl.dot(
                    tl.trans(xt2), xt2, allow_tf32=False
                )
                gxv = tl.sum(xt * res1[:, None], axis=0) + tl.sum(
                    xt2 * res2[:, None], axis=0
                )
        else:
            # Residual and its image gradient (gx, gy) = dr/d(u, v) in the DT
            # field.
            if HAS_BIN:
                fld = tgt * KF + tl.load(bin_ptr + row * P + p, mask=valid, other=0).to(
                    tl.int32
                )
            if SITE:  # sub-pixel point-to-tangent residual (lm_helpers.tangent)
                if HAS_BIN:
                    val, gx, gy, zmask = _sample_dt(
                        dt_ptr, fld, u, v, Hc, Wc, valid, True, HAS_BIN
                    )
                else:
                    val, gx, gy, zmask = _sample_dt(
                        dt_ptr, tgt, u, v, Hc, Wc, valid, True, False
                    )
                sh = (
                    tl.load(ph_ptr + row * P + p, mask=valid, other=0.0)
                    if PHOTO
                    else 0.0
                )
                val, gx, gy = _tangent(
                    site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy, clamp_max,
                    sh, zmask,
                )  # fmt: skip
            else:
                if HAS_BIN:
                    val, gx, gy = _sample_dt(
                        dt_ptr, fld, u, v, Hc, Wc, valid, False, HAS_BIN
                    )
                else:
                    val, gx, gy = _sample_dt(
                        dt_ptr, tgt, u, v, Hc, Wc, valid, False, False
                    )
            res = tl.where(valid, val, 0.0)
            # IRLS weight w = rho'(r) / r: 1 in Huber's quadratic zone, delta / r
            # in its linear zone, 0 past the clamp (the cost is flat there, so
            # the edge has no gradient), times 1 / n_valid (EPO's per-row
            # mean). With it, the Gauss-Newton system of the robust cost is
            # sum w J^T J and sum w J^T r.
            w = tl.where(res <= huber_delta, 1.0, huber_delta / tl.maximum(res, 1e-12))
            w = tl.where(valid & (res <= clamp_max), w, 0.0)
            w = w * tl.load(invn_ptr + row)
            if HAS_EW:  # the soft mutual check's per-edge weight
                w = w * tl.load(ew_ptr + src * P + p, mask=valid, other=0.0)
            if PHOTO_W:  # the photometric match's per-lane weight
                w = w * tl.load(pw_ptr + row * P + p, mask=valid, other=0.0)
            keep = valid.to(tl.float32)
            (
                c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13,
                c14, c15, dr_dz, e0, e1, e2, e3, e4, e5,
            ) = _columns(
                gx, gy, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy,
                dz, xs0, xs1, xs2, r2s, k1s, k2s, alpha_s, alpha_t, cxt, cyt,
                fs, fsy, HAS_K1, HAS_K2, EXT,
            )  # fmt: skip
            # dr/da = dr/dz' * dz'/da = dr_dz * z. Each edge has its own scale,
            # so this column goes to the landmark storage, never into the
            # 16x16 block.
            ca = dr_dz * z * keep
            # One tensor-core dot gives this program's share of J^T W J (fp32,
            # no TF32), and a reduction its share of J^T W r.
            tile = _tile16(
                c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13,
                c14, c15, BLOCK_P,
            )  # fmt: skip
            wtile = tile * w[:, None]
            acc = tl.dot(tl.trans(wtile), tile, allow_tf32=False)
            gvec = tl.sum(wtile * res[:, None], axis=0)
            if EXT:
                xt = _tile6(e0, e1, e2, e3, e4, e5, BLOCK_P)
                wxt = xt * w[:, None]
                hx = tl.dot(tl.trans(wxt), tile, allow_tf32=False)
                hxx = tl.dot(tl.trans(wxt), xt, allow_tf32=False)
                gxv = tl.sum(wxt * res[:, None], axis=0)
        slot = row * nblk + blk
        tl.store(Hb_ptr + slot * 256 + cols[:, None] * 16 + cols[None, :], acc)
        tl.store(gb_ptr + slot * 16 + cols, gvec)
        if EXT:
            # tl.dot needs 16-wide operands: the six used rows are stored.
            r6 = cols[:, None] < 6
            tl.store(
                Hx_ptr + slot * 96 + cols[:, None] * 16 + cols[None, :], hx, mask=r6
            )
            tl.store(
                Hxx_ptr + slot * 36 + cols[:, None] * 6 + cols[None, :], hxx,
                mask=r6 & (cols[None, :] < 6),
            )  # fmt: skip
            tl.store(gx_ptr + slot * 6 + cols, gxv, mask=cols < 6)

        if NEED_LAND:
            vd = vdst_ptr + VW * row
            # A target with the source's camera shares its intrinsics: they
            # join the own columns (vdst -1, lm_helpers.rows._landmark_layout).
            vi = tl.load(vd + 6)
            if FEAT:
                # The two samples' depth terms, summed: h = sum ca^2, g_a = sum
                # ca r and the coupling c_k ca with every camera column.
                h_acc += ca * ca + ca2 * ca2
                ga_acc += ca * res1 + ca2 * res2
                o0 += c0 * ca + d0 * ca2
                o1 += c1 * ca + d1 * ca2
                o2 += c2 * ca + d2 * ca2
                o3 += c3 * ca + d3 * ca2
                o4 += c4 * ca + d4 * ca2
                o5 += c5 * ca + d5 * ca2
                o6 += c6 * ca + d6 * ca2
                o7 += c7 * ca + d7 * ca2
                tl.store(V_ptr + tl.load(vd) * P + p, c8 * ca + d8 * ca2, mask=mask)
                tl.store(V_ptr + tl.load(vd + 1) * P + p, c9 * ca + d9 * ca2, mask=mask)
                tl.store(
                    V_ptr + tl.load(vd + 2) * P + p, c10 * ca + d10 * ca2, mask=mask
                )
                tl.store(
                    V_ptr + tl.load(vd + 3) * P + p, c11 * ca + d11 * ca2, mask=mask
                )
                tl.store(
                    V_ptr + tl.load(vd + 4) * P + p, c12 * ca + d12 * ca2, mask=mask
                )
                tl.store(
                    V_ptr + tl.load(vd + 5) * P + p, c13 * ca + d13 * ca2, mask=mask
                )
                if EXT:
                    o8 += e0 * ca + f0 * ca2
                    o9 += e1 * ca + f1 * ca2
                    o10 += e2 * ca + f2 * ca2
                if vi < 0:
                    o6 += c14 * ca + d14 * ca2
                    o7 += c15 * ca + d15 * ca2
                    if EXT:
                        o8 += e3 * ca + f3 * ca2
                        o9 += e4 * ca + f4 * ca2
                        o10 += e5 * ca + f5 * ca2
                else:
                    tl.store(V_ptr + vi * P + p, c14 * ca + d14 * ca2, mask=mask)
                    tl.store(
                        V_ptr + tl.load(vd + 7) * P + p, c15 * ca + d15 * ca2, mask=mask
                    )
                    if EXT:
                        tl.store(
                            V_ptr + tl.load(vd + 8) * P + p,
                            e3 * ca + f3 * ca2,
                            mask=mask,
                        )
                        tl.store(
                            V_ptr + tl.load(vd + 9) * P + p,
                            e4 * ca + f4 * ca2,
                            mask=mask,
                        )
                        tl.store(
                            V_ptr + tl.load(vd + 10) * P + p,
                            e5 * ca + f5 * ca2,
                            mask=mask,
                        )
            else:
                # Per-edge depth terms for the Schur complement (lm_helpers.solve):
                # h = sum w ca^2 (the edge's diagonal), g_a = sum w ca r and the
                # coupling V = sum w ca c_k with every camera column. An edge of the
                # source image appears in all rows of that source, so h, g_a and its
                # own 8 camera columns sum over this loop, in registers. The 8 target
                # columns belong to this row alone: one writer each, a plain store.
                wJa = w * ca
                h_acc += wJa * ca
                ga_acc += wJa * res
                o0 += c0 * wJa
                o1 += c1 * wJa
                o2 += c2 * wJa
                o3 += c3 * wJa
                o4 += c4 * wJa
                o5 += c5 * wJa
                o6 += c6 * wJa
                o7 += c7 * wJa
                tl.store(V_ptr + tl.load(vd) * P + p, c8 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 1) * P + p, c9 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 2) * P + p, c10 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 3) * P + p, c11 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 4) * P + p, c12 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 5) * P + p, c13 * wJa, mask=mask)
                if EXT:
                    o8 += e0 * wJa
                    o9 += e1 * wJa
                    o10 += e2 * wJa
                if vi < 0:
                    o6 += c14 * wJa
                    o7 += c15 * wJa
                    if EXT:
                        o8 += e3 * wJa
                        o9 += e4 * wJa
                        o10 += e5 * wJa
                else:
                    tl.store(V_ptr + vi * P + p, c14 * wJa, mask=mask)
                    tl.store(V_ptr + tl.load(vd + 7) * P + p, c15 * wJa, mask=mask)
                    if EXT:
                        tl.store(V_ptr + tl.load(vd + 8) * P + p, e3 * wJa, mask=mask)
                        tl.store(V_ptr + tl.load(vd + 9) * P + p, e4 * wJa, mask=mask)
                        tl.store(V_ptr + tl.load(vd + 10) * P + p, e5 * wJa, mask=mask)
    if NEED_LAND and HAS_LIST:
        s = blk * BLOCK_P + tl.arange(0, BLOCK_P)
        sk = s < K
        mk = tl.num_programs(1).to(tl.int64) * K  # one component: m x K
        ob = obuf_ptr + r0.to(tl.int64) * K + s
        tl.store(ob, h_acc, mask=sk)
        tl.store(ob + mk, ga_acc, mask=sk)
        tl.store(ob + 2 * mk, o0, mask=sk)
        tl.store(ob + 3 * mk, o1, mask=sk)
        tl.store(ob + 4 * mk, o2, mask=sk)
        tl.store(ob + 5 * mk, o3, mask=sk)
        tl.store(ob + 6 * mk, o4, mask=sk)
        tl.store(ob + 7 * mk, o5, mask=sk)
        tl.store(ob + 8 * mk, o6, mask=sk)
        tl.store(ob + 9 * mk, o7, mask=sk)
        if EXT:
            tl.store(ob + 10 * mk, o8, mask=sk)
            tl.store(ob + 11 * mk, o9, mask=sk)
            tl.store(ob + 12 * mk, o10, mask=sk)
    elif NEED_LAND:
        off = src * P + p
        tl.store(h_ptr + off, h_acc, mask=mask)
        tl.store(ga_ptr + off, ga_acc, mask=mask)
        own = V_ptr + tl.load(vown_ptr + src) * P + p
        tl.store(own + 0 * P, o0, mask=mask)
        tl.store(own + 1 * P, o1, mask=mask)
        tl.store(own + 2 * P, o2, mask=mask)
        tl.store(own + 3 * P, o3, mask=mask)
        tl.store(own + 4 * P, o4, mask=mask)
        tl.store(own + 5 * P, o5, mask=mask)
        tl.store(own + 6 * P, o6, mask=mask)
        tl.store(own + 7 * P, o7, mask=mask)
        if EXT:
            tl.store(own + 8 * P, o8, mask=mask)
            tl.store(own + 9 * P, o9, mask=mask)
            tl.store(own + 10 * P, o10, mask=mask)


def lm_rows_blocks_triton(  # noqa: PLR0913
    edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t, R_ts, t_ts,
    hw_t, dt, inv_n, land=None, vdst=None, clamp_max=10.0, huber_delta=1.0,
    min_depth=1e-3, block_p=None, k1_s=None, k1_t=None, seg=None, k2_s=None,
    k2_t=None, ext=False, asp_s=None, asp_t=None, bins=None, n_fields=1,
    live=None, site=None, feat=None, num_warps=None, ew=None, ph=None, pw=None,
):  # fmt: skip
    """Per-row normal equations, and the per-edge depth terms into ``land``.

    Arguments are those of :func:`lm_rows_cost_triton` plus ``inv_n``
    (``(m,)``, ``1 / n_valid`` from that function), ``seg`` (int32
    ``(n_seg + 1,)``, the boundaries of the runs of rows with the same
    source, from :func:`row_segments`; computed when ``None``. Without
    ``land`` any split works and ``None`` gives one row per program, the
    most parallel) and, when the depth terms are wanted, ``land`` (the
    storage of
    ``lm_helpers.system._new_landmarks``; every row of a source must be in
    these ``m`` rows, as the kernel overwrites the source's ``h``, ``g`` and
    own ``V`` rows) and ``vdst`` (``(m, 8)``, the ``V`` rows of each row's
    target columns; ``(m, 11)`` with ``ext``; ``-1`` from column 6 on: the
    target's intrinsics are the source's own) and ``ext`` (the extended
    layout: ``k2`` and principal-point columns too). ``block_p`` defaults to
    256, or 128 with ``ext``: its second tile and two extra dots spill
    registers at 256 (15x slower pass); at 128 the pass costs 1.4x the base
    layout's. With ``feat`` (the featuremetric term's inputs, as
    :func:`lm_rows_cost_triton`) 64 edges and 8 warps, or 32 edges and 4
    warps with ``ext``: the term holds three ``(BLOCK_P, C)`` accumulators
    and two tiles (facade, 2832 rows x 12288 edges, 8-channel maps: 25 ms a
    pass vs 41 at 128 x 4; with ``ext`` 56 ms vs 53 at 64 x 4, which spills
    54 registers). ``num_warps``: warps per program (``None``: as above).
    With ``feat["list"]`` (the rows' edge lists of
    :func:`lm_helpers.system.edge_lists`) each program walks one row's list,
    and the own depth terms are summed into ``land`` by
    :func:`_reduce_lists` with the list's ``plan`` for these rows; ``land``
    must then be zero where no listed edge lands.

    Returns:
        ``Hb (m, n, n)`` and ``gb (m, n)`` over the camera columns of
        ``lm_helpers.layout`` (``n`` = 16, or 22 with ``ext``); the depth
        terms are written into ``land`` in place.
    """
    m, P = src.shape[0], depth.shape[1]
    dev, dtype = depth.device, torch.float32
    if block_p is None:
        block_p = (32 if ext else 64) if feat is not None else (128 if ext else 256)
    if num_warps is None:
        num_warps = 8 if feat is not None and not ext else 4
    lst = feat.get("list") if feat is not None else None
    if lst is not None:  # one row per program; the lists hold live edges only
        seg, live = torch.arange(m + 1, device=dev, dtype=torch.int32), None
    if seg is None:
        seg = (
            row_segments(src)
            if land is not None
            else torch.arange(m + 1, device=dev, dtype=torch.int32)
        )
    nblk = triton.cdiv(P if lst is None else lst["idx"].shape[1], block_p)
    # One partial block per (row, edge block): every slot has one writer.
    Hb = torch.empty(m, nblk, 16, 16, device=dev, dtype=dtype)
    gb = torch.empty(m, nblk, 16, device=dev, dtype=dtype)
    empty = torch.empty(0, device=dev, dtype=dtype)
    need = land is not None
    if ext:
        Hx = torch.empty(m, nblk, 6, 16, device=dev, dtype=dtype)
        Hxx = torch.empty(m, nblk, 6, 6, device=dev, dtype=dtype)
        gx = torch.empty(m, nblk, 6, device=dev, dtype=dtype)
    else:
        Hx = Hxx = gx = empty
    obuf = empty
    if need and lst is not None:  # each row's own depth terms, by list slot
        obuf = torch.empty(
            (13 if ext else 10), m, lst["idx"].shape[1], device=dev, dtype=dtype
        )
    _blocks_kernel[(nblk, seg.shape[0] - 1)](
        *_common(edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
                 R_ts, t_ts, hw_t, dt),
        _k1(k1_s, alpha_s), _k1(k1_t, alpha_t), *_k2(k2_s, k2_t, alpha_s),
        _aspect(asp_s, alpha_s), _aspect(asp_t, alpha_t), inv_n, seg, Hb, gb,
        land["h"] if need else empty, land["g"] if need else empty,
        land["V"] if need else empty,
        land["vown"] if need else empty.to(torch.long),
        vdst if need else empty.to(torch.long), Hx, Hxx, gx,
        alpha_s if bins is None else bins.contiguous(),
        src if live is None else live,
        alpha_s if site is None else site, 0 if site is None else site.shape[0],
        *_feat_args(feat, alpha_s), P, dt.shape[-2], dt.shape[-1],
        clamp_max, huber_delta, min_depth, obuf,
        alpha_s if ew is None else ew.contiguous(),
        alpha_s if ph is None else ph.contiguous(),
        alpha_s if pw is None else pw.contiguous(), BLOCK_P=block_p, NEED_LAND=need,
        HAS_K1=k1_s is not None, HAS_K2=k2_s is not None, EXT=ext,
        VW=11 if ext else 8,
        HAS_BIN=bins is not None, KF=n_fields, HAS_LIVE=live is not None,
        SITE=site is not None, FEAT=feat is not None, C=_feat_channels(feat),
        HAS_LIST=_feat_list(feat), HAS_EW=ew is not None, PHOTO=ph is not None,
        PHOTO_W=pw is not None,
        num_stages=1,  # the row walk is no GEMM loop: pipelining only costs
        num_warps=num_warps,
    )  # fmt: skip
    if need and lst is not None:
        _reduce_lists(land, lst["plan"], obuf, P)
    Hb, gb = Hb.sum(1), gb.sum(1)  # the edge blocks, in a fixed order
    if not ext:
        return Hb, gb
    Hx, Hxx = Hx.sum(1), Hxx.sum(1)
    H = torch.empty(m, 22, 22, device=dev, dtype=dtype)
    H[:, :16, :16] = Hb
    H[:, 16:, :16] = Hx
    H[:, :16, 16:] = Hx.transpose(1, 2)
    H[:, 16:, 16:] = Hxx
    return H, torch.cat([gb, gx.sum(1)], 1)


def _reduce_lists(land, plan, obuf, P):
    """Sum the rows' own depth terms (``obuf (VW + 2, m, K)`` by list slot:
    ``h``, ``g`` and the ``VW`` own ``V`` columns) over each source's rows
    into ``land``, in the plan's fixed order (float atomics would change the
    sums from run to run; :mod:`lm_helpers.scatter`). ``plan``: ``(gather,
    uniq, counts)``, the listed slots ``row * K + slot`` in key order, the
    distinct keys ``src * P + p`` and their run lengths
    (:func:`lm_helpers.system.edge_lists`).
    """
    gat, uniq, counts = plan
    vals = obuf.view(obuf.shape[0], -1)[:, gat].T.contiguous()
    sums = torch.segment_reduce(vals, "sum", lengths=counts, unsafe=True)
    land["h"].view(-1)[uniq] = sums[:, 0]
    land["g"].view(-1)[uniq] = sums[:, 1]
    base = land["vown"][uniq // P] * P + uniq % P  # V row vown[src] + k
    V = land["V"].view(-1)
    for k in range(obuf.shape[0] - 2):
        V[base + k * P] = sums[:, 2 + k]


def row_segments(src):
    """Boundaries of the runs of equal ``src`` (rows sorted by source).

    Returns int32 ``(n_seg + 1,)``: run ``i`` is rows ``seg[i]:seg[i + 1]``.
    """
    m = src.shape[0]
    cut = torch.nonzero(src[1:] != src[:-1])[:, 0] + 1
    ends = torch.tensor([m], device=src.device, dtype=cut.dtype)
    return torch.cat([cut.new_zeros(1), cut, ends]).to(torch.int32)
