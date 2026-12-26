"""The Jacobian row kernel: residual, analytic Jacobian, each row's
Gauss-Newton block and the per-edge depth terms.
"""

import torch
import triton
import triton.language as tl

from epo.triton_dev.lm_helpers.system.common import (
    _aspect,
    _columns,
    _columns_dt_tgt,
    _columns_pose,
    _columns_pose_tgt,
    _common,
    _dr_dz,
    _feat_args,
    _feat_channels,
    _feat_list,
    _k1,
    _k2,
    _lift_source,
    _list_edges,
    _project,
    _project_cached_ray,
    _project_target,
    _ray_args,
    _sample_dt,
    _sample_feat,
    _tangent,
    _tile6,
    _tile10,
    _tile16,
    _tile16_pose,
)


@triton.jit
def _dead_block(  # noqa: PLR0913
    Hb_ptr, gb_ptr, Hx_ptr, Hxx_ptr, gx_ptr, h_ptr, ga_ptr, V_ptr, vown_ptr,
    vdst_ptr, hs_ptr, gs_ptr, vs_ptr, vx_ptr,
    src, r0, r1, blk, nblk, p, mask, P,
    BLOCK_P: tl.constexpr, NEED_LAND: tl.constexpr, EXT: tl.constexpr,
    VW: tl.constexpr, POSE_ONLY: tl.constexpr = False,
    SCALE_ONLY: tl.constexpr = False,
):  # fmt: skip
    """What :func:`_blocks_kernel` stores for an edge block without a valid
    edge, without the walk: every row's zero partial blocks and, with
    ``NEED_LAND``, zero depth terms (each row's target ``V`` rows, the
    source's ``VW`` own rows, ``h`` and ``g``), or zero scale partials with
    ``SCALE_ONLY``.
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
        if SCALE_ONLY:
            tl.store(hs_ptr + slot, 0.0)
            tl.store(gs_ptr + slot, 0.0)
            tl.store(vs_ptr + slot * 16 + cols, tl.zeros([16], dtype=tl.float32))
            if EXT:
                tl.store(
                    vx_ptr + slot * 6 + cols,
                    tl.zeros([16], dtype=tl.float32),
                    mask=cols < 6,
                )
        if NEED_LAND:
            vd = vdst_ptr + VW * row
            for k in tl.static_range(6):
                tl.store(V_ptr + tl.load(vd + k) * P + p, z, mask=mask)
            if not POSE_ONLY:
                if tl.load(vd + 6) >= 0:  # else the own columns hold them
                    for k in tl.static_range(6, VW):
                        tl.store(V_ptr + tl.load(vd + k) * P + p, z, mask=mask)
    if NEED_LAND:
        tl.store(h_ptr + src * P + p, z, mask=mask)
        tl.store(ga_ptr + src * P + p, z, mask=mask)
        own = V_ptr + tl.load(vown_ptr + src) * P + p
        if POSE_ONLY:
            for k in tl.static_range(6):
                tl.store(own + k * P, z, mask=mask)
        else:
            for k in tl.static_range(VW):  # 8 own columns, 11 with EXT
                tl.store(own + k * P, z, mask=mask)


@triton.jit
def _blocks_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr, seg_ptr,
    Hb_ptr, gb_ptr, h_ptr, ga_ptr, V_ptr, vown_ptr, vdst_ptr, Hx_ptr, Hxx_ptr, gx_ptr,
    hs_ptr, gs_ptr, vs_ptr, vx_ptr,
    bin_ptr, live_ptr, site_ptr, n_site, maps_ptr, srcf_ptr, ftgt_ptr, fsc_ptr,
    fidx_ptr, fnidx_ptr, K, fcut_ptr, Hf, Wf, P, Hc, Wc, clamp_max, huber_delta,
    min_depth, obuf_ptr, ew_ptr, ph_ptr, pw_ptr,
    ray_x_ptr, ray_y_ptr, ray_v_ptr, ppt_ptr,
    BLOCK_P: tl.constexpr, NEED_LAND: tl.constexpr, HAS_K1: tl.constexpr,
    HAS_K2: tl.constexpr, EXT: tl.constexpr, VW: tl.constexpr, HAS_BIN: tl.constexpr,
    KF: tl.constexpr,
    HAS_LIVE: tl.constexpr, SITE: tl.constexpr, FEAT: tl.constexpr, C: tl.constexpr,
    HAS_LIST: tl.constexpr, HAS_EW: tl.constexpr, PHOTO: tl.constexpr, PHOTO_W: tl.constexpr,
    POSE_ONLY: tl.constexpr = False, SANITIZE: tl.constexpr = False,
    SCALE_ONLY: tl.constexpr = False, HOIST_SRC: tl.constexpr = False,
    HAS_RAY: tl.constexpr = False, HAS_PPT: tl.constexpr = False,
    ROW_SRC: tl.constexpr = False,  # srcf indexed by row (M, P, C), not image (N, P, C)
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
    if r0 >= r1:
        return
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
                vown_ptr, vdst_ptr, hs_ptr, gs_ptr, vs_ptr, vx_ptr,
                src, r0, r1, blk, nblk, p, mask, P,
                BLOCK_P, False, EXT, VW, POSE_ONLY, SCALE_ONLY,
            )  # fmt: skip
            return
    if HAS_LIVE:
        if blk * BLOCK_P >= tl.load(live_ptr + src):
            _dead_block(
                Hb_ptr, gb_ptr, Hx_ptr, Hxx_ptr, gx_ptr, h_ptr, ga_ptr, V_ptr,
                vown_ptr, vdst_ptr, hs_ptr, gs_ptr, vs_ptr, vx_ptr,
                src, r0, r1, blk, nblk, p, mask, P,
                BLOCK_P, NEED_LAND, EXT, VW, POSE_ONLY, SCALE_ONLY,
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
    if HOIST_SRC and not HAS_LIST:
        if not (FEAT and HAS_RAY and POSE_ONLY):
            alpha_s = tl.load(als_ptr + r0)
            fs = tl.load(ks_ptr + 3 * r0) * (1.0 + alpha_s)
            cxs = tl.load(ks_ptr + 3 * r0 + 1)
            cys = tl.load(ks_ptr + 3 * r0 + 2)
            fsy = fs * tl.load(asps_ptr + r0)
            k1s = tl.load(k1s_ptr + r0)
            k2s = tl.load(k2s_ptr + r0) if HAS_K2 else 0.0
        if FEAT and HAS_RAY:
            base = src.to(tl.int64) * P + p
            dx = tl.load(ray_x_ptr + base, mask=mask, other=0.0)
            dy = tl.load(ray_y_ptr + base, mask=mask, other=0.0)
            src_valid = mask & tl.load(ray_v_ptr + base, mask=mask, other=0).to(tl.int1)
            z = tl.load(depth_ptr + base, mask=mask, other=1.0)
            a = tl.load(a_ptr + base, mask=mask, other=0.0)
            zp = z * (1.0 + a)
            dz = zp > min_depth
            zc = tl.where(dz, zp, min_depth)
            r2s = dx * dx + dy * dy
        else:
            src_valid, dx, dy, zc, dz, z, r2s = _lift_source(
                p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
                fs, fsy, cxs, cys, min_depth, k1s, k2s, HAS_K2,
            )  # fmt: skip
    for row in range(r0, r1):
        tgt = tl.load(tgt_ptr + row)
        if not (HOIST_SRC and not HAS_LIST) and not (FEAT and HAS_RAY and POSE_ONLY):
            alpha_s = tl.load(als_ptr + row)
            fs = tl.load(ks_ptr + 3 * row) * (1.0 + alpha_s)
            cxs = tl.load(ks_ptr + 3 * row + 1)
            cys = tl.load(ks_ptr + 3 * row + 2)
            fsy = fs * tl.load(asps_ptr + row)
            k1s = tl.load(k1s_ptr + row)
            k2s = tl.load(k2s_ptr + row) if HAS_K2 else 0.0
        alpha_t = tl.load(alt_ptr + row)
        ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
        cxt = tl.load(kt_ptr + 3 * row + 1)
        cyt = tl.load(kt_ptr + 3 * row + 2)
        aspt = tl.load(aspt_ptr + row)
        ppt = tl.load(ppt_ptr + row) if (EXT and HAS_PPT) else 1.0
        fty = ft * aspt
        k1t = tl.load(k1t_ptr + row)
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
        if HOIST_SRC and not HAS_LIST:
            (
                valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, xn, yn, st, r2t,
            ) = _project_target(
                src_valid, dx, dy, zc, ft, fty, cxt, cyt,
                r00, r01, r02, r10, r11, r12, r20, r21, r22,
                tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
                tl.load(tts_ptr + 3 * row + 2),
                tl.load(hw_ptr + 2 * row).to(tl.float32),
                tl.load(hw_ptr + 2 * row + 1).to(tl.float32), k1t, k2t, HAS_K2,
            )  # fmt: skip
        elif FEAT and HAS_RAY:
            (
                valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy, dz, z, r2s,
                xn, yn, st, r2t,
            ) = _project_cached_ray(
                p, src, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr, a_ptr, P,
                ft, fty, cxt, cyt,
                r00, r01, r02, r10, r11, r12, r20, r21, r22,
                tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
                tl.load(tts_ptr + 3 * row + 2),
                tl.load(hw_ptr + 2 * row).to(tl.float32),
                tl.load(hw_ptr + 2 * row + 1).to(tl.float32), min_depth,
                k1t, k2t, HAS_K2,
            )  # fmt: skip
        else:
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
                tl.load(fcut_ptr + row), tl.load(invn_ptr + row),
                row if ROW_SRC else src, p, P, u, v, valid, Hf, Wf, C, BLOCK_P,
            )  # fmt: skip
            keep = fok.to(tl.float32)
            if POSE_ONLY:
                # Sample 1 contracted completely before building Sample 2 to
                # reduce peak live Jacobian vectors and register pressure.
                (
                    c0, c1, c2, c3, c4, c5, c8, c9, c10, c11, c12, c13, dr_dz,
                ) = _columns_pose(
                    g1x, g1y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                    xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                    dx, dy, dz, xs0, xs1, xs2, HAS_K2, SANITIZE, False,
                )  # fmt: skip
                tile = _tile16_pose(
                    c0, c1, c2, c3, c4, c5, c8, c9, c10, c11, c12, c13, BLOCK_P
                )
                acc = tl.dot(tl.trans(tile), tile, allow_tf32=False)
                gvec = tl.sum(tile * res1[:, None], axis=0)
                if NEED_LAND:
                    ca = tl.where(keep != 0.0, dr_dz * z, 0.0)
                    h_acc += ca * ca
                    ga_acc += ca * res1
                    o0 += c0 * ca
                    o1 += c1 * ca
                    o2 += c2 * ca
                    o3 += c3 * ca
                    o4 += c4 * ca
                    o5 += c5 * ca
                    t0, t1, t2 = c8 * ca, c9 * ca, c10 * ca
                    t3, t4, t5 = c11 * ca, c12 * ca, c13 * ca
                # Sample 2 (gx == 0, radial cross-term in hx preserved).
                (
                    d0, d1, d2, d3, d4, d5, d8, d9, d10, d11, d12, d13, dr_dz2,
                ) = _columns_pose(
                    0.0, g2y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                    xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                    dx, dy, dz, xs0, xs1, xs2, HAS_K2, SANITIZE, True,
                )  # fmt: skip
                tile = _tile16_pose(
                    d0, d1, d2, d3, d4, d5, d8, d9, d10, d11, d12, d13, BLOCK_P
                )
                acc = acc + tl.dot(tl.trans(tile), tile, allow_tf32=False)
                gvec = gvec + tl.sum(tile * res2[:, None], axis=0)
                if NEED_LAND:
                    ca2 = tl.where(keep != 0.0, dr_dz2 * z, 0.0)
                    h_acc += ca2 * ca2
                    ga_acc += ca2 * res2
                    o0 += d0 * ca2
                    o1 += d1 * ca2
                    o2 += d2 * ca2
                    o3 += d3 * ca2
                    o4 += d4 * ca2
                    o5 += d5 * ca2
                    vd = vdst_ptr + VW * row
                    tl.store(V_ptr + tl.load(vd) * P + p, t0 + d8 * ca2, mask=mask)
                    tl.store(V_ptr + tl.load(vd + 1) * P + p, t1 + d9 * ca2, mask=mask)
                    tl.store(V_ptr + tl.load(vd + 2) * P + p, t2 + d10 * ca2, mask=mask)
                    tl.store(V_ptr + tl.load(vd + 3) * P + p, t3 + d11 * ca2, mask=mask)
                    tl.store(V_ptr + tl.load(vd + 4) * P + p, t4 + d12 * ca2, mask=mask)
                    tl.store(V_ptr + tl.load(vd + 5) * P + p, t5 + d13 * ca2, mask=mask)
            else:
                (
                    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13,
                    c14, c15, dr_dz, e0, e1, e2, e3, e4, e5,
                ) = _columns(
                    g1x, g1y, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                    xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy,
                    dz, xs0, xs1, xs2, r2s, k1s, k2s, alpha_s, alpha_t, cxt, cyt,
                    fs, fsy, HAS_K1, HAS_K2, EXT, ppt,
                )  # fmt: skip
                (
                    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13,
                    d14, d15, dr_dz2, f0, f1, f2, f3, f4, f5,
                ) = _columns(
                    g1x * 0.0, g2y, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft,
                    Zs, xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22, dx,
                    dy, dz, xs0, xs1, xs2, r2s, k1s, k2s, alpha_s, alpha_t, cxt,
                    cyt, fs, fsy, HAS_K1, HAS_K2, EXT, ppt,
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
            if PHOTO_W:  # per-lane cost weight (photometric or visibility)
                w = w * tl.load(
                    pw_ptr + row.to(tl.int64) * P + p, mask=valid, other=0.0
                )
            keep = valid.to(tl.float32)
            if POSE_ONLY:
                (
                    c0, c1, c2, c3, c4, c5, c8, c9, c10, c11, c12, c13, dr_dz,
                ) = _columns_pose(
                    gx, gy, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                    xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                    dx, dy, dz, xs0, xs1, xs2, HAS_K2, SANITIZE, False,
                )  # fmt: skip
                ca = tl.where(keep != 0.0, dr_dz * z, 0.0)
                tile = _tile16_pose(
                    c0, c1, c2, c3, c4, c5, c8, c9, c10, c11, c12, c13, BLOCK_P
                )
                wtile = tile * w[:, None]
                acc = tl.dot(tl.trans(wtile), tile, allow_tf32=False)
                gvec = tl.sum(wtile * res[:, None], axis=0)
            else:
                (
                    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13,
                    c14, c15, dr_dz, e0, e1, e2, e3, e4, e5,
                ) = _columns(
                    gx, gy, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                    xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy,
                    dz, xs0, xs1, xs2, r2s, k1s, k2s, alpha_s, alpha_t, cxt, cyt,
                    fs, fsy, HAS_K1, HAS_K2, EXT, ppt,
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

        if SCALE_ONLY and not FEAT:
            # Per-lens scale mode: reduce edge-depth diagonal, gradient, and
            # camera-scale coupling over the edge block without writing V.
            wca = w * ca
            tl.store(hs_ptr + slot, tl.sum(wca * ca, axis=0))
            tl.store(gs_ptr + slot, tl.sum(wca * res, axis=0))
            tl.store(vs_ptr + slot * 16 + cols, tl.sum(tile * wca[:, None], axis=0))
            if EXT:
                tl.store(
                    vx_ptr + slot * 6 + cols,
                    tl.sum(xt * wca[:, None], axis=0),
                    mask=cols < 6,
                )

        if NEED_LAND and not (FEAT and POSE_ONLY):
            vd = vdst_ptr + VW * row
            if FEAT:
                vi = tl.load(vd + 6)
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
                tl.store(V_ptr + tl.load(vd) * P + p, c8 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 1) * P + p, c9 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 2) * P + p, c10 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 3) * P + p, c11 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 4) * P + p, c12 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 5) * P + p, c13 * wJa, mask=mask)
                if not POSE_ONLY:
                    vi = tl.load(vd + 6)
                    o6 += c6 * wJa
                    o7 += c7 * wJa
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
                            tl.store(
                                V_ptr + tl.load(vd + 8) * P + p, e3 * wJa, mask=mask
                            )
                            tl.store(
                                V_ptr + tl.load(vd + 9) * P + p, e4 * wJa, mask=mask
                            )
                            tl.store(
                                V_ptr + tl.load(vd + 10) * P + p, e5 * wJa, mask=mask
                            )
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
        if not POSE_ONLY:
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
        if not POSE_ONLY:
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
    pose_only=False, scale_only=False, hoist_src=None, pp_scale_t=None,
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
    eff_ext = ext and not pose_only
    eff_scale = bool(scale_only and land is None and feat is None)
    feat_c = _feat_channels(feat)
    if block_p is None:
        if feat is not None:
            if pose_only:
                block_p = 128 if feat_c <= 8 else 64
            else:
                block_p = 32 if eff_ext else 64
        else:
            block_p = 128 if ext else 256
    if num_warps is None:
        num_warps = 4 if pose_only else (8 if feat is not None and not eff_ext else 4)
    lst = feat.get("list") if feat is not None else None
    if lst is not None:  # one row per program; the lists hold live edges only
        seg, live = torch.arange(m + 1, device=dev, dtype=torch.int32), None
    if seg is None:
        seg = (
            row_segments(src)
            if land is not None
            else torch.arange(m + 1, device=dev, dtype=torch.int32)
        )
    if lst is not None and "idx" not in lst:
        raise ValueError(
            "csr_only edge list lacks 'idx'/'plans'; supported only with full-slice "
            "CSR cost/pose_only kernels (partials=False)"
        )
    nblk = triton.cdiv(P if lst is None else lst["idx"].shape[1], block_p)
    # One partial block per (row, edge block): every slot has one writer.
    Hb = torch.empty(m, nblk, 16, 16, device=dev, dtype=dtype)
    gb = torch.empty(m, nblk, 16, device=dev, dtype=dtype)
    empty = torch.empty(0, device=dev, dtype=dtype)
    need = land is not None
    if eff_ext:
        Hx = torch.empty(m, nblk, 6, 16, device=dev, dtype=dtype)
        Hxx = torch.empty(m, nblk, 6, 6, device=dev, dtype=dtype)
        gx = torch.empty(m, nblk, 6, device=dev, dtype=dtype)
    else:
        Hx = Hxx = gx = empty
    if eff_scale:
        hs = torch.empty(m, nblk, device=dev, dtype=dtype)
        gs = torch.empty(m, nblk, device=dev, dtype=dtype)
        vs = torch.empty(m, nblk, 16, device=dev, dtype=dtype)
        vx = torch.empty(m, nblk, 6, device=dev, dtype=dtype) if eff_ext else empty
    else:
        hs = gs = vs = vx = empty
    obuf = empty
    if need and lst is not None:  # each row's own depth terms, by list slot
        obuf_c = 8 if pose_only else (13 if eff_ext else 10)
        obuf = torch.empty(obuf_c, m, lst["idx"].shape[1], device=dev, dtype=dtype)
    sanitize = ext or (k1_s is not None) or (k2_s is not None)
    if hoist_src is None:
        # Hoist source lifting whenever register pressure stays favorable
        # (all non-landmark, EXT, and FEAT modes; non-EXT DT landmarks stays
        # unhoisted to avoid spills). Independent of segment row count so
        # _TRITON_PRIMED covers every chunk without late recompiles.
        hoist = bool(lst is None and (not need or eff_ext or feat is not None))
    else:
        hoist = bool(hoist_src and lst is None)
    common = _common(
        edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
        R_ts, t_ts, hw_t, dt,
    )  # fmt: skip
    rx, ry, rv, has_ray = _ray_args(feat, common[0], common[3])
    ppt_arg = alpha_s if pp_scale_t is None else pp_scale_t.to(dtype).contiguous()
    with torch.cuda.device(dev):
        _blocks_kernel[(nblk, seg.shape[0] - 1)](
            *common,
            _k1(k1_s, alpha_s), _k1(k1_t, alpha_t), *_k2(k2_s, k2_t, alpha_s),
            _aspect(asp_s, alpha_s), _aspect(asp_t, alpha_t), inv_n, seg, Hb, gb,
            land["h"] if need else empty, land["g"] if need else empty,
            land["V"] if need else empty,
            land["vown"] if need else empty.to(torch.long),
            vdst if need else empty.to(torch.long), Hx, Hxx, gx,
            hs, gs, vs, vx,
            alpha_s if bins is None else bins.contiguous(),
            src if live is None else live,
            alpha_s if site is None else site, 0 if site is None else site.shape[0],
            *_feat_args(feat, alpha_s), P, dt.shape[-2], dt.shape[-1],
            clamp_max, huber_delta, min_depth, obuf,
            alpha_s if ew is None else ew.contiguous(),
            alpha_s if ph is None else ph.contiguous(),
            alpha_s if pw is None else pw.contiguous(),
            rx, ry, rv, ppt_arg, BLOCK_P=block_p, NEED_LAND=need,
            HAS_K1=k1_s is not None, HAS_K2=k2_s is not None, EXT=eff_ext,
            VW=11 if ext else 8,
            HAS_BIN=bins is not None, KF=n_fields, HAS_LIVE=live is not None,
            SITE=site is not None, FEAT=feat is not None, C=_feat_channels(feat),
            HAS_LIST=_feat_list(feat), HAS_EW=ew is not None, PHOTO=ph is not None,
            PHOTO_W=pw is not None, POSE_ONLY=pose_only, SANITIZE=sanitize,
            SCALE_ONLY=eff_scale, HOIST_SRC=hoist, HAS_RAY=has_ray,
            HAS_PPT=pp_scale_t is not None,
            ROW_SRC=bool(feat is not None and feat.get("row_src", False)),
            num_stages=1,  # the row walk is no GEMM loop: pipelining only costs
            num_warps=num_warps,
        )  # fmt: skip
    if need and lst is not None:
        _reduce_lists(land, lst["plan"], obuf, P)
    Hb, gb = Hb.sum(1), gb.sum(1)  # the edge blocks, in a fixed order
    scale_out = None
    if eff_scale:
        vs_r = torch.cat([vs.sum(1), vx.sum(1)], 1) if eff_ext else vs.sum(1)
        scale_out = (hs.sum(1), gs.sum(1), vs_r)
    if not eff_ext:
        return (Hb, gb, scale_out) if eff_scale else (Hb, gb)
    Hx, Hxx = Hx.sum(1), Hxx.sum(1)
    H = torch.empty(m, 22, 22, device=dev, dtype=dtype)
    H[:, :16, :16] = Hb
    H[:, 16:, :16] = Hx
    H[:, :16, 16:] = Hx.transpose(1, 2)
    H[:, 16:, 16:] = Hxx
    g_out = torch.cat([gb, gx.sum(1)], 1)
    return (H, g_out, scale_out) if eff_scale else (H, g_out)


@triton.jit
def _depth_only_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr, seg_ptr,
    h_ptr, ga_ptr, bin_ptr, live_ptr, site_ptr, n_site,
    P, Hc, Wc, clamp_max, huber_delta, min_depth,
    ew_ptr, ph_ptr, pw_ptr,
    BLOCK_P: tl.constexpr, HAS_K1: tl.constexpr, HAS_K2: tl.constexpr,
    EXT: tl.constexpr, HAS_BIN: tl.constexpr, KF: tl.constexpr,
    HAS_LIVE: tl.constexpr, SITE: tl.constexpr, HAS_EW: tl.constexpr,
    PHOTO: tl.constexpr, PHOTO_W: tl.constexpr,
):  # fmt: skip
    """Per-edge depth normal-equation diagonal ``h`` and gradient ``ga`` only.

    Used by :meth:`EPOLM._refit_depth` (cameras frozen): avoids all camera
    columns, ``tl.dot``, ``Hb/gb`` partial buffers, and ``V`` writes.
    """
    blk = tl.program_id(0)
    r0 = tl.load(seg_ptr + tl.program_id(1))
    r1 = tl.load(seg_ptr + tl.program_id(1) + 1)
    if r0 >= r1:
        return
    src = tl.load(src_ptr + r0)
    p = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = p < P
    if HAS_LIVE:
        if blk * BLOCK_P >= tl.load(live_ptr + src):
            z = tl.zeros([BLOCK_P], dtype=tl.float32)
            tl.store(h_ptr + src * P + p, z, mask=mask)
            tl.store(ga_ptr + src * P + p, z, mask=mask)
            return
    h_acc = tl.zeros([BLOCK_P], dtype=tl.float32)
    ga_acc = tl.zeros([BLOCK_P], dtype=tl.float32)
    # Source edges and undistorted rays are invariant across all rows of src.
    alpha_s = tl.load(als_ptr + r0)
    fs = tl.load(ks_ptr + 3 * r0) * (1.0 + alpha_s)
    cxs = tl.load(ks_ptr + 3 * r0 + 1)
    cys = tl.load(ks_ptr + 3 * r0 + 2)
    fsy = fs * tl.load(asps_ptr + r0)
    k1s = tl.load(k1s_ptr + r0)
    k2s = tl.load(k2s_ptr + r0) if HAS_K2 else 0.0
    src_valid, dx, dy, zc, dz, z, _ = _lift_source(
        p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
        fs, fsy, cxs, cys, min_depth, k1s, k2s, HAS_K2,
    )  # fmt: skip
    for row in range(r0, r1):
        tgt = tl.load(tgt_ptr + row)
        alpha_t = tl.load(alt_ptr + row)
        ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
        cxt = tl.load(kt_ptr + 3 * row + 1)
        cyt = tl.load(kt_ptr + 3 * row + 2)
        aspt = tl.load(aspt_ptr + row)
        fty = ft * aspt
        k1t = tl.load(k1t_ptr + row)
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
            valid, u, v, _, _, _, xt0, xt1, Zs, xn, yn, st, r2t,
        ) = _project_target(
            src_valid, dx, dy, zc, ft, fty, cxt, cyt,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
            tl.load(tts_ptr + 3 * row + 2),
            tl.load(hw_ptr + 2 * row).to(tl.float32),
            tl.load(hw_ptr + 2 * row + 1).to(tl.float32), k1t, k2t, HAS_K2,
        )  # fmt: skip
        if HAS_BIN:
            fld = tgt * KF + tl.load(bin_ptr + row * P + p, mask=valid, other=0).to(
                tl.int32
            )
        if SITE:
            if HAS_BIN:
                val, gx, gy, zmask = _sample_dt(
                    dt_ptr, fld, u, v, Hc, Wc, valid, True, HAS_BIN
                )
            else:
                val, gx, gy, zmask = _sample_dt(
                    dt_ptr, tgt, u, v, Hc, Wc, valid, True, False
                )
            sh = tl.load(ph_ptr + row * P + p, mask=valid, other=0.0) if PHOTO else 0.0
            val, gx, gy = _tangent(
                site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy,
                clamp_max, sh, zmask,
            )  # fmt: skip
        else:
            if HAS_BIN:
                val, gx, gy = _sample_dt(
                    dt_ptr, fld, u, v, Hc, Wc, valid, False, HAS_BIN
                )
            else:
                val, gx, gy = _sample_dt(dt_ptr, tgt, u, v, Hc, Wc, valid, False, False)
        res = tl.where(valid, val, 0.0)
        w = tl.where(res <= huber_delta, 1.0, huber_delta / tl.maximum(res, 1e-12))
        w = tl.where(valid & (res <= clamp_max), w, 0.0)
        w = w * tl.load(invn_ptr + row)
        if HAS_EW:
            w = w * tl.load(ew_ptr + src * P + p, mask=valid, other=0.0)
        if PHOTO_W:
            w = w * tl.load(pw_ptr + row.to(tl.int64) * P + p, mask=valid, other=0.0)
        keep = valid.to(tl.float32)
        dr_dz = _dr_dz(
            gx, gy, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
            r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz,
            HAS_K1, HAS_K2, EXT,
        )  # fmt: skip
        ca = dr_dz * z * keep
        wca = w * ca
        h_acc += wca * ca
        ga_acc += wca * res
    tl.store(h_ptr + src * P + p, h_acc, mask=mask)
    tl.store(ga_ptr + src * P + p, ga_acc, mask=mask)


def lm_rows_depth_only_triton(  # noqa: PLR0913
    edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t, R_ts, t_ts,
    hw_t, dt, inv_n, land, clamp_max=10.0, huber_delta=1.0, min_depth=1e-3,
    k1_s=None, k1_t=None, seg=None, k2_s=None, k2_t=None, ext=False,
    asp_s=None, asp_t=None, bins=None, n_fields=1, live=None, site=None,
    ew=None, ph=None, pw=None, block_p=None,
):  # fmt: skip
    """Fill ``land['h']`` and ``land['g']`` in place (cameras frozen)."""
    P = depth.shape[1]
    if block_p is None:
        block_p = 128 if ext else 256
    if seg is None:
        seg = row_segments(src)
    nblk = triton.cdiv(P, block_p)
    with torch.cuda.device(depth.device):
        _depth_only_kernel[(nblk, seg.shape[0] - 1)](
            *_common(edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
                     R_ts, t_ts, hw_t, dt),
            _k1(k1_s, alpha_s), _k1(k1_t, alpha_t), *_k2(k2_s, k2_t, alpha_s),
            _aspect(asp_s, alpha_s), _aspect(asp_t, alpha_t), inv_n, seg,
            land["h"], land["g"],
            alpha_s if bins is None else bins.contiguous(),
            src if live is None else live,
            alpha_s if site is None else site, 0 if site is None else site.shape[0],
            P, dt.shape[-2], dt.shape[-1], clamp_max, huber_delta, min_depth,
            alpha_s if ew is None else ew.contiguous(),
            alpha_s if ph is None else ph.contiguous(),
            alpha_s if pw is None else pw.contiguous(),
            BLOCK_P=block_p, HAS_K1=k1_s is not None, HAS_K2=k2_s is not None,
            EXT=ext, HAS_BIN=bins is not None, KF=n_fields,
            HAS_LIVE=live is not None, SITE=site is not None,
            HAS_EW=ew is not None, PHOTO=ph is not None, PHOTO_W=pw is not None,
            num_stages=1, num_warps=4,
        )  # fmt: skip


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


_SYM6_IDX_CACHE = {}
_SYM6_FLAT = (
    0, 1, 2, 3, 4, 5,
    1, 6, 7, 8, 9, 10,
    2, 7, 11, 12, 13, 14,
    3, 8, 12, 15, 16, 17,
    4, 9, 13, 16, 18, 19,
    5, 10, 14, 17, 19, 20,
)  # fmt: skip


def _unpack_sym6(s32):
    """Unpack ``(m, 32)`` R5 sym-upper+grad rows into ``(H_tt (m, 6, 6), g_t (m, 6))``."""
    dev = s32.device
    idx = _SYM6_IDX_CACHE.get(dev)
    if idx is None:
        idx = torch.tensor(_SYM6_FLAT, device=dev, dtype=torch.long)
        _SYM6_IDX_CACHE[dev] = idx
    return s32[:, idx].view(-1, 6, 6), s32[:, 21:27]


@triton.jit
def _contract_sym6(c0, c1, c2, c3, c4, c5, r):
    """21 upper-triangle ``J^T J`` entries + 6 ``J^T r`` entries in pure FP32 FMA.

    Avoids ``tl.dot``'s 16x16 zero-padded tile and shared-memory footprint
    (16-512 B smem, 0 spills across SM75-SM120).
    """
    h00 = tl.sum(c0 * c0, axis=0)
    h01 = tl.sum(c0 * c1, axis=0)
    h02 = tl.sum(c0 * c2, axis=0)
    h03 = tl.sum(c0 * c3, axis=0)
    h04 = tl.sum(c0 * c4, axis=0)
    h05 = tl.sum(c0 * c5, axis=0)
    h11 = tl.sum(c1 * c1, axis=0)
    h12 = tl.sum(c1 * c2, axis=0)
    h13 = tl.sum(c1 * c3, axis=0)
    h14 = tl.sum(c1 * c4, axis=0)
    h15 = tl.sum(c1 * c5, axis=0)
    h22 = tl.sum(c2 * c2, axis=0)
    h23 = tl.sum(c2 * c3, axis=0)
    h24 = tl.sum(c2 * c4, axis=0)
    h25 = tl.sum(c2 * c5, axis=0)
    h33 = tl.sum(c3 * c3, axis=0)
    h34 = tl.sum(c3 * c4, axis=0)
    h35 = tl.sum(c3 * c5, axis=0)
    h44 = tl.sum(c4 * c4, axis=0)
    h45 = tl.sum(c4 * c5, axis=0)
    h55 = tl.sum(c5 * c5, axis=0)
    g0 = tl.sum(c0 * r, axis=0)
    g1 = tl.sum(c1 * r, axis=0)
    g2 = tl.sum(c2 * r, axis=0)
    g3 = tl.sum(c3 * r, axis=0)
    g4 = tl.sum(c4 * r, axis=0)
    g5 = tl.sum(c5 * r, axis=0)
    return (
        h00, h01, h02, h03, h04, h05,
        h11, h12, h13, h14, h15,
        h22, h23, h24, h25,
        h33, h34, h35,
        h44, h45,
        h55,
        g0, g1, g2, g3, g4, g5,
    )  # fmt: skip


@triton.jit
def _store_sym6_pair(  # noqa: PLR0913
    out32_ptr, slot,
    a00, a01, a02, a03, a04, a05, a11, a12, a13, a14, a15,
    a22, a23, a24, a25, a33, a34, a35, a44, a45, a55,
    g0, g1, g2, g3, g4, g5,
    b00, b01, b02, b03, b04, b05, b11, b12, b13, b14, b15,
    b22, b23, b24, b25, b33, b34, b35, b44, b45, b55,
    q0, q1, q2, q3, q4, q5,
):  # fmt: skip
    """Store summed 2-sample R5 27-float partial block into 32-float slot."""
    base = out32_ptr + slot * 32
    tl.store(base + 0, a00 + b00)
    tl.store(base + 1, a01 + b01)
    tl.store(base + 2, a02 + b02)
    tl.store(base + 3, a03 + b03)
    tl.store(base + 4, a04 + b04)
    tl.store(base + 5, a05 + b05)
    tl.store(base + 6, a11 + b11)
    tl.store(base + 7, a12 + b12)
    tl.store(base + 8, a13 + b13)
    tl.store(base + 9, a14 + b14)
    tl.store(base + 10, a15 + b15)
    tl.store(base + 11, a22 + b22)
    tl.store(base + 12, a23 + b23)
    tl.store(base + 13, a24 + b24)
    tl.store(base + 14, a25 + b25)
    tl.store(base + 15, a33 + b33)
    tl.store(base + 16, a34 + b34)
    tl.store(base + 17, a35 + b35)
    tl.store(base + 18, a44 + b44)
    tl.store(base + 19, a45 + b45)
    tl.store(base + 20, a55 + b55)
    tl.store(base + 21, g0 + q0)
    tl.store(base + 22, g1 + q1)
    tl.store(base + 23, g2 + q2)
    tl.store(base + 24, g3 + q3)
    tl.store(base + 25, g4 + q4)
    tl.store(base + 26, g5 + q5)


@triton.jit(do_not_specialize=("K", "Hf", "Wf", "P", "M_stride"))
def _blocks_feat_pose_tgt_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr, order_ptr,
    Hb_ptr, gb_ptr, hp_ptr, gp_ptr, V_ptr, vdst_ptr,
    live_ptr, maps_ptr, srcf_ptr, ftgt_ptr, fsc_ptr,
    fidx_ptr, fnidx_ptr, K, fcut_ptr, Hf, Wf, P, min_depth,
    ray_x_ptr, ray_y_ptr, ray_v_ptr,
    hbuf_ptr, M_stride,
    BLOCK_P: tl.constexpr, NEED_LAND: tl.constexpr, HAS_K2: tl.constexpr,
    HAS_LIVE: tl.constexpr, C: tl.constexpr, VW: tl.constexpr,
    SANITIZE: tl.constexpr, HAS_RAY: tl.constexpr = False,
    READ_H: tl.constexpr = False, USE_R5: tl.constexpr = False,
    ROW_SRC: tl.constexpr = False,
):  # fmt: skip
    """Target-major featuremetric pose-only Jacobian kernel with SE(3) adjoint.

    Launches one row per program in target-major ``order_ptr[pid_1]`` order so
    resident programs share one target image's feature map in L2. Builds only
    the 6 target-pose columns (``_columns_pose_tgt``) per whitened sample,
    writing compact R5 32-float sym-upper+grad partials (``USE_R5=True`` at
    ``BLOCK_P=128``) or ``(6, 6)`` / ``(6,)`` partials (``USE_R5=False``), plus
    (with ``NEED_LAND``) the 6 target-pose ``V`` rows and ``(hp, gp)`` partials.
    """
    blk = tl.program_id(0)
    nblk = tl.num_programs(0)
    cslot = tl.program_id(1)
    row = tl.load(order_ptr + cslot)
    cols = tl.arange(0, 16)
    r6 = cols[:, None] < 6
    c6m = cols[None, :] < 6
    src = tl.load(src_ptr + row)
    p = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = p < P
    ftgt = tl.load(ftgt_ptr + row)
    dead = ftgt < 0
    if HAS_LIVE:
        dead = dead | (blk * BLOCK_P >= tl.load(live_ptr + src))
    if dead:
        slot = cslot.to(tl.int64) * nblk + blk
        if USE_R5:
            tl.store(
                Hb_ptr + slot * 32 + tl.arange(0, 32),
                tl.zeros([32], dtype=tl.float32),
            )
        else:
            tl.store(
                Hb_ptr + slot * 36 + cols[:, None] * 6 + cols[None, :],
                tl.zeros([16, 16], dtype=tl.float32),
                mask=r6 & c6m,
            )
            tl.store(
                gb_ptr + slot * 6 + cols,
                tl.zeros([16], dtype=tl.float32),
                mask=cols < 6,
            )
        if NEED_LAND:
            z = tl.zeros([BLOCK_P], dtype=tl.float32)
            off = cslot.to(tl.int64) * P + p
            tl.store(hp_ptr + off, z, mask=mask)
            tl.store(gp_ptr + off, z, mask=mask)
            vd = vdst_ptr + VW * row.to(tl.int64)
            for k in tl.static_range(6):
                tl.store(V_ptr + tl.load(vd + k) * P + p, z, mask=mask)
        return

    alpha_t = tl.load(alt_ptr + row)
    ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
    cxt = tl.load(kt_ptr + 3 * row + 1)
    cyt = tl.load(kt_ptr + 3 * row + 2)
    aspt = tl.load(aspt_ptr + row)
    fty = ft * aspt
    k1t = tl.load(k1t_ptr + row)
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
    if HAS_RAY:
        (
            valid, u, v, _, _, _, xt0, xt1, Zs, dx, dy, dz, z, _,
            xn, yn, st, r2t,
        ) = _project_cached_ray(
            p, src, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr, a_ptr, P,
            ft, fty, cxt, cyt,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
            tl.load(tts_ptr + 3 * row + 2),
            tl.load(hw_ptr + 2 * row).to(tl.float32),
            tl.load(hw_ptr + 2 * row + 1).to(tl.float32),
            min_depth, k1t, k2t, HAS_K2,
        )  # fmt: skip
    else:
        alpha_s = tl.load(als_ptr + row)
        fs = tl.load(ks_ptr + 3 * row) * (1.0 + alpha_s)
        cxs = tl.load(ks_ptr + 3 * row + 1)
        cys = tl.load(ks_ptr + 3 * row + 2)
        fsy = fs * tl.load(asps_ptr + row)
        k1s = tl.load(k1s_ptr + row)
        k2s = tl.load(k2s_ptr + row) if HAS_K2 else 0.0
        (
            valid, u, v, _, _, _, xt0, xt1, Zs, dx, dy, dz, z, _,
            xn, yn, st, r2t,
        ) = _project(
            p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
            fs, fsy, cxs, cys, ft, fty, cxt, cyt,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
            tl.load(tts_ptr + 3 * row + 2),
            tl.load(hw_ptr + 2 * row).to(tl.float32),
            tl.load(hw_ptr + 2 * row + 1).to(tl.float32),
            min_depth, k1s, k1t, k2s, k2t, HAS_K2,
        )  # fmt: skip
    if READ_H:
        s_inv = tl.sqrt_rn(tl.load(invn_ptr + row))
        h0 = row.to(tl.int64) * P + p
        h1 = h0 + M_stride
        h2 = h1 + M_stride
        h3 = h2 + M_stride
        h4 = h3 + M_stride
        rmask = mask & valid
        g1x = tl.load(hbuf_ptr + h0, mask=rmask, other=0.0).to(tl.float32) * s_inv
        g1y = tl.load(hbuf_ptr + h1, mask=rmask, other=0.0).to(tl.float32) * s_inv
        res1 = tl.load(hbuf_ptr + h2, mask=rmask, other=0.0).to(tl.float32) * s_inv
        g2y = tl.load(hbuf_ptr + h3, mask=rmask, other=0.0).to(tl.float32) * s_inv
        res2 = tl.load(hbuf_ptr + h4, mask=rmask, other=0.0).to(tl.float32) * s_inv
        keep = valid.to(tl.float32)
    else:
        fok, _, g1x, g1y, res1, g2y, res2 = _sample_feat(
            maps_ptr, srcf_ptr, ftgt,
            tl.load(fsc_ptr + 2 * row), tl.load(fsc_ptr + 2 * row + 1),
            tl.load(fcut_ptr + row), tl.load(invn_ptr + row),
            row if ROW_SRC else src, p, P, u, v, valid, Hf, Wf, C, BLOCK_P,
        )  # fmt: skip
        keep = fok.to(tl.float32)

    # Sample 1 contracted completely before Sample 2 to keep registers low.
    c8, c9, c10, c11, c12, c13, dr_dz = _columns_pose_tgt(
        g1x, g1y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
        r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz,
        HAS_K2, SANITIZE, False,
    )  # fmt: skip
    if USE_R5:
        (
            a00, a01, a02, a03, a04, a05, a11, a12, a13, a14, a15,
            a22, a23, a24, a25, a33, a34, a35, a44, a45, a55,
            g0, g1, g2, g3, g4, g5,
        ) = _contract_sym6(c8, c9, c10, c11, c12, c13, res1)  # fmt: skip
    else:
        tile = _tile6(c8, c9, c10, c11, c12, c13, BLOCK_P)
        acc = tl.dot(tl.trans(tile), tile, input_precision="ieee")
        gvec = tl.sum(tile * res1[:, None], axis=0)
    if NEED_LAND:
        ca = tl.where(keep != 0.0, dr_dz * z, 0.0)
        h_row = ca * ca
        g_row = ca * res1
        t0, t1, t2 = c8 * ca, c9 * ca, c10 * ca
        t3, t4, t5 = c11 * ca, c12 * ca, c13 * ca

    # Sample 2 (gx == 0, radial cross-term in hx preserved).
    d8, d9, d10, d11, d12, d13, dr_dz2 = _columns_pose_tgt(
        0.0, g2y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
        r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz,
        HAS_K2, SANITIZE, True,
    )  # fmt: skip
    slot = cslot.to(tl.int64) * nblk + blk
    if USE_R5:
        (
            b00, b01, b02, b03, b04, b05, b11, b12, b13, b14, b15,
            b22, b23, b24, b25, b33, b34, b35, b44, b45, b55,
            q0, q1, q2, q3, q4, q5,
        ) = _contract_sym6(d8, d9, d10, d11, d12, d13, res2)  # fmt: skip
        _store_sym6_pair(
            Hb_ptr, slot,
            a00, a01, a02, a03, a04, a05, a11, a12, a13, a14, a15,
            a22, a23, a24, a25, a33, a34, a35, a44, a45, a55,
            g0, g1, g2, g3, g4, g5,
            b00, b01, b02, b03, b04, b05, b11, b12, b13, b14, b15,
            b22, b23, b24, b25, b33, b34, b35, b44, b45, b55,
            q0, q1, q2, q3, q4, q5,
        )  # fmt: skip
    else:
        tile = _tile6(d8, d9, d10, d11, d12, d13, BLOCK_P)
        acc = acc + tl.dot(tl.trans(tile), tile, input_precision="ieee")
        gvec = gvec + tl.sum(tile * res2[:, None], axis=0)
        tl.store(
            Hb_ptr + slot * 36 + cols[:, None] * 6 + cols[None, :], acc, mask=r6 & c6m
        )
        tl.store(gb_ptr + slot * 6 + cols, gvec, mask=cols < 6)
    if NEED_LAND:
        ca2 = tl.where(keep != 0.0, dr_dz2 * z, 0.0)
        h_row += ca2 * ca2
        g_row += ca2 * res2
        off = cslot.to(tl.int64) * P + p
        tl.store(hp_ptr + off, h_row, mask=mask)
        tl.store(gp_ptr + off, g_row, mask=mask)
        vd = vdst_ptr + VW * row.to(tl.int64)
        tl.store(V_ptr + tl.load(vd) * P + p, t0 + d8 * ca2, mask=mask)
        tl.store(V_ptr + tl.load(vd + 1) * P + p, t1 + d9 * ca2, mask=mask)
        tl.store(V_ptr + tl.load(vd + 2) * P + p, t2 + d10 * ca2, mask=mask)
        tl.store(V_ptr + tl.load(vd + 3) * P + p, t3 + d11 * ca2, mask=mask)
        tl.store(V_ptr + tl.load(vd + 4) * P + p, t4 + d12 * ca2, mask=mask)
        tl.store(V_ptr + tl.load(vd + 5) * P + p, t5 + d13 * ca2, mask=mask)


@triton.jit(do_not_specialize=("Hf", "Wf", "P", "NNZ"))
def _blocks_feat_pose_tgt_csr_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr,
    tile_row_ptr, tile_off_ptr, tile_cslot_ptr, csr_off_ptr, csr_p_ptr, fnidx_ptr,
    Hb_ptr, gb_ptr, hp_ptr, gp_ptr, V_ptr, vdst_ptr,
    maps_ptr, srcf_ptr, ftgt_ptr, fsc_ptr, fcut_ptr, Hf, Wf, P, min_depth,
    ray_x_ptr, ray_y_ptr, ray_v_ptr, hbuf_ptr, NNZ,
    BLOCK_P: tl.constexpr, NEED_LAND: tl.constexpr, HAS_K2: tl.constexpr,
    C: tl.constexpr, VW: tl.constexpr, SANITIZE: tl.constexpr,
    HAS_RAY: tl.constexpr = False, READ_H: tl.constexpr = False,
    USE_R5: tl.constexpr = False, ROW_SRC: tl.constexpr = False,
):  # fmt: skip
    """Target-major flat-CSR featuremetric pose-only Jacobian kernel.

    Grid ``(T_chunk,)`` over compact target-major CSR tiles with zero padding
    waste. Supports coalesced ``(5, NNZ)`` M2 handoff reads (``READ_H=True``),
    pure-FMA R5 contraction (``USE_R5=True``), and free/frozen tile partitioning
    (``NEED_LAND=False`` tiles never touch ``V`` or ``hp/gp``).
    """
    tid = tl.program_id(0)
    row = tl.load(tile_row_ptr + tid)
    ftgt = tl.load(ftgt_ptr + row)
    cols = tl.arange(0, 16)
    r6 = cols[:, None] < 6
    c6m = cols[None, :] < 6
    tid64 = tid.to(tl.int64)
    if ftgt < 0:
        if USE_R5:
            tl.store(
                Hb_ptr + tid64 * 32 + tl.arange(0, 32),
                tl.zeros([32], dtype=tl.float32),
            )
        else:
            tl.store(
                Hb_ptr + tid64 * 36 + cols[:, None] * 6 + cols[None, :],
                tl.zeros([16, 16], dtype=tl.float32),
                mask=r6 & c6m,
            )
            tl.store(
                gb_ptr + tid64 * 6 + cols,
                tl.zeros([16], dtype=tl.float32),
                mask=cols < 6,
            )
        return
    off = tl.load(tile_off_ptr + tid)
    n_row = tl.load(fnidx_ptr + row)
    s = off + tl.arange(0, BLOCK_P)
    sm = s < n_row
    e = tl.load(csr_off_ptr + row).to(tl.int64) + s.to(tl.int64)
    p = tl.load(csr_p_ptr + e, mask=sm, other=P)
    src = tl.load(src_ptr + row)
    alpha_t = tl.load(alt_ptr + row)
    ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
    cxt = tl.load(kt_ptr + 3 * row + 1)
    cyt = tl.load(kt_ptr + 3 * row + 2)
    aspt = tl.load(aspt_ptr + row)
    fty = ft * aspt
    k1t = tl.load(k1t_ptr + row)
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
    if HAS_RAY:
        (
            valid, u, v, _, _, _, xt0, xt1, Zs, dx, dy, dz, z, _,
            xn, yn, st, r2t,
        ) = _project_cached_ray(
            p, src, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr, a_ptr, P,
            ft, fty, cxt, cyt,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
            tl.load(tts_ptr + 3 * row + 2),
            tl.load(hw_ptr + 2 * row).to(tl.float32),
            tl.load(hw_ptr + 2 * row + 1).to(tl.float32),
            min_depth, k1t, k2t, HAS_K2,
        )  # fmt: skip
    else:
        alpha_s = tl.load(als_ptr + row)
        fs = tl.load(ks_ptr + 3 * row) * (1.0 + alpha_s)
        cxs = tl.load(ks_ptr + 3 * row + 1)
        cys = tl.load(ks_ptr + 3 * row + 2)
        fsy = fs * tl.load(asps_ptr + row)
        k1s = tl.load(k1s_ptr + row)
        k2s = tl.load(k2s_ptr + row) if HAS_K2 else 0.0
        (
            valid, u, v, _, _, _, xt0, xt1, Zs, dx, dy, dz, z, _,
            xn, yn, st, r2t,
        ) = _project(
            p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
            fs, fsy, cxs, cys, ft, fty, cxt, cyt,
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
            tl.load(tts_ptr + 3 * row + 2),
            tl.load(hw_ptr + 2 * row).to(tl.float32),
            tl.load(hw_ptr + 2 * row + 1).to(tl.float32),
            min_depth, k1s, k1t, k2s, k2t, HAS_K2,
        )  # fmt: skip
    valid = valid & sm
    if READ_H:
        s_inv = tl.sqrt_rn(tl.load(invn_ptr + row))
        nnz64 = NNZ.to(tl.int64)
        g1x = tl.load(hbuf_ptr + e, mask=valid, other=0.0).to(tl.float32) * s_inv
        g1y = (
            tl.load(hbuf_ptr + e + nnz64, mask=valid, other=0.0).to(tl.float32) * s_inv
        )
        res1 = (
            tl.load(hbuf_ptr + e + 2 * nnz64, mask=valid, other=0.0).to(tl.float32)
            * s_inv
        )
        g2y = (
            tl.load(hbuf_ptr + e + 3 * nnz64, mask=valid, other=0.0).to(tl.float32)
            * s_inv
        )
        res2 = (
            tl.load(hbuf_ptr + e + 4 * nnz64, mask=valid, other=0.0).to(tl.float32)
            * s_inv
        )
        keep = valid.to(tl.float32)
    else:
        fok, _, g1x, g1y, res1, g2y, res2 = _sample_feat(
            maps_ptr, srcf_ptr, ftgt,
            tl.load(fsc_ptr + 2 * row), tl.load(fsc_ptr + 2 * row + 1),
            tl.load(fcut_ptr + row), tl.load(invn_ptr + row),
            row if ROW_SRC else src, p, P, u, v, valid, Hf, Wf, C, BLOCK_P,
        )  # fmt: skip
        keep = fok.to(tl.float32)

    c8, c9, c10, c11, c12, c13, dr_dz = _columns_pose_tgt(
        g1x, g1y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
        r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz,
        HAS_K2, SANITIZE, False,
    )  # fmt: skip
    if USE_R5:
        (
            a00, a01, a02, a03, a04, a05, a11, a12, a13, a14, a15,
            a22, a23, a24, a25, a33, a34, a35, a44, a45, a55,
            g0, g1, g2, g3, g4, g5,
        ) = _contract_sym6(c8, c9, c10, c11, c12, c13, res1)  # fmt: skip
    else:
        tile = _tile6(c8, c9, c10, c11, c12, c13, BLOCK_P)
        acc = tl.dot(tl.trans(tile), tile, input_precision="ieee")
        gvec = tl.sum(tile * res1[:, None], axis=0)
    if NEED_LAND:
        ca = tl.where(keep != 0.0, dr_dz * z, 0.0)
        h_row = ca * ca
        g_row = ca * res1
        t0, t1, t2 = c8 * ca, c9 * ca, c10 * ca
        t3, t4, t5 = c11 * ca, c12 * ca, c13 * ca

    d8, d9, d10, d11, d12, d13, dr_dz2 = _columns_pose_tgt(
        0.0, g2y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
        r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz,
        HAS_K2, SANITIZE, True,
    )  # fmt: skip
    if USE_R5:
        (
            b00, b01, b02, b03, b04, b05, b11, b12, b13, b14, b15,
            b22, b23, b24, b25, b33, b34, b35, b44, b45, b55,
            q0, q1, q2, q3, q4, q5,
        ) = _contract_sym6(d8, d9, d10, d11, d12, d13, res2)  # fmt: skip
        _store_sym6_pair(
            Hb_ptr, tid64,
            a00, a01, a02, a03, a04, a05, a11, a12, a13, a14, a15,
            a22, a23, a24, a25, a33, a34, a35, a44, a45, a55,
            g0, g1, g2, g3, g4, g5,
            b00, b01, b02, b03, b04, b05, b11, b12, b13, b14, b15,
            b22, b23, b24, b25, b33, b34, b35, b44, b45, b55,
            q0, q1, q2, q3, q4, q5,
        )  # fmt: skip
    else:
        tile = _tile6(d8, d9, d10, d11, d12, d13, BLOCK_P)
        acc = acc + tl.dot(tl.trans(tile), tile, input_precision="ieee")
        gvec = gvec + tl.sum(tile * res2[:, None], axis=0)
        tl.store(
            Hb_ptr + tid64 * 36 + cols[:, None] * 6 + cols[None, :], acc, mask=r6 & c6m
        )
        tl.store(gb_ptr + tid64 * 6 + cols, gvec, mask=cols < 6)
    if NEED_LAND:
        ca2 = tl.where(keep != 0.0, dr_dz2 * z, 0.0)
        h_row += ca2 * ca2
        g_row += ca2 * res2
        cslot = tl.load(tile_cslot_ptr + tid).to(tl.int64)
        off_hg = cslot * P + p
        tl.store(hp_ptr + off_hg, h_row, mask=sm)
        tl.store(gp_ptr + off_hg, g_row, mask=sm)
        vd = vdst_ptr + VW * row.to(tl.int64)
        tl.store(V_ptr + tl.load(vd) * P + p, t0 + d8 * ca2, mask=sm)
        tl.store(V_ptr + tl.load(vd + 1) * P + p, t1 + d9 * ca2, mask=sm)
        tl.store(V_ptr + tl.load(vd + 2) * P + p, t2 + d10 * ca2, mask=sm)
        tl.store(V_ptr + tl.load(vd + 3) * P + p, t3 + d11 * ca2, mask=sm)
        tl.store(V_ptr + tl.load(vd + 4) * P + p, t4 + d12 * ca2, mask=sm)
        tl.store(V_ptr + tl.load(vd + 5) * P + p, t5 + d13 * ca2, mask=sm)


@triton.jit
def _seg_sum_r5_kernel(in32_ptr, row_t0_ptr, row_t1_ptr, out32_ptr):
    """Deterministic per-row reduction of contiguous CSR R5 32-float tiles."""
    i = tl.program_id(0)
    t0 = tl.load(row_t0_ptr + i)
    t1 = tl.load(row_t1_ptr + i)
    c = tl.arange(0, 32)
    m = c < 27
    acc = tl.zeros([32], dtype=tl.float32)
    for t in range(t0, t1):
        acc += tl.load(in32_ptr + t.to(tl.int64) * 32 + c, mask=m, other=0.0)
    tl.store(out32_ptr + i.to(tl.int64) * 32 + c, acc, mask=m)


@triton.jit
def _seg_sum_r0_kernel(
    in_h_ptr, in_g_ptr, row_t0_ptr, row_t1_ptr, out_h_ptr, out_g_ptr
):
    """Deterministic per-row reduction of contiguous CSR R0 (6x6, 6) tiles."""
    i = tl.program_id(0)
    t0 = tl.load(row_t0_ptr + i)
    t1 = tl.load(row_t1_ptr + i)
    c64 = tl.arange(0, 64)
    mh = c64 < 36
    c8 = tl.arange(0, 8)
    mg = c8 < 6
    ah = tl.zeros([64], dtype=tl.float32)
    ag = tl.zeros([8], dtype=tl.float32)
    for t in range(t0, t1):
        t64 = t.to(tl.int64)
        ah += tl.load(in_h_ptr + t64 * 36 + c64, mask=mh, other=0.0)
        ag += tl.load(in_g_ptr + t64 * 6 + c8, mask=mg, other=0.0)
    i64 = i.to(tl.int64)
    tl.store(out_h_ptr + i64 * 36 + c64, ah, mask=mh)
    tl.store(out_g_ptr + i64 * 6 + c8, ag, mask=mg)


@triton.jit
def _reduce_hg_chunk_kernel(  # noqa: PLR0913
    hp_ptr, gp_ptr, c_slots_ptr, c_src_ptr, c_seg_ptr, live_ptr,
    h_ptr, ga_ptr, P, BP: tl.constexpr, HAS_LIVE: tl.constexpr,
):  # fmt: skip
    """Deterministic per-source accumulation of one target-chunk's ``(hp, gp)``."""
    blk = tl.program_id(0)
    sid = tl.program_id(1)
    r0 = tl.load(c_seg_ptr + sid)
    r1 = tl.load(c_seg_ptr + sid + 1)
    if r0 >= r1:
        return
    src = tl.load(c_src_ptr + sid).to(tl.int64)
    p = blk * BP + tl.arange(0, BP)
    m = p < P
    if HAS_LIVE:
        if blk * BP >= tl.load(live_ptr + src):
            return
    out_off = src * P + p
    h_acc = tl.load(h_ptr + out_off, mask=m, other=0.0)
    g_acc = tl.load(ga_ptr + out_off, mask=m, other=0.0)
    for k in range(r0, r1):
        cslot = tl.load(c_slots_ptr + k).to(tl.int64)
        off = cslot * P + p
        h_acc += tl.load(hp_ptr + off, mask=m, other=0.0)
        g_acc += tl.load(gp_ptr + off, mask=m, other=0.0)
    tl.store(h_ptr + out_off, h_acc, mask=m)
    tl.store(ga_ptr + out_off, g_acc, mask=m)


@triton.jit
def _reduce_pose_own_v_kernel(  # noqa: PLR0913
    V_ptr, vown_ptr, vdst_ptr, src_ptr, seg_ptr, rts_ptr, tts_ptr, bad_ptr,
    live_ptr, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr, a_ptr, row_free_ptr,
    P, min_depth,
    VW: tl.constexpr, BP: tl.constexpr, HAS_LIVE: tl.constexpr,
    USE_3COMP: tl.constexpr = False, CHECK_FREE: tl.constexpr = False,
):  # fmt: skip
    """Deterministic per-source reconstruction of own pose ``V`` rows ``o0..o5``.

    Skips rows flagged in ``bad_ptr`` (accumulated directly by the fallback
    kernel) and, with ``CHECK_FREE=True``, skips frozen-depth source segments
    so ``vown[src] == 0`` never corrupts image 0. With ``USE_3COMP=True``
    (cached rays), reads only target translation rows ``p3..p5`` (2x fewer DRAM
    reads), sums ``o3..o5 = sum(-R^T p3..p5)``, and reconstructs
    ``o0..o2 = X_s x o3..o5`` once post-loop with NaN guard (zero ``|t_ts|``
    cancellation).
    """
    blk = tl.program_id(0)
    r0 = tl.load(seg_ptr + tl.program_id(1))
    r1 = tl.load(seg_ptr + tl.program_id(1) + 1)
    if r0 >= r1:
        return
    if CHECK_FREE:
        if tl.load(row_free_ptr + r0) == 0:
            return
    src = tl.load(src_ptr + r0).to(tl.int64)
    p = blk * BP + tl.arange(0, BP)
    m = p < P
    own = V_ptr + tl.load(vown_ptr + src) * P + p
    if HAS_LIVE:
        if blk * BP >= tl.load(live_ptr + src):
            z = tl.zeros([BP], dtype=tl.float32)
            for k in tl.static_range(6):
                tl.store(own + k * P, z, mask=m)
            return
    o3 = tl.zeros([BP], dtype=tl.float32)
    o4 = tl.zeros([BP], dtype=tl.float32)
    o5 = tl.zeros([BP], dtype=tl.float32)
    if not USE_3COMP:
        o0 = tl.zeros([BP], dtype=tl.float32)
        o1 = tl.zeros([BP], dtype=tl.float32)
        o2 = tl.zeros([BP], dtype=tl.float32)
    for row in range(r0, r1):
        if tl.load(bad_ptr + row) == 0:
            vd = vdst_ptr + VW * row.to(tl.int64)
            p3 = tl.load(V_ptr + tl.load(vd + 3) * P + p, mask=m, other=0.0)
            p4 = tl.load(V_ptr + tl.load(vd + 4) * P + p, mask=m, other=0.0)
            p5 = tl.load(V_ptr + tl.load(vd + 5) * P + p, mask=m, other=0.0)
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
            o3 -= r00 * p3 + r10 * p4 + r20 * p5
            o4 -= r01 * p3 + r11 * p4 + r21 * p5
            o5 -= r02 * p3 + r12 * p4 + r22 * p5
            if not USE_3COMP:
                p0 = tl.load(V_ptr + tl.load(vd) * P + p, mask=m, other=0.0)
                p1 = tl.load(V_ptr + tl.load(vd + 1) * P + p, mask=m, other=0.0)
                p2 = tl.load(V_ptr + tl.load(vd + 2) * P + p, mask=m, other=0.0)
                tx = tl.load(tts_ptr + 3 * row)
                ty = tl.load(tts_ptr + 3 * row + 1)
                tz = tl.load(tts_ptr + 3 * row + 2)
                q0 = ty * p5 - tz * p4 - p0
                q1 = tz * p3 - tx * p5 - p1
                q2 = tx * p4 - ty * p3 - p2
                o0 += r00 * q0 + r10 * q1 + r20 * q2
                o1 += r01 * q0 + r11 * q1 + r21 * q2
                o2 += r02 * q0 + r12 * q1 + r22 * q2
    if USE_3COMP:
        base = src * P + p
        rv = m & tl.load(ray_v_ptr + base, mask=m, other=0).to(tl.int1)
        dx = tl.load(ray_x_ptr + base, mask=rv, other=0.0)
        dy = tl.load(ray_y_ptr + base, mask=rv, other=0.0)
        z = tl.load(depth_ptr + base, mask=rv, other=1.0)
        a = tl.load(a_ptr + base, mask=rv, other=0.0)
        zp = z * (1.0 + a)
        zc = tl.where(zp > min_depth, zp, min_depth)
        ok = rv & (zc == zc) & (tl.abs(zc) < 1e30)
        xs0 = tl.where(ok, zc * dx, 0.0)
        xs1 = tl.where(ok, zc * dy, 0.0)
        xs2 = tl.where(ok, zc, 0.0)
        o0 = tl.where(ok, xs1 * o5 - xs2 * o4, 0.0)
        o1 = tl.where(ok, xs2 * o3 - xs0 * o5, 0.0)
        o2 = tl.where(ok, xs0 * o4 - xs1 * o3, 0.0)
    tl.store(own + 0 * P, o0, mask=m)
    tl.store(own + 1 * P, o1, mask=m)
    tl.store(own + 2 * P, o2, mask=m)
    tl.store(own + 3 * P, o3, mask=m)
    tl.store(own + 4 * P, o4, mask=m)
    tl.store(own + 5 * P, o5, mask=m)


def _adjoint_bad_rows(H_tt, H_ss, t_ts, tol=5e-6):
    """Exact a-posteriori conditioning and PSD certificate for ``M^T H_tt M``.

    Flags any row where FP32 dot-product round-off in ``H_tt`` amplified by
    ``M`` could exceed ``tol`` of ``H_ss``'s block scale, where ``H_ss`` fails
    a 6x6 Cholesky PSD check at the same ``tol * scale`` shift (above the FP32
    round-off floor on rank-deficient pairs), or where any entry is non-finite.
    Pure device tensor ops (no cuSOLVER calls; CUDA-graph safe).
    """
    tr_w = (H_tt[:, 0, 0] + H_tt[:, 1, 1] + H_tt[:, 2, 2]).clamp(min=0.0)
    tr_v = (H_tt[:, 3, 3] + H_tt[:, 4, 4] + H_tt[:, 5, 5]).clamp(min=0.0)
    tn = torch.linalg.norm(t_ts.double(), dim=1)
    err = (tr_w.sqrt() + tn * tr_v.sqrt()).square() * 1.1920929e-7
    sc = H_ss.abs().amax(dim=(1, 2))
    nz = (H_tt.abs().amax(dim=(1, 2)) > 0.0) | (sc > 0.0)
    finite = (
        torch.isfinite(H_tt).all(dim=(1, 2))
        & torch.isfinite(H_ss).all(dim=(1, 2))
        & torch.isfinite(t_ts).all(dim=1)
    )
    eye = torch.eye(6, device=H_ss.device, dtype=H_ss.dtype)
    L = 0.5 * (H_ss + H_ss.transpose(1, 2))
    idx = torch.arange(6, device=H_ss.device)
    L[:, idx, idx] = L[:, idx, idx] + torch.where(sc > 0.0, sc * tol, 1.0)[:, None]
    L = torch.where(finite[:, None, None], L, eye)
    psd = torch.ones(H_ss.shape[0], device=H_ss.device, dtype=torch.bool)
    for j in range(6):
        d = L[:, j, j]
        if j > 0:
            d = d - (L[:, j, :j] * L[:, j, :j]).sum(dim=1)
        pos = d > 0.0
        psd = psd & pos
        dj = torch.where(pos, d, 1.0).sqrt()
        L[:, j, j] = dj
        if j < 5:
            col = L[:, j + 1 :, j]
            if j > 0:
                col = col - torch.bmm(L[:, j + 1 :, :j], L[:, j, :j, None]).squeeze(-1)
            L[:, j + 1 :, j] = col / dj[:, None]
    bad = (nz & ((err > tol * sc) | ~psd)) | ~finite
    return bad.to(torch.uint8).contiguous()


def _relative_pose_adjoint(R_ts, t_ts):
    """Exact target-to-source camera-frame relative-pose adjoint in float64:
    ``M = [[-R^T, R^T [t]_x], [0, -R^T]]``.
    """
    m = R_ts.shape[0]
    dev = R_ts.device
    R = R_ts.double()
    t = t_ts.double()
    tx_mat = torch.zeros(m, 3, 3, device=dev, dtype=torch.float64)
    tx_mat[:, 0, 1] = -t[:, 2]
    tx_mat[:, 0, 2] = t[:, 1]
    tx_mat[:, 1, 0] = t[:, 2]
    tx_mat[:, 1, 2] = -t[:, 0]
    tx_mat[:, 2, 0] = -t[:, 1]
    tx_mat[:, 2, 1] = t[:, 0]
    RT = R.transpose(1, 2)
    M = torch.zeros(m, 6, 6, device=dev, dtype=torch.float64)
    M[:, :3, :3] = -RT
    M[:, :3, 3:] = torch.bmm(RT, tx_mat)
    M[:, 3:, 3:] = -RT
    return M


def expand_pose_adjoint(H_tt, g_t, R_ts, t_ts, return_bad=False):
    """Expand compact ``(M, 6, 6)`` / ``(M, 6)`` target-pose normal equations to
    full ``(M, 16, 16)`` / ``(M, 16)`` pose-only blocks in float64 via ``M``.
    """
    m = R_ts.shape[0]
    dev = R_ts.device
    M = _relative_pose_adjoint(R_ts, t_ts)

    Htt = H_tt.double()
    gt = g_t.double()
    H_st = torch.bmm(M, Htt)
    H_ss = torch.bmm(H_st, M.transpose(1, 2))
    g_s = torch.bmm(M, gt[:, :, None])[:, :, 0]

    H = torch.zeros(m, 16, 16, device=dev, dtype=H_tt.dtype)
    g = torch.zeros(m, 16, device=dev, dtype=g_t.dtype)
    H[:, :6, :6] = H_ss.to(H_tt.dtype)
    H[:, :6, 8:14] = H_st.to(H_tt.dtype)
    H[:, 8:14, :6] = H_st.transpose(1, 2).to(H_tt.dtype)
    H[:, 8:14, 8:14] = Htt.to(H_tt.dtype)
    g[:, :6] = g_s.to(g_t.dtype)
    g[:, 8:14] = gt.to(g_t.dtype)
    if return_bad:
        return H, g, _adjoint_bad_rows(Htt, H_ss, t_ts)
    return H, g


def expand_dt_adjoint(
    H_red, g_red, R_ts, t_ts, ext, pose_only=False, vs_red=None, return_bad=False
):
    """Expand reduced DT normal equations (and optional ``vs_red``) to the full
    layout in float64 via :func:`_relative_pose_adjoint`.

    * ``pose_only=True``: ``(M, 6, 6)`` -> ``(M, 16, 16)`` (zeros at intrinsics).
    * ``pose_only=False, ext=False``: ``(M, 10, 10)`` -> ``(M, 16, 16)``.
    * ``pose_only=False, ext=True``: ``(M, 16, 16)`` -> ``(M, 22, 22)``.
    """
    m = R_ts.shape[0]
    dev = R_ts.device
    out_dtype = H_red.dtype
    M = _relative_pose_adjoint(R_ts, t_ts)
    if pose_only:
        H, g, bad = expand_pose_adjoint(H_red, g_red, R_ts, t_ts, return_bad=True)
        vs_out = None
        if vs_red is not None:
            vr = vs_red.double()
            v_s = torch.bmm(M, vr[:, :, None])[:, :, 0]
            vs_out = torch.zeros(m, 16, device=dev, dtype=vs_red.dtype)
            vs_out[:, :6] = v_s.to(vs_red.dtype)
            vs_out[:, 8:14] = vr.to(vs_red.dtype)
        return (H, g, vs_out, bad) if return_bad else (H, g, vs_out)

    n_full = 22 if ext else 16
    Hr = H_red.double()
    gr = g_red.double()
    H_tt = Hr[:, :6, :6]
    H_tr = Hr[:, :6, 6:]
    H_rr = Hr[:, 6:, 6:]
    H_st = torch.bmm(M, H_tt)
    H_ss = torch.bmm(H_st, M.transpose(1, 2))
    H_sr = torch.bmm(M, H_tr)
    g_s = torch.bmm(M, gr[:, :6, None])[:, :, 0]
    g_t = gr[:, :6]

    H = torch.empty(m, n_full, n_full, device=dev, dtype=out_dtype)
    H[:, 0:6, 0:6] = H_ss.to(out_dtype)
    H[:, 0:6, 8:14] = H_st.to(out_dtype)
    H[:, 8:14, 0:6] = H_st.transpose(1, 2).to(out_dtype)
    H[:, 8:14, 8:14] = H_tt.to(out_dtype)

    H[:, 0:6, 6:8] = H_sr[:, :, 0:2].to(out_dtype)
    H[:, 6:8, 0:6] = H_sr[:, :, 0:2].transpose(1, 2).to(out_dtype)
    H[:, 0:6, 14:n_full] = H_sr[:, :, 2:].to(out_dtype)
    H[:, 14:n_full, 0:6] = H_sr[:, :, 2:].transpose(1, 2).to(out_dtype)

    H[:, 8:14, 6:8] = H_tr[:, :, 0:2].to(out_dtype)
    H[:, 6:8, 8:14] = H_tr[:, :, 0:2].transpose(1, 2).to(out_dtype)
    H[:, 8:14, 14:n_full] = H_tr[:, :, 2:].to(out_dtype)
    H[:, 14:n_full, 8:14] = H_tr[:, :, 2:].transpose(1, 2).to(out_dtype)

    H[:, 6:8, 6:8] = H_rr[:, 0:2, 0:2].to(out_dtype)
    H[:, 6:8, 14:n_full] = H_rr[:, 0:2, 2:].to(out_dtype)
    H[:, 14:n_full, 6:8] = H_rr[:, 2:, 0:2].to(out_dtype)
    H[:, 14:n_full, 14:n_full] = H_rr[:, 2:, 2:].to(out_dtype)

    g = torch.empty(m, n_full, device=dev, dtype=g_red.dtype)
    g[:, 0:6] = g_s.to(g_red.dtype)
    g[:, 6:8] = gr[:, 6:8].to(g_red.dtype)
    g[:, 8:14] = g_t.to(g_red.dtype)
    g[:, 14:n_full] = gr[:, 8:].to(g_red.dtype)

    vs_out = None
    if vs_red is not None:
        vr = vs_red.double()
        v_s = torch.bmm(M, vr[:, :6, None])[:, :, 0]
        vs_out = torch.empty(m, n_full, device=dev, dtype=vs_red.dtype)
        vs_out[:, 0:6] = v_s.to(vs_red.dtype)
        vs_out[:, 6:8] = vr[:, 6:8].to(vs_red.dtype)
        vs_out[:, 8:14] = vr[:, :6].to(vs_red.dtype)
        vs_out[:, 14:n_full] = vr[:, 8:].to(vs_red.dtype)
    if return_bad:
        return H, g, vs_out, _adjoint_bad_rows(H_tt, H_ss, t_ts)
    return H, g, vs_out


@triton.jit
def _blocks_dt_tgt_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr, order_ptr,
    Hb_ptr, gb_ptr, hs_ptr, gs_ptr, vs_ptr, obuf_ptr, V_ptr, vdst_ptr,
    bin_ptr, live_ptr, site_ptr, n_site, ew_ptr, ph_ptr, pw_ptr, ppt_ptr,
    P, Hc, Wc, clamp_max, huber_delta, min_depth,
    BLOCK_P: tl.constexpr, NEED_LAND: tl.constexpr, SCALE_ONLY: tl.constexpr,
    POSE_ONLY: tl.constexpr, EXT: tl.constexpr, N_RED: tl.constexpr,
    N_OWN: tl.constexpr, VW: tl.constexpr, HAS_K2: tl.constexpr,
    HAS_BIN: tl.constexpr, KF: tl.constexpr, HAS_LIVE: tl.constexpr,
    SITE: tl.constexpr, HAS_EW: tl.constexpr, PHOTO: tl.constexpr,
    PHOTO_W: tl.constexpr, HAS_PPT: tl.constexpr = False,
):  # fmt: skip
    """Target-major DT Jacobian kernel with exact SE(3) adjoint elimination.

    Launches one row per program in target-major ``order_ptr[pid_1]`` order so
    resident programs share one target image's distance/site fields in L2.
    Omits source-pose columns ``c0..c5``, reducing the inner Jacobian tile from
    ``16 -> 10`` (standard), ``22 -> 16`` (single tile with ``EXT``), or
    ``12 -> 6`` (``POSE_ONLY``). Source-pose blocks and own pose ``V`` rows are
    reconstructed outside the edge walk via the exact relative-pose adjoint.
    """
    blk = tl.program_id(0)
    nblk = tl.num_programs(0)
    cslot = tl.program_id(1)
    row = tl.load(order_ptr + cslot)
    row64 = row.to(tl.int64)
    cols = tl.arange(0, 16)
    rm = cols[:, None] < N_RED
    cm = cols[None, :] < N_RED
    src = tl.load(src_ptr + row)
    src64 = src.to(tl.int64)
    p = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = p < P
    slot = cslot.to(tl.int64) * nblk + blk

    if HAS_LIVE:
        if blk * BLOCK_P >= tl.load(live_ptr + src):
            tl.store(
                Hb_ptr + slot * (N_RED * N_RED) + cols[:, None] * N_RED + cols[None, :],
                tl.zeros([16, 16], dtype=tl.float32),
                mask=rm & cm,
            )
            tl.store(
                gb_ptr + slot * N_RED + cols,
                tl.zeros([16], dtype=tl.float32),
                mask=cols < N_RED,
            )
            if SCALE_ONLY:
                tl.store(hs_ptr + slot, 0.0)
                tl.store(gs_ptr + slot, 0.0)
                tl.store(
                    vs_ptr + slot * N_RED + cols,
                    tl.zeros([16], dtype=tl.float32),
                    mask=cols < N_RED,
                )
            if NEED_LAND:
                z = tl.zeros([BLOCK_P], dtype=tl.float32)
                off = (cslot.to(tl.int64) * N_OWN) * P + p
                for ch in tl.static_range(N_OWN):
                    tl.store(obuf_ptr + off + ch * P, z, mask=mask)
                vd = vdst_ptr + VW * row64
                for k in tl.static_range(6):
                    tl.store(V_ptr + tl.load(vd + k) * P + p, z, mask=mask)
                if not POSE_ONLY:
                    if tl.load(vd + 6) >= 0:
                        for k in tl.static_range(6, VW):
                            tl.store(V_ptr + tl.load(vd + k) * P + p, z, mask=mask)
            return

    tgt = tl.load(tgt_ptr + row)
    alpha_s = tl.load(als_ptr + row)
    fs = tl.load(ks_ptr + 3 * row) * (1.0 + alpha_s)
    cxs = tl.load(ks_ptr + 3 * row + 1)
    cys = tl.load(ks_ptr + 3 * row + 2)
    fsy = fs * tl.load(asps_ptr + row)
    k1s = tl.load(k1s_ptr + row)
    k2s = tl.load(k2s_ptr + row) if HAS_K2 else 0.0
    alpha_t = tl.load(alt_ptr + row)
    ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
    cxt = tl.load(kt_ptr + 3 * row + 1)
    cyt = tl.load(kt_ptr + 3 * row + 2)
    aspt = tl.load(aspt_ptr + row)
    ppt = tl.load(ppt_ptr + row) if (EXT and HAS_PPT) else 1.0
    fty = ft * aspt
    k1t = tl.load(k1t_ptr + row)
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
        tl.load(hw_ptr + 2 * row + 1).to(tl.float32),
        min_depth, k1s, k1t, k2s, k2t, HAS_K2,
    )  # fmt: skip

    if HAS_BIN:
        fld = tgt * KF + tl.load(bin_ptr + row64 * P + p, mask=valid, other=0).to(
            tl.int32
        )
    if SITE:
        if HAS_BIN:
            val, gx, gy, zmask = _sample_dt(
                dt_ptr, fld, u, v, Hc, Wc, valid, True, True
            )
        else:
            val, gx, gy, zmask = _sample_dt(
                dt_ptr, tgt, u, v, Hc, Wc, valid, True, False
            )
        sh = tl.load(ph_ptr + row64 * P + p, mask=valid, other=0.0) if PHOTO else 0.0
        val, gx, gy = _tangent(
            site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy,
            clamp_max, sh, zmask,
        )  # fmt: skip
    else:
        if HAS_BIN:
            val, gx, gy = _sample_dt(dt_ptr, fld, u, v, Hc, Wc, valid, False, True)
        else:
            val, gx, gy = _sample_dt(dt_ptr, tgt, u, v, Hc, Wc, valid, False, False)

    res = tl.where(valid, val, 0.0)
    w = tl.where(res <= huber_delta, 1.0, huber_delta / tl.maximum(res, 1e-12))
    w = tl.where(valid & (res <= clamp_max), w, 0.0) * tl.load(invn_ptr + row)
    if HAS_EW:
        w = w * tl.load(ew_ptr + src64 * P + p, mask=valid, other=0.0)
    if PHOTO_W:
        w = w * tl.load(pw_ptr + row64 * P + p, mask=valid, other=0.0)
    keep = valid.to(tl.float32)

    if POSE_ONLY:
        c8, c9, c10, c11, c12, c13, dr_dz = _columns_pose_tgt(
            gx, gy, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs, xt0, xt1,
            r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy, dz,
            HAS_K2, True, False,
        )  # fmt: skip
        tile = _tile6(c8, c9, c10, c11, c12, c13, BLOCK_P)
        z0 = keep * 0.0
        c6 = z0
        c7 = z0
        c14 = z0
        c15 = z0
        e0 = z0
        e1 = z0
        e2 = z0
        e3 = z0
        e4 = z0
        e5 = z0
    else:
        (
            c8, c9, c10, c11, c12, c13, c6, c7, c14, c15,
            e0, e1, e2, e3, e4, e5, dr_dz,
        ) = _columns_dt_tgt(
            gx, gy, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
            xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22, dx, dy,
            dz, xs0, xs1, xs2, r2s, k1s, k2s, alpha_s, alpha_t, cxt, cyt,
            fs, fsy, HAS_K2, EXT, ppt,
        )  # fmt: skip
        if EXT:
            tile = _tile16(
                c8, c9, c10, c11, c12, c13, c6, c7, c14, c15,
                e0, e1, e2, e3, e4, e5, BLOCK_P,
            )  # fmt: skip
        else:
            tile = _tile10(
                c8, c9, c10, c11, c12, c13, c6, c7, c14, c15, BLOCK_P
            )  # fmt: skip

    wtile = tile * w[:, None]
    acc = tl.dot(tl.trans(wtile), tile, input_precision="ieee")
    gvec = tl.sum(wtile * res[:, None], axis=0)
    tl.store(
        Hb_ptr + slot * (N_RED * N_RED) + cols[:, None] * N_RED + cols[None, :],
        acc,
        mask=rm & cm,
    )
    tl.store(gb_ptr + slot * N_RED + cols, gvec, mask=cols < N_RED)

    if SCALE_ONLY:
        ca = tl.where(keep != 0.0, dr_dz * z, 0.0)
        wca = w * ca
        tl.store(hs_ptr + slot, tl.sum(wca * ca, axis=0))
        tl.store(gs_ptr + slot, tl.sum(wca * res, axis=0))
        tl.store(
            vs_ptr + slot * N_RED + cols,
            tl.sum(tile * wca[:, None], axis=0),
            mask=cols < N_RED,
        )

    if NEED_LAND:
        ca = tl.where(keep != 0.0, dr_dz * z, 0.0)
        wJa = w * ca
        off = (cslot.to(tl.int64) * N_OWN) * P + p
        tl.store(obuf_ptr + off, wJa * ca, mask=mask)
        tl.store(obuf_ptr + off + P, wJa * res, mask=mask)
        vd = vdst_ptr + VW * row64
        tl.store(V_ptr + tl.load(vd) * P + p, c8 * wJa, mask=mask)
        tl.store(V_ptr + tl.load(vd + 1) * P + p, c9 * wJa, mask=mask)
        tl.store(V_ptr + tl.load(vd + 2) * P + p, c10 * wJa, mask=mask)
        tl.store(V_ptr + tl.load(vd + 3) * P + p, c11 * wJa, mask=mask)
        tl.store(V_ptr + tl.load(vd + 4) * P + p, c12 * wJa, mask=mask)
        tl.store(V_ptr + tl.load(vd + 5) * P + p, c13 * wJa, mask=mask)
        if not POSE_ONLY:
            vi = tl.load(vd + 6)
            o6r = c6 * wJa
            o7r = c7 * wJa
            if EXT:
                o8r = e0 * wJa
                o9r = e1 * wJa
                o10r = e2 * wJa
            if vi < 0:
                o6r += c14 * wJa
                o7r += c15 * wJa
                if EXT:
                    o8r += e3 * wJa
                    o9r += e4 * wJa
                    o10r += e5 * wJa
            else:
                tl.store(V_ptr + vi * P + p, c14 * wJa, mask=mask)
                tl.store(V_ptr + tl.load(vd + 7) * P + p, c15 * wJa, mask=mask)
                if EXT:
                    tl.store(V_ptr + tl.load(vd + 8) * P + p, e3 * wJa, mask=mask)
                    tl.store(V_ptr + tl.load(vd + 9) * P + p, e4 * wJa, mask=mask)
                    tl.store(V_ptr + tl.load(vd + 10) * P + p, e5 * wJa, mask=mask)
            tl.store(obuf_ptr + off + 2 * P, o6r, mask=mask)
            tl.store(obuf_ptr + off + 3 * P, o7r, mask=mask)
            if EXT:
                tl.store(obuf_ptr + off + 4 * P, o8r, mask=mask)
                tl.store(obuf_ptr + off + 5 * P, o9r, mask=mask)
                tl.store(obuf_ptr + off + 6 * P, o10r, mask=mask)


@triton.jit
def _reduce_dt_own_chunk_kernel(  # noqa: PLR0913
    obuf_ptr, c_slots_ptr, c_src_ptr, c_seg_ptr, live_ptr,
    h_ptr, ga_ptr, V_ptr, vown_ptr, P,
    BP: tl.constexpr, N_OWN: tl.constexpr, HAS_LIVE: tl.constexpr,
):  # fmt: skip
    """Deterministic per-source accumulation of one target-chunk's own depth terms."""
    blk = tl.program_id(0)
    sid = tl.program_id(1)
    r0 = tl.load(c_seg_ptr + sid)
    r1 = tl.load(c_seg_ptr + sid + 1)
    if r0 >= r1:
        return
    src = tl.load(c_src_ptr + sid).to(tl.int64)
    p = blk * BP + tl.arange(0, BP)
    m = p < P
    if HAS_LIVE:
        if blk * BP >= tl.load(live_ptr + src):
            return
    out_off = src * P + p
    h_acc = tl.load(h_ptr + out_off, mask=m, other=0.0)
    g_acc = tl.load(ga_ptr + out_off, mask=m, other=0.0)
    if N_OWN >= 4:
        own = V_ptr + tl.load(vown_ptr + src) * P + p
        o6 = tl.load(own + 6 * P, mask=m, other=0.0)
        o7 = tl.load(own + 7 * P, mask=m, other=0.0)
    if N_OWN >= 7:
        o8 = tl.load(own + 8 * P, mask=m, other=0.0)
        o9 = tl.load(own + 9 * P, mask=m, other=0.0)
        o10 = tl.load(own + 10 * P, mask=m, other=0.0)
    for k in range(r0, r1):
        cslot = tl.load(c_slots_ptr + k).to(tl.int64)
        off = (cslot * N_OWN) * P + p
        h_acc += tl.load(obuf_ptr + off, mask=m, other=0.0)
        g_acc += tl.load(obuf_ptr + off + P, mask=m, other=0.0)
        if N_OWN >= 4:
            o6 += tl.load(obuf_ptr + off + 2 * P, mask=m, other=0.0)
            o7 += tl.load(obuf_ptr + off + 3 * P, mask=m, other=0.0)
        if N_OWN >= 7:
            o8 += tl.load(obuf_ptr + off + 4 * P, mask=m, other=0.0)
            o9 += tl.load(obuf_ptr + off + 5 * P, mask=m, other=0.0)
            o10 += tl.load(obuf_ptr + off + 6 * P, mask=m, other=0.0)
    tl.store(h_ptr + out_off, h_acc, mask=m)
    tl.store(ga_ptr + out_off, g_acc, mask=m)
    if N_OWN >= 4:
        tl.store(own + 6 * P, o6, mask=m)
        tl.store(own + 7 * P, o7, mask=m)
    if N_OWN >= 7:
        tl.store(own + 8 * P, o8, mask=m)
        tl.store(own + 9 * P, o9, mask=m)
        tl.store(own + 10 * P, o10, mask=m)


def _fallback_dot64(dev):
    """Whether to accumulate FP64 direct-fallback Grams via ``tl.dot``.

    Allow-list verified consumer GPUs; datacenter parts (SM80, SM90, SM100/103)
    and unknown future architectures default safely to the native 8-point
    outer-product FP64 reduction (avoiding Triton 3.x MMAv2 ``largeK`` asserts).
    """
    return torch.cuda.get_device_capability(dev) in (
        (7, 5),
        (8, 6),
        (8, 9),
        (12, 0),
    )


@triton.jit(
    do_not_specialize=(
        "n_site",
        "scale_only",
        "pose_only",
        "kf",
        "has_live",
        "has_site",
        "has_ew",
        "has_photo",
        "has_photo_w",
    )
)
def _dt_direct_fallback_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr,
    bad_ptr, H_full_ptr, g_full_ptr, vs_full_ptr,
    bin_ptr, live_ptr, site_ptr, n_site, ew_ptr, ph_ptr, pw_ptr, ppt_ptr,
    P, Hc, Wc, clamp_max, huber_delta, min_depth,
    scale_only, pose_only, kf, has_live, has_site, has_ew,
    has_photo, has_photo_w,
    BLOCK_P: tl.constexpr, EXT: tl.constexpr, N_FULL: tl.constexpr,
    HAS_K2: tl.constexpr, HAS_BIN: tl.constexpr, USE_DOT64: tl.constexpr = True,
    HAS_PPT: tl.constexpr = False,
):  # fmt: skip
    """Per-row early-exit direct DT Jacobian fallback for rows flagged in
    ``bad_ptr`` by :func:`_adjoint_bad_rows`.

    Exits immediately for any unflagged row (the common case) and runs all
    flagged rows in parallel across SMs, accumulating directly in IEEE-754
    FP64 via ``tl.dot`` without the adjoint.
    """
    row = tl.program_id(0)
    if tl.load(bad_ptr + row) == 0:
        return
    src = tl.load(src_ptr + row)
    src64 = src.to(tl.int64)
    n_lim = P
    if has_live != 0:
        n_lim = tl.minimum(tl.load(live_ptr + src).to(tl.int32), P)
    cols = tl.arange(0, 16)
    r6 = cols[:, None] < 6
    c6m = cols[None, :] < 6
    row64 = row.to(tl.int64)
    tgt = tl.load(tgt_ptr + row)
    alpha_s = tl.load(als_ptr + row)
    fs = tl.load(ks_ptr + 3 * row) * (1.0 + alpha_s)
    cxs = tl.load(ks_ptr + 3 * row + 1)
    cys = tl.load(ks_ptr + 3 * row + 2)
    fsy = fs * tl.load(asps_ptr + row)
    k1s = tl.load(k1s_ptr + row)
    k2s = tl.load(k2s_ptr + row) if HAS_K2 else 0.0
    alpha_t = tl.load(alt_ptr + row)
    ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
    cxt = tl.load(kt_ptr + 3 * row + 1)
    cyt = tl.load(kt_ptr + 3 * row + 2)
    aspt = tl.load(aspt_ptr + row)
    ppt = tl.load(ppt_ptr + row) if (EXT and HAS_PPT) else 1.0
    fty = ft * aspt
    k1t = tl.load(k1t_ptr + row)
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
    tx = tl.load(tts_ptr + 3 * row)
    ty = tl.load(tts_ptr + 3 * row + 1)
    tz = tl.load(tts_ptr + 3 * row + 2)
    Ht = tl.load(hw_ptr + 2 * row).to(tl.float32)
    Wt = tl.load(hw_ptr + 2 * row + 1).to(tl.float32)
    inv_n = tl.load(invn_ptr + row)
    H16 = tl.zeros([16, 16], dtype=tl.float64)
    g16 = tl.zeros([16], dtype=tl.float64)
    Hx = tl.zeros([16, 16], dtype=tl.float64)
    Hxx = tl.zeros([16, 16], dtype=tl.float64)
    gxv = tl.zeros([16], dtype=tl.float64)
    vs16 = tl.zeros([16], dtype=tl.float64)
    vsx = tl.zeros([16], dtype=tl.float64)
    b = 0
    while b < n_lim:
        p = b + tl.arange(0, BLOCK_P)
        (
            valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy, dz, z, r2s,
            xn, yn, st, r2t,
        ) = _project(
            p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
            fs, fsy, cxs, cys, ft, fty, cxt, cyt,
            r00, r01, r02, r10, r11, r12, r20, r21, r22, tx, ty, tz,
            Ht, Wt, min_depth, k1s, k1t, k2s, k2t, HAS_K2,
        )  # fmt: skip
        if HAS_BIN:
            fld = tgt * kf + tl.load(bin_ptr + row64 * P + p, mask=valid, other=0).to(
                tl.int32
            )
            val, gx, gy, zmask = _sample_dt(
                dt_ptr, fld, u, v, Hc, Wc, valid, True, True
            )
        else:
            val, gx, gy, zmask = _sample_dt(
                dt_ptr, tgt, u, v, Hc, Wc, valid, True, False
            )
        if has_site != 0:
            sh = tl.zeros([BLOCK_P], dtype=tl.float32)
            if has_photo != 0:
                sh = tl.load(ph_ptr + row64 * P + p, mask=valid, other=0.0)
            val, gx, gy = _tangent(
                site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy,
                clamp_max, sh, zmask,
            )  # fmt: skip
        res = tl.where(valid, val, 0.0)
        w = tl.where(res <= huber_delta, 1.0, huber_delta / tl.maximum(res, 1e-12))
        w = tl.where(valid & (res <= clamp_max), w, 0.0) * inv_n
        if has_ew != 0:
            w = w * tl.load(ew_ptr + src64 * P + p, mask=valid, other=0.0)
        if has_photo_w != 0:
            w = w * tl.load(pw_ptr + row64 * P + p, mask=valid, other=0.0)
        keep = valid.to(tl.float32)
        (
            c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12,
            c13, c14, c15, dr_dz, e0, e1, e2, e3, e4, e5,
        ) = _columns(
            gx, gy, keep, u, v, aspt, xn, yn, r2t, st, k1t, k2t, ft,
            Zs, xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22,
            dx, dy, dz, xs0, xs1, xs2, r2s, k1s, k2s, alpha_s,
            alpha_t, cxt, cyt, fs, fsy, True, HAS_K2, EXT, ppt,
        )  # fmt: skip
        if pose_only != 0:
            z0 = tl.zeros([BLOCK_P], dtype=tl.float32)
            c6, c7, c14, c15 = z0, z0, z0, z0
        tile = _tile16(
            c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12,
            c13, c14, c15, BLOCK_P,
        )  # fmt: skip
        tile64 = tile.to(tl.float64)
        w64 = w.to(tl.float64)
        wtile64 = tile64 * w64[:, None]
        res64 = res.to(tl.float64)
        if USE_DOT64:
            H16 += tl.dot(tl.trans(wtile64), tile64)
        else:
            H16 += tl.sum(wtile64[:, :, None] * tile64[:, None, :], axis=0)
        g16 += tl.sum(wtile64 * res64[:, None], axis=0)
        if EXT:
            xtile64 = _tile6(e0, e1, e2, e3, e4, e5, BLOCK_P).to(tl.float64)
            wxtile64 = xtile64 * w64[:, None]
            if USE_DOT64:
                Hx += tl.dot(tl.trans(wtile64), xtile64)
                Hxx += tl.dot(tl.trans(wxtile64), xtile64)
            else:
                Hx += tl.sum(wtile64[:, :, None] * xtile64[:, None, :], axis=0)
                Hxx += tl.sum(wxtile64[:, :, None] * xtile64[:, None, :], axis=0)
            gxv += tl.sum(wxtile64 * res64[:, None], axis=0)
        if scale_only != 0:
            ca = tl.where(keep != 0.0, dr_dz * z, 0.0)
            wca64 = w64 * ca.to(tl.float64)
            vs16 += tl.sum(tile64 * wca64[:, None], axis=0)
            if EXT:
                vsx += tl.sum(xtile64 * wca64[:, None], axis=0)
        b += BLOCK_P
    hb = H_full_ptr + row64 * (N_FULL * N_FULL)
    tl.store(hb + cols[:, None] * N_FULL + cols[None, :], H16.to(tl.float32))
    tl.store(g_full_ptr + row64 * N_FULL + cols, g16.to(tl.float32))
    if EXT:
        Hx32 = Hx.to(tl.float32)
        tl.store(hb + cols[:, None] * N_FULL + (16 + cols[None, :]), Hx32, mask=c6m)
        tl.store(
            hb + (16 + cols[:, None]) * N_FULL + cols[None, :],
            tl.trans(Hx32),
            mask=r6,
        )
        tl.store(
            hb + (16 + cols[:, None]) * N_FULL + (16 + cols[None, :]),
            Hxx.to(tl.float32),
            mask=r6 & c6m,
        )
        tl.store(
            g_full_ptr + row64 * N_FULL + (16 + cols),
            gxv.to(tl.float32),
            mask=cols < 6,
        )
    if scale_only != 0:
        tl.store(vs_full_ptr + row64 * N_FULL + cols, vs16.to(tl.float32))
        if EXT:
            tl.store(
                vs_full_ptr + row64 * N_FULL + (16 + cols),
                vsx.to(tl.float32),
                mask=cols < 6,
            )


@triton.jit(
    do_not_specialize=(
        "n_site",
        "kf",
        "has_live",
        "has_site",
        "has_ew",
        "has_photo",
        "has_photo_w",
    )
)
def _dt_direct_fallback_v_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr,
    seg_ptr, bad_ptr, V_ptr, vown_ptr,
    bin_ptr, live_ptr, site_ptr, n_site, ew_ptr, ph_ptr, pw_ptr,
    P, Hc, Wc, clamp_max, huber_delta, min_depth,
    kf, has_live, has_site, has_ew, has_photo, has_photo_w,
    BP: tl.constexpr, HAS_K2: tl.constexpr, HAS_BIN: tl.constexpr,
):  # fmt: skip
    """Deterministic point-tile parallel ``V`` accumulation for DT rows flagged
    in ``bad_ptr`` (zero atomics, bit-exact across runs).
    """
    pid_p = tl.program_id(0)
    sid = tl.program_id(1)
    r0 = tl.load(seg_ptr + sid)
    r1 = tl.load(seg_ptr + sid + 1)
    if r0 >= r1:
        return
    n_bad = 0
    for r in range(r0, r1):
        n_bad += (tl.load(bad_ptr + r) != 0).to(tl.int32)
    if n_bad == 0:
        return
    src = tl.load(src_ptr + r0)
    src64 = src.to(tl.int64)
    n_lim = P
    if has_live != 0:
        n_lim = tl.minimum(tl.load(live_ptr + src).to(tl.int32), P)
    p = pid_p * BP + tl.arange(0, BP)
    if pid_p * BP >= n_lim:
        return
    mask = p < n_lim
    v0 = tl.zeros([BP], dtype=tl.float32)
    v1, v2, v3, v4, v5 = v0, v0, v0, v0, v0
    for row in range(r0, r1):
        if tl.load(bad_ptr + row) != 0:
            row64 = row.to(tl.int64)
            tgt = tl.load(tgt_ptr + row)
            alpha_s = tl.load(als_ptr + row)
            fs = tl.load(ks_ptr + 3 * row) * (1.0 + alpha_s)
            cxs = tl.load(ks_ptr + 3 * row + 1)
            cys = tl.load(ks_ptr + 3 * row + 2)
            fsy = fs * tl.load(asps_ptr + row)
            k1s = tl.load(k1s_ptr + row)
            k2s = tl.load(k2s_ptr + row) if HAS_K2 else 0.0
            alpha_t = tl.load(alt_ptr + row)
            ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
            cxt = tl.load(kt_ptr + 3 * row + 1)
            cyt = tl.load(kt_ptr + 3 * row + 2)
            aspt = tl.load(aspt_ptr + row)
            fty = ft * aspt
            k1t = tl.load(k1t_ptr + row)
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
            tx = tl.load(tts_ptr + 3 * row)
            ty = tl.load(tts_ptr + 3 * row + 1)
            tz = tl.load(tts_ptr + 3 * row + 2)
            Ht = tl.load(hw_ptr + 2 * row).to(tl.float32)
            Wt = tl.load(hw_ptr + 2 * row + 1).to(tl.float32)
            inv_n = tl.load(invn_ptr + row)
            (
                valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy, dz, z, r2s,
                xn, yn, st, r2t,
            ) = _project(
                p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
                fs, fsy, cxs, cys, ft, fty, cxt, cyt,
                r00, r01, r02, r10, r11, r12, r20, r21, r22, tx, ty, tz,
                Ht, Wt, min_depth, k1s, k1t, k2s, k2t, HAS_K2,
            )  # fmt: skip
            valid = valid & mask
            if HAS_BIN:
                fld = tgt * kf + tl.load(
                    bin_ptr + row64 * P + p, mask=valid, other=0
                ).to(tl.int32)
                val, gx, gy, zmask = _sample_dt(
                    dt_ptr, fld, u, v, Hc, Wc, valid, True, True
                )
            else:
                val, gx, gy, zmask = _sample_dt(
                    dt_ptr, tgt, u, v, Hc, Wc, valid, True, False
                )
            if has_site != 0:
                sh = tl.zeros([BP], dtype=tl.float32)
                if has_photo != 0:
                    sh = tl.load(ph_ptr + row64 * P + p, mask=valid, other=0.0)
                val, gx, gy = _tangent(
                    site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy,
                    clamp_max, sh, zmask,
                )  # fmt: skip
            res = tl.where(valid, val, 0.0)
            w = tl.where(res <= huber_delta, 1.0, huber_delta / tl.maximum(res, 1e-12))
            w = tl.where(valid & (res <= clamp_max), w, 0.0) * inv_n
            if has_ew != 0:
                w = w * tl.load(ew_ptr + src64 * P + p, mask=valid, other=0.0).to(
                    tl.float32
                )
            if has_photo_w != 0:
                w = w * tl.load(pw_ptr + row64 * P + p, mask=valid, other=0.0)
            keep = valid.to(tl.float32)
            (
                c0, c1, c2, c3, c4, c5, _, _, _, _, _, _, dr_dz,
            ) = _columns_pose(
                gx, gy, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                dx, dy, dz, xs0, xs1, xs2, HAS_K2, True, False,
            )  # fmt: skip
            wJa = w * tl.where(keep != 0.0, dr_dz * z, 0.0)
            v0 += c0 * wJa
            v1 += c1 * wJa
            v2 += c2 * wJa
            v3 += c3 * wJa
            v4 += c4 * wJa
            v5 += c5 * wJa
    own = V_ptr + tl.load(vown_ptr + src64) * P + p
    tl.store(own + 0 * P, tl.load(own + 0 * P, mask=mask, other=0.0) + v0, mask=mask)
    tl.store(own + 1 * P, tl.load(own + 1 * P, mask=mask, other=0.0) + v1, mask=mask)
    tl.store(own + 2 * P, tl.load(own + 2 * P, mask=mask, other=0.0) + v2, mask=mask)
    tl.store(own + 3 * P, tl.load(own + 3 * P, mask=mask, other=0.0) + v3, mask=mask)
    tl.store(own + 4 * P, tl.load(own + 4 * P, mask=mask, other=0.0) + v4, mask=mask)
    tl.store(own + 5 * P, tl.load(own + 5 * P, mask=mask, other=0.0) + v5, mask=mask)


@triton.jit(
    do_not_specialize=(
        "K",
        "Hf",
        "Wf",
        "P",
        "has_live",
        "has_csr",
        "h_stride",
    )
)
def _feat_direct_fallback_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr,
    bad_ptr, H_full_ptr, g_full_ptr,
    live_ptr, maps_ptr, srcf_ptr, ftgt_ptr, fsc_ptr,
    fidx_ptr, fnidx_ptr, K, fcut_ptr, Hf, Wf, P, min_depth,
    csr_off_ptr, csr_p_ptr,
    ray_x_ptr, ray_y_ptr, ray_v_ptr, hbuf_ptr, h_stride,
    has_live, has_csr,
    BLOCK_P: tl.constexpr, HAS_K2: tl.constexpr, C: tl.constexpr,
    HAS_RAY: tl.constexpr = False, READ_H: tl.constexpr = False,
    USE_DOT64: tl.constexpr = True, ROW_SRC: tl.constexpr = False,
):  # fmt: skip
    """Per-row early-exit direct FEAT pose-only fallback for rows flagged
    in ``bad_ptr`` by :func:`_adjoint_bad_rows` (supports dense and CSR lists,
    as well as mixed free/frozen depth via ``row_free_ptr``).
    """
    row = tl.program_id(0)
    if tl.load(bad_ptr + row) == 0:
        return
    src = tl.load(src_ptr + row)
    n_lim = P
    if has_live != 0:
        n_lim = tl.minimum(tl.load(live_ptr + src).to(tl.int32), P)
    cols = tl.arange(0, 16)
    row64 = row.to(tl.int64)
    ftgt = tl.load(ftgt_ptr + row)
    H16 = tl.zeros([16, 16], dtype=tl.float64)
    g16 = tl.zeros([16], dtype=tl.float64)
    if ftgt >= 0:
        alpha_s = tl.load(als_ptr + row)
        fs = tl.load(ks_ptr + 3 * row) * (1.0 + alpha_s)
        cxs = tl.load(ks_ptr + 3 * row + 1)
        cys = tl.load(ks_ptr + 3 * row + 2)
        fsy = fs * tl.load(asps_ptr + row)
        k1s = tl.load(k1s_ptr + row)
        k2s = tl.load(k2s_ptr + row) if HAS_K2 else 0.0
        alpha_t = tl.load(alt_ptr + row)
        ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
        cxt = tl.load(kt_ptr + 3 * row + 1)
        cyt = tl.load(kt_ptr + 3 * row + 2)
        aspt = tl.load(aspt_ptr + row)
        fty = ft * aspt
        k1t = tl.load(k1t_ptr + row)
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
        tx = tl.load(tts_ptr + 3 * row)
        ty = tl.load(tts_ptr + 3 * row + 1)
        tz = tl.load(tts_ptr + 3 * row + 2)
        Ht = tl.load(hw_ptr + 2 * row).to(tl.float32)
        Wt = tl.load(hw_ptr + 2 * row + 1).to(tl.float32)
        fsc_x = tl.load(fsc_ptr + 2 * row)
        fsc_y = tl.load(fsc_ptr + 2 * row + 1)
        inv_n = tl.load(invn_ptr + row)
        cutoff = tl.load(fcut_ptr + row)
        r_lim = n_lim
        r_off = tl.zeros((), dtype=tl.int64)
        if has_csr != 0:
            r_lim = tl.load(fnidx_ptr + row).to(tl.int32)
            r_off = tl.load(csr_off_ptr + row).to(tl.int64)
        b = 0
        while b < r_lim:
            s = b + tl.arange(0, BLOCK_P)
            if has_csr != 0:
                sm = s < r_lim
                p = tl.load(csr_p_ptr + r_off + s.to(tl.int64), mask=sm, other=P)
                mask = sm
            else:
                p = s
                mask = p < P
            if HAS_RAY:
                (
                    valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy,
                    dz, z, _, xn, yn, st, r2t,
                ) = _project_cached_ray(
                    p, src, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr,
                    a_ptr, P, ft, fty, cxt, cyt,
                    r00, r01, r02, r10, r11, r12, r20, r21, r22,
                    tx, ty, tz, Ht, Wt, min_depth, k1t, k2t, HAS_K2,
                )  # fmt: skip
            else:
                (
                    valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy,
                    dz, z, _, xn, yn, st, r2t,
                ) = _project(
                    p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
                    fs, fsy, cxs, cys, ft, fty, cxt, cyt,
                    r00, r01, r02, r10, r11, r12, r20, r21, r22,
                    tx, ty, tz, Ht, Wt, min_depth, k1s, k1t, k2s, k2t,
                    HAS_K2,
                )  # fmt: skip
            valid = valid & mask
            if READ_H:
                s_inv = tl.sqrt_rn(inv_n)
                hs64 = h_stride.to(tl.int64)
                if has_csr != 0:
                    e_off = r_off + s.to(tl.int64)
                else:
                    e_off = row64 * P + p.to(tl.int64)
                g1x = (
                    tl.load(hbuf_ptr + e_off, mask=valid, other=0.0).to(tl.float32)
                    * s_inv
                )
                g1y = (
                    tl.load(hbuf_ptr + e_off + hs64, mask=valid, other=0.0).to(
                        tl.float32
                    )
                    * s_inv
                )
                res1 = (
                    tl.load(hbuf_ptr + e_off + 2 * hs64, mask=valid, other=0.0).to(
                        tl.float32
                    )
                    * s_inv
                )
                g2y = (
                    tl.load(hbuf_ptr + e_off + 3 * hs64, mask=valid, other=0.0).to(
                        tl.float32
                    )
                    * s_inv
                )
                res2 = (
                    tl.load(hbuf_ptr + e_off + 4 * hs64, mask=valid, other=0.0).to(
                        tl.float32
                    )
                    * s_inv
                )
                keep = valid.to(tl.float32)
            else:
                fok, _, g1x, g1y, res1, g2y, res2 = _sample_feat(
                    maps_ptr, srcf_ptr, ftgt, fsc_x, fsc_y, cutoff,
                    inv_n, row if ROW_SRC else src, p, P, u, v, valid,
                    Hf, Wf, C, BLOCK_P,
                )  # fmt: skip
                keep = fok.to(tl.float32)
            (
                c0, c1, c2, c3, c4, c5, c8, c9, c10, c11, c12, c13, dr_dz,
            ) = _columns_pose(
                g1x, g1y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                dx, dy, dz, xs0, xs1, xs2, HAS_K2, True, False,
            )  # fmt: skip
            tile = _tile16_pose(
                c0, c1, c2, c3, c4, c5, c8, c9, c10, c11, c12, c13, BLOCK_P
            )
            tile64 = tile.to(tl.float64)
            if USE_DOT64:
                H16 += tl.dot(tl.trans(tile64), tile64)
            else:
                H16 += tl.sum(tile64[:, :, None] * tile64[:, None, :], axis=0)
            g16 += tl.sum(tile64 * res1[:, None].to(tl.float64), axis=0)

            (
                d0, d1, d2, d3, d4, d5, d8, d9, d10, d11, d12, d13,
                dr_dz2,
            ) = _columns_pose(
                0.0, g2y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                dx, dy, dz, xs0, xs1, xs2, HAS_K2, True, True,
            )  # fmt: skip
            tile = _tile16_pose(
                d0, d1, d2, d3, d4, d5, d8, d9, d10, d11, d12, d13, BLOCK_P
            )
            tile64 = tile.to(tl.float64)
            if USE_DOT64:
                H16 += tl.dot(tl.trans(tile64), tile64)
            else:
                H16 += tl.sum(tile64[:, :, None] * tile64[:, None, :], axis=0)
            g16 += tl.sum(tile64 * res2[:, None].to(tl.float64), axis=0)
            b += BLOCK_P
    tl.store(
        H_full_ptr + row64 * 256 + cols[:, None] * 16 + cols[None, :],
        H16.to(tl.float32),
    )
    tl.store(g_full_ptr + row64 * 16 + cols, g16.to(tl.float32))


@triton.jit(
    do_not_specialize=(
        "K",
        "Hf",
        "Wf",
        "P",
        "has_live",
        "has_csr",
        "h_stride",
    )
)
def _feat_direct_fallback_v_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, invn_ptr,
    seg_ptr, bad_ptr, V_ptr, vown_ptr,
    live_ptr, maps_ptr, srcf_ptr, ftgt_ptr, fsc_ptr,
    fidx_ptr, fnidx_ptr, K, fcut_ptr, Hf, Wf, P, min_depth,
    csr_off_ptr, csr_p_ptr, row_free_ptr,
    ray_x_ptr, ray_y_ptr, ray_v_ptr, hbuf_ptr, h_stride,
    has_live, has_csr,
    BLOCK_P: tl.constexpr, HAS_K2: tl.constexpr, C: tl.constexpr,
    HAS_RAY: tl.constexpr = False, READ_H: tl.constexpr = False,
    USE_DOT64: tl.constexpr = True, ROW_SRC: tl.constexpr = False,
):  # fmt: skip
    """Deterministic per-source ``V`` accumulation for FEAT rows flagged in
    ``bad_ptr`` (FP32 only, no Gram matmuls, zero atomics, supports dense+CSR).
    """
    sid = tl.program_id(0)
    r0 = tl.load(seg_ptr + sid)
    r1 = tl.load(seg_ptr + sid + 1)
    if r0 >= r1:
        return
    n_bad = 0
    for r in range(r0, r1):
        n_bad += ((tl.load(bad_ptr + r) != 0) & (tl.load(row_free_ptr + r) != 0)).to(
            tl.int32
        )
    if n_bad == 0:
        return
    src = tl.load(src_ptr + r0)
    src64 = src.to(tl.int64)
    n_lim = P
    if has_live != 0:
        n_lim = tl.minimum(tl.load(live_ptr + src).to(tl.int32), P)
    for row in range(r0, r1):
        if (tl.load(bad_ptr + row) != 0) & (tl.load(row_free_ptr + row) != 0):
            row64 = row.to(tl.int64)
            ftgt = tl.load(ftgt_ptr + row)
            if ftgt >= 0:
                alpha_s = tl.load(als_ptr + row)
                fs = tl.load(ks_ptr + 3 * row) * (1.0 + alpha_s)
                cxs = tl.load(ks_ptr + 3 * row + 1)
                cys = tl.load(ks_ptr + 3 * row + 2)
                fsy = fs * tl.load(asps_ptr + row)
                k1s = tl.load(k1s_ptr + row)
                k2s = tl.load(k2s_ptr + row) if HAS_K2 else 0.0
                alpha_t = tl.load(alt_ptr + row)
                ft = tl.load(kt_ptr + 3 * row) * (1.0 + alpha_t)
                cxt = tl.load(kt_ptr + 3 * row + 1)
                cyt = tl.load(kt_ptr + 3 * row + 2)
                aspt = tl.load(aspt_ptr + row)
                fty = ft * aspt
                k1t = tl.load(k1t_ptr + row)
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
                tx = tl.load(tts_ptr + 3 * row)
                ty = tl.load(tts_ptr + 3 * row + 1)
                tz = tl.load(tts_ptr + 3 * row + 2)
                Ht = tl.load(hw_ptr + 2 * row).to(tl.float32)
                Wt = tl.load(hw_ptr + 2 * row + 1).to(tl.float32)
                fsc_x = tl.load(fsc_ptr + 2 * row)
                fsc_y = tl.load(fsc_ptr + 2 * row + 1)
                inv_n = tl.load(invn_ptr + row)
                cutoff = tl.load(fcut_ptr + row)
                r_lim = n_lim
                r_off = tl.zeros((), dtype=tl.int64)
                if has_csr != 0:
                    r_lim = tl.load(fnidx_ptr + row).to(tl.int32)
                    r_off = tl.load(csr_off_ptr + row).to(tl.int64)
                b = 0
                while b < r_lim:
                    s = b + tl.arange(0, BLOCK_P)
                    if has_csr != 0:
                        sm = s < r_lim
                        p = tl.load(
                            csr_p_ptr + r_off + s.to(tl.int64), mask=sm, other=P
                        )
                        mask = sm
                    else:
                        p = s
                        mask = p < P
                    if HAS_RAY:
                        (
                            valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy,
                            dz, z, _, xn, yn, st, r2t,
                        ) = _project_cached_ray(
                            p, src, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr,
                            a_ptr, P, ft, fty, cxt, cyt,
                            r00, r01, r02, r10, r11, r12, r20, r21, r22,
                            tx, ty, tz, Ht, Wt, min_depth, k1t, k2t, HAS_K2,
                        )  # fmt: skip
                    else:
                        (
                            valid, u, v, xs0, xs1, xs2, xt0, xt1, Zs, dx, dy,
                            dz, z, _, xn, yn, st, r2t,
                        ) = _project(
                            p, src, edges_ptr, depth_ptr, a_ptr, pad_ptr, P,
                            fs, fsy, cxs, cys, ft, fty, cxt, cyt,
                            r00, r01, r02, r10, r11, r12, r20, r21, r22,
                            tx, ty, tz, Ht, Wt, min_depth, k1s, k1t, k2s, k2t,
                            HAS_K2,
                        )  # fmt: skip
                    valid = valid & mask
                    if READ_H:
                        s_inv = tl.sqrt_rn(inv_n)
                        hs64 = h_stride.to(tl.int64)
                        if has_csr != 0:
                            e_off = r_off + s.to(tl.int64)
                        else:
                            e_off = row64 * P + p.to(tl.int64)
                        g1x = (
                            tl.load(hbuf_ptr + e_off, mask=valid, other=0.0).to(
                                tl.float32
                            )
                            * s_inv
                        )
                        g1y = (
                            tl.load(hbuf_ptr + e_off + hs64, mask=valid, other=0.0).to(
                                tl.float32
                            )
                            * s_inv
                        )
                        g2y = (
                            tl.load(
                                hbuf_ptr + e_off + 3 * hs64, mask=valid, other=0.0
                            ).to(tl.float32)
                            * s_inv
                        )
                        keep = valid.to(tl.float32)
                    else:
                        fok, _, g1x, g1y, _, g2y, _ = _sample_feat(
                            maps_ptr, srcf_ptr, ftgt, fsc_x, fsc_y, cutoff,
                            inv_n, row if ROW_SRC else src, p, P, u, v, valid,
                            Hf, Wf, C, BLOCK_P,
                        )  # fmt: skip
                        keep = fok.to(tl.float32)
                    (
                        c0, c1, c2, c3, c4, c5, _, _, _, _, _, _, dr_dz,
                    ) = _columns_pose(
                        g1x, g1y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                        xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                        dx, dy, dz, xs0, xs1, xs2, HAS_K2, True, False,
                    )  # fmt: skip
                    ca = tl.where(keep != 0.0, dr_dz * z, 0.0)
                    (
                        d0, d1, d2, d3, d4, d5, _, _, _, _, _, _, dr_dz2,
                    ) = _columns_pose(
                        0.0, g2y, keep, aspt, xn, yn, r2t, st, k1t, k2t, ft, Zs,
                        xt0, xt1, r00, r01, r02, r10, r11, r12, r20, r21, r22,
                        dx, dy, dz, xs0, xs1, xs2, HAS_K2, True, True,
                    )  # fmt: skip
                    ca2 = tl.where(keep != 0.0, dr_dz2 * z, 0.0)
                    own = V_ptr + tl.load(vown_ptr + src64) * P + p
                    tl.store(
                        own + 0 * P,
                        tl.load(own + 0 * P, mask=mask, other=0.0) + c0 * ca + d0 * ca2,
                        mask=mask,
                    )
                    tl.store(
                        own + 1 * P,
                        tl.load(own + 1 * P, mask=mask, other=0.0) + c1 * ca + d1 * ca2,
                        mask=mask,
                    )
                    tl.store(
                        own + 2 * P,
                        tl.load(own + 2 * P, mask=mask, other=0.0) + c2 * ca + d2 * ca2,
                        mask=mask,
                    )
                    tl.store(
                        own + 3 * P,
                        tl.load(own + 3 * P, mask=mask, other=0.0) + c3 * ca + d3 * ca2,
                        mask=mask,
                    )
                    tl.store(
                        own + 4 * P,
                        tl.load(own + 4 * P, mask=mask, other=0.0) + c4 * ca + d4 * ca2,
                        mask=mask,
                    )
                    tl.store(
                        own + 5 * P,
                        tl.load(own + 5 * P, mask=mask, other=0.0) + c5 * ca + d5 * ca2,
                        mask=mask,
                    )
                    b += BLOCK_P
                tl.debug_barrier()  # the next row may reach an edge from another warp


def lm_rows_dt_tgt_triton(  # noqa: PLR0913
    edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t, R_ts, t_ts,
    hw_t, dt, inv_n, plan, land=None, vdst=None, clamp_max=10.0,
    huber_delta=1.0, min_depth=1e-3, k1_s=None, k1_t=None, k2_s=None,
    k2_t=None, ext=False, asp_s=None, asp_t=None, bins=None, n_fields=1,
    live=None, site=None, ew=None, ph=None, pw=None, pose_only=False,
    scale_only=False, block_p=128, num_warps=4, pp_scale_t=None,
):  # fmt: skip
    """Target-major DT normal equations and landmark/scale terms with certified
    SE(3) adjoint expansion and per-source direct fallback for ill-conditioned
    rows.
    """
    m, P = src.shape[0], depth.shape[1]
    dev, dtype = depth.device, torch.float32
    eff_ext = bool(ext and not pose_only)
    eff_scale = bool(scale_only and land is None)
    n_full = 22 if eff_ext else 16
    if m == 0 or P == 0:
        H0 = torch.zeros(m, n_full, n_full, device=dev, dtype=dtype)
        g0 = torch.zeros(m, n_full, device=dev, dtype=dtype)
        if eff_scale:
            sc0 = (
                torch.zeros(m, device=dev, dtype=dtype),
                torch.zeros(m, device=dev, dtype=dtype),
                torch.zeros(m, n_full, device=dev, dtype=dtype),
            )
            return H0, g0, sc0
        return H0, g0

    n_red = 6 if pose_only else (16 if eff_ext else 10)
    need = land is not None
    n_own = 0 if not need else (2 if pose_only else (7 if eff_ext else 4))
    vw = 11 if ext else 8
    nblk = triton.cdiv(P, block_p)
    chunks, seg_all, max_c = plan
    Hb_c = torch.empty(max_c, nblk, n_red, n_red, device=dev, dtype=dtype)
    gb_c = torch.empty(max_c, nblk, n_red, device=dev, dtype=dtype)
    H_red = torch.empty(m, n_red, n_red, device=dev, dtype=dtype)
    g_red = torch.empty(m, n_red, device=dev, dtype=dtype)
    empty = torch.empty(0, device=dev, dtype=dtype)
    empty_l = empty.to(torch.long)

    if eff_scale:
        hs_c = torch.empty(max_c, nblk, device=dev, dtype=dtype)
        gs_c = torch.empty(max_c, nblk, device=dev, dtype=dtype)
        vs_c = torch.empty(max_c, nblk, n_red, device=dev, dtype=dtype)
        hs_all = torch.empty(m, device=dev, dtype=dtype)
        gs_all = torch.empty(m, device=dev, dtype=dtype)
        vs_red = torch.empty(m, n_red, device=dev, dtype=dtype)
    else:
        hs_c = gs_c = vs_c = empty
        hs_all = gs_all = vs_red = None

    obuf = torch.empty(max_c, n_own, P, device=dev, dtype=dtype) if need else empty
    common = _common(
        edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
        R_ts, t_ts, hw_t, dt,
    )  # fmt: skip
    k1s_c, k1t_c = _k1(k1_s, alpha_s), _k1(k1_t, alpha_t)
    k2s_c, k2t_c = _k2(k2_s, k2_t, alpha_s)
    asps_c, aspt_c = _aspect(asp_s, alpha_s), _aspect(asp_t, alpha_t)
    bins_c = alpha_s if bins is None else bins.contiguous()
    live_arg = seg_all if live is None else live.to(torch.int32).contiguous()
    site_c = alpha_s if site is None else site
    n_site = 0 if site is None else site.shape[0]
    ew_c = alpha_s if ew is None else ew.contiguous()
    ph_c = alpha_s if ph is None else ph.contiguous()
    pw_c = alpha_s if pw is None else pw.contiguous()
    ppt_c = alpha_s if pp_scale_t is None else pp_scale_t.to(dtype).contiguous()
    has_ppt = pp_scale_t is not None
    v_ptr = land["V"] if need else empty
    vown_ptr = land["vown"] if need else empty_l
    vd_ptr = vdst if need else empty_l
    has_live = live is not None
    has_k2 = k2_s is not None

    # Own intrinsic V rows accumulate across target chunks: zero them once so
    # reused land_buf["V"] (and tail edges past live[src]) never carry stale data.
    if need and not pose_only and seg_all.shape[0] > 1:
        src_u = common[4][seg_all[:-1].long()].long()
        offs = torch.arange(6, vw, device=dev, dtype=torch.long)
        own_intr = (land["vown"][src_u][:, None] + offs[None, :]).reshape(-1)
        land["V"].index_fill_(0, own_intr, 0.0)

    with torch.cuda.device(dev):
        for ord_c, c_slots, c_src, c_seg in chunks:
            mc = ord_c.shape[0]
            _blocks_dt_tgt_kernel[(nblk, mc)](
                *common, k1s_c, k1t_c, k2s_c, k2t_c, asps_c, aspt_c, inv_n, ord_c,
                Hb_c, gb_c, hs_c, gs_c, vs_c, obuf, v_ptr, vd_ptr,
                bins_c, live_arg, site_c, n_site, ew_c, ph_c, pw_c, ppt_c,
                P, dt.shape[-2], dt.shape[-1], clamp_max, huber_delta, min_depth,
                BLOCK_P=block_p, NEED_LAND=need, SCALE_ONLY=eff_scale,
                POSE_ONLY=pose_only, EXT=eff_ext, N_RED=n_red, N_OWN=n_own, VW=vw,
                HAS_K2=has_k2, HAS_BIN=bins is not None, KF=n_fields,
                HAS_LIVE=has_live, SITE=site is not None, HAS_EW=ew is not None,
                PHOTO=ph is not None, PHOTO_W=pw is not None, HAS_PPT=has_ppt,
                num_stages=1, num_warps=num_warps,
            )  # fmt: skip
            H_red[ord_c] = Hb_c[:mc].sum(1)
            g_red[ord_c] = gb_c[:mc].sum(1)
            if eff_scale:
                hs_all[ord_c] = hs_c[:mc].sum(1)
                gs_all[ord_c] = gs_c[:mc].sum(1)
                vs_red[ord_c] = vs_c[:mc].sum(1)
            if need and c_src.shape[0] > 0:
                _reduce_dt_own_chunk_kernel[(triton.cdiv(P, 256), c_src.shape[0])](
                    obuf, c_slots, c_src, c_seg, live_arg,
                    land["h"], land["g"], land["V"], land["vown"], P,
                    BP=256, N_OWN=n_own, HAS_LIVE=has_live, num_warps=4,
                )  # fmt: skip

        del Hb_c, gb_c, hs_c, gs_c, vs_c, obuf
        H_full, g_full, vs_full, bad_u8 = expand_dt_adjoint(
            H_red, g_red, common[10], common[11], ext=eff_ext, pose_only=pose_only,
            vs_red=vs_red, return_bad=True,
        )  # fmt: skip
        n_seg = seg_all.shape[0] - 1
        if need and n_seg > 0:
            for s0 in range(0, n_seg, 65532):
                ns = min(65532, n_seg - s0)
                _reduce_pose_own_v_kernel[(triton.cdiv(P, 256), ns)](
                    land["V"], land["vown"], vdst, common[4], seg_all[s0 : s0 + ns + 1],
                    common[10], common[11], bad_u8, live_arg,
                    common[0], common[0], common[3], common[1], common[2], bad_u8,
                    P, min_depth, VW=vw, BP=256, HAS_LIVE=has_live, USE_3COMP=False,
                    CHECK_FREE=False, num_warps=4,
                )  # fmt: skip
        m_fb = int(H_full.shape[0])
        if m_fb > 0:
            vs_ptr = vs_full if eff_scale else empty
            bins_fb = seg_all if bins is None else bins_c
            use_dot64 = _fallback_dot64(H_full.device)
            _dt_direct_fallback_kernel[(m_fb,)](
                *common, k1s_c, k1t_c, k2s_c, k2t_c, asps_c, aspt_c, inv_n,
                bad_u8, H_full, g_full, vs_ptr,
                bins_fb, live_arg, site_c, n_site,
                ew_c, ph_c, pw_c, ppt_c, P, dt.shape[-2], dt.shape[-1], clamp_max,
                huber_delta, min_depth,
                int(eff_scale), int(pose_only), int(n_fields),
                int(has_live), int(site is not None), int(ew is not None),
                int(ph is not None), int(pw is not None),
                BLOCK_P=32 if use_dot64 else 8, EXT=eff_ext, N_FULL=n_full,
                HAS_K2=has_k2, HAS_BIN=bins is not None, USE_DOT64=use_dot64,
                HAS_PPT=has_ppt,
                num_stages=1, num_warps=4,
            )  # fmt: skip
            if need and n_seg > 0 and P > 0:
                for s0 in range(0, n_seg, 65532):
                    ns = min(65532, n_seg - s0)
                    _dt_direct_fallback_v_kernel[(triton.cdiv(P, 256), ns)](
                        *common, k1s_c, k1t_c, k2s_c, k2t_c, asps_c, aspt_c, inv_n,
                        seg_all[s0 : s0 + ns + 1], bad_u8, v_ptr, vown_ptr,
                        bins_fb, live_arg, site_c, n_site, ew_c, ph_c, pw_c,
                        P, dt.shape[-2], dt.shape[-1], clamp_max, huber_delta,
                        min_depth, int(n_fields), int(has_live),
                        int(site is not None), int(ew is not None),
                        int(ph is not None), int(pw is not None),
                        BP=256, HAS_K2=has_k2, HAS_BIN=bins is not None,
                        num_stages=1, num_warps=4,
                    )  # fmt: skip
    if eff_scale:
        return H_full, g_full, (hs_all, gs_all, vs_full)
    return H_full, g_full


def _build_chunk_csr_tiles(ord_c, nidx, block_p):
    """Build target-major flat CSR tile tensors for one chunk's rows ``ord_c``."""
    mc = int(ord_c.shape[0])
    dev = ord_c.device
    if mc == 0:
        empty_i = torch.empty(0, device=dev, dtype=torch.int32)
        return empty_i, empty_i, empty_i, empty_i, empty_i, 0
    nt = (nidx[ord_c.long()].long() + block_p - 1) // block_p
    total_t = int(nt.sum().item())
    if total_t == 0:
        empty_i = torch.empty(0, device=dev, dtype=torch.int32)
        z = torch.zeros(mc, device=dev, dtype=torch.int32)
        return empty_i, empty_i, empty_i, z, z, 0
    cslots = torch.arange(mc, device=dev, dtype=torch.int64)
    tile_cslot = torch.repeat_interleave(cslots, nt)
    tile_row = ord_c[tile_cslot].to(torch.int32).contiguous()
    nt_start = torch.cumsum(nt, 0) - nt
    tile_k = torch.arange(total_t, device=dev, dtype=torch.int64) - nt_start[tile_cslot]
    tile_off = (tile_k * block_p).to(torch.int32).contiguous()
    row_t0 = nt_start.to(torch.int32).contiguous()
    row_t1 = (nt_start + nt).to(torch.int32).contiguous()
    return (
        tile_row,
        tile_off,
        tile_cslot.to(torch.int32).contiguous(),
        row_t0,
        row_t1,
        total_t,
    )


def _feat_csr_chunk_tiles(lst, plan_id, chunks_free, chunks_froz, block_p):
    """Cached per-chunk CSR tile schedules on ``lst['tile_cache']`` (CUDA-graph safe)."""
    cache = lst.setdefault("tile_cache", {})
    key = ("jac", plan_id, int(block_p), len(chunks_free), len(chunks_froz))
    cached = cache.get(key)
    if cached is not None:
        return cached
    nidx = lst["nidx"]
    free_t = [_build_chunk_csr_tiles(ch[0], nidx, block_p) for ch in chunks_free]
    froz_t = [_build_chunk_csr_tiles(ord_f, nidx, block_p) for ord_f in chunks_froz]
    res = (free_t, froz_t)
    cache[key] = res
    return res


def lm_rows_feat_pose_tgt_triton(  # noqa: PLR0913
    edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t, R_ts, t_ts,
    hw_t, dt, inv_n, feat, plan, land=None, vdst=None, min_depth=1e-3,
    k1_s=None, k1_t=None, k2_s=None, k2_t=None, ext=False, asp_s=None,
    asp_t=None, live=None, block_p=None, num_warps=None,
):  # fmt: skip
    """Target-major featuremetric pose-only normal equations and landmark terms
    with R5 pure-FMA contraction, CSR compaction, 3-component ``V_s^rot``
    reconstruction, free/frozen depth partitioning, certified SE(3) adjoint
    expansion, and per-source FP64 direct fallback for ill-conditioned rows.
    """
    m, P = src.shape[0], depth.shape[1]
    dev, dtype = depth.device, torch.float32
    if m == 0 or P == 0:
        return (
            torch.zeros(m, 16, 16, device=dev, dtype=dtype),
            torch.zeros(m, 16, device=dev, dtype=dtype),
        )
    feat_c = _feat_channels(feat)
    if block_p is None:
        block_p = 128 if feat_c <= 8 else 64
    if num_warps is None:
        num_warps = 4
    use_r5 = bool(block_p == 128 and num_warps == 4)
    lst = feat.get("list") if feat is not None else None
    use_csr = bool(lst is not None and "csr_p" in lst)

    # Support both legacy 3-tuple plan (chunks, seg_all, max_c) and partitioned
    # 6-tuple plan (chunks_free, chunks_froz, seg_all, row_free, max_c, plan_id).
    if len(plan) == 3:
        chunks_all, seg_all, max_c = plan
        if land is not None:
            chunks_free = chunks_all
            chunks_froz = []
            row_free = torch.ones(m, device=dev, dtype=torch.uint8)
        else:
            chunks_free = []
            chunks_froz = [ch[0] for ch in chunks_all]
            row_free = torch.zeros(m, device=dev, dtype=torch.uint8)
        plan_id = id(plan)
    else:
        chunks_free, chunks_froz, seg_all, row_free, max_c, plan_id = plan
        if land is None:
            chunks_froz = [ch[0] for ch in chunks_free] + list(chunks_froz)
            chunks_free = []
            row_free = torch.zeros(m, device=dev, dtype=torch.uint8)

    need = land is not None and len(chunks_free) > 0
    H_tt = torch.zeros(m, 6, 6, device=dev, dtype=dtype)
    g_t = torch.zeros(m, 6, device=dev, dtype=dtype)
    empty = torch.empty(0, device=dev, dtype=dtype)
    empty_l = empty.to(torch.long)
    empty_i = empty.to(torch.int32)
    vw = 11 if ext else 8
    sanitize = True
    common = _common(
        edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
        R_ts, t_ts, hw_t, dt,
    )  # fmt: skip
    k1s_c, k1t_c = _k1(k1_s, alpha_s), _k1(k1_t, alpha_t)
    k2s_c, k2t_c = _k2(k2_s, k2_t, alpha_s)
    asps_c, aspt_c = _aspect(asp_s, alpha_s), _aspect(asp_t, alpha_t)
    fargs = _feat_args(feat, alpha_s)
    rx, ry, rv, has_ray = _ray_args(feat, common[0], common[3])
    live_arg = seg_all if live is None else live.to(torch.int32).contiguous()
    has_live = live is not None
    has_k2 = k2_s is not None
    hp = torch.empty(max_c, P, device=dev, dtype=dtype) if need else empty
    gp = torch.empty(max_c, P, device=dev, dtype=dtype) if need else empty
    v_ptr = land["V"] if need else empty
    vown_ptr = land["vown"] if need else empty_l
    vd_ptr = vdst if need else empty_l
    hbuf = feat.get("handoff_read") if feat is not None else None
    read_h = hbuf is not None
    row_src = bool(feat is not None and feat.get("row_src", False))

    with torch.cuda.device(dev):
        if use_csr:
            csr_p = lst["csr_p"].contiguous()
            csr_off = lst["csr_off"].contiguous()
            fnidx = lst["nidx"].contiguous()
            nnz = int(csr_p.shape[0])
            if read_h:
                if hbuf.numel() < 5 * nnz or not hbuf.is_contiguous():
                    raise ValueError(
                        f"feat['handoff_read'] must be contiguous with >= {5 * nnz} "
                        f"elements for CSR mode, got shape {tuple(hbuf.shape)}"
                    )
            free_t, froz_t = _feat_csr_chunk_tiles(
                lst, plan_id, chunks_free, chunks_froz, block_p
            )
            max_t = max([t[5] for t in free_t] + [t[5] for t in froz_t] + [0])
            if max_t > 0:
                if use_r5:
                    out_t = torch.empty(max_t, 32, device=dev, dtype=dtype)
                    gb_t = empty
                    row32 = torch.empty(max(max_c, 1), 32, device=dev, dtype=dtype)
                else:
                    out_t = torch.empty(max_t, 6, 6, device=dev, dtype=dtype)
                    gb_t = torch.empty(max_t, 6, device=dev, dtype=dtype)
                    row_h = torch.empty(max(max_c, 1), 6, 6, device=dev, dtype=dtype)
                    row_g = torch.empty(max(max_c, 1), 6, device=dev, dtype=dtype)
                hbuf_arg = hbuf if read_h else out_t

                for (ord_c, c_slots, c_src, c_seg), tinfo in zip(
                    chunks_free, free_t, strict=True
                ):
                    mc = int(ord_c.shape[0])
                    tile_row, tile_off, tile_cslot, row_t0, row_t1, total_t = tinfo
                    if mc == 0 or total_t == 0:
                        continue
                    hp[:mc].zero_()
                    gp[:mc].zero_()
                    _blocks_feat_pose_tgt_csr_kernel[(total_t,)](
                        common[0], common[1], common[2], common[3], common[4],
                        common[6], common[7], common[8], common[9], common[10],
                        common[11], common[12], k1s_c, k1t_c, k2s_c, k2t_c,
                        asps_c, aspt_c, inv_n, tile_row, tile_off, tile_cslot,
                        csr_off, csr_p, fnidx, out_t, gb_t, hp, gp, v_ptr, vd_ptr,
                        fargs[0], fargs[1], fargs[2], fargs[3], fargs[7],
                        fargs[8], fargs[9], P, min_depth, rx, ry, rv, hbuf_arg, nnz,
                        BLOCK_P=block_p, NEED_LAND=True, HAS_K2=has_k2, C=feat_c,
                        VW=vw, SANITIZE=sanitize, HAS_RAY=has_ray, READ_H=read_h,
                        USE_R5=use_r5, ROW_SRC=row_src, num_stages=1,
                        num_warps=num_warps,
                    )  # fmt: skip
                    if use_r5:
                        _seg_sum_r5_kernel[(mc,)](
                            out_t, row_t0, row_t1, row32, num_warps=1
                        )
                        hc, gc = _unpack_sym6(row32[:mc])
                        H_tt[ord_c] = hc
                        g_t[ord_c] = gc
                    else:
                        _seg_sum_r0_kernel[(mc,)](
                            out_t, gb_t, row_t0, row_t1, row_h, row_g, num_warps=1
                        )
                        H_tt[ord_c] = row_h[:mc]
                        g_t[ord_c] = row_g[:mc]
                    if c_src.shape[0] > 0:
                        _reduce_hg_chunk_kernel[(triton.cdiv(P, 256), c_src.shape[0])](
                            hp, gp, c_slots, c_src, c_seg, live_arg,
                            land["h"], land["g"], P, BP=256, HAS_LIVE=has_live,
                            num_warps=4,
                        )  # fmt: skip

                for ord_f, tinfo in zip(chunks_froz, froz_t, strict=True):
                    mc = int(ord_f.shape[0])
                    tile_row, tile_off, tile_cslot, row_t0, row_t1, total_t = tinfo
                    if mc == 0 or total_t == 0:
                        continue
                    _blocks_feat_pose_tgt_csr_kernel[(total_t,)](
                        common[0], common[1], common[2], common[3], common[4],
                        common[6], common[7], common[8], common[9], common[10],
                        common[11], common[12], k1s_c, k1t_c, k2s_c, k2t_c,
                        asps_c, aspt_c, inv_n, tile_row, tile_off, tile_cslot,
                        csr_off, csr_p, fnidx, out_t, gb_t, hp, gp, v_ptr, vd_ptr,
                        fargs[0], fargs[1], fargs[2], fargs[3], fargs[7],
                        fargs[8], fargs[9], P, min_depth, rx, ry, rv, hbuf_arg, nnz,
                        BLOCK_P=block_p, NEED_LAND=False, HAS_K2=has_k2, C=feat_c,
                        VW=vw, SANITIZE=sanitize, HAS_RAY=has_ray, READ_H=read_h,
                        USE_R5=use_r5, ROW_SRC=row_src, num_stages=1,
                        num_warps=num_warps,
                    )  # fmt: skip
                    if use_r5:
                        if mc > row32.shape[0]:
                            row32 = torch.empty(mc, 32, device=dev, dtype=dtype)
                        _seg_sum_r5_kernel[(mc,)](
                            out_t, row_t0, row_t1, row32, num_warps=1
                        )
                        hc, gc = _unpack_sym6(row32[:mc])
                        H_tt[ord_f] = hc
                        g_t[ord_f] = gc
                    else:
                        if mc > row_h.shape[0]:
                            row_h = torch.empty(mc, 6, 6, device=dev, dtype=dtype)
                            row_g = torch.empty(mc, 6, device=dev, dtype=dtype)
                        _seg_sum_r0_kernel[(mc,)](
                            out_t, gb_t, row_t0, row_t1, row_h, row_g, num_warps=1
                        )
                        H_tt[ord_f] = row_h[:mc]
                        g_t[ord_f] = row_g[:mc]
                del out_t, gb_t
        else:
            nblk = triton.cdiv(P, block_p)
            if read_h:
                if hbuf.shape != (5, m, P) or not hbuf.is_contiguous():
                    raise ValueError(
                        f"feat['handoff_read'] must be contiguous (5, {m}, {P}), "
                        f"got {tuple(hbuf.shape)}"
                    )
            max_rows_any = max(
                [int(ch[0].shape[0]) for ch in chunks_free]
                + [int(o.shape[0]) for o in chunks_froz]
                + [1]
            )
            if use_r5:
                Hb_c = torch.empty(max_rows_any, nblk, 32, device=dev, dtype=dtype)
                gb_c = empty
            else:
                Hb_c = torch.empty(max_rows_any, nblk, 6, 6, device=dev, dtype=dtype)
                gb_c = torch.empty(max_rows_any, nblk, 6, device=dev, dtype=dtype)
            hbuf_arg = hbuf if read_h else Hb_c
            m_stride = m * P
            csr_off = empty_l
            csr_p = empty_i

            for ord_c, c_slots, c_src, c_seg in chunks_free:
                mc = int(ord_c.shape[0])
                if mc == 0:
                    continue
                _blocks_feat_pose_tgt_kernel[(nblk, mc)](
                    *common, k1s_c, k1t_c, k2s_c, k2t_c, asps_c, aspt_c, inv_n, ord_c,
                    Hb_c, gb_c, hp, gp, v_ptr, vd_ptr, live_arg, *fargs, P,
                    min_depth, rx, ry, rv, hbuf_arg, m_stride, BLOCK_P=block_p,
                    NEED_LAND=True, HAS_K2=has_k2, HAS_LIVE=has_live, C=feat_c, VW=vw,
                    SANITIZE=sanitize, HAS_RAY=has_ray, READ_H=read_h, USE_R5=use_r5,
                    ROW_SRC=row_src, num_stages=1, num_warps=num_warps,
                )  # fmt: skip
                if use_r5:
                    hc, gc = _unpack_sym6(Hb_c[:mc].sum(1))
                    H_tt[ord_c] = hc
                    g_t[ord_c] = gc
                else:
                    H_tt[ord_c] = Hb_c[:mc].sum(1)
                    g_t[ord_c] = gb_c[:mc].sum(1)
                if c_src.shape[0] > 0:
                    _reduce_hg_chunk_kernel[(triton.cdiv(P, 256), c_src.shape[0])](
                        hp, gp, c_slots, c_src, c_seg, live_arg,
                        land["h"], land["g"], P, BP=256, HAS_LIVE=has_live,
                        num_warps=4,
                    )  # fmt: skip

            for ord_f in chunks_froz:
                mc = int(ord_f.shape[0])
                if mc == 0:
                    continue
                _blocks_feat_pose_tgt_kernel[(nblk, mc)](
                    *common, k1s_c, k1t_c, k2s_c, k2t_c, asps_c, aspt_c, inv_n, ord_f,
                    Hb_c, gb_c, hp, gp, v_ptr, vd_ptr, live_arg, *fargs, P,
                    min_depth, rx, ry, rv, hbuf_arg, m_stride, BLOCK_P=block_p,
                    NEED_LAND=False, HAS_K2=has_k2, HAS_LIVE=has_live, C=feat_c, VW=vw,
                    SANITIZE=sanitize, HAS_RAY=has_ray, READ_H=read_h, USE_R5=use_r5,
                    ROW_SRC=row_src, num_stages=1, num_warps=num_warps,
                )  # fmt: skip
                if use_r5:
                    hc, gc = _unpack_sym6(Hb_c[:mc].sum(1))
                    H_tt[ord_f] = hc
                    g_t[ord_f] = gc
                else:
                    H_tt[ord_f] = Hb_c[:mc].sum(1)
                    g_t[ord_f] = gb_c[:mc].sum(1)
            del Hb_c, gb_c

        del hp, gp
        H_full, g_full, bad_u8 = expand_pose_adjoint(
            H_tt, g_t, common[10], common[11], return_bad=True
        )
        n_seg = seg_all.shape[0] - 1
        if need and n_seg > 0:
            check_free = len(chunks_froz) > 0
            for s0 in range(0, n_seg, 65532):
                ns = min(65532, n_seg - s0)
                _reduce_pose_own_v_kernel[(triton.cdiv(P, 256), ns)](
                    land["V"], land["vown"], vdst, common[4],
                    seg_all[s0 : s0 + ns + 1], common[10], common[11], bad_u8,
                    live_arg, rx, ry, rv, common[1], common[2], row_free, P,
                    min_depth, VW=vw, BP=256, HAS_LIVE=has_live, USE_3COMP=has_ray,
                    CHECK_FREE=check_free, num_warps=4,
                )  # fmt: skip
        m_fb = int(H_full.shape[0])
        if m_fb > 0:
            fb_hbuf = hbuf if read_h else empty
            fb_hstride = int(csr_p.shape[0]) if use_csr else m * P
            use_dot64 = _fallback_dot64(H_full.device)
            _feat_direct_fallback_kernel[(m_fb,)](
                *common, k1s_c, k1t_c, k2s_c, k2t_c, asps_c, aspt_c, inv_n,
                bad_u8, H_full, g_full,
                live_arg, *fargs, P, min_depth,
                csr_off, csr_p, rx, ry, rv, fb_hbuf, fb_hstride,
                int(has_live), int(use_csr),
                BLOCK_P=32 if use_dot64 else 8, HAS_K2=has_k2, C=feat_c,
                HAS_RAY=has_ray, READ_H=read_h, USE_DOT64=use_dot64,
                ROW_SRC=row_src, num_stages=1, num_warps=4,
            )  # fmt: skip
            if need and n_seg > 0 and P > 0:
                for s0 in range(0, n_seg, 65532):
                    ns = min(65532, n_seg - s0)
                    _feat_direct_fallback_v_kernel[(ns,)](
                        *common, k1s_c, k1t_c, k2s_c, k2t_c, asps_c, aspt_c, inv_n,
                        seg_all[s0 : s0 + ns + 1], bad_u8, v_ptr, vown_ptr,
                        live_arg, *fargs, P, min_depth,
                        csr_off, csr_p, row_free, rx, ry, rv, fb_hbuf, fb_hstride,
                        int(has_live), int(use_csr),
                        BLOCK_P=128, HAS_K2=has_k2, C=feat_c,
                        HAS_RAY=has_ray, READ_H=read_h, ROW_SRC=row_src,
                        num_stages=1, num_warps=4,
                    )  # fmt: skip
    return H_full, g_full
