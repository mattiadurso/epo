"""The residual-only row kernel: the line search's cost and the per-row
valid counts (``n_valid``) of the Jacobian pass.
"""

import torch
import triton
import triton.language as tl

from epo.triton_dev.lm_helpers.system.common import (
    _aspect,
    _common,
    _feat_args,
    _feat_channels,
    _feat_list,
    _k1,
    _k2,
    _list_edges,
    _project,
    _project_cached_ray,
    _ray_args,
    _sample_dt,
    _sample_feat,
    _sample_feat_n2,
    _sample_feat_norm,
    _tangent,
)


@triton.jit
def _cost_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, rho_ptr, cnt_ptr,
    bin_ptr, live_ptr, order_ptr, site_ptr, n_site, maps_ptr, srcf_ptr,
    ftgt_ptr, fsc_ptr, fidx_ptr, fnidx_ptr, K, fcut_ptr, Hf, Wf, P, Hc, Wc,
    clamp_max, huber_delta, min_depth, ew_ptr, ph_ptr, pw_ptr,
    ray_x_ptr, ray_y_ptr, ray_v_ptr,
    hbuf_ptr, M_stride,
    BLOCK_P: tl.constexpr, HAS_K2: tl.constexpr, HAS_BIN: tl.constexpr,
    KF: tl.constexpr, HAS_LIVE: tl.constexpr, SITE: tl.constexpr,
    FEAT: tl.constexpr, C: tl.constexpr, HAS_LIST: tl.constexpr,
    HAS_EW: tl.constexpr, PHOTO: tl.constexpr, PHOTO_W: tl.constexpr,
    HAS_RAY: tl.constexpr = False, WRITE_H: tl.constexpr = False,
    ROW_SRC: tl.constexpr = False,  # srcf indexed by row (M, P, C), not image (N, P, C)
):  # fmt: skip
    """Per-row clamped-Huber cost (per block) and valid-edge count.

    Grid ``(ceil(P / BLOCK_P), rows)``, the edge block the fast axis and
    program ``j`` of the slow axis scoring row ``order[j]`` (the rows in
    target-major order): the programs resident at any moment then sample
    one target image's fields, which stay in L2 between them (grouped
    program ordering for cache reuse, as in Triton's matmul tutorial, "L2
    cache optimizations"). One program scores ``BLOCK_P`` edges
    of one row and stores its partial sum in ``rho[row, block]``; the host
    sums the blocks in a fixed order (float atomics would make the cost, and
    so LM's accept / stop decisions, vary from run to run) and divides by
    the count, giving EPO's per-row masked mean. The count is an integer, so
    its atomics are exact.

    With ``HAS_BIN`` the field stack holds ``KF`` fields per image and edge
    ``p`` of row ``row`` samples field ``tgt * KF + bin[row, p]`` (oriented
    nearest-neighbour fields after Canny-VO, Zhou, Li, Kneip, IEEE T-RO
    2019, Sec. V); without it the per-row scalar index is used unchanged.

    With ``HAS_LIVE``, ``live[i]`` bounds image ``i``'s valid edges (none at
    ``p >= live[i]``): a block past it stores the zero it would sum to and
    skips the projection. With ``SITE``, ``site`` (``(n_site, Hc, Wc, 3)``)
    turns the field residual into the sub-pixel point-to-tangent one
    (:func:`_tangent`). With ``FEAT`` the row's cost is the featuremetric
    term's Tukey cost over the feature points (``pad`` is their mask;
    :func:`_sample_feat`), the count theirs. With ``HAS_LIST`` the edge
    block walks the row's edge list (``fidx (m, K)``, ``fnidx (m,)`` long),
    not ``0 .. P``: a block past the list stores its zero.
    """
    blk = tl.program_id(0)
    nblk = tl.num_programs(0)
    row = tl.load(order_ptr + tl.program_id(1))
    row64 = row.to(tl.int64)
    if FEAT:
        ftgt = tl.load(ftgt_ptr + row)
        if ftgt < 0:
            tl.store(rho_ptr + row64 * nblk + blk, 0.0)
            return
    if HAS_LIST:
        if blk * BLOCK_P >= tl.load(fnidx_ptr + row):
            tl.store(rho_ptr + row64 * nblk + blk, 0.0)
            return
        p = _list_edges(fidx_ptr, row, blk, K, P, BLOCK_P)
    else:
        p = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    # Per-row camera scalars; the effective focal is f (1 + alpha) in x and
    # f (1 + alpha) aspect in y.
    src = tl.load(src_ptr + row)
    src64 = src.to(tl.int64)
    if HAS_LIVE:
        if blk * BLOCK_P >= tl.load(live_ptr + src):
            tl.store(rho_ptr + row64 * nblk + blk, 0.0)
            return
    tgt = tl.load(tgt_ptr + row)
    ft = tl.load(kt_ptr + 3 * row) * (1.0 + tl.load(alt_ptr + row))
    cxt = tl.load(kt_ptr + 3 * row + 1)
    cyt = tl.load(kt_ptr + 3 * row + 2)
    fty = ft * tl.load(aspt_ptr + row)
    r = rts_ptr + 9 * row
    if FEAT and HAS_RAY:
        valid, u, v, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = _project_cached_ray(
            p, src, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr, a_ptr, P,
            ft, fty, cxt, cyt,
            tl.load(r), tl.load(r + 1), tl.load(r + 2),
            tl.load(r + 3), tl.load(r + 4), tl.load(r + 5),
            tl.load(r + 6), tl.load(r + 7), tl.load(r + 8),
            tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
            tl.load(tts_ptr + 3 * row + 2),
            tl.load(hw_ptr + 2 * row).to(tl.float32),
            tl.load(hw_ptr + 2 * row + 1).to(tl.float32), min_depth,
            tl.load(k1t_ptr + row), tl.load(k2t_ptr + row) if HAS_K2 else 0.0,
            HAS_K2,
        )  # fmt: skip
    else:
        fs = tl.load(ks_ptr + 3 * row) * (1.0 + tl.load(als_ptr + row))
        cxs = tl.load(ks_ptr + 3 * row + 1)
        cys = tl.load(ks_ptr + 3 * row + 2)
        fsy = fs * tl.load(asps_ptr + row)
        valid, u, v, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = _project(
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
    if FEAT:
        if WRITE_H:
            valid, rho, l11, l21, r1, l22, r2 = _sample_feat(
                maps_ptr, srcf_ptr, ftgt, tl.load(fsc_ptr + 2 * row),
                tl.load(fsc_ptr + 2 * row + 1), tl.load(fcut_ptr + row), 1.0,
                row if ROW_SRC else src, p, P, u, v, valid, Hf, Wf, C, BLOCK_P,
            )  # fmt: skip
            hmask = p < P
            h0 = row64 * P + p
            h1 = h0 + M_stride
            h2 = h1 + M_stride
            h3 = h2 + M_stride
            h4 = h3 + M_stride
            if hbuf_ptr.dtype.element_ty == tl.float16:
                l11 = tl.minimum(tl.maximum(l11, -65504.0), 65504.0)
                l21 = tl.minimum(tl.maximum(l21, -65504.0), 65504.0)
                r1 = tl.minimum(tl.maximum(r1, -65504.0), 65504.0)
                l22 = tl.minimum(tl.maximum(l22, -65504.0), 65504.0)
                r2 = tl.minimum(tl.maximum(r2, -65504.0), 65504.0)
            tl.store(hbuf_ptr + h0, l11, mask=hmask)
            tl.store(hbuf_ptr + h1, l21, mask=hmask)
            tl.store(hbuf_ptr + h2, r1, mask=hmask)
            tl.store(hbuf_ptr + h3, l22, mask=hmask)
            tl.store(hbuf_ptr + h4, r2, mask=hmask)
        else:
            valid, n2 = _sample_feat_n2(
                maps_ptr, srcf_ptr, ftgt, tl.load(fsc_ptr + 2 * row),
                tl.load(fsc_ptr + 2 * row + 1), row if ROW_SRC else src, p, P, u, v,
                valid, Hf, Wf, C, BLOCK_P,
            )  # fmt: skip
            cutoff = tl.load(fcut_ptr + row)
            c2 = cutoff * cutoff
            inside = valid & (n2 < c2)
            tk = 1.0 - n2 / c2
            rho = tl.where(
                inside, c2 / 6 * (1.0 - tk * tk * tk), tl.where(valid, c2 / 6, 0.0)
            )
    else:
        if HAS_BIN:
            fld = tgt * KF + tl.load(bin_ptr + row64 * P + p, mask=valid, other=0).to(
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
            sh = (
                tl.load(ph_ptr + row64 * P + p, mask=valid, other=0.0) if PHOTO else 0.0
            )
            val, gx, gy = _tangent(
                site_ptr, n_site, tgt, u, v, Hc, Wc, valid, val, gx, gy, clamp_max, sh,
                zmask,
            )  # fmt: skip
        else:
            if HAS_BIN:
                val, gx, gy = _sample_dt(
                    dt_ptr, fld, u, v, Hc, Wc, valid, False, HAS_BIN
                )
            else:
                val, gx, gy = _sample_dt(dt_ptr, tgt, u, v, Hc, Wc, valid, False, False)
        # The residual is the distance to the nearest target edge (>= 0). It
        # is clamped, so a mismatched edge costs a constant, then Huber-ed.
        res = tl.where(valid, val, 0.0)
        rc = tl.minimum(res, clamp_max)
        rho = tl.where(
            rc <= huber_delta, 0.5 * rc * rc, huber_delta * (rc - 0.5 * huber_delta)
        )
        if HAS_EW:  # the soft mutual check's per-edge weight
            rho = rho * tl.load(ew_ptr + src64 * P + p, mask=valid, other=0.0)
        if PHOTO_W:  # the photometric match's per-lane weight
            rho = rho * tl.load(pw_ptr + row64 * P + p, mask=valid, other=0.0)
    tl.store(rho_ptr + row64 * nblk + blk, tl.sum(tl.where(valid, rho, 0.0)))
    tl.atomic_add(cnt_ptr + row, tl.sum(valid.to(tl.int32)))


@triton.jit(do_not_specialize=("Hf", "Wf", "P", "NNZ"))
def _cost_feat_csr_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr,
    tile_row_ptr, tile_off_ptr, csr_off_ptr, csr_p_ptr, fnidx_ptr,
    rho_t_ptr, cnt_ptr,
    maps_ptr, srcf_ptr, ftgt_ptr, fsc_ptr, fcut_ptr, Hf, Wf, P, min_depth,
    ray_x_ptr, ray_y_ptr, ray_v_ptr, hbuf_ptr, NNZ,
    BLOCK_P: tl.constexpr, HAS_K2: tl.constexpr, C: tl.constexpr,
    HAS_RAY: tl.constexpr = False, WRITE_H: tl.constexpr = False,
    ROW_SRC: tl.constexpr = False,  # srcf indexed by row (M, P, C), not image (N, P, C)
):  # fmt: skip
    """Target-major flat-CSR featuremetric cost kernel with optional M2 handoff.

    Grid ``(T,)`` over compact target-major CSR tiles ``(tile_row, tile_off)``
    with zero padding waste. With ``WRITE_H``, writes pre-``inv_n`` whitened
    tuples coalesced into ``hbuf`` viewed as ``(5, NNZ)`` (reusing the dense
    ``(5, M, P)`` persistent handoff buffer with zero extra VRAM).
    """
    tid = tl.program_id(0)
    row = tl.load(tile_row_ptr + tid)
    ftgt = tl.load(ftgt_ptr + row)
    if ftgt < 0:
        tl.store(rho_t_ptr + tid, 0.0)
        return
    off = tl.load(tile_off_ptr + tid)
    n_row = tl.load(fnidx_ptr + row)
    s = off + tl.arange(0, BLOCK_P)
    sm = s < n_row
    e = tl.load(csr_off_ptr + row).to(tl.int64) + s.to(tl.int64)
    p = tl.load(csr_p_ptr + e, mask=sm, other=P)
    src = tl.load(src_ptr + row)
    ft = tl.load(kt_ptr + 3 * row) * (1.0 + tl.load(alt_ptr + row))
    cxt = tl.load(kt_ptr + 3 * row + 1)
    cyt = tl.load(kt_ptr + 3 * row + 2)
    fty = ft * tl.load(aspt_ptr + row)
    r = rts_ptr + 9 * row
    if HAS_RAY:
        valid, u, v, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = _project_cached_ray(
            p, src, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr, a_ptr, P,
            ft, fty, cxt, cyt,
            tl.load(r), tl.load(r + 1), tl.load(r + 2),
            tl.load(r + 3), tl.load(r + 4), tl.load(r + 5),
            tl.load(r + 6), tl.load(r + 7), tl.load(r + 8),
            tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
            tl.load(tts_ptr + 3 * row + 2),
            tl.load(hw_ptr + 2 * row).to(tl.float32),
            tl.load(hw_ptr + 2 * row + 1).to(tl.float32), min_depth,
            tl.load(k1t_ptr + row), tl.load(k2t_ptr + row) if HAS_K2 else 0.0,
            HAS_K2,
        )  # fmt: skip
    else:
        fs = tl.load(ks_ptr + 3 * row) * (1.0 + tl.load(als_ptr + row))
        cxs = tl.load(ks_ptr + 3 * row + 1)
        cys = tl.load(ks_ptr + 3 * row + 2)
        fsy = fs * tl.load(asps_ptr + row)
        valid, u, v, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = _project(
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
    valid = valid & sm
    if WRITE_H:
        valid, rho, l11, l21, r1, l22, r2 = _sample_feat(
            maps_ptr, srcf_ptr, ftgt, tl.load(fsc_ptr + 2 * row),
            tl.load(fsc_ptr + 2 * row + 1), tl.load(fcut_ptr + row), 1.0,
            row if ROW_SRC else src, p, P, u, v, valid, Hf, Wf, C, BLOCK_P,
        )  # fmt: skip
        nnz64 = NNZ.to(tl.int64)
        if hbuf_ptr.dtype.element_ty == tl.float16:
            l11 = tl.minimum(tl.maximum(l11, -65504.0), 65504.0)
            l21 = tl.minimum(tl.maximum(l21, -65504.0), 65504.0)
            r1 = tl.minimum(tl.maximum(r1, -65504.0), 65504.0)
            l22 = tl.minimum(tl.maximum(l22, -65504.0), 65504.0)
            r2 = tl.minimum(tl.maximum(r2, -65504.0), 65504.0)
        tl.store(hbuf_ptr + e, l11, mask=sm)
        tl.store(hbuf_ptr + e + nnz64, l21, mask=sm)
        tl.store(hbuf_ptr + e + 2 * nnz64, r1, mask=sm)
        tl.store(hbuf_ptr + e + 3 * nnz64, l22, mask=sm)
        tl.store(hbuf_ptr + e + 4 * nnz64, r2, mask=sm)
    else:
        valid, n2 = _sample_feat_n2(
            maps_ptr, srcf_ptr, ftgt, tl.load(fsc_ptr + 2 * row),
            tl.load(fsc_ptr + 2 * row + 1), row if ROW_SRC else src, p, P, u, v, valid,
            Hf, Wf, C, BLOCK_P,
        )  # fmt: skip
        cutoff = tl.load(fcut_ptr + row)
        c2 = cutoff * cutoff
        inside = valid & (n2 < c2)
        tk = 1.0 - n2 / c2
        rho = tl.where(
            inside, c2 / 6 * (1.0 - tk * tk * tk), tl.where(valid, c2 / 6, 0.0)
        )
    tl.store(rho_t_ptr + tid, tl.sum(tl.where(valid, rho, 0.0)))
    tl.atomic_add(cnt_ptr + row, tl.sum(valid.to(tl.int32)))


@triton.jit
def _seg_sum_1d_kernel(in_ptr, row_t0_ptr, row_t1_ptr, out_ptr):
    """Deterministic per-row sum of contiguous CSR tile partials ``in_ptr[t0:t1]``."""
    row = tl.program_id(0)
    t0 = tl.load(row_t0_ptr + row)
    t1 = tl.load(row_t1_ptr + row)
    acc = 0.0
    for t in range(t0, t1):
        acc += tl.load(in_ptr + t)
    tl.store(out_ptr + row, acc)


def _cost_csr_tile_plan(lst, order, order_c, m, block_p):
    """Cached target-major flat CSR tile schedule for :func:`_cost_feat_csr_kernel`.

    Uses a single-slot identity+version cache keyed on the caller's ``order``
    tensor (never the ephemeral ``order_c`` contiguous copy) to prevent CUDA
    allocator pointer-reuse (ABA) hits and unbounded cache growth.
    """
    cache = lst.setdefault("tile_cache", {})
    key = ("cost", int(block_p))
    if order is None:
        ord_ver = None
    else:
        try:
            ord_ver = order._version
        except RuntimeError:
            ord_ver = None
    cached = cache.get(key)
    if (
        cached is not None
        and cached[0] is order
        and (order is None or (ord_ver is not None and cached[1] == ord_ver))
        and cached[2] == m
    ):
        return cached[3]
    dev = order_c.device
    ord_r = order_c.long()
    nidx = lst["nidx"]
    nt = (nidx[ord_r].long() + block_p - 1) // block_p
    total_t = int(nt.sum().item())
    if total_t > 0:
        tile_ord = torch.repeat_interleave(
            torch.arange(m, device=dev, dtype=torch.int64), nt
        )
        tile_row = ord_r[tile_ord].to(torch.int32).contiguous()
        nt_start = torch.cumsum(nt, 0) - nt
        tile_k = (
            torch.arange(total_t, device=dev, dtype=torch.int64) - nt_start[tile_ord]
        )
        tile_off = (tile_k * block_p).to(torch.int32).contiguous()
        row_t0 = torch.empty(m, device=dev, dtype=torch.int32)
        row_t1 = torch.empty(m, device=dev, dtype=torch.int32)
        row_t0[ord_r] = nt_start.to(torch.int32)
        row_t1[ord_r] = (nt_start + nt).to(torch.int32)
    else:
        empty_i = torch.empty(0, device=dev, dtype=torch.int32)
        tile_row = empty_i
        tile_off = empty_i
        row_t0 = torch.zeros(m, device=dev, dtype=torch.int32)
        row_t1 = torch.zeros(m, device=dev, dtype=torch.int32)
    plan = (tile_row, tile_off, row_t0, row_t1, total_t)
    if order is None or ord_ver is not None:
        cache[key] = (order, ord_ver, m, plan)
    return plan


def lm_rows_cost_triton(  # noqa: PLR0913
    edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t, R_ts, t_ts,
    hw_t, dt, clamp_max=10.0, huber_delta=1.0, min_depth=1e-3, block_p=None,
    k1_s=None, k1_t=None, k2_s=None, k2_t=None, asp_s=None, asp_t=None,
    bins=None, n_fields=1, partials=False, live=None, order=None, site=None,
    feat=None, num_warps=None, ew=None, ph=None, pw=None,
):  # fmt: skip
    """Per-row clamped-Huber cost and valid-edge count.

    Args:
        edges: ``(N, P, 2)`` edge pixels of every image.
        depth: ``(N, P)`` raw depth at those pixels.
        a: ``(N, P)`` per-edge depth scale (``z' = z (1 + a)``).
        pad: ``(N, P)`` bool, valid (non-padding, positive-depth) edges.
        src: ``(m,)`` source image of each row.
        tgt: ``(m,)`` target image of each row.
        k_s: ``(m, 3)`` source ``[f, cx, cy]``.
        alpha_s: ``(m,)`` source focal scale.
        k_t: ``(m, 3)`` target ``[f, cx, cy]``.
        alpha_t: ``(m,)`` target focal scale.
        R_ts: ``(m, 3, 3)`` source-to-target rotation from
            :func:`lm_helpers.rotations.relative_pose`.
        t_ts: ``(m, 3)`` source-to-target translation.
        hw_t: ``(m, 2)`` int ``(H, W)`` of the target image.
        dt: ``(N, 1, Hc, Wc)`` distance fields.
        clamp_max: Residual clamp in px.
        huber_delta: Huber threshold in px.
        min_depth: Lower clamp of the corrected depth.
        block_p: Edges per program (``None``: 256, or with ``feat`` 128 for
            ``C <= 8`` and 64 otherwise). At 512 the
            Jacobian kernel needs more shared memory than it can get and runs
            4x slower; 1024 does not fit.
        k1_s: ``(m,)`` source radial distortion (``None``: 0).
        k1_t: ``(m,)`` target radial distortion (``None``: 0).
        k2_s: ``(m,)`` fixed second radial term of the source camera
            (``None``: the one-term model, compiled without it).
        k2_t: ``(m,)`` same for the target camera; given with ``k2_s``.
        asp_s: ``(m,)`` source ``f_y / f_x``, the image resize's anisotropy
            (``None``: 1); ``f_y = f (1 + alpha) aspect``.
        asp_t: ``(m,)`` same for the target camera.
        bins: ``(m, P)`` uint8 field index of each edge within its target's
            ``n_fields`` oriented fields (``dt`` then holds ``N n_fields``
            fields, image-major); ``None``: one field per image.
        n_fields: Fields per image in ``dt`` (with ``bins``).
        partials: Return the per-block partial sums ``(m, n_blocks)`` of the
            Huber terms instead of the per-row cost (the caller reduces them).
        live: ``(N,)`` int32, no valid edge of image ``i`` at ``p >=
            live[i]``: the blocks past it are skipped (``None``: none).
        order: ``(m,)`` int32 permutation, the order the programs take the
            rows in (target-major for L2 reuse of the fields; the result
            does not depend on it). ``None``: row order.
        site: ``(N, Hc, Wc, 3)`` maps of :func:`lm_helpers.tangent.site_maps`:
            the sub-pixel point-to-tangent residual replaces the field's
            (``None``: the field residual, compiled without it).
        feat: the featuremetric term's inputs (``None``: the field residual):
            ``maps (N, Hf, Wf, C)`` channel-last maps (``C`` a power of two),
            ``src (N, P, C)`` (or ``(M, P, C)`` with ``row_src=True``) the
            edges' reference features, ``tgt (m,)``
            int32 map of each row (``-1``: no map, no valid edge), ``scale
            (m, 2)`` map over working frame per axis, the Tukey ``cutoff``
            and ``list`` (``None``: every edge; else each row scores only
            the edges of its list, ``lm_helpers.system.edge_lists``, and its
            ``n_off`` unlisted edges count as past the cutoff); ``pad`` is
            then the feature points' mask. The row's cost is their Tukey
            cost, as ``lm_helpers.residuals._feature_terms``
            (``_sample_feat``).
        num_warps: Warps per program (``None``: 4, or 8 with ``feat`` and
            ``C > 8``).
        ew: ``(N, P)`` per-edge weight of the field term's Huber cost (the
            soft mutual check, ``lm_helpers.mutual.mutual_weights``; ``None``:
            1, compiled without it). The valid count stays unweighted.
        ph: ``(m, P)`` per-lane photometric shift of the tangent residual
            (``lm_helpers.photo``; ``None``: none, compiled without it).
        pw: ``(m, P)`` per-lane weight of the field term's Huber cost
            (photometric float32 or visibility uint8; ``None``: 1).

    Returns:
        ``(cost_rows (m,), n_valid (m,) int32)``.
    """
    m, P = src.shape[0], depth.shape[1]
    feat_c = _feat_channels(feat)
    if block_p is None:
        if feat is not None:
            block_p = 128 if feat_c <= 8 else 64
        else:
            block_p = 256
    if num_warps is None:
        if feat is not None:
            num_warps = 4 if feat_c <= 8 else 8
        else:
            num_warps = 4
    lst = feat.get("list") if feat is not None else None
    if lst is not None:
        live = None  # the lists hold live edges only
    use_csr = bool(
        feat is not None and lst is not None and "csr_p" in lst and not partials
    )
    cnt = torch.zeros(m, device=depth.device, dtype=torch.int32)
    order_c = (
        torch.arange(m, device=depth.device, dtype=torch.int32)
        if order is None
        else order.contiguous()
    )
    common = _common(
        edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
        R_ts, t_ts, hw_t, dt,
    )  # fmt: skip
    k1s_c, k1t_c = _k1(k1_s, alpha_s), _k1(k1_t, alpha_t)
    k2_c = _k2(k2_s, k2_t, alpha_s)
    asps_c, aspt_c = _aspect(asp_s, alpha_s), _aspect(asp_t, alpha_t)
    fargs = _feat_args(feat, alpha_s)
    rx, ry, rv, has_ray = _ray_args(feat, common[0], common[3])
    row_src = bool(feat is not None and feat.get("row_src", False))
    if use_csr:
        tile_row, tile_off, row_t0, row_t1, total_t = _cost_csr_tile_plan(
            lst, order, order_c, m, block_p
        )
        csr_p = lst["csr_p"].contiguous()
        csr_off = lst["csr_off"].contiguous()
        nnz = int(csr_p.shape[0])
        hbuf = feat.get("handoff_write")
        write_h = hbuf is not None
        if write_h:
            if hbuf.numel() < 5 * nnz or not hbuf.is_contiguous():
                raise ValueError(
                    f"feat['handoff_write'] must be contiguous with >= {5 * nnz} "
                    f"elements for CSR mode, got shape {tuple(hbuf.shape)}"
                )
        rho = torch.zeros(m, device=depth.device, dtype=torch.float32)
        if total_t > 0 and m > 0:
            rho_t = torch.empty(total_t, device=depth.device, dtype=torch.float32)
            hbuf_arg = hbuf if write_h else rho_t
            with torch.cuda.device(depth.device):
                _cost_feat_csr_kernel[(total_t,)](
                    common[0], common[1], common[2], common[3], common[4],
                    common[6], common[7], common[8], common[9], common[10], common[11],
                    common[12], k1s_c, k1t_c, *k2_c, asps_c, aspt_c,
                    tile_row, tile_off, csr_off, csr_p, lst["nidx"].contiguous(),
                    rho_t, cnt, fargs[0], fargs[1], fargs[2], fargs[3], fargs[7],
                    fargs[8], fargs[9], P, min_depth, rx, ry, rv, hbuf_arg, nnz,
                    BLOCK_P=block_p, HAS_K2=k2_s is not None, C=feat_c,
                    HAS_RAY=has_ray, WRITE_H=write_h, ROW_SRC=row_src,
                    num_stages=1, num_warps=num_warps,
                )  # fmt: skip
                _seg_sum_1d_kernel[(m,)](rho_t, row_t0, row_t1, rho, num_warps=1)
        cut = feat["cutoff"]
        c2_6 = (
            (cut.double().square() / 6.0).to(rho.dtype)
            if torch.is_tensor(cut)
            else (float(cut) ** 2 / 6.0)
        )
        n_off = lst["n_off"]
        rho = torch.where(n_off > 0, rho + n_off.to(rho.dtype) * c2_6, rho)
        cnt = cnt + n_off
        return rho / cnt.clamp(min=1).to(rho.dtype), cnt

    if lst is not None and "idx" not in lst:
        raise ValueError(
            "csr_only edge list lacks 'idx'/'plans'; supported only with full-slice "
            "CSR cost/pose_only kernels (partials=False)"
        )
    nblk = triton.cdiv(P if lst is None else lst["idx"].shape[1], block_p)
    rho = torch.empty(m, nblk, device=depth.device, dtype=torch.float32)
    bins_c = alpha_s if bins is None else bins.contiguous()
    live_arg = src if live is None else live
    site_c = alpha_s if site is None else site
    n_site = 0 if site is None else site.shape[0]
    ew_c = alpha_s if ew is None else ew.contiguous()
    ph_c = alpha_s if ph is None else ph.contiguous()
    pw_c = alpha_s if pw is None else pw.contiguous()
    hbuf = feat.get("handoff_write") if (feat is not None and lst is None) else None
    write_h = hbuf is not None
    if write_h:
        if hbuf.shape != (5, m, P) or not hbuf.is_contiguous():
            raise ValueError(
                f"feat['handoff_write'] must be contiguous (5, {m}, {P}), "
                f"got {tuple(hbuf.shape)}"
            )
    hbuf_arg = hbuf if write_h else rho
    m_stride = m * P
    launch_kw = {"num_stages": 1} if feat is not None else {}
    with torch.cuda.device(depth.device):
        for row0 in range(0, m, 65532):
            nm = min(65532, m - row0)
            _cost_kernel[(nblk, nm)](
                *common, k1s_c, k1t_c, *k2_c, asps_c, aspt_c, rho, cnt,
                bins_c, live_arg, order_c[row0 : row0 + nm], site_c, n_site,
                *fargs, P, dt.shape[-2], dt.shape[-1], clamp_max, huber_delta,
                min_depth, ew_c, ph_c, pw_c, rx, ry, rv, hbuf_arg, m_stride,
                BLOCK_P=block_p, HAS_K2=k2_s is not None, HAS_BIN=bins is not None,
                KF=n_fields, HAS_LIVE=live is not None, SITE=site is not None,
                FEAT=feat is not None, C=feat_c, HAS_LIST=_feat_list(feat),
                HAS_EW=ew is not None, PHOTO=ph is not None,
                PHOTO_W=pw is not None, HAS_RAY=has_ray, WRITE_H=write_h,
                ROW_SRC=row_src, num_warps=num_warps, **launch_kw,
            )  # fmt: skip
    if partials:
        return rho, cnt
    rho = rho.sum(1)  # per-block partials, in a fixed order
    if lst is not None:  # the unlisted edges, past the cutoff (c^2 / 6 each)
        cut = feat["cutoff"]
        c2_6 = (
            (cut.double().square() / 6.0).to(rho.dtype)
            if torch.is_tensor(cut)
            else (float(cut) ** 2 / 6.0)
        )
        n_off = lst["n_off"]
        rho = torch.where(n_off > 0, rho + n_off.to(rho.dtype) * c2_6, rho)
        cnt = cnt + n_off
    return rho / cnt.clamp(min=1).to(rho.dtype), cnt


@triton.jit(do_not_specialize=("K", "Hf", "Wf", "P", "L"))
def _feat_norms_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr,
    live_ptr, order_ptr, maps_ptr, srcf_ptr, ftgt_ptr, fsc_ptr,
    fidx_ptr, fnidx_ptr, K, fcut_ptr, Hf, Wf, P, L, min_depth,
    norm_ptr, valid_ptr, ray_x_ptr, ray_y_ptr, ray_v_ptr,
    BLOCK_P: tl.constexpr, HAS_K2: tl.constexpr, HAS_LIVE: tl.constexpr,
    C: tl.constexpr, HAS_LIST: tl.constexpr, HAS_RAY: tl.constexpr = False,
    ROW_SRC: tl.constexpr = False,
):  # fmt: skip
    """Per-row featuremetric residual norms and validity mask.

    Writes directly to original ascending row positions ``row`` while walking
    rows in target-major ``order`` for L2 reuse of target feature maps.
    ``norm_ptr`` and ``valid_ptr`` are pre-zeroed so skipped blocks (past
    ``fnidx`` / ``live`` or on pyramid-level rows with ``ftgt < 0``) exit
    immediately.
    """
    blk = tl.program_id(0)
    row = tl.load(order_ptr + tl.program_id(1))
    ftgt = tl.load(ftgt_ptr + row)
    if ftgt < 0:
        return
    slot = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    if HAS_LIST:
        if blk * BLOCK_P >= tl.load(fnidx_ptr + row):
            return
        p = _list_edges(fidx_ptr, row, blk, K, P, BLOCK_P)
    else:
        p = slot
    src = tl.load(src_ptr + row)
    if HAS_LIVE:
        if blk * BLOCK_P >= tl.load(live_ptr + src):
            return
    ft = tl.load(kt_ptr + 3 * row) * (1.0 + tl.load(alt_ptr + row))
    cxt = tl.load(kt_ptr + 3 * row + 1)
    cyt = tl.load(kt_ptr + 3 * row + 2)
    fty = ft * tl.load(aspt_ptr + row)
    r = rts_ptr + 9 * row
    if HAS_RAY:
        valid, u, v, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = _project_cached_ray(
            p, src, ray_x_ptr, ray_y_ptr, ray_v_ptr, depth_ptr, a_ptr, P,
            ft, fty, cxt, cyt,
            tl.load(r), tl.load(r + 1), tl.load(r + 2),
            tl.load(r + 3), tl.load(r + 4), tl.load(r + 5),
            tl.load(r + 6), tl.load(r + 7), tl.load(r + 8),
            tl.load(tts_ptr + 3 * row), tl.load(tts_ptr + 3 * row + 1),
            tl.load(tts_ptr + 3 * row + 2),
            tl.load(hw_ptr + 2 * row).to(tl.float32),
            tl.load(hw_ptr + 2 * row + 1).to(tl.float32), min_depth,
            tl.load(k1t_ptr + row), tl.load(k2t_ptr + row) if HAS_K2 else 0.0,
            HAS_K2,
        )  # fmt: skip
    else:
        fs = tl.load(ks_ptr + 3 * row) * (1.0 + tl.load(als_ptr + row))
        cxs = tl.load(ks_ptr + 3 * row + 1)
        cys = tl.load(ks_ptr + 3 * row + 2)
        fsy = fs * tl.load(asps_ptr + row)
        valid, u, v, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ = _project(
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
    ok, norm = _sample_feat_norm(
        maps_ptr, srcf_ptr, ftgt, tl.load(fsc_ptr + 2 * row),
        tl.load(fsc_ptr + 2 * row + 1), row if ROW_SRC else src, p, P, u, v, valid,
        Hf, Wf, C, BLOCK_P,
    )  # fmt: skip
    s_mask = slot < L
    out = row.to(tl.int64) * L + slot
    tl.store(norm_ptr + out, norm, mask=s_mask)
    tl.store(valid_ptr + out, ok, mask=s_mask)


def lm_feat_norms_triton(  # noqa: PLR0913
    edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t, R_ts, t_ts,
    hw_t, dt, feat, min_depth=1e-3, k1_s=None, k1_t=None, k2_s=None, k2_t=None,
    asp_s=None, asp_t=None, live=None, order=None, block_p=None, num_warps=None,
):  # fmt: skip
    """Per-row featuremetric residual norms ``(m, L)`` and validity mask."""
    m, P = src.shape[0], depth.shape[1]
    feat_c = _feat_channels(feat)
    if block_p is None:
        block_p = 128 if feat_c <= 8 else 64
    if num_warps is None:
        num_warps = 4 if feat_c <= 8 else 8
    lst = feat.get("list")
    if lst is not None:
        live = None
    if lst is not None and "idx" not in lst:
        raise ValueError(
            "csr_only edge list lacks 'idx'/'plans'; supported only with full-slice "
            "CSR cost/pose_only kernels (partials=False)"
        )
    L = P if lst is None else lst["idx"].shape[1]
    dev = depth.device
    norms = torch.zeros(m, L, device=dev, dtype=torch.float32)
    valid = torch.zeros(m, L, device=dev, dtype=torch.bool)
    if m == 0 or L == 0:
        return norms, valid
    nblk = triton.cdiv(L, block_p)
    if order is None:
        order = torch.arange(m, device=dev, dtype=torch.int32)
    order_c = order.contiguous()
    common = _common(
        edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
        R_ts, t_ts, hw_t, dt,
    )  # fmt: skip
    k1s_c, k1t_c = _k1(k1_s, alpha_s), _k1(k1_t, alpha_t)
    k2_c = _k2(k2_s, k2_t, alpha_s)
    asps_c, aspt_c = _aspect(asp_s, alpha_s), _aspect(asp_t, alpha_t)
    live_arg = src if live is None else live
    fargs = _feat_args(feat, alpha_s)
    rx, ry, rv, has_ray = _ray_args(feat, common[0], common[3])
    row_src = bool(feat is not None and feat.get("row_src", False))
    with torch.cuda.device(dev):
        for row0 in range(0, m, 65532):
            nm = min(65532, m - row0)
            _feat_norms_kernel[(nblk, nm)](
                *common, k1s_c, k1t_c, *k2_c, asps_c, aspt_c, live_arg,
                order_c[row0 : row0 + nm], *fargs, P, L, min_depth, norms, valid,
                rx, ry, rv, BLOCK_P=block_p, HAS_K2=k2_s is not None,
                HAS_LIVE=live is not None, C=feat_c, HAS_LIST=_feat_list(feat),
                HAS_RAY=has_ray, ROW_SRC=row_src, num_stages=1, num_warps=num_warps,
            )  # fmt: skip
    return norms, valid
