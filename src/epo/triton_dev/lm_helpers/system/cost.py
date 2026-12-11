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
    _sample_dt,
    _sample_feat,
    _tangent,
)


@triton.jit
def _cost_kernel(  # noqa: PLR0913
    edges_ptr, depth_ptr, a_ptr, pad_ptr, src_ptr, tgt_ptr,
    ks_ptr, kt_ptr, als_ptr, alt_ptr, rts_ptr, tts_ptr, hw_ptr, dt_ptr,
    k1s_ptr, k1t_ptr, k2s_ptr, k2t_ptr, asps_ptr, aspt_ptr, rho_ptr, cnt_ptr,
    bin_ptr, live_ptr, order_ptr, site_ptr, n_site, maps_ptr, srcf_ptr,
    ftgt_ptr, fsc_ptr, fidx_ptr, fnidx_ptr, K, cutoff, Hf, Wf, P, Hc, Wc,
    clamp_max, huber_delta, min_depth, ew_ptr, ph_ptr, pw_ptr,
    BLOCK_P: tl.constexpr, HAS_K2: tl.constexpr, HAS_BIN: tl.constexpr,
    KF: tl.constexpr, HAS_LIVE: tl.constexpr, SITE: tl.constexpr,
    FEAT: tl.constexpr, C: tl.constexpr, HAS_LIST: tl.constexpr,
    HAS_EW: tl.constexpr, PHOTO: tl.constexpr, PHOTO_W: tl.constexpr,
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
    if HAS_LIST:
        if blk * BLOCK_P >= tl.load(fnidx_ptr + row):
            tl.store(rho_ptr + row * nblk + blk, 0.0)
            return
        p = _list_edges(fidx_ptr, row, blk, K, P, BLOCK_P)
    else:
        p = blk * BLOCK_P + tl.arange(0, BLOCK_P)
    # Per-row camera scalars; the effective focal is f (1 + alpha) in x and
    # f (1 + alpha) aspect in y.
    src = tl.load(src_ptr + row)
    if HAS_LIVE:
        if blk * BLOCK_P >= tl.load(live_ptr + src):
            tl.store(rho_ptr + row * nblk + blk, 0.0)
            return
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
        valid, rho, _, _, _, _, _ = _sample_feat(
            maps_ptr, srcf_ptr, tl.load(ftgt_ptr + row), tl.load(fsc_ptr + 2 * row),
            tl.load(fsc_ptr + 2 * row + 1), cutoff, 1.0, src, p, P, u, v, valid,
            Hf, Wf, C, BLOCK_P,
        )  # fmt: skip
    else:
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
            rho = rho * tl.load(ew_ptr + src * P + p, mask=valid, other=0.0)
        if PHOTO_W:  # the photometric match's per-lane weight
            rho = rho * tl.load(pw_ptr + row * P + p, mask=valid, other=0.0)
    tl.store(rho_ptr + row * nblk + blk, tl.sum(tl.where(valid, rho, 0.0)))
    tl.atomic_add(cnt_ptr + row, tl.sum(valid.to(tl.int32)))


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
        block_p: Edges per program (``None``: 256, or 64 with ``feat``, whose
            16-tap sample runs 2x faster there with 8 warps). At 512 the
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
            ``src (N, P, C)`` the edges' reference features, ``tgt (m,)``
            int32 map of each row (``-1``: no map, no valid edge), ``scale
            (m, 2)`` map over working frame per axis, the Tukey ``cutoff``
            and ``list`` (``None``: every edge; else each row scores only
            the edges of its list, ``lm_helpers.system.edge_lists``, and its
            ``n_off`` unlisted edges count as past the cutoff); ``pad`` is
            then the feature points' mask. The row's cost is their Tukey
            cost, as ``lm_helpers.residuals._feature_terms``
            (``_sample_feat``).
        num_warps: Warps per program (``None``: 4, or 8 with ``feat``).
        ew: ``(N, P)`` per-edge weight of the field term's Huber cost (the
            soft mutual check, ``lm_helpers.mutual.mutual_weights``; ``None``:
            1, compiled without it). The valid count stays unweighted.
        ph: ``(m, P)`` per-lane photometric shift of the tangent residual
            (``lm_helpers.photo``; ``None``: none, compiled without it).
        pw: ``(m, P)`` per-lane weight of the field term's Huber cost from
            the photometric match (``lm_helpers.photo``; ``None``: 1).

    Returns:
        ``(cost_rows (m,), n_valid (m,) int32)``.
    """
    m, P = src.shape[0], depth.shape[1]
    if block_p is None:
        block_p = 64 if feat is not None else 256
    if num_warps is None:
        num_warps = 8 if feat is not None else 4
    lst = feat.get("list") if feat is not None else None
    if lst is not None:
        live = None  # the lists hold live edges only
    nblk = triton.cdiv(P if lst is None else lst["idx"].shape[1], block_p)
    rho = torch.empty(m, nblk, device=depth.device, dtype=torch.float32)
    cnt = torch.zeros(m, device=depth.device, dtype=torch.int32)
    if order is None:
        order = torch.arange(m, device=depth.device, dtype=torch.int32)
    _cost_kernel[(nblk, m)](
        *_common(edges, depth, a, pad, src, tgt, k_s, alpha_s, k_t, alpha_t,
                 R_ts, t_ts, hw_t, dt),
        _k1(k1_s, alpha_s), _k1(k1_t, alpha_t), *_k2(k2_s, k2_t, alpha_s),
        _aspect(asp_s, alpha_s), _aspect(asp_t, alpha_t), rho, cnt,
        alpha_s if bins is None else bins.contiguous(),
        src if live is None else live, order.contiguous(),
        alpha_s if site is None else site, 0 if site is None else site.shape[0],
        *_feat_args(feat, alpha_s), P, dt.shape[-2], dt.shape[-1], clamp_max,
        huber_delta, min_depth, alpha_s if ew is None else ew.contiguous(),
        alpha_s if ph is None else ph.contiguous(),
        alpha_s if pw is None else pw.contiguous(), BLOCK_P=block_p, HAS_K2=k2_s is not None, HAS_BIN=bins is not None,
        KF=n_fields, HAS_LIVE=live is not None, SITE=site is not None,
        FEAT=feat is not None, C=_feat_channels(feat), HAS_LIST=_feat_list(feat),
        HAS_EW=ew is not None, PHOTO=ph is not None,
        PHOTO_W=pw is not None, num_warps=num_warps,
    )  # fmt: skip
    if partials:
        return rho, cnt
    rho = rho.sum(1)  # per-block partials, in a fixed order
    if lst is not None:  # the unlisted edges, past the cutoff (c^2 / 6 each)
        cut = float(feat["cutoff"])
        rho = rho + lst["n_off"].to(rho.dtype) * (cut * cut / 6)
        cnt = cnt + lst["n_off"]
    return rho / cnt.clamp(min=1).to(rho.dtype), cnt
