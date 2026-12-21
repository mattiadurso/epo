"""Block-sparse attention over all frames, for the 3DFMs' global layers.

Inspired by ASAP-3R (arXiv:2612.14391): each query needs only a small set of
keys, and similar queries can share one block selection. Both the algorithm
and the Triton kernels here are EPO's own clean-room implementation:

1. Per head, keys are grouped by deterministic spherical k-means and stably
   ordered into blocks of ``BN`` (no reordered copies of ``K``/``V``).
2. Queries are grouped the same way and stably ordered into tiles of ``BM``.
3. Each query group selects the ``L`` key blocks with the highest block
   log-sum-exp against the group's mean query (``_block_lse``).
4. Omitted blocks are represented by their mean key/value with ``log2(size)``
   bias, optionally corrected using each group centroid's exact-vs-compressed
   omitted-tail mass ratio and value mean delta (``tail_correction``).
5. One online-softmax kernel (``_sparse_attention``) runs compressed blocks
   (applying the 2-line centroid correction), selected exact blocks, and
   exact special keys, using FP16 block products when ``_fp16_safe`` holds.

Contract: ``q``, ``k``, ``v`` of shape ``(B, H, N, D)`` in bfloat16 or
float16 with contiguous last dim ``D in {16, 32, 64, 128}``.
"""

import math

import torch
import triton
import triton.language as tl

from epo.wrapper.sparse_attention import fits_int32_offsets, valid_clusters

LOG2E = 1.4426950408889634
F16_MAX_VALUE = 512.0
F16_MAX_LOGIT = 512.0
F16_MAX_OPERAND = 65000.0


def _resolve_scale(d: int, scale) -> float:
    """Resolve explicit attention scale without clobbering ``0.0``."""
    return 1.0 / math.sqrt(d) if scale is None else float(scale)


@triton.jit
def _nearest_centroid(
    x_ptr, c_ptr, out_ptr, N, H, C, sx_b, sx_h, sx_n,
    D: tl.constexpr, BM: tl.constexpr, BC: tl.constexpr,
):  # fmt: skip
    """``out[bh, n]`` = index of unit centroid in ``c[bh]`` with max dot."""
    pid, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    rows = pid * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    x = tl.load(
        x_ptr + b * sx_b + h * sx_h + rows[:, None] * sx_n + d[None, :],
        mask=rows[:, None] < N,
        other=0.0,
    )
    best = tl.full([BM], -float("inf"), tl.float32)
    arg = tl.zeros([BM], tl.int32)
    cs = tl.arange(0, BC)
    for c0 in range(0, C, BC):
        c_ok = (c0 + cs) < C
        cen = tl.load(
            c_ptr + (bh * C + c0 + cs[:, None]) * D + d[None, :],
            mask=c_ok[:, None],
            other=0.0,
        )
        score = tl.where(c_ok[None, :], tl.dot(x, tl.trans(cen)), -float("inf"))
        top = tl.max(score, axis=1)
        where = tl.argmax(score, axis=1).to(tl.int32) + c0
        better = top > best
        arg = tl.where(better, where, arg)
        best = tl.where(better, top, best)
    tl.store(out_ptr + bh * N + rows, arg, mask=rows < N)


@triton.jit
def _segmented_group_sum(
    x_ptr, order_ptr, starts_ptr, counts_ptr, out_ptr,
    N, H, C, S_SEG, sx_b, sx_h, sx_n,
    D: tl.constexpr, STEP: tl.constexpr,
):  # fmt: skip
    """Deterministic fixed-order partial FP32 sum of group ``c`` split ``s``."""
    c, s, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // H, bh % H
    cnt = tl.load(counts_ptr + bh * C + c)
    start = tl.load(starts_ptr + bh * C + c)
    chunk = tl.cdiv(cnt, S_SEG)
    lo, hi = s * chunk, tl.minimum((s + 1) * chunk, cnt)
    d = tl.arange(0, D)
    acc = tl.zeros([D], tl.float32)
    off = tl.arange(0, STEP)
    for pos in range(lo, hi, STEP):
        ok = (pos + off) < hi
        idx = tl.load(order_ptr + bh * N + start + pos + off, mask=ok, other=0)
        vals = tl.load(
            x_ptr + b * sx_b + h * sx_h + idx[:, None] * sx_n + d[None, :],
            mask=ok[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(vals, axis=0)
    tl.store(out_ptr + ((bh * C + c) * S_SEG + s) * D + d, acc)


@triton.jit
def _sorted_block_means(
    k_ptr, v_ptr, korder_ptr, km_ptr, vm_ptr, cnt_ptr, NK, N, H, NB,
    sk_b, sk_h, sk_n, sv_b, sv_h, sv_n,
    D: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    """Mean key, mean value and size of key block ``pid`` of head ``bh``."""
    blk, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    pos = blk * BN + tl.arange(0, BN)
    ok = pos < NK
    n = tl.load(korder_ptr + bh * N + pos, mask=ok, other=0)
    d = tl.arange(0, D)
    kk = tl.load(
        k_ptr + b * sk_b + h * sk_h + n[:, None] * sk_n + d[None, :],
        mask=ok[:, None],
        other=0.0,
    ).to(tl.float32)
    vv = tl.load(
        v_ptr + b * sv_b + h * sv_h + n[:, None] * sv_n + d[None, :],
        mask=ok[:, None],
        other=0.0,
    ).to(tl.float32)
    cnt = tl.sum(ok.to(tl.float32), axis=0)
    inv = 1.0 / tl.maximum(cnt, 1.0)
    out = (bh * NB + blk) * D + d
    tl.store(km_ptr + out, (tl.sum(kk, axis=0) * inv).to(km_ptr.dtype.element_ty))
    tl.store(vm_ptr + out, (tl.sum(vv, axis=0) * inv).to(vm_ptr.dtype.element_ty))
    tl.store(cnt_ptr + bh * NB + blk, cnt)


@triton.jit
def _block_lse(
    k_ptr, korder_ptr, gq_ptr, out_ptr, NK, N, H, NB, G, sk_b, sk_h, sk_n,
    qk_scale, D: tl.constexpr, BN: tl.constexpr, BG: tl.constexpr,
):  # fmt: skip
    """``out[bh, g, blk]`` = log2 sum_{i in blk} exp2(gq[g] . k_i * qk_scale)."""
    blk, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    pos = blk * BN + tl.arange(0, BN)
    ok = pos < NK
    n = tl.load(korder_ptr + bh * N + pos, mask=ok, other=0)
    d = tl.arange(0, D)
    kk = tl.load(
        k_ptr + b * sk_b + h * sk_h + n[:, None] * sk_n + d[None, :],
        mask=ok[:, None],
        other=0.0,
    )
    gs = tl.arange(0, BG)
    for g0 in range(0, G, BG):
        live = g0 + gs < G
        gq = tl.load(
            gq_ptr + (bh * G + g0 + gs[:, None]) * D + d[None, :],
            mask=live[:, None],
            other=0.0,
        )
        s = tl.where(ok[None, :], tl.dot(gq, tl.trans(kk)) * qk_scale, -float("inf"))
        m = tl.max(s, axis=1)
        m_ref = tl.where(m == -float("inf"), 0.0, m)
        lse = m_ref + tl.log2(tl.sum(tl.exp2(s - m_ref[:, None]), axis=1))
        tl.store(out_ptr + (bh * G + g0 + gs) * NB + blk, lse, mask=live)


@triton.jit
def _centroid_tail_exact(
    gq_ptr, k_ptr, v_ptr, korder_ptr, bits_ptr,
    m_out_ptr, l_out_ptr, acc_out_ptr,
    NK, N, H, NB, G, W, S_K,
    sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, qk_scale,
    D: tl.constexpr, BG: tl.constexpr, BN: tl.constexpr,
):  # fmt: skip
    """Split-K centroid attention over omitted ordinary keys (FP32 accum)."""
    split, gt, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, h = bh // H, bh % H
    gs = gt * BG + tl.arange(0, BG)
    live = gs < G
    d, j = tl.arange(0, D), tl.arange(0, BN)
    gq = tl.load(
        gq_ptr + (bh * G + gs[:, None]) * D + d[None, :],
        mask=live[:, None],
        other=0.0,
    )
    blks_per = tl.cdiv(NB, S_K)
    b_lo, b_hi = split * blks_per, tl.minimum((split + 1) * blks_per, NB)
    m_i = tl.full([BG], -float("inf"), tl.float32)
    l_i = tl.zeros([BG], tl.float32)
    acc = tl.zeros([BG, D], tl.float32)
    for blk in range(b_lo, b_hi):
        word = tl.load(bits_ptr + (bh * G + gs) * W + blk // 32, mask=live, other=-1)
        omit = live & (((word >> (blk % 32)) & 1) == 0)
        pos = blk * BN + j
        pos_ok = pos < NK
        n = tl.load(korder_ptr + bh * N + pos, mask=pos_ok, other=0)
        kk = tl.load(
            k_ptr + b * sk_b + h * sk_h + n[:, None] * sk_n + d[None, :],
            mask=pos_ok[:, None],
            other=0.0,
        )
        vv = tl.load(
            v_ptr + b * sv_b + h * sv_h + n[:, None] * sv_n + d[None, :],
            mask=pos_ok[:, None],
            other=0.0,
        )
        s = tl.where(
            omit[:, None] & pos_ok[None, :],
            tl.dot(gq, tl.trans(kk)) * qk_scale,
            -float("inf"),
        )
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_ref = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(s - m_ref[:, None])
        alpha = tl.exp2(m_i - m_ref)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
        m_i = m_new
    base = (bh * S_K + split) * G + gs
    tl.store(m_out_ptr + base, m_i, mask=live)
    tl.store(l_out_ptr + base, l_i, mask=live)
    tl.store(acc_out_ptr + base[:, None] * D + d[None, :], acc, mask=live[:, None])


@triton.jit
def _centroid_tail_compressed(
    gq_ptr, km_ptr, vm_ptr, bbias_ptr, bits_ptr,
    m_out_ptr, l_out_ptr, acc_out_ptr,
    NB, G, W, S_K, qk_scale,
    D: tl.constexpr, BG: tl.constexpr, BX: tl.constexpr,
):  # fmt: skip
    """Split-K centroid attention over omitted block means (matched dtype, FP32 accum)."""
    split, gt, bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    gs = gt * BG + tl.arange(0, BG)
    live = gs < G
    d, xb = tl.arange(0, D), tl.arange(0, BX)
    gq = tl.load(
        gq_ptr + (bh * G + gs[:, None]) * D + d[None, :],
        mask=live[:, None],
        other=0.0,
    )
    tiles_per = tl.cdiv(tl.cdiv(NB, BX), S_K)
    b_lo = split * tiles_per * BX
    b_hi = tl.minimum((split + 1) * tiles_per * BX, NB)
    m_i = tl.full([BG], -float("inf"), tl.float32)
    l_i = tl.zeros([BG], tl.float32)
    acc = tl.zeros([BG, D], tl.float32)
    for b0 in range(b_lo, b_hi, BX):
        blk = b0 + xb
        b_ok = blk < b_hi
        kk = tl.load(
            km_ptr + (bh * NB + blk[:, None]) * D + d[None, :],
            mask=b_ok[:, None],
            other=0.0,
        )
        vv = tl.load(
            vm_ptr + (bh * NB + blk[:, None]) * D + d[None, :],
            mask=b_ok[:, None],
            other=0.0,
        )
        bias = tl.load(bbias_ptr + bh * NB + blk, mask=b_ok, other=0.0)
        word = tl.load(
            bits_ptr + (bh * G + gs[:, None]) * W + (blk // 32)[None, :],
            mask=live[:, None] & b_ok[None, :],
            other=-1,
        )
        omit = (
            live[:, None] & b_ok[None, :] & (((word >> (blk % 32)[None, :]) & 1) == 0)
        )
        s = tl.where(
            omit,
            tl.dot(gq, tl.trans(kk)) * qk_scale + bias[None, :],
            -float("inf"),
        )
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_ref = tl.where(m_new == -float("inf"), 0.0, m_new)
        p = tl.exp2(s - m_ref[:, None])
        alpha = tl.exp2(m_i - m_ref)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
        m_i = m_new
    base = (bh * S_K + split) * G + gs
    tl.store(m_out_ptr + base, m_i, mask=live)
    tl.store(l_out_ptr + base, l_i, mask=live)
    tl.store(acc_out_ptr + base[:, None] * D + d[None, :], acc, mask=live[:, None])


@triton.jit
def _softmax_step(q, kk, vv, ok, bias, m_i, l_i, acc, qk_scale, F16: tl.constexpr):
    """One online-softmax step over a tile of keys (log2 units)."""
    if F16:
        kk_f, vv_f = kk.to(tl.float16), vv.to(tl.float16)
        s = tl.dot(q, tl.trans(kk_f), out_dtype=tl.float16).to(tl.float32) + bias
    else:
        s = tl.dot(q, tl.trans(kk.to(q.dtype))) * qk_scale + bias
    s = tl.where(ok, s, -float("inf"))
    m_new = tl.maximum(m_i, tl.max(s, axis=1))
    m_ref = tl.where(m_new == -float("inf"), 0.0, m_new)
    p = tl.exp2(s - m_ref[:, None])
    alpha = tl.exp2(m_i - m_ref)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    if F16:
        pv = tl.dot(p.to(tl.float16), vv_f, out_dtype=tl.float16).to(tl.float32)
    else:
        pv = tl.dot(p.to(vv.dtype), vv)
    return m_new, l_i, acc * alpha[:, None] + pv


@triton.jit
def _attend_compressed(
    q, km_ptr, vm_ptr, bbias_ptr, bits_ptr, lr_ptr, vd_ptr,
    bh, group, G, NB, W, qk_scale, d, m_i, l_i, acc,
    BX: tl.constexpr, HAS_CORR: tl.constexpr, F16: tl.constexpr,
):  # fmt: skip
    """Compressed omitted blocks + optional 2-line centroid tail correction."""
    xb = tl.arange(0, BX)
    bits = bits_ptr + (bh * G + group) * W
    for c0 in range(0, NB, BX):
        blk = c0 + xb
        okc = blk < NB
        word = tl.load(bits + blk // 32, mask=okc, other=-1)
        okc = okc & (((word >> (blk % 32)) & 1) == 0)
        kk = tl.load(
            km_ptr + (bh * NB + blk[:, None]) * d.shape[0] + d[None, :],
            mask=okc[:, None],
            other=0.0,
        )
        vv = tl.load(
            vm_ptr + (bh * NB + blk[:, None]) * d.shape[0] + d[None, :],
            mask=okc[:, None],
            other=0.0,
        )
        bias = tl.load(bbias_ptr + bh * NB + blk, mask=okc, other=0.0)
        m_i, l_i, acc = _softmax_step(
            q, kk, vv, okc[None, :], bias[None, :], m_i, l_i, acc, qk_scale, F16
        )
    if HAS_CORR:
        lr = tl.load(lr_ptr + bh * G + group)
        vd = tl.load(vd_ptr + (bh * G + group) * d.shape[0] + d)
        acc = acc + l_i[:, None] * vd[None, :]
        m_i = tl.where(l_i > 0.0, m_i + lr, m_i)
    return m_i, l_i, acc


@triton.jit
def _sparse_attention(
    q_ptr, k_ptr, v_ptr, o_ptr, qorder_ptr, korder_ptr, tiles_ptr, sel_ptr,
    km_ptr, vm_ptr, bbias_ptr, ksp_ptr, vsp_ptr, bits_ptr, lr_ptr, vd_ptr,
    N, NK, H, T, L, G, NB, MS, W,
    sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, so_b, so_h, so_n,
    qk_scale,
    D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BX: tl.constexpr,
    HAS_COMP: tl.constexpr, HAS_SP: tl.constexpr, HAS_CORR: tl.constexpr,
    F16: tl.constexpr,
):  # fmt: skip
    """Sparse online softmax: compressed (+ tail correction), selected, special."""
    t, bh = tl.program_id(0), tl.program_id(1)
    b, h = bh // H, bh % H
    tile = tiles_ptr + (bh * T + t) * 3
    group, first, count = tl.load(tile), tl.load(tile + 1), tl.load(tile + 2)
    if count <= 0:
        return
    i, d = tl.arange(0, BM), tl.arange(0, D)
    live = i < count
    rows = tl.load(qorder_ptr + bh * N + first + i, mask=live, other=0)
    q = tl.load(
        q_ptr + b * sq_b + h * sq_h + rows[:, None] * sq_n + d[None, :],
        mask=live[:, None],
        other=0.0,
    )
    if F16:
        q = (q.to(tl.float32) * qk_scale).to(tl.float16)
    m_i = tl.full([BM], -float("inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    if HAS_COMP:
        m_i, l_i, acc = _attend_compressed(
            q, km_ptr, vm_ptr, bbias_ptr, bits_ptr, lr_ptr, vd_ptr,
            bh, group, G, NB, W, qk_scale, d, m_i, l_i, acc, BX, HAS_CORR, F16,
        )  # fmt: skip
    j = tl.arange(0, BN)
    sel = sel_ptr + (bh * G + group) * L
    for s in range(L):
        pos = tl.load(sel + s) * BN + j
        ok = pos < NK
        n = tl.load(korder_ptr + bh * N + pos, mask=ok, other=0)
        kk = tl.load(
            k_ptr + b * sk_b + h * sk_h + n[:, None] * sk_n + d[None, :],
            mask=ok[:, None],
            other=0.0,
        )
        vv = tl.load(
            v_ptr + b * sv_b + h * sv_h + n[:, None] * sv_n + d[None, :],
            mask=ok[:, None],
            other=0.0,
        )
        m_i, l_i, acc = _softmax_step(
            q, kk, vv, ok[None, :], 0.0, m_i, l_i, acc, qk_scale, F16
        )
    if HAS_SP:
        xb = tl.arange(0, BX)
        for sp0 in range(0, MS, BX):
            sp = sp0 + xb
            oks = sp < MS
            kk = tl.load(
                ksp_ptr + (bh * MS + sp[:, None]) * D + d[None, :],
                mask=oks[:, None],
                other=0.0,
            )
            vv = tl.load(
                vsp_ptr + (bh * MS + sp[:, None]) * D + d[None, :],
                mask=oks[:, None],
                other=0.0,
            )
            m_i, l_i, acc = _softmax_step(
                q, kk, vv, oks[None, :], 0.0, m_i, l_i, acc, qk_scale, F16
            )
    out = acc / tl.maximum(l_i, 1e-30)[:, None]
    tl.store(
        o_ptr + b * so_b + h * so_h + rows[:, None] * so_n + d[None, :],
        out.to(o_ptr.dtype.element_ty),
        mask=live[:, None],
    )


def _seeds(n, count, seed, device, allowed=None, cache=None, cache_key=None):
    """``count`` deterministic random row indices below ``n`` (where ``allowed``)."""
    if cache is not None and cache_key is not None and cache_key in cache:
        return cache[cache_key]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(n, generator=gen)
    if allowed is not None:
        idx = idx[allowed.cpu()[idx]]
    if idx.numel() == 0:
        out = torch.zeros(count, dtype=torch.long, device=device)
    else:
        if idx.numel() < count:
            idx = idx.repeat(-(-count // idx.numel()))
        out = idx[:count].to(device)
    if cache is not None and cache_key is not None:
        cache[cache_key] = out
    return out


def _sorted_group_sums(x, order, counts, C):
    """Deterministic FP32 group sums from a pre-sorted ``order`` and ``counts``."""
    B, H, N, D = x.shape
    BH, S_SEG = B * H, 16
    starts = (torch.cumsum(counts, 1) - counts).to(torch.int32).contiguous()
    cnt32 = counts.to(torch.int32).contiguous()
    partials = torch.empty(BH, C, S_SEG, D, device=x.device, dtype=torch.float32)
    with torch.cuda.device(x.device):
        _segmented_group_sum[(C, S_SEG, BH)](
            x, order, starts, cnt32, partials,
            N, H, C, S_SEG, x.stride(0), x.stride(1), x.stride(2),
            D=D, STEP=128,
        )  # fmt: skip
    return partials.sum(dim=2)


def _group_sums(x, assign, C, allowed=None):
    """Deterministic ``(BH, C, D)`` float32 sums of rows per group."""
    BH = x.shape[0] * x.shape[1]
    eff = torch.where(allowed, assign, C) if allowed is not None else assign
    n_groups = C + 1 if allowed is not None else C
    order = torch.argsort(eff, dim=1, stable=True).to(torch.int32).contiguous()
    counts = torch.zeros(BH, n_groups, dtype=torch.int64, device=x.device)
    counts.scatter_add_(1, eff.long(), torch.ones_like(eff, dtype=torch.int64))
    return _sorted_group_sums(x, order, counts, n_groups)[:, :C]


def kmeans(x, clusters, iters, seed=0, allowed=None, return_counts=True, seed_idx=None):
    """Deterministic spherical k-means of every head of ``x`` ``(B, H, N, D)``."""
    B, H, N, D = x.shape
    BH, C = B * H, clusters
    if seed_idx is None:
        seed_idx = _seeds(N, C, seed, x.device, allowed)
    cen = torch.nn.functional.normalize(x[:, :, seed_idx].float(), dim=-1)
    cen = cen.reshape(BH, C, D).to(x.dtype).contiguous()
    assign = torch.empty(BH, N, dtype=torch.int32, device=x.device)
    for it in range(iters + 1):
        with torch.cuda.device(x.device):
            _nearest_centroid[(triton.cdiv(N, 128), BH)](
                x, cen, assign, N, H, C, x.stride(0), x.stride(1), x.stride(2),
                D=D, BM=128, BC=min(C, 128),
            )  # fmt: skip
        if it == iters:
            break
        sums = _group_sums(x, assign, C, allowed)
        empty = sums.abs().sum(-1, keepdim=True) == 0
        new = torch.nn.functional.normalize(sums, dim=-1)
        cen = torch.where(empty, cen.float(), new).to(x.dtype).contiguous()
    if not return_counts:
        return assign, None
    counts = torch.zeros(BH, C, dtype=torch.int64, device=x.device)
    counts.scatter_add_(1, assign.long(), torch.ones_like(assign, dtype=torch.int64))
    return assign, counts


def _tiles(assign, counts, bm):
    """Stably sorted query order and ``(group, first, count)`` tiles."""
    BH, N = assign.shape
    C = counts.shape[1]
    order = torch.argsort(assign, dim=1, stable=True).to(torch.int32).contiguous()
    ntiles = (counts + bm - 1) // bm
    tile_end = torch.cumsum(ntiles, 1)
    tile_start = tile_end - ntiles
    row_start = torch.cumsum(counts, 1) - counts
    T = triton.cdiv(N, bm) + C
    t = torch.arange(T, device=assign.device).expand(BH, T).contiguous()
    g = torch.searchsorted(tile_end, t, right=True).clamp_max(C - 1)
    local = t - tile_start.gather(1, g)
    first = row_start.gather(1, g) + local * bm
    count = (counts.gather(1, g) - local * bm).clamp(0, bm)
    count = torch.where(t < tile_end[:, -1:], count, 0)
    return order, torch.stack((g, first, count), -1).to(torch.int32).contiguous()


def _fp16_safe(q, k, v, scale, bn):
    """Whether FP16 block products stay strictly finite and well-conditioned."""
    qn = torch.linalg.vector_norm(q, dim=-1, dtype=torch.float32).max()
    kn = torch.linalg.vector_norm(k, dim=-1, dtype=torch.float32).max()
    va = torch.stack(torch.aminmax(v)).abs().max().float()
    qa_n, ka_n, va_n = torch.stack((qn, kn, va)).tolist()
    if not (math.isfinite(qa_n) and math.isfinite(ka_n) and math.isfinite(va_n)):
        return False
    abs_s = abs(scale) * LOG2E
    if (
        qa_n * abs_s > F16_MAX_OPERAND
        or ka_n > F16_MAX_OPERAND
        or va_n > F16_MAX_OPERAND
    ):
        return False
    return (
        va_n * max(bn, 64) <= F16_MAX_VALUE * 64.0
        and qa_n * ka_n * abs_s <= F16_MAX_LOGIT
    )


def _merge_splits(m_part, l_part, acc_part):
    """Fixed-order exact online-softmax merge over split-K dimension 1."""
    m_max = m_part.max(dim=1).values
    has_data = torch.isfinite(m_max)
    m_safe = torch.where(has_data, m_max, 0.0)
    w = torch.where(
        torch.isfinite(m_part), torch.exp2(m_part - m_safe[:, None, :]), 0.0
    )
    l_tot = (l_part * w).sum(dim=1)
    lse = m_safe + torch.log2(l_tot.clamp_min(1e-30))
    mu = (acc_part * w.unsqueeze(-1)).sum(dim=1) / l_tot.clamp_min(1e-30).unsqueeze(-1)
    return lse, mu, has_data


def _tail_correction(
    gq, k, v, korder, km, vm, bbias, bits, NK, N, H, NB, G, W, qk_scale, bn
):
    """Centroid tail correction ``(log_ratio [BH, G], val_delta [BH, G, D])``."""
    BH, _, D = gq.shape
    dev = gq.device
    S_K = 8 if NB >= 32 else 1
    BG = min(64, G)
    m_p = torch.empty(BH, S_K, G, device=dev, dtype=torch.float32)
    l_p = torch.empty(BH, S_K, G, device=dev, dtype=torch.float32)
    a_p = torch.empty(BH, S_K, G, D, device=dev, dtype=torch.float32)
    with torch.cuda.device(dev):
        _centroid_tail_exact[(S_K, triton.cdiv(G, BG), BH)](
            gq, k, v, korder, bits, m_p, l_p, a_p, NK, N, H, NB, G, W, S_K,
            k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
            qk_scale, D=D, BG=BG, BN=bn, num_warps=4, num_stages=2,
        )  # fmt: skip
        lse_ex, mu_ex, has_omit = _merge_splits(m_p, l_p, a_p)
        _centroid_tail_compressed[(S_K, triton.cdiv(G, BG), BH)](
            gq, km, vm, bbias, bits, m_p, l_p, a_p, NB, G, W, S_K, qk_scale,
            D=D, BG=BG, BX=64, num_warps=4, num_stages=2,
        )  # fmt: skip
    lse_c, mu_c, _ = _merge_splits(m_p, l_p, a_p)
    log_ratio = torch.where(has_omit, lse_ex - lse_c, 0.0).contiguous()
    val_delta = torch.where(has_omit.unsqueeze(-1), mu_ex - mu_c, 0.0).contiguous()
    return log_ratio, val_delta


def _prepare_keys(
    k, v, special, key_clusters, key_iters, seed, compressed, bn, meta, sp_key
):
    """Order ordinary keys into blocks and compute block means if compressed."""
    B, H, N, D = k.shape
    BH, dev = B * H, k.device
    MS = 0 if special is None else special.numel()
    plain = None
    if MS:
        pkey = ("plain", sp_key)
        if meta is not None and pkey in meta:
            plain = meta[pkey]
        else:
            if (special < 0).any() or (special >= N).any():
                raise ValueError("special indices must be unique and within [0, N)")
            plain = torch.ones(N, dtype=torch.bool, device=dev)
            plain[special] = False
            if plain.sum().item() != N - MS:
                raise ValueError("special indices must be unique and within [0, N)")
            if meta is not None:
                meta[pkey] = plain
    k_seeds = _seeds(
        N,
        key_clusters,
        seed + 1,
        dev,
        plain,
        meta,
        ("kseeds", key_clusters, seed + 1, sp_key),
    )
    kassign, _ = kmeans(k, key_clusters, key_iters, seed + 1, plain, False, k_seeds)
    if MS:
        kassign[:, special] = key_clusters
    korder = torch.argsort(kassign, dim=1, stable=True).to(torch.int32).contiguous()
    NK = N - MS
    NB = triton.cdiv(NK, bn) if NK > 0 else 0
    km = vm = bbias = None
    if compressed and NB > 0:
        km, vm = (
            torch.empty(BH, NB, D, device=dev, dtype=k.dtype),
            torch.empty(BH, NB, D, device=dev, dtype=v.dtype),
        )
        cnt = torch.empty(BH, NB, device=dev, dtype=torch.float32)
        with torch.cuda.device(dev):
            _sorted_block_means[(NB, BH)](
                k, v, korder, km, vm, cnt, NK, N, H, NB,
                k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
                D=D, BN=bn,
            )  # fmt: skip
        bbias = torch.log2(cnt.clamp_min(1.0)).contiguous()
    return korder, NK, NB, MS, km, vm, bbias


def _select_blocks(k, korder, gq, NK, NB, groups, select, qk_scale, bn, compressed):
    """Select top-``select`` blocks per query group and build omitted-block bitset."""
    B, H, N, _ = k.shape
    BH, dev = B * H, k.device
    if NB == 0:
        return torch.empty(BH, groups, 0, dtype=torch.int32, device=dev), None
    scores = torch.empty(BH, groups, NB, device=dev, dtype=torch.float32)
    with torch.cuda.device(dev):
        _block_lse[(NB, BH)](
            k, korder, gq, scores, NK, N, H, NB, groups,
            k.stride(0), k.stride(1), k.stride(2), qk_scale,
            D=k.shape[-1], BN=bn, BG=min(64, groups),
        )  # fmt: skip
    L = max(1, min(NB, round(select * NB)))
    sel = (
        torch.sort(torch.topk(scores, L, dim=2, sorted=False).indices, dim=2)
        .values.to(torch.int32)
        .contiguous()
    )
    if not compressed:
        return sel, None
    W = triton.cdiv(NB, 32)
    flags = torch.zeros(BH, groups, W, dtype=torch.int64, device=dev)
    flags.scatter_add_(2, (sel // 32).long(), 1 << (sel % 32).long())
    bits = (
        torch.where(flags >= 2**31, flags - 2**32, flags).to(torch.int32).contiguous()
    )
    return sel, bits


def _validate_args(groups, key_clusters, select, iters, key_iters, bn):
    if not valid_clusters(groups):
        raise ValueError(f"unsupported groups={groups}")
    if not valid_clusters(key_clusters):
        raise ValueError(f"unsupported key_clusters={key_clusters}")
    if not (0.0 < select <= 1.0):
        raise ValueError(f"select must be in (0, 1], got {select}")
    if iters < 0 or key_iters < 0:
        raise ValueError("iters and key_iters must be >= 0")
    if bn not in (16, 32, 64, 128):
        raise ValueError(f"bn must be in (16, 32, 64, 128), got {bn}")


def plan(
    q, k, v, special, select, groups=256, key_clusters=256, iters=1,
    key_iters=2, compressed=True, bm=128, bn=64, seed=0, scale=None,
    fp16=True, tail_correction=True, meta=None, sp_key=None,
):  # fmt: skip
    """Build deterministic block-sparse plan for :func:`attend`."""
    _validate_args(groups, key_clusters, select, iters, key_iters, bn)
    if not fits_int32_offsets(q, k, v):
        raise ValueError("q/k/v tensor element offsets exceed signed int32 range")
    B, H, N, D = k.shape
    BH, dev = B * H, k.device
    eff_scale = _resolve_scale(D, scale)
    qk_scale = LOG2E * eff_scale
    key_tag = (N, dev) if sp_key is None else sp_key
    korder, NK, NB, MS, km, vm, bbias = _prepare_keys(
        k, v, special, key_clusters, key_iters, seed, compressed, bn, meta, key_tag
    )
    q_seeds = _seeds(N, groups, seed, dev, None, meta, ("qseeds", N, groups, seed, dev))
    qassign, counts = kmeans(q, groups, iters, seed, seed_idx=q_seeds)
    qorder, tiles = _tiles(qassign, counts, bm)
    gq = (
        (_sorted_group_sums(q, qorder, counts, groups) / counts.clamp_min(1)[..., None])
        .to(q.dtype)
        .contiguous()
    )
    sel, bits = _select_blocks(
        k, korder, gq, NK, NB, groups, select, qk_scale, bn, compressed
    )
    log_ratio = val_delta = None
    if compressed and NB > 0 and tail_correction:
        log_ratio, val_delta = _tail_correction(
            gq, k, v, korder, km, vm, bbias, bits,
            NK, N, H, NB, groups, bits.shape[2], qk_scale, bn,
        )  # fmt: skip
    ksp = k[:, :, special].reshape(BH, MS, D).contiguous() if MS else None
    vsp = v[:, :, special].reshape(BH, MS, D).contiguous() if MS else None
    f16 = bool(fp16 and _fp16_safe(q, k, v, eff_scale, bn))
    return dict(
        qorder=qorder,
        korder=korder,
        tiles=tiles,
        sel=sel,
        km=km,
        vm=vm,
        bbias=bbias,
        ksp=ksp,
        vsp=vsp,
        bits=bits,
        log_ratio=log_ratio,
        val_delta=val_delta,
        NK=NK,
        NB=NB,
        MS=MS,
        bm=bm,
        bn=bn,
        scale=scale,
        f16=f16,
    )


def attend(q, k, v, p, out=None):
    """Sparse attention of ``q`` over ``k`` / ``v`` along plan ``p``."""
    B, H, N, D = q.shape
    if out is None:
        out = torch.empty(B, N, H, D, device=q.device, dtype=q.dtype).transpose(1, 2)
    T = p["tiles"].shape[1]
    sel = p["sel"]
    G, L = sel.shape[1], sel.shape[2]
    has_comp = p["km"] is not None and p["NB"] > 0
    has_sp = p["ksp"] is not None and p["MS"] > 0
    has_corr = has_comp and p["log_ratio"] is not None
    W = p["bits"].shape[2] if has_comp else 1
    with torch.cuda.device(q.device):
        _sparse_attention[(T, B * H)](
            q, k, v, out, p["qorder"], p["korder"], p["tiles"], sel,
            p["km"] if has_comp else q, p["vm"] if has_comp else q,
            p["bbias"] if has_comp else q, p["ksp"] if has_sp else q,
            p["vsp"] if has_sp else q, p["bits"] if has_comp else sel,
            p["log_ratio"] if has_corr else q, p["val_delta"] if has_corr else q,
            N, p["NK"], H, T, L, G, p["NB"], p["MS"], W,
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2), out.stride(0), out.stride(1), out.stride(2),
            LOG2E * _resolve_scale(D, p["scale"]),
            D=D, BM=p["bm"], BN=p["bn"], BX=64, HAS_COMP=has_comp,
            HAS_SP=has_sp, HAS_CORR=has_corr, F16=p["f16"], num_warps=4, num_stages=2,
        )  # fmt: skip
    return out


def reference(q, k, v, p):
    """Exact PyTorch FP32 reference matching :func:`attend` (for tests)."""
    B, H, N, D = q.shape
    out = torch.empty(B, H, N, D, device=q.device, dtype=torch.float32)
    qorder, korder = p["qorder"].long(), p["korder"].long()
    tiles, sel, bn, NK, NB, MS = (
        p["tiles"].long(),
        p["sel"].long(),
        p["bn"],
        p["NK"],
        p["NB"],
        p["MS"],
    )
    eff_scale = _resolve_scale(D, p["scale"])
    has_comp, has_sp = p["km"] is not None and NB > 0, p["ksp"] is not None and MS > 0
    has_corr = has_comp and p["log_ratio"] is not None
    for bh in range(B * H):
        b, h = divmod(bh, H)
        qq, kk, vv = q[b, h].float(), k[b, h].float(), v[b, h].float()
        for g, first, count in tiles[bh].tolist():
            if count == 0:
                continue
            rows = qorder[bh, first : first + count]
            qr = qq[rows]
            m_t = torch.full((count,), -float("inf"), device=q.device)
            z_t, num_t = (
                torch.zeros((count,), device=q.device),
                torch.zeros((count, D), device=q.device),
            )
            if has_comp:
                omit = torch.ones(NB, dtype=torch.bool, device=q.device)
                omit[sel[bh, g]] = False
                if omit.any():
                    lc = (qr @ p["km"][bh, omit].float().T) * eff_scale + p["bbias"][
                        bh, omit
                    ].float() / LOG2E
                    m_t = lc.max(dim=-1).values
                    pt = torch.exp(lc - m_t[:, None])
                    z_t, num_t = pt.sum(dim=-1), pt @ p["vm"][bh, omit].float()
                    if has_corr:
                        num_t = (
                            num_t
                            + z_t[:, None] * p["val_delta"][bh, g].float()[None, :]
                        )
                        m_t = m_t + p["log_ratio"][bh, g].float() / LOG2E
            allow = torch.zeros(N, dtype=torch.bool, device=q.device)
            for blk in sel[bh, g].tolist():
                allow[
                    korder[
                        bh,
                        torch.arange(
                            blk * bn, min((blk + 1) * bn, NK), device=q.device
                        ),
                    ]
                ] = True
            ex_k = ([kk[allow]] if allow.any() else []) + (
                [p["ksp"][bh].float()] if has_sp else []
            )
            ex_v = ([vv[allow]] if allow.any() else []) + (
                [p["vsp"][bh].float()] if has_sp else []
            )
            if ex_k:
                le = (qr @ torch.cat(ex_k, 0).T) * eff_scale
                m_e = le.max(dim=-1).values
                pe = torch.exp(le - m_e[:, None])
                z_e, num_e = pe.sum(dim=-1), pe @ torch.cat(ex_v, 0)
            else:
                m_e = torch.full((count,), -float("inf"), device=q.device)
                z_e, num_e = (
                    torch.zeros((count,), device=q.device),
                    torch.zeros((count, D), device=q.device),
                )
            m_all = torch.maximum(m_e, m_t)
            m_safe = torch.where(torch.isfinite(m_all), m_all, 0.0)
            ae = torch.where(torch.isfinite(m_e), torch.exp(m_e - m_safe), 0.0)
            at = torch.where(torch.isfinite(m_t), torch.exp(m_t - m_safe), 0.0)
            out[b, h, rows] = (num_e * ae[:, None] + num_t * at[:, None]) / (
                z_e * ae + z_t * at
            ).clamp_min(1e-30)[:, None]
    return out
