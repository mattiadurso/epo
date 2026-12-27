"""Fused, bit-exact Triton passes for VGGT-Omega's transformer blocks, for
:func:`wrapper.vggt_omega_wrapper._use_fused_blocks` (the rules in
:mod:`triton_dev`: same float32 operations in the same order as PyTorch's
kernels, ``enable_fp_fusion=False`` at launch and explicit ``tl.fma`` where
nvcc contracts).

The LayerNorm statistics follow ``vectorized_layer_norm_kernel``
(``aten/src/ATen/native/cuda/layer_norm_kernel.cu``): one block of 128
threads (4 warps of 32) per row, vectors of 4; thread ``t`` folds the
elements of vectors ``t``, ``t + 128``, ... into a Welford state one by one
(``cuWelfordOnlineSum``), each warp then merges lanes ``l`` and
``l + offset`` for offsets 16 .. 1 (``WARP_SHFL_DOWN``,
``cuWelfordCombine(own, other)``), warps 0 / 1 merge warps 2 / 3 and warp 0
merges warp 1; ``var = sigma2 / N``, ``rstd = rsqrtf(var + eps)``,
``y = gamma * (rstd * (x - mean)) + beta``. Reproduced here as tensor folds,
the outputs, means and inverse deviations equal ``torch.native_layer_norm``'s
bit for bit.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _online(m, s, c, v):
    """``cuWelfordOnlineSum``."""
    d = v - m
    c2 = c + 1.0
    m2 = tl.fma(d, tl.math.div_rn(1.0, c2), m)
    return m2, tl.fma(d, v - m2, s), c2


@triton.jit
def _combine(mB, sB, cB, mA, sA, cA):
    """``cuWelfordCombine(dataB=own, dataA=other)``."""
    d = mB - mA
    c = cA + cB
    coef = tl.math.div_rn(1.0, tl.where(c > 0, c, 1.0))
    nA = cA * coef
    nB = cB * coef
    m = tl.fma(nA, mA, nB * mB)
    s = tl.fma((d * d) * cA, nB, sA + sB)
    pos = c > 0
    return tl.where(pos, m, 0.0), tl.where(pos, s, 0.0), c


@triton.jit
def _fold(m, s, c, W: tl.constexpr, L: tl.constexpr):
    """``[W, L] -> [W, L // 2]``: lane ``l`` merges lane ``l + L // 2``."""
    mo, mx = tl.split(tl.permute(tl.reshape(m, [W, 2, L // 2]), (0, 2, 1)))
    so, sx = tl.split(tl.permute(tl.reshape(s, [W, 2, L // 2]), (0, 2, 1)))
    co, cx = tl.split(tl.permute(tl.reshape(c, [W, 2, L // 2]), (0, 2, 1)))
    return _combine(mo, so, co, mx, sx, cx)


@triton.jit
def _residual(x_ptr, y_ptr, g_ptr, offs, HAS_Y: tl.constexpr, HAS_G: tl.constexpr):
    """``x + ls(y)`` in float32 (``y`` bfloat16, ``ls`` = ``y * gamma`` or
    identity), each operation rounded on its own; ``x`` alone without ``y``.
    """
    x = tl.load(x_ptr + offs).to(tl.float32)
    if HAS_Y:
        y = tl.load(y_ptr + offs).to(tl.float32)
        if HAS_G:
            y = y * tl.load(g_ptr + offs % 1024)
        x = x + y
    return x


@triton.jit
def _block_norm_kernel(
    x_ptr, y_ptr, g_ptr, w_ptr, b_ptr, xo_ptr, no_ptr, eps,
    HAS_Y: tl.constexpr, HAS_G: tl.constexpr,
):  # fmt: skip
    """One row of 1024: ``r = x + ls(y)`` (written to ``xo`` when ``HAS_Y``)
    and ``LayerNorm(r)`` cast to bfloat16 (``no``): the norm and the cast
    autocast applies before the next linear layer, in one pass.
    """
    row = tl.program_id(0).to(tl.int64) * 1024
    t = tl.arange(0, 128)
    m = tl.zeros([128], tl.float32)
    s = tl.zeros([128], tl.float32)
    c = tl.zeros([128], tl.float32)
    for e in tl.static_range(8):  # thread t's elements, in its order
        v = _residual(
            x_ptr, y_ptr, g_ptr, row + (e // 4) * 512 + t * 4 + (e % 4), HAS_Y, HAS_G
        )
        m, s, c = _online(m, s, c, v)
    m, s, c = tl.reshape(m, [4, 32]), tl.reshape(s, [4, 32]), tl.reshape(c, [4, 32])
    m, s, c = _fold(m, s, c, 4, 32)
    m, s, c = _fold(m, s, c, 4, 16)
    m, s, c = _fold(m, s, c, 4, 8)
    m, s, c = _fold(m, s, c, 4, 4)
    m, s, c = _fold(m, s, c, 4, 2)
    m, s, c = tl.reshape(m, [1, 4]), tl.reshape(s, [1, 4]), tl.reshape(c, [1, 4])
    m, s, c = _fold(m, s, c, 1, 4)
    m, s, c = _fold(m, s, c, 1, 2)
    mean = tl.sum(tl.reshape(m, [1]), 0)
    rstd = tl.math.rsqrt(tl.math.div_rn(tl.sum(tl.reshape(s, [1]), 0), 1024.0) + eps)
    o = tl.arange(0, 1024)
    r = _residual(x_ptr, y_ptr, g_ptr, row + o, HAS_Y, HAS_G)
    if HAS_Y:
        tl.store(xo_ptr + row + o, r)
    n = tl.fma(tl.load(w_ptr + o), rstd * (r - mean), tl.load(b_ptr + o))
    tl.store(no_ptr + row + o, n.to(tl.bfloat16))


@triton.jit
def _residual_kernel(
    x_ptr, y_ptr, g_ptr, out_ptr, n, HAS_G: tl.constexpr, BLOCK: tl.constexpr
):
    """``x + ls(y)`` in float32 (the end of a block)."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    x = tl.load(x_ptr + offs, mask=live, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + offs, mask=live, other=0.0).to(tl.float32)
    if HAS_G:
        y = y * tl.load(g_ptr + offs % 1024, mask=live, other=0.0)
    tl.store(out_ptr + offs, x + y, mask=live)


def block_norm(x, norm, y=None, gamma=None):
    """``LayerNorm(x + ls(y))`` as bfloat16 and, with ``y``, the float32
    residual ``x + ls(y)`` (``(residual, normed)``; ``(None, normed)``
    without ``y``). ``x``: float32 or bfloat16 ``(..., 1024)``, contiguous;
    ``y``: bfloat16, same shape; ``gamma``: the LayerScale (float32) or
    ``None`` for none; ``norm``: the ``nn.LayerNorm`` (float32 affine).
    """
    rows = x.numel() // 1024
    no = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    xo = (
        torch.empty(x.shape, device=x.device, dtype=torch.float32)
        if y is not None
        else no
    )
    with torch.cuda.device(x.device):
        _block_norm_kernel[(rows,)](
            x, y if y is not None else x, gamma if gamma is not None else norm.weight,
            norm.weight, norm.bias, xo, no, norm.eps,
            HAS_Y=y is not None, HAS_G=gamma is not None,
            enable_fp_fusion=False, num_warps=4,
        )  # fmt: skip
    return (xo if y is not None else None), no


def residual(x, y, gamma=None):
    """``x + ls(y)`` in float32 (``x`` float32, ``y`` bfloat16, contiguous)."""
    out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    n = x.numel()
    BLOCK = 4096
    with torch.cuda.device(x.device):
        _residual_kernel[(triton.cdiv(n, BLOCK),)](
            x, y, gamma if gamma is not None else x, out, n,
            HAS_G=gamma is not None, BLOCK=BLOCK, enable_fp_fusion=False, num_warps=8,
        )  # fmt: skip
    return out


@triton.jit
def _qk_kernel(
    qkv_ptr, w_ptr, b_ptr, sin_ptr, cos_ptr, out_ptr, n_tok, N, prefix, which, eps,
    H: tl.constexpr, TOK: tl.constexpr, HAS_NORM: tl.constexpr,
    HAS_ROPE: tl.constexpr, NHD: tl.constexpr,
):  # fmt: skip
    """Optional per-head LayerNorm (64 wide) of ``q`` or ``k`` (``which`` 0 / 1)
    read straight from the ``qkv`` linear's ``(B, N, 3, H, 64)`` output, RoPE on
    the tokens from ``prefix`` on when ``HAS_ROPE`` (as
    :func:`triton_dev.wrapper.vggt_omega_wrapper.rope_bf16_triton`), cast
    to bfloat16, written ``(B, H, N, 64)`` contiguous (``(B, N, H, 64)``
    with ``NHD``). LayerNorm of 64: in
    torch's kernel threads 0..15 hold one vector of 4 each and the others
    are empty (merging an empty state is exact identity), so the fold is
    lanes 0..15 with offsets 8 .. 1.
    """
    R: tl.constexpr = TOK * H
    tok = tl.program_id(0).to(tl.int64) * TOK + tl.arange(0, TOK)
    live = tok < n_tok
    h = tl.arange(0, H)
    d = tl.arange(0, 64)
    src = tok[:, None] * (3 * H * 64) + which * (H * 64) + h[None, :] * 64  # [TOK, H]
    src = tl.reshape(src, [R])
    lr = tl.reshape(tl.broadcast_to(live[:, None], [TOK, H]), [R])
    x = tl.load(qkv_ptr + src[:, None] + d[None, :], mask=lr[:, None], other=0.0).to(
        tl.float32
    )  # [R, 64]
    if HAS_NORM:
        # thread j < 16 holds x[:, 4j .. 4j + 3]
        xa, xb = tl.split(
            tl.permute(tl.reshape(x, [R, 16, 2, 2]), (0, 1, 3, 2))
        )  # a = 0 / 1 -> elements 0,1 / 2,3
        x0, x1 = tl.split(xa)
        x2, x3 = tl.split(xb)
        m = tl.zeros([R, 16], tl.float32)
        s = tl.zeros([R, 16], tl.float32)
        c = tl.zeros([R, 16], tl.float32)
        m, s, c = _online(m, s, c, x0)
        m, s, c = _online(m, s, c, x1)
        m, s, c = _online(m, s, c, x2)
        m, s, c = _online(m, s, c, x3)
        m, s, c = _fold(m, s, c, R, 16)
        m, s, c = _fold(m, s, c, R, 8)
        m, s, c = _fold(m, s, c, R, 4)
        m, s, c = _fold(m, s, c, R, 2)  # [R, 1]
        rstd = tl.math.rsqrt(tl.math.div_rn(s, 64.0) + eps)
        y = tl.fma(
            tl.load(w_ptr + d)[None, :], rstd * (x - m), tl.load(b_ptr + d)[None, :]
        )
    else:
        y = x
    if HAS_ROPE:
        n = tl.reshape(tl.broadcast_to((tok % N)[:, None], [TOK, H]), [R])
        t = tl.maximum(n - prefix, 0)
        y0, y1 = tl.split(tl.permute(tl.reshape(y, [R, 2, 32]), (0, 2, 1)))
        cs = tl.load(
            cos_ptr + t[:, None] * 64 + d[None, :], mask=lr[:, None], other=0.0
        )
        sn = tl.load(
            sin_ptr + t[:, None] * 64 + d[None, :], mask=lr[:, None], other=0.0
        )
        c0, c1 = tl.split(tl.permute(tl.reshape(cs, [R, 2, 32]), (0, 2, 1)))
        s0, s1 = tl.split(tl.permute(tl.reshape(sn, [R, 2, 32]), (0, 2, 1)))
        r0 = y0 * c0 + (y1 * -1.0) * s0
        r1 = y1 * c1 + y0 * s1
        rot = tl.reshape(tl.permute(tl.join(r0, r1), (0, 2, 1)), [R, 64])
        y = tl.where((n >= prefix)[:, None], rot, y)
    if NHD:
        dst = (tok[:, None] * H + h[None, :]) * 64  # [TOK, H]
    else:
        b = tok // N
        dst = ((b[:, None] * H + h[None, :]) * N + (tok % N)[:, None]) * 64
    dst = tl.reshape(dst, [R])
    tl.store(out_ptr + dst[:, None] + d[None, :], y.to(tl.bfloat16), mask=lr[:, None])


def qk_norm_rope(qkv, which, norm, H, rope=None, tok_per_prog=4, nhd=False):
    """``q`` (``which=0``) or ``k`` (1) of ``qkv`` (bfloat16 ``(B, N, 3 H
    64)``, contiguous) after the optional ``q_norm`` / ``k_norm`` (``norm=None``
    skips normalization), the RoPE when ``rope=(sin, cos)`` and the cast to
    bfloat16, as a ``(B, H, N, 64)`` tensor: contiguous, as the model's chain
    leaves it, or with ``nhd`` a view of ``(B, N, H, 64)`` memory (the layout
    FlashAttention reads and writes; same values).
    """
    B, N, _ = qkv.shape
    shape = (B, N, H, 64) if nhd else (B, H, N, 64)
    out = torch.empty(shape, device=qkv.device, dtype=torch.bfloat16)
    n_tok = B * N
    has_norm = norm is not None
    w = norm.weight if has_norm else qkv
    b = norm.bias if has_norm else qkv
    eps = norm.eps if has_norm else 0.0
    if rope is not None:
        sin, cos = rope
        sin, cos, prefix = sin.contiguous(), cos.contiguous(), N - sin.shape[0]
    else:
        sin = cos = w
        prefix = 0
    with torch.cuda.device(qkv.device):
        _qk_kernel[(triton.cdiv(n_tok, tok_per_prog),)](
            qkv, w, b, sin, cos, out, n_tok, N, prefix, which, eps,
            H=H, TOK=tok_per_prog, HAS_NORM=has_norm, HAS_ROPE=rope is not None,
            NHD=nhd, enable_fp_fusion=False, num_warps=4,
        )  # fmt: skip
    return out.transpose(1, 2) if nhd else out


# ── Dense (DPT) head ──────────────────────────────────────────────────────
# The head runs in float32 with autocast off. cuDNN convolutions are called
# exactly as the module calls them minus the bias, which PyTorch adds in a
# separate ``add_`` anyway (``at::_convolution``); the bias, the residual
# sums, the positional embedding and the ReLUs that follow each convolution
# are applied here in one pass, each operation rounded on its own in
# PyTorch's order (float addition commutes exactly, so only the grouping
# matters). ReLU is ``clamp_min(x, 0)``: NaN passes through, ``-0.0`` -> ``0``.


@triton.jit
def _head_ew_kernel(
    c_ptr, b_ptr, r_ptr, o_ptr, ob_ptr, p_ptr, y_ptr, z_ptr, n, C, HW, CHW,
    CL: tl.constexpr, HAS_B: tl.constexpr, HAS_R: tl.constexpr,
    HAS_O: tl.constexpr, HAS_OB: tl.constexpr, HAS_P: tl.constexpr,
    STORE_Y: tl.constexpr, STORE_Z: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """``t = c (+ b) (+ r)``; ``t = (o (+ ob)) + t``; ``t = t + p``; stores
    ``t`` (``y``) and / or ``relu(t)`` (``z``). float32 ``(N, C, H, W)``
    tensors sharing one dense layout, NCHW or channels-last (``CL``), walked
    in memory order; ``b`` / ``ob`` per channel, ``p`` one contiguous
    ``(C, H, W)`` image for the whole batch.
    """
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    if CL:
        ch = offs % C
        pix = ch * HW + (offs // C) % HW
    else:
        ch = (offs // HW) % C
        pix = offs % CHW
    t = tl.load(c_ptr + offs, mask=live, other=0.0)
    if HAS_B:
        t = t + tl.load(b_ptr + ch, mask=live, other=0.0)
    if HAS_R:
        t = t + tl.load(r_ptr + offs, mask=live, other=0.0)
    if HAS_O:
        o = tl.load(o_ptr + offs, mask=live, other=0.0)
        if HAS_OB:
            o = o + tl.load(ob_ptr + ch, mask=live, other=0.0)
        t = o + t
    if HAS_P:
        t = t + tl.load(p_ptr + pix, mask=live, other=0.0)
    if STORE_Y:
        tl.store(y_ptr + offs, t, mask=live)
    if STORE_Z:
        tl.store(z_ptr + offs, tl.where(t != t, t, tl.maximum(t, 0.0)), mask=live)


def _layout(x):
    """``"nchw"``, ``"cl"`` (channels-last) or ``None`` for other strides."""
    if x.is_contiguous():
        return "nchw"
    if x.is_contiguous(memory_format=torch.channels_last):
        return "cl"
    return None


def head_ew(c, b=None, r=None, o=None, ob=None, p=None, y=True, z=False):
    """:func:`_head_ew_kernel` on ``c`` (``(N, C, H, W)`` float32): returns
    ``(t or None, relu(t) or None)`` in ``c``'s layout, as PyTorch's
    elementwise ops leave it. Mixed or other layouts run the same chain in
    PyTorch. ``p``: contiguous ``(C, H, W)``.
    """
    N, C, H, W = c.shape
    lay = _layout(c)
    if lay is None or any(t is not None and t.stride() != c.stride() for t in (r, o)):
        t = c if b is None else c + b.view(1, -1, 1, 1)
        if r is not None:
            t = t + r
        if o is not None:
            t = (o if ob is None else o + ob.view(1, -1, 1, 1)) + t
        if p is not None:
            t = t + p
        return (t if y else None), (torch.relu(t) if z else None)
    n = c.numel()
    yo = torch.empty_like(c) if y else None
    zo = torch.empty_like(c) if z else None
    BLOCK = 4096
    with torch.cuda.device(c.device):
        _head_ew_kernel[(triton.cdiv(n, BLOCK),)](
            c, b if b is not None else c, r if r is not None else c,
            o if o is not None else c, ob if ob is not None else c,
            p if p is not None else c, yo if y else c, zo if z else c,
            n, C, H * W, C * H * W, CL=lay == "cl",
            HAS_B=b is not None, HAS_R=r is not None, HAS_O=o is not None,
            HAS_OB=ob is not None, HAS_P=p is not None, STORE_Y=y, STORE_Z=z,
            BLOCK=BLOCK, enable_fp_fusion=False, num_warps=8,
        )  # fmt: skip
    return yo, zo


@triton.jit
def _head_tail_kernel(
    c_ptr, b_ptr, out_ptr, n, h, w, sn, sc, sh, sw, R: tl.constexpr,
    PLUS_ONE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """``exp(pixel_shuffle(c + b, R))`` (``+ 1`` after the exponential with
    ``PLUS_ONE``) in the ``(N, h R, w R)`` layout of the permuted output;
    ``c``: ``(N, R * R, h, w)`` with strides ``(sn, sc, sh, sw)``. ``exp`` is
    libdevice's ``expf``, the function PyTorch's kernel calls.
    """
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    W = w * R
    X = offs % W
    Y = (offs // W) % (h * R)
    img = offs // (W * h * R)
    ch = (Y % R) * R + X % R
    src = img * sn + ch * sc + (Y // R) * sh + (X // R) * sw
    v = tl.load(c_ptr + src, mask=live, other=0.0) + tl.load(
        b_ptr + ch, mask=live, other=0.0
    )
    e = libdevice.exp(v)
    if PLUS_ONE:
        e = 1.0 + e
    tl.store(out_ptr + offs, e, mask=live)


def head_tail(c, b, out, R, plus_one):
    """:func:`_head_tail_kernel` from ``c`` (``(N, R*R, h, w)``, any
    strides) into ``out`` (``N * h R * w R`` contiguous float32 elements).
    """
    N, _, h, w = c.shape
    n = N * h * R * w * R
    assert out.is_contiguous() and out.numel() == n
    BLOCK = 4096
    with torch.cuda.device(c.device):
        _head_tail_kernel[(triton.cdiv(n, BLOCK),)](
            c, b, out, n, h, w, *c.stride(), R=R, PLUS_ONE=plus_one, BLOCK=BLOCK,
            enable_fp_fusion=False, num_warps=8,
        )  # fmt: skip
