"""The dense-feature kernels of :mod:`lm_helpers.dense_features`: the bias
and ReLU of a half-precision convolution in one in-place pass, and the bicubic
sampling of the feature maps (the tap weights of
:func:`triton_dev.lm_helpers.system.common._cr`).
"""

import torch
import triton
import triton.language as tl

from epo.triton_dev.lm_helpers.system.common import _cr


@triton.jit
def _norm_to_fp16_nhwc_kernel(
    x_ptr, out_ptr, n_pix, hw,
    m0, m1, m2, s0, s1, s2,
    IS_U8: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """Single-pass ``(B, 3, H, W)`` uint8/float to ImageNet-normalised fp16 NHWC."""
    p = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    ok = p < n_pix
    hw64 = tl.zeros((), dtype=tl.int64) + hw
    b = p // hw64
    rem = p - b * hw64
    base = b * 3 * hw64 + rem
    z = 0 if IS_U8 else 0.0
    r = tl.load(x_ptr + base, mask=ok, other=z).to(tl.float32)
    g = tl.load(x_ptr + base + hw64, mask=ok, other=z).to(tl.float32)
    bl = tl.load(x_ptr + base + 2 * hw64, mask=ok, other=z).to(tl.float32)
    if IS_U8:
        r = tl.div_rn(r, 255.0)
        g = tl.div_rn(g, 255.0)
        bl = tl.div_rn(bl, 255.0)
    r = tl.div_rn(r - m0, s0).to(tl.float16)
    g = tl.div_rn(g - m1, s1).to(tl.float16)
    bl = tl.div_rn(bl - m2, s2).to(tl.float16)
    dst = p * 3
    tl.store(out_ptr + dst, r, mask=ok)
    tl.store(out_ptr + dst + 1, g, mask=ok)
    tl.store(out_ptr + dst + 2, bl, mask=ok)


def norm_to_fp16_nhwc_triton(x, mean, std):
    """Fused ``(B, 3, H, W)`` uint8/float to ``(B, 3, H, W)`` fp16 ``channels_last``."""
    xc = x.contiguous()
    B, C, H, W = xc.shape
    assert C == 3, f"expected 3 RGB channels, got {C}"
    out = torch.empty((B, H, W, 3), device=xc.device, dtype=torch.float16)
    n_pix = B * H * W
    if n_pix == 0:
        return out.permute(0, 3, 1, 2)
    block = 1024
    with torch.cuda.device(xc.device):
        _norm_to_fp16_nhwc_kernel[(triton.cdiv(n_pix, block),)](
            xc, out, n_pix, H * W,
            float(mean[0]), float(mean[1]), float(mean[2]),
            float(std[0]), float(std[1]), float(std[2]),
            IS_U8=(xc.dtype == torch.uint8), BLOCK=block,
            enable_fp_fusion=False, num_warps=4,
        )  # fmt: skip
    return out.permute(0, 3, 1, 2)


@triton.jit
def _bias_relu_kernel(
    x, b, n, HW, C: tl.constexpr, NHWC: tl.constexpr, BLOCK: tl.constexpr
):
    """In place ``relu(x + b)`` on a half ``(B, C, H, W)`` (NCHW or NHWC) map,
    ``b`` half per channel: the sum in float32 then rounded to half, as
    PyTorch's ``add_`` does on half tensors, then the ReLU (``clamp_min``:
    NaN passes through).
    """
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    ch = (offs % C) if NHWC else ((offs // HW) % C)
    v = tl.load(x + offs, mask=live, other=0.0).to(tl.float32)
    v = v + tl.load(b + ch, mask=live, other=0.0).to(tl.float32)
    v = v.to(tl.float16)
    tl.store(x + offs, tl.where(v != v, v, tl.maximum(v, 0.0)), mask=live)


def bias_relu_triton(y, bias):
    """In place ``relu(y + bias)`` per channel of a contiguous NCHW or
    ``channels_last`` (NHWC) half ``(B, C, H, W)`` map on CUDA, in one pass;
    returns ``y``.
    """
    b = bias.to(torch.float16).contiguous()  # autocast's cast of the bias
    nhwc = y.is_contiguous(memory_format=torch.channels_last) and not y.is_contiguous()
    buf = y.permute(0, 2, 3, 1) if nhwc else y
    n = buf.numel()
    if n == 0:
        return y
    with torch.cuda.device(buf.device):
        _bias_relu_kernel[(triton.cdiv(n, 4096),)](
            buf,
            b,
            n,
            y.shape[-2] * y.shape[-1],
            C=y.shape[1],
            NHWC=nhwc,
            BLOCK=4096,
            enable_fp_fusion=False,
            num_warps=8,
        )
    return y


@triton.jit
def _proj_store_nhwc_kernel(  # noqa: PLR0913
    y_ptr, bias_ptr, u_ptr, maps_ptr, idx_ptr,
    n_pix, HW, W, Hc, Wc, K,
    C: tl.constexpr, K_PAD: tl.constexpr,
    HAS_BIAS_RELU: tl.constexpr, BLOCK_P: tl.constexpr,
):  # fmt: skip
    """Fused ``(optional bias+ReLU) -> L2 norm -> U^T d (fp16) / |d| -> maps``.

    Reads ``y`` in physical NHWC ``(B, H, W, C)`` half once, matches
    ``_project_conv``'s intermediate fp16 projection rounding, and stores
    directly into the padded ``(N, Hc, Wc, K)`` half canvas at ``idx_ptr[b]``.
    """
    p0 = tl.program_id(0).to(tl.int64) * BLOCK_P
    p = p0 + tl.arange(0, BLOCK_P)
    mp = p < n_pix
    c = tl.arange(0, C)
    kp = tl.arange(0, K_PAD)
    mk = kp < K

    y = tl.load(
        y_ptr + p[:, None] * C + c[None, :],
        mask=mp[:, None],
        other=0.0,
    )
    if HAS_BIAS_RELU:
        b = tl.load(bias_ptr + c).to(tl.float32)
        d = (y.to(tl.float32) + b[None, :]).to(tl.float16)
        d = tl.where(d != d, d, tl.maximum(d, 0.0)).to(tl.float16)
    else:
        d = y

    d_f32 = d.to(tl.float32)
    n_raw = tl.sqrt_rn(tl.sum(d_f32 * d_f32, axis=1))
    norm = tl.where(n_raw != n_raw, n_raw, tl.maximum(n_raw, 1e-12))

    u = tl.load(
        u_ptr + c[:, None].to(tl.int64) * K + kp[None, :],
        mask=mk[None, :],
        other=0.0,
    )
    # Match torch.einsum("chw,ck->hwk", out, U_cast).float(): fp16 matmul
    # accumulates in fp32 and rounds to fp16 before dividing by the fp32 norm.
    proj_h = tl.dot(d, u, out_dtype=tl.float32).to(tl.float16)
    out = tl.div_rn(proj_h.to(tl.float32), norm[:, None]).to(tl.float16)

    b_idx = p // HW
    rem = p - b_idx * HW
    ry = rem // W
    rx = rem - ry * W
    im = tl.load(idx_ptr + b_idx, mask=mp, other=0).to(tl.int64)
    dst = ((im * Hc + ry) * Wc + rx) * K
    tl.store(
        maps_ptr + dst[:, None] + kp[None, :],
        out,
        mask=mp[:, None] & mk[None, :],
    )


@triton.jit(do_not_specialize=("n_pix", "HW", "W", "Hc", "Wc"))
def _proj_store_affine_nhwc_kernel(  # noqa: PLR0913
    y_ptr, bias_ptr, u_ptr, proj_bias_ptr, maps_ptr, idx_ptr,
    n_pix, HW, W, Hc, Wc, K,
    C: tl.constexpr, K_PAD: tl.constexpr,
    HAS_BIAS_RELU: tl.constexpr, BLOCK_P: tl.constexpr,
):  # fmt: skip
    """Fused ``(optional bias+ReLU) -> L2 norm -> W^T (d / |d|) + b_proj -> maps``.

    Keeps the matrix-vector projection in float32 through the division and
    affine bias addition before rounding once to float16, avoiding intermediate
    float16 overflow under whitened projections while reading ``y`` once.
    """
    p0 = tl.program_id(0).to(tl.int64) * BLOCK_P
    p = p0 + tl.arange(0, BLOCK_P)
    mp = p < n_pix
    c = tl.arange(0, C)
    kp = tl.arange(0, K_PAD)
    mk = kp < K

    y = tl.load(
        y_ptr + p[:, None] * C + c[None, :],
        mask=mp[:, None],
        other=0.0,
    )
    if HAS_BIAS_RELU:
        b = tl.load(bias_ptr + c).to(tl.float32)
        d = (y.to(tl.float32) + b[None, :]).to(tl.float16)
        d = tl.where(d != d, d, tl.maximum(d, 0.0)).to(tl.float16)
    else:
        d = y

    d_f32 = d.to(tl.float32)
    n_raw = tl.sqrt_rn(tl.sum(d_f32 * d_f32, axis=1))
    norm = tl.where(n_raw != n_raw, n_raw, tl.maximum(n_raw, 1e-12))

    u = tl.load(
        u_ptr + c[:, None].to(tl.int64) * K + kp[None, :],
        mask=mk[None, :],
        other=0.0,
    )
    proj = tl.dot(d, u, out_dtype=tl.float32)
    pb = tl.load(proj_bias_ptr + kp, mask=mk, other=0.0).to(tl.float32)
    out = (tl.div_rn(proj, norm[:, None]) + pb[None, :]).to(tl.float16)

    b_idx = p // HW
    rem = p - b_idx * HW
    ry = rem // W
    rx = rem - ry * W
    im = tl.load(idx_ptr + b_idx, mask=mp, other=0).to(tl.int64)
    dst = ((im * Hc + ry) * Wc + rx) * K
    tl.store(
        maps_ptr + dst[:, None] + kp[None, :],
        out,
        mask=mp[:, None] & mk[None, :],
    )


def project_store_nhwc_triton(y, U_half, maps, img_idx, bias=None, proj_bias=None):
    """Fused ``(optional bias+ReLU) -> L2 norm -> project (+ optional affine
    bias) -> store`` into ``maps (N, Hc, Wc, K)`` from a half ``(B, C, H, W)``
    ``channels_last`` (or NCHW) tensor on CUDA (power-of-two ``C``).
    """
    buf = y.permute(0, 2, 3, 1).contiguous()
    B, H, W, C = buf.shape
    N, Hc, Wc, K = maps.shape
    assert maps.dtype == torch.float16 and maps.is_contiguous()
    assert H <= Hc and W <= Wc, f"image {(H, W)} exceeds canvas {(Hc, Wc)}"
    assert C >= 16 and (C & (C - 1)) == 0, f"C must be power of two >= 16, got {C}"
    n_pix = B * H * W
    if n_pix == 0 or K == 0:
        return
    u_c = (
        U_half
        if U_half.dtype == torch.float16 and U_half.is_contiguous()
        else U_half.to(torch.float16).contiguous()
    )
    if torch.is_tensor(img_idx):
        idx_t = img_idx.to(device=buf.device, dtype=torch.int64).contiguous()
    else:
        assert all(0 <= int(i) < N for i in img_idx), f"img_idx out of [0, {N})"
        idx_t = torch.tensor(img_idx, device=buf.device, dtype=torch.int64)
    assert idx_t.ndim == 1 and idx_t.numel() == B
    k_pad = max(16, 1 << (K - 1).bit_length())
    has_br = bias is not None
    if has_br:
        b_t = (
            bias
            if bias.dtype == torch.float16 and bias.is_contiguous()
            else bias.to(torch.float16).contiguous()
        )
    else:
        b_t = u_c
    block_p = 64
    if proj_bias is not None:
        pb_t = proj_bias.to(device=buf.device, dtype=torch.float32).contiguous()
        msg = f"proj_bias must have shape ({K},), got {tuple(pb_t.shape)}"
        assert pb_t.ndim == 1 and pb_t.numel() == K, msg
        # Zero-spill tile sizing across SM75..SM120 (ptxas verified for K_PAD 16/32/64).
        aff_block_p = 16 if k_pad >= 64 else (32 if k_pad >= 32 else 64)
        with torch.cuda.device(buf.device):
            _proj_store_affine_nhwc_kernel[(triton.cdiv(n_pix, aff_block_p),)](
                buf,
                b_t,
                u_c,
                pb_t,
                maps,
                idx_t,
                n_pix,
                H * W,
                W,
                Hc,
                Wc,
                K,
                C=C,
                K_PAD=k_pad,
                HAS_BIAS_RELU=has_br,
                BLOCK_P=aff_block_p,
                enable_fp_fusion=False,
                num_warps=8,
            )
        return
    with torch.cuda.device(buf.device):
        _proj_store_nhwc_kernel[(triton.cdiv(n_pix, block_p),)](
            buf,
            b_t,
            u_c,
            maps,
            idx_t,
            n_pix,
            H * W,
            W,
            Hc,
            Wc,
            K,
            C=C,
            K_PAD=k_pad,
            HAS_BIAS_RELU=has_br,
            BLOCK_P=block_p,
            enable_fp_fusion=False,
            num_warps=4,
        )


@triton.jit
def _bicubic_kernel(
    maps, img, xs, ys, val, gxs, gys, P, Hc, Wc, total,
    C: tl.constexpr, GRAD: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = offs < total
    im = tl.load(img + offs // P, mask=ok, other=0).to(tl.int64)
    x = tl.load(xs + offs, mask=ok, other=0.0)
    y = tl.load(ys + offs, mask=ok, other=0.0)
    x0, y0 = tl.floor(x), tl.floor(y)
    tx, ty = x - x0, y - y0
    xi, yi = x0.to(tl.int64), y0.to(tl.int64)
    c = tl.arange(0, C)
    acc = tl.zeros([BLOCK, C], dtype=tl.float32)
    acc_x = tl.zeros([BLOCK, C], dtype=tl.float32)
    acc_y = tl.zeros([BLOCK, C], dtype=tl.float32)
    for i in tl.static_range(4):
        wy, dy = _cr(ty, i)
        yy = tl.minimum(tl.maximum(yi + (i - 1), 0), Hc - 1)
        for j in tl.static_range(4):
            wx, dx = _cr(tx, j)
            xx = tl.minimum(tl.maximum(xi + (j - 1), 0), Wc - 1)
            base = ((im * Hc + yy) * Wc + xx) * C
            t = tl.load(maps + base[:, None] + c[None, :], mask=ok[:, None], other=0.0)
            t = t.to(tl.float32)
            acc += (wy * wx)[:, None] * t
            if GRAD:
                acc_x += (wy * dx)[:, None] * t
                acc_y += (dy * wx)[:, None] * t
    out = offs.to(tl.int64)[:, None] * C + c[None, :]
    tl.store(val + out, acc, mask=ok[:, None])
    if GRAD:
        tl.store(gxs + out, acc_x, mask=ok[:, None])
        tl.store(gys + out, acc_y, mask=ok[:, None])


def sample_bicubic_triton(maps, img_idx, x, y, grad):
    """:func:`lm_helpers.dense_features.sample_bicubic` in one pass (float32
    coordinates on CUDA, a power-of-two channel count).
    """
    _, Hc, Wc, C = maps.shape
    m, P = x.shape
    val = torch.empty(m, P, C, device=x.device, dtype=torch.float32)
    gx = torch.empty_like(val) if grad else val
    gy = torch.empty_like(val) if grad else val
    total, block = m * P, 128
    with torch.cuda.device(x.device):
        _bicubic_kernel[(triton.cdiv(total, block),)](
            maps.contiguous(), img_idx.contiguous(), x.contiguous(), y.contiguous(),
            val, gx, gy, P, Hc, Wc, total, C=C, GRAD=grad, BLOCK=block,
        )  # fmt: skip
    return (val, gx, gy) if grad else val
