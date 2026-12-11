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
def _bias_relu_kernel(x, b, n, HW, BLOCK: tl.constexpr):
    """In place ``relu(x + b)`` on a half ``(C, H, W)`` map, ``b`` half per
    channel: the sum in float32 then rounded to half, as PyTorch's ``add_``
    does on half tensors, then the ReLU (``clamp_min``: NaN passes through).
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = offs < n
    v = tl.load(x + offs, mask=live, other=0.0).to(tl.float32)
    v = v + tl.load(b + offs // HW, mask=live, other=0.0).to(tl.float32)
    v = v.to(tl.float16)
    tl.store(x + offs, tl.where(v != v, v, tl.maximum(v, 0.0)), mask=live)


def bias_relu_triton(y, bias):
    """In place ``relu(y + bias)`` per channel of a contiguous half
    ``(1, C, H, W)`` map on CUDA, in one pass; returns ``y``.
    """
    b = bias.to(torch.float16)  # autocast's cast of the bias
    n = y.numel()
    _bias_relu_kernel[(triton.cdiv(n, 4096),)](
        y,
        b,
        n,
        y.shape[-2] * y.shape[-1],
        BLOCK=4096,
        enable_fp_fusion=False,
        num_warps=8,
    )
    return y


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
    _bicubic_kernel[(triton.cdiv(total, block),)](
        maps.contiguous(), img_idx.contiguous(), x.contiguous(), y.contiguous(),
        val, gx, gy, P, Hc, Wc, total, C=C, GRAD=grad, BLOCK=block,
    )  # fmt: skip
    return (val, gx, gy) if grad else val
