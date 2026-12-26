"""Fused structure-tensor ``lambda_min`` kernels for :mod:`lm_helpers.feature_corners`.

Computes ``lambda_min(G_F)`` directly from NHWC ``maps`` in two passes over
three scalar planes: optional 2x2 average pool, L2 normalisation, central
differences and outer products in pass 1, followed by a 5x5 zero-padded box
mean and the smaller eigenvalue in pass 2.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _load_norm_feat(
    maps_ptr, base_b, y, x, valid, Hc, Wc,
    DS: tl.constexpr, C: tl.constexpr, IS_FP16: tl.constexpr,
):  # fmt: skip
    """Load and L2-normalise ``(BW, C)`` descriptors at row ``y``, cols ``x``."""
    c = tl.arange(0, C)
    m = valid[:, None]
    if DS == 2:
        y0 = (y.to(tl.int64) * 2) * Wc
        y1 = (y.to(tl.int64) * 2 + 1) * Wc
        x0 = x.to(tl.int64) * 2
        x1 = x0 + 1
        v00 = tl.load(
            maps_ptr + (base_b + y0 + x0)[:, None] * C + c[None, :], mask=m, other=0.0
        ).to(tl.float32)
        v01 = tl.load(
            maps_ptr + (base_b + y0 + x1)[:, None] * C + c[None, :], mask=m, other=0.0
        ).to(tl.float32)
        v10 = tl.load(
            maps_ptr + (base_b + y1 + x0)[:, None] * C + c[None, :], mask=m, other=0.0
        ).to(tl.float32)
        v11 = tl.load(
            maps_ptr + (base_b + y1 + x1)[:, None] * C + c[None, :], mask=m, other=0.0
        ).to(tl.float32)
        v = (((v00 + v01) + v10) + v11) * 0.25
        if IS_FP16:
            v = v.to(tl.float16).to(tl.float32)
    else:
        off = (base_b + y.to(tl.int64) * Wc + x.to(tl.int64))[:, None] * C + c[None, :]
        v = tl.load(maps_ptr + off, mask=m, other=0.0).to(tl.float32)
    n = tl.sqrt_rn(tl.sum(v * v, axis=1))
    n = tl.where(n != n, n, tl.maximum(n, 1e-6))
    return tl.where(m, tl.div_rn(v, n[:, None]), 0.0)


@triton.jit
def _grad_outer_kernel(
    maps_ptr, g11_ptr, g12_ptr, g22_ptr, H, W, Hc, Wc,
    DS: tl.constexpr, C: tl.constexpr, IS_FP16: tl.constexpr, BW: tl.constexpr,
):  # fmt: skip
    """Per-pixel ``(gx.gx, gx.gy, gy.gy)`` directly from NHWC ``maps``."""
    bx = tl.program_id(0)
    y = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    x = bx * BW + tl.arange(0, BW)
    in_w = x < W
    base_b = b * Hc * Wc
    has_x = in_w & (x >= 1) & (x < W - 1) & (W >= 3)
    has_y = in_w & (y >= 1) & (y < H - 1) & (H >= 3)
    xm = tl.where(has_x, x - 1, 0)
    xp = tl.where(has_x, x + 1, 0)
    ym = tl.where(y >= 1, y - 1, 0)
    yp = tl.where(y < H - 1, y + 1, 0)
    gx = 0.5 * (
        _load_norm_feat(maps_ptr, base_b, y, xp, has_x, Hc, Wc, DS, C, IS_FP16)
        - _load_norm_feat(maps_ptr, base_b, y, xm, has_x, Hc, Wc, DS, C, IS_FP16)
    )
    gy = 0.5 * (
        _load_norm_feat(maps_ptr, base_b, yp, x, has_y, Hc, Wc, DS, C, IS_FP16)
        - _load_norm_feat(maps_ptr, base_b, ym, x, has_y, Hc, Wc, DS, C, IS_FP16)
    )
    out = (b * H + y.to(tl.int64)) * W + x.to(tl.int64)
    tl.store(g11_ptr + out, tl.sum(gx * gx, axis=1), mask=in_w)
    tl.store(g12_ptr + out, tl.sum(gx * gy, axis=1), mask=in_w)
    tl.store(g22_ptr + out, tl.sum(gy * gy, axis=1), mask=in_w)


@triton.jit
def _box5_lmin_kernel(
    g11_ptr, g12_ptr, g22_ptr, out_ptr, H, W, BW: tl.constexpr
):  # fmt: skip
    """5x5 zero-padded box mean of ``(g11, g12, g22)`` fused with ``lambda_min``."""
    bx = tl.program_id(0)
    y = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    x = bx * BW + tl.arange(0, BW)
    in_w = x < W
    base_b = b * H * W
    s11 = tl.zeros([BW], dtype=tl.float32)
    s12 = tl.zeros([BW], dtype=tl.float32)
    s22 = tl.zeros([BW], dtype=tl.float32)
    for iy in tl.static_range(5):
        yy = y + (iy - 2)
        rok = (yy >= 0) & (yy < H)
        roff = base_b + yy.to(tl.int64) * W
        for ix in tl.static_range(5):
            xx = x + (ix - 2)
            m = in_w & rok & (xx >= 0) & (xx < W)
            off = roff + xx.to(tl.int64)
            s11 += tl.load(g11_ptr + off, mask=m, other=0.0)
            s12 += tl.load(g12_ptr + off, mask=m, other=0.0)
            s22 += tl.load(g22_ptr + off, mask=m, other=0.0)
    s11 = tl.div_rn(s11, 25.0)
    s12 = tl.div_rn(s12, 25.0)
    s22 = tl.div_rn(s22, 25.0)
    tr = s11 + s22
    df = s11 - s22
    d2 = df * df + 4.0 * s12 * s12
    disc = tl.sqrt_rn(tl.where(d2 != d2, d2, tl.maximum(d2, 0.0)))
    diff = tr - disc
    lmin = 0.5 * tl.where(diff != diff, diff, tl.maximum(diff, 0.0))
    tl.store(out_ptr + (b * H + y.to(tl.int64)) * W + x.to(tl.int64), lmin, mask=in_w)


def structure_lmin_triton(maps_chunk, stride_ds):
    """Fused structure-tensor ``lambda_min`` on ``(B, Hc, Wc, C)`` CUDA maps."""
    buf = maps_chunk.contiguous()
    B, Hc, Wc, C = buf.shape
    eff_ds = 2 if (stride_ds > 1 and Hc >= 2 and Wc >= 2) else 1
    H, W = Hc // eff_ds, Wc // eff_ds
    dev = buf.device
    g11 = torch.empty((B, H, W), device=dev, dtype=torch.float32)
    g12 = torch.empty((B, H, W), device=dev, dtype=torch.float32)
    g22 = torch.empty((B, H, W), device=dev, dtype=torch.float32)
    out = torch.empty((B, H, W), device=dev, dtype=torch.float32)
    if B == 0 or H == 0 or W == 0:
        return out, eff_ds
    bw = 64 if C <= 16 else 32
    is_fp16 = buf.dtype == torch.float16
    with torch.cuda.device(dev):
        _grad_outer_kernel[(triton.cdiv(W, bw), H, B)](
            buf, g11, g12, g22, H, W, Hc, Wc,
            DS=eff_ds, C=C, IS_FP16=is_fp16, BW=bw,
            enable_fp_fusion=False, num_warps=4,
        )  # fmt: skip
        _box5_lmin_kernel[(triton.cdiv(W, 128), H, B)](
            g11, g12, g22, out, H, W, BW=128,
            enable_fp_fusion=False, num_warps=4,
        )  # fmt: skip
    return out, eff_ds
