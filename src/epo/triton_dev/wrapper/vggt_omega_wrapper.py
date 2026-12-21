"""VGGT-Omega's rotary position embedding in one launch, for
:func:`wrapper.vggt_omega_wrapper._use_fused_rope`; bit-identical to the
model's PyTorch chain (the rules in :mod:`triton_dev`).
"""

import torch
import triton
import triton.language as tl

_ROWS = 32


@triton.jit
def _rope_kernel(
    x_ptr, sin_ptr, cos_ptr, out_ptr, n_rows, H, N, prefix,
    sxb, sxh, sxn,
    D: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    """``SelfAttention.apply_rope`` on one of ``q`` / ``k`` (``(B, H, N, D)``,
    unit stride on ``D``), then the cast to bfloat16 that scaled-dot-product
    attention under autocast applies to it.

    Rows below ``prefix`` (camera, register and storage tokens) are copied;
    the others get ``x * cos + rotate_half(x) * sin`` with each product and
    the sum rounded to float32 on their own, as PyTorch's three kernels do
    (``enable_fp_fusion=False`` at launch), and ``-x2`` as ``x2 * -1.0``.
    """
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    live = row < n_rows
    n = row % N
    bh = row // N
    src = x_ptr + (bh // H) * sxb + (bh % H) * sxh + n * sxn
    d = tl.arange(0, D)
    half = D // 2
    m = live[:, None]
    x = tl.load(src[:, None] + d[None, :], mask=m, other=0.0).to(tl.float32)
    partner = tl.load(src[:, None] + ((d + half) % D)[None, :], mask=m, other=0.0)
    partner = partner.to(tl.float32)
    rot = tl.where(d[None, :] < half, partner * -1.0, partner)
    t = tl.maximum(n - prefix, 0)
    off = t[:, None] * D + d[None, :]
    c = tl.load(cos_ptr + off, mask=m, other=0.0)
    s = tl.load(sin_ptr + off, mask=m, other=0.0)
    y = tl.where((n >= prefix)[:, None], x * c + rot * s, x)
    tl.store(out_ptr + row[:, None] * D + d[None, :], y.to(tl.bfloat16), mask=m)


def rope_bf16_triton(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor):
    """``apply_rope``'s output for ``x`` (``(B, H, N, D)``, float32 or
    bfloat16), cast to bfloat16, contiguous. ``sin`` / ``cos``: float32
    ``(HW, D)``, the last ``HW`` tokens' angles.
    """
    B, H, N, D = x.shape
    assert x.stride(-1) == 1 and sin.dtype == cos.dtype == torch.float32
    sin, cos = sin.contiguous(), cos.contiguous()
    out = torch.empty(B, H, N, D, device=x.device, dtype=torch.bfloat16)
    n_rows = B * H * N
    with torch.cuda.device(x.device):
        _rope_kernel[(triton.cdiv(n_rows, _ROWS),)](
            x, sin, cos, out, n_rows, H, N, N - sin.shape[0],
            x.stride(0), x.stride(1), x.stride(2), D=D, ROWS=_ROWS,
            enable_fp_fusion=False,
        )  # fmt: skip
    return out
