"""Quaternion to rotation matrix in one launch, for
:func:`lm_helpers.rotations.quat_to_rotmat`; bit-identical to its PyTorch
chain (the rules in :mod:`triton_dev`).
"""

import torch
import triton
import triton.language as tl

_BLOCK = 128


@triton.jit
def _rotmat(w, x, y, z):
    """``lm_helpers.rotations.quat_to_rotmat``'s nine entries, row-major."""
    r0 = 1 - 2 * (y * y + z * z)
    r1 = 2 * (x * y - w * z)
    r2 = 2 * (x * z + w * y)
    r3 = 2 * (x * y + w * z)
    r4 = 1 - 2 * (x * x + z * z)
    r5 = 2 * (y * z - w * x)
    r6 = 2 * (x * z - w * y)
    r7 = 2 * (y * z + w * x)
    r8 = 1 - 2 * (x * x + y * y)
    return r0, r1, r2, r3, r4, r5, r6, r7, r8


@triton.jit
def _store9(ptr, i, m, r0, r1, r2, r3, r4, r5, r6, r7, r8):
    """Store a row-major 3x3 per lane ``i`` at ``ptr + 9 i``."""
    o = ptr + 9 * i
    tl.store(o + 0, r0, mask=m)
    tl.store(o + 1, r1, mask=m)
    tl.store(o + 2, r2, mask=m)
    tl.store(o + 3, r3, mask=m)
    tl.store(o + 4, r4, mask=m)
    tl.store(o + 5, r5, mask=m)
    tl.store(o + 6, r6, mask=m)
    tl.store(o + 7, r7, mask=m)
    tl.store(o + 8, r8, mask=m)


@triton.jit
def _quat_to_rotmat_kernel(q_ptr, R_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    w = tl.load(q_ptr + 4 * i, mask=m)
    x = tl.load(q_ptr + 4 * i + 1, mask=m)
    y = tl.load(q_ptr + 4 * i + 2, mask=m)
    z = tl.load(q_ptr + 4 * i + 3, mask=m)
    r0, r1, r2, r3, r4, r5, r6, r7, r8 = _rotmat(w, x, y, z)
    _store9(R_ptr, i, m, r0, r1, r2, r3, r4, r5, r6, r7, r8)


def quat_to_rotmat_triton(q):
    """``(N, 4)`` float32 CUDA unit quaternions -> ``(N, 3, 3)``, one launch."""
    q = q.contiguous()
    n = q.shape[0]
    R = torch.empty(n, 3, 3, device=q.device, dtype=q.dtype)
    if n:
        _quat_to_rotmat_kernel[(triton.cdiv(n, _BLOCK),)](
            q, R, n, BLOCK=_BLOCK, enable_fp_fusion=False
        )
    return R
