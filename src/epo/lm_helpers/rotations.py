"""Quaternion helpers (scalar-first ``(w, x, y, z)``) and relative pose.

Written out rather than taken from a library so the whole chain stays
differentiable in float64 for ``tests/test_lm_jacobian.py`` and keeps one
convention across the solver, the Triton kernels and the COLMAP export.
"""

import torch

from epo.triton_dev.dispatch import dispatch, kernel

quat_to_rotmat_triton = kernel(
    "epo.triton_dev.lm_helpers.rotations", "quat_to_rotmat_triton"
)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """``(..., 4)`` unit quaternions -> ``(..., 3, 3)`` rotation matrices.

    A float32 CUDA batch without autograd takes one fused launch
    (:func:`triton_dev.lm_helpers.rotations.quat_to_rotmat_triton`, the same values).
    """
    fused = q.dtype == torch.float32 and q.dim() == 2
    fused = fused and not (q.requires_grad and torch.is_grad_enabled())
    return dispatch(quat_to_rotmat_triton, _quat_to_rotmat_torch, q, on=q, when=fused)


def _quat_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    """:func:`quat_to_rotmat` in plain torch (any shape, differentiable)."""
    w, x, y, z = q.unbind(-1)
    row0 = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]
    row1 = [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]
    row2 = [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    return torch.stack([torch.stack(r, -1) for r in (row0, row1, row2)], -2)


def rotmat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """``(..., 3, 3)`` rotations -> ``(..., 4)`` unit quaternions (Shepperd)."""
    m = R.reshape(-1, 3, 3)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]
    # Four candidate 4*q_i*q vectors; pick the one with the largest pivot.
    c0 = torch.stack([1 + m00 + m11 + m22, m21 - m12, m02 - m20, m10 - m01], -1)
    c1 = torch.stack([m21 - m12, 1 + m00 - m11 - m22, m01 + m10, m02 + m20], -1)
    c2 = torch.stack([m02 - m20, m01 + m10, 1 - m00 + m11 - m22, m12 + m21], -1)
    c3 = torch.stack([m10 - m01, m02 + m20, m12 + m21, 1 - m00 - m11 + m22], -1)
    cands = torch.stack([c0, c1, c2, c3], 1)  # (B, 4, 4)
    pivots = torch.stack([c0[:, 0], c1[:, 1], c2[:, 2], c3[:, 3]], -1)
    best = pivots.argmax(-1)
    q = cands[torch.arange(m.shape[0], device=R.device), best]
    q = q / q.norm(dim=-1, keepdim=True)
    q = torch.where(q[:, :1] < 0, -q, q)
    return q.reshape(*R.shape[:-2], 4)


def rotvec_to_quat(v: torch.Tensor) -> torch.Tensor:
    """so(3) exponential map ``(..., 3)`` -> unit quaternion ``(..., 4)``."""
    theta = v.norm(dim=-1, keepdim=True)
    half = 0.5 * theta
    # sin(theta/2)/theta with a Taylor branch for tiny angles.
    small = theta < 1e-6
    k = torch.where(
        small, 0.5 - theta * theta / 48.0, torch.sin(half) / theta.clamp(min=1e-30)
    )
    return torch.cat([torch.cos(half), k * v], -1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product ``a * b`` of ``(..., 4)`` quaternions."""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def relative_pose(R_s, t_s, R_t, t_t):
    """Source-to-target rotation and translation, contiguous for the kernels."""
    R_ts = R_t @ R_s.transpose(1, 2)
    t_ts = t_t - (R_ts @ t_s[..., None])[..., 0]
    return R_ts.contiguous(), t_ts.contiguous()
