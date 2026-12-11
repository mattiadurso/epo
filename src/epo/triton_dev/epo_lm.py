"""The LM retraction (``EPOLM._retract``) in three kernels and one PyTorch
product, bit-identical to its PyTorch chain (the rules in :mod:`triton_dev`).
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from epo.triton_dev.lm_helpers.rotations import _BLOCK, _rotmat, _store9


@triton.jit
def _step(d_ptr, idx, s, m):
    """``float32(scale * delta[idx])``, the product in float64 as PyTorch's
    ``(scale * delta).to(float32)``.
    """
    return (tl.load(d_ptr + idx, mask=m, other=0.0) * s).to(tl.float32)


@triton.jit
def _retract_kernel(  # noqa: PLR0913
    d_ptr, s_ptr, s_val, q_ptr, al_ptr, k1_ptr, k2_ptr, c_ptr,
    q_out, rd_out, mv_out, al_out, k1_out, k2_out, c_out, N, C,
    S_PTR: tl.constexpr, HAS_K1: tl.constexpr, HAS_K2: tl.constexpr,
    HAS_C: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """Per image: the rotation part of ``EPOLM._retract``; per camera: its
    intrinsics' steps (``C <= N``, so one grid covers both).
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(s_ptr).to(tl.float64) if S_PTR else s_val.to(tl.float64)
    m = i < N
    v0 = _step(d_ptr, 6 * i, s, m)
    v1 = _step(d_ptr, 6 * i + 1, s, m)
    v2 = _step(d_ptr, 6 * i + 2, s, m)
    # amax over the six entries, NaN-propagating like PyTorch's
    big = tl.maximum(tl.abs(v0), tl.abs(v1), propagate_nan=tl.PropagateNan.ALL)
    big = tl.maximum(big, tl.abs(v2), propagate_nan=tl.PropagateNan.ALL)
    for j in tl.static_range(3, 6):
        dj = tl.abs(_step(d_ptr, 6 * i + j, s, m))
        big = tl.maximum(big, dj, propagate_nan=tl.PropagateNan.ALL)
    moved = big > 0
    # rotvec_to_quat
    theta = tl.sqrt_rn((v0 * v0 + v2 * v2) + v1 * v1)
    half = 0.5 * theta
    th2 = theta * theta
    k_small = 0.5 - th2 * (1.0 / 48.0)
    k_big = libdevice.div_rn(libdevice.sin(half), tl.where(theta < 1e-30, 1e-30, theta))
    k = tl.where(theta < 1e-6, k_small, k_big)
    dw = libdevice.cos(half)
    dx = k * v0
    dy = k * v1
    dz = k * v2
    # quat_mul(dq, q), then q / q.norm()
    bw = tl.load(q_ptr + 4 * i, mask=m)
    bx = tl.load(q_ptr + 4 * i + 1, mask=m)
    by = tl.load(q_ptr + 4 * i + 2, mask=m)
    bz = tl.load(q_ptr + 4 * i + 3, mask=m)
    qw = dw * bw - dx * bx - dy * by - dz * bz
    qx = dw * bx + dx * bw + dy * bz - dz * by
    qy = dw * by - dx * bz + dy * bw + dz * bx
    qz = dw * bz + dx * by - dy * bx + dz * bw
    nrm = tl.sqrt_rn((qw * qw + qy * qy) + (qx * qx + qz * qz))
    tl.store(q_out + 4 * i, tl.where(moved, libdevice.div_rn(qw, nrm), bw), mask=m)
    tl.store(q_out + 4 * i + 1, tl.where(moved, libdevice.div_rn(qx, nrm), bx), mask=m)
    tl.store(q_out + 4 * i + 2, tl.where(moved, libdevice.div_rn(qy, nrm), by), mask=m)
    tl.store(q_out + 4 * i + 3, tl.where(moved, libdevice.div_rn(qz, nrm), bz), mask=m)
    r0, r1, r2, r3, r4, r5, r6, r7, r8 = _rotmat(dw, dx, dy, dz)
    _store9(rd_out, i, m, r0, r1, r2, r3, r4, r5, r6, r7, r8)
    tl.store(mv_out + i, moved.to(tl.int8), mask=m)
    # Cameras: alpha, k1, k2, (cx, cy) take dc[6N + j C + c].
    mc = i < C
    o = 6 * N + i
    tl.store(al_out + i, tl.load(al_ptr + i, mask=mc) + _step(d_ptr, o, s, mc), mask=mc)
    if HAS_K1:
        k1 = tl.load(k1_ptr + i, mask=mc) + _step(d_ptr, o + C, s, mc)
        tl.store(k1_out + i, k1, mask=mc)
    if HAS_K2:
        k2 = tl.load(k2_ptr + i, mask=mc) + _step(d_ptr, o + 2 * C, s, mc)
        tl.store(k2_out + i, k2, mask=mc)
    if HAS_C:
        cx = tl.load(c_ptr + 2 * i, mask=mc) + _step(d_ptr, o + 3 * C, s, mc)
        cy = tl.load(c_ptr + 2 * i + 1, mask=mc) + _step(d_ptr, o + 4 * C, s, mc)
        tl.store(c_out + 2 * i, cx, mask=mc)
        tl.store(c_out + 2 * i + 1, cy, mask=mc)


@triton.jit
def _translate_kernel(rt_ptr, d_ptr, s_ptr, s_val, t_ptr, mv_ptr, t_out, N,
                      S_PTR: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """``t <- R_d t + dt`` where the image moved, ``t`` where it did not."""
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)  # flat (N, 3) entry
    m = j < 3 * N
    s = tl.load(s_ptr).to(tl.float64) if S_PTR else s_val.to(tl.float64)
    img = j // 3
    dt = _step(d_ptr, 6 * img + 3 + j % 3, s, m)
    moved = tl.load(mv_ptr + img, mask=m) != 0
    t = tl.load(t_ptr + j, mask=m)
    tl.store(t_out + j, tl.where(moved, tl.load(rt_ptr + j, mask=m) + dt, t), mask=m)


@triton.jit
def _axpy_kernel(
    a_ptr, d_ptr, own_ptr, s_ptr, s_val, out_ptr, n,
    S_PTR: tl.constexpr, HAS_OWN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """``a + scale * d`` (float32), plus ``(1 - scale) * own`` inside the step
    when ``HAS_OWN`` and ``scale > 1`` (same rounding order as PyTorch).
    """
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = j < n
    s = tl.load(s_ptr) if S_PTR else s_val
    step = s * tl.load(d_ptr + j, mask=m)
    if HAS_OWN:
        if S_PTR:
            if s > 1.0:
                step = step + (1.0 - s) * tl.load(own_ptr + j, mask=m)
        else:
            step = step + (1.0 - s) * tl.load(own_ptr + j, mask=m)
    out = tl.load(a_ptr + j, mask=m) + step
    tl.store(out_ptr + j, out, mask=m)


def _scale_args(scale):
    """``(pointer, value, is_pointer)`` of a Python or 0-d tensor scale."""
    if torch.is_tensor(scale):
        return scale, 0.0, True
    return None, float(scale), False


def retract_triton(params, d_cam, d_depth, scale, n_img, n_cam, d_own=None):
    """``EPOLM._retract`` on float32 CUDA tensors, bit-identical to it.

    Args:
        params: the LM state (``q``, ``t``, ``alpha``, ``a``; optionally
            ``k1``, ``k2``, ``c``).
        d_cam: ``(n,)`` float64 camera step (pose rows first, then alpha,
            k1, k2, cx, cy per camera).
        d_depth: ``(N, P)`` float32 per-edge depth step.
        scale: step length, a float or a 0-d float32 CUDA tensor; a power of
            two (the line search's), so ``scale * step`` is exact either way.
        n_img: number of images.
        n_cam: number of cameras.
        d_own: optional ``(N, P)`` float32 own-residual part of ``d_depth``;
            when set and ``scale > 1``, ``(1 - scale) * d_own`` is added to
            the depth step so ``d_own`` stays capped at unit scale.

    Returns:
        The new state dict, as ``EPOLM._retract``.
    """
    q0, t0, dev = params["q"].contiguous(), params["t"].contiguous(), d_cam.device
    d_cam = d_cam.contiguous()
    s_ptr, s_val, s_is_ptr = _scale_args(scale)
    s_arg = s_ptr if s_is_ptr else d_cam  # unread placeholder pointer
    q, t = torch.empty_like(q0), torch.empty_like(t0)
    Rd = torch.empty(n_img, 3, 3, device=dev, dtype=q0.dtype)
    moved = torch.empty(n_img, device=dev, dtype=torch.int8)
    new = {"q": q, "t": t, "alpha": torch.empty_like(params["alpha"])}
    for k in ("k1", "k2", "c"):  # the key order of EPOLM._retract
        if k in params:
            new[k] = torch.empty_like(params[k])
    ph = params["alpha"]  # placeholder for absent terms (never read)
    grid = (triton.cdiv(n_img, _BLOCK),)
    _retract_kernel[grid](
        d_cam, s_arg, s_val, q0, params["alpha"],
        params.get("k1", ph), params.get("k2", ph), params.get("c", ph).contiguous(),
        q, Rd, moved, new["alpha"], new.get("k1", ph), new.get("k2", ph),
        new.get("c", ph), n_img, n_cam, S_PTR=s_is_ptr, HAS_K1="k1" in params,
        HAS_K2="k2" in params, HAS_C="c" in params, BLOCK=_BLOCK,
        enable_fp_fusion=False,
    )  # fmt: skip
    Rt = (Rd @ params["t"][..., None])[..., 0]  # PyTorch's product, as there
    _translate_kernel[(triton.cdiv(3 * n_img, _BLOCK),)](
        Rt, d_cam, s_arg, s_val, t0, moved, t, n_img, S_PTR=s_is_ptr,
        BLOCK=_BLOCK, enable_fp_fusion=False,
    )  # fmt: skip
    a0 = params["a"].contiguous()
    a = torch.empty_like(a0)
    n = a0.numel()
    has_own = d_own is not None and (s_is_ptr or s_val > 1.0)
    own = d_own.contiguous() if has_own else a0
    _axpy_kernel[(triton.cdiv(n, 1024),)](
        a0, d_depth.contiguous(), own, s_ptr if s_is_ptr else a0, s_val,
        a, n, S_PTR=s_is_ptr, HAS_OWN=has_own, BLOCK=1024, enable_fp_fusion=False,
    )  # fmt: skip
    new["a"] = a
    return new
