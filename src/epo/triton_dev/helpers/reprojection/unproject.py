"""Fused unproject (pixel -> world), with an analytical backward.

Used once per iteration by :func:`helpers.reprojection.unproject_2D_to_world`
(``unproject_edges_to_3D``): replaces ``K_inv @ [u, v, 1] * depth -> R_inv @
xyz_cam + t_inv`` with one kernel and one autograd node.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# ===========================================================================
# Fused unproject kernel: (xy, K, depth, P)  →  xyz_world
# ===========================================================================
#
# Reference math (per point, fixed pixel coords ``(u, v)``, learnable
# ``K, depth, P``):
#
#   xyz_cam = depth · K_inv · [u, v, 1]
#           = ( depth · (u - cx) / fx,
#               depth · (v - cy) / fy,
#               depth )
#
#   xyz_world = R^T · (xyz_cam - t)      where (R, t) = (P[:3,:3], P[:3,3])
#
# ``K_inv`` is the closed-form pinhole inverse; the reference's
# :func:`invert_K` only touches ``fx, fy, cx, cy`` so autograd only emits
# gradients for those four entries — we match exactly. ``invert_P`` uses
# ``R_inv = R^T`` and ``t_inv = -R^T t`` so the gradient flows to ``R, t``
# of the original ``P``.
#
# Tensor shapes (B = N_images, N = max_edges per image):
#   xy0    (B, N, 2)   pixel coords — *no grad*
#   depth  (B, N)      depth values — grad through depth-scale/shift
#   K      (B, 3, 3)   intrinsics   — grad on (0,0), (1,1), (0,2), (1,2)
#   P      (B, 4, 4)   extrinsics   — grad on the top-left 3×4 block
#   out    (B, N, 3)   xyz_world


@triton.jit
def _undistort_scale(c_raw):
    """Scale ``s`` with ``x_u = x_d / s`` for ``c = k1 r_d^2`` (SIMPLE_RADIAL).

    ``s = 1 + k1 r_u^2`` solves ``s^3 - s^2 - c = 0``; four Newton steps from
    ``1 + c``, with ``c`` floored at -0.14 — the same solver as
    :func:`helpers.reprojection.undistort_pixels`.
    """
    c = tl.maximum(c_raw, -0.14)
    s = 1.0 + c
    for _ in tl.static_range(4):
        s = s - (s * s * s - s * s - c) / (3.0 * s * s - 2.0 * s)
    return s


@triton.jit
def _unproject_fwd_kernel(
    XY_ptr,  # (B, N, 2) — pixel coords
    DEPTH_ptr,  # (B, N)    — corrected depth (already a·z+b·)
    K_ptr,  # (B, 3, 3) — intrinsics (only fx, fy, cx, cy read)
    P_ptr,  # (B, 4, 4) — extrinsics
    K1D_ptr,  # (B,) — radial k1 (HAS_DIST only; dummy otherwise)
    XYZW_ptr,  # (B, N, 3) — output xyz_world
    # xyz_cam NOT saved: the fused bwd kernel recomputes xc/yc/zc from
    # (xy, K, depth) and absorbs all post-bwd PyTorch reductions (grad_R bmm,
    # gr.sum, grad_K sums). Single consumer → no cross-kernel FP-order risk.
    B,
    N,
    s_xy_b,
    s_xy_n,
    s_d_b,
    s_K_b,
    s_P_b,
    s_xyzw_b,
    s_xyzw_n,
    BLOCK_N: tl.constexpr,
    HAS_DIST: tl.constexpr,
):
    """Pixel → world: collapses the four-op chain into one kernel.

    ``HAS_DIST``: the camera is SIMPLE_RADIAL; the normalised pixel ``x_d``
    is undistorted to ``x_u = x_d / s`` first (:func:`_undistort_scale`).

    Grid layout ``(ceil(N / BLOCK_N), B)`` — axis 0 (CUDA blockIdx.x) varies
    fastest, so consecutive blocks share ``pid_b`` and reuse per-batch K/P
    and the per-row (B, N) tensors (xy0, depth) in L1.
    """
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    # ---- Load xy0 (u, v) ------------------------------------------------
    xy_row = pid_b * s_xy_b + n_offs * s_xy_n
    u = tl.load(XY_ptr + xy_row + 0, mask=n_mask, other=0.0)
    v = tl.load(XY_ptr + xy_row + 1, mask=n_mask, other=0.0)

    # ---- Load depth -----------------------------------------------------
    z = tl.load(DEPTH_ptr + pid_b * s_d_b + n_offs, mask=n_mask, other=0.0)

    # ---- Load K (only the 4 entries pinhole uses) -----------------------
    Kb = K_ptr + pid_b * s_K_b
    fx = tl.load(Kb + 0)  # K[0,0]
    cx = tl.load(Kb + 2)  # K[0,2]
    fy = tl.load(Kb + 4)  # K[1,1]
    cy = tl.load(Kb + 5)  # K[1,2]

    # ---- Load P (R 3×3 + t) --------------------------------------------
    Pb = P_ptr + pid_b * s_P_b
    R00 = tl.load(Pb + 0)
    R01 = tl.load(Pb + 1)
    R02 = tl.load(Pb + 2)
    t0 = tl.load(Pb + 3)
    R10 = tl.load(Pb + 4)
    R11 = tl.load(Pb + 5)
    R12 = tl.load(Pb + 6)
    t1 = tl.load(Pb + 7)
    R20 = tl.load(Pb + 8)
    R21 = tl.load(Pb + 9)
    R22 = tl.load(Pb + 10)
    t2 = tl.load(Pb + 11)

    # ---- xyz_cam = depth · K_inv · [u, v, 1] ---------------------------
    # K_inv = [[1/fx, 0, -cx/fx],
    #          [0, 1/fy, -cy/fy],
    #          [0,    0,    1   ]]
    inv_fx = 1.0 / fx
    inv_fy = 1.0 / fy
    if HAS_DIST:
        k1 = tl.load(K1D_ptr + pid_b)
        xd = (u - cx) * inv_fx
        yd = (v - cy) * inv_fy
        sc = _undistort_scale(k1 * (xd * xd + yd * yd))
        xc = z * (xd / sc)
        yc = z * (yd / sc)
    else:
        xc = z * (u - cx) * inv_fx
        yc = z * (v - cy) * inv_fy
    zc = z

    # ---- xyz_world = R^T · (xyz_cam - t) -------------------------------
    Yx = xc - t0
    Yy = yc - t1
    Yz = zc - t2
    # R^T row-i, col-k uses R[k, i]; here we accumulate per output component.
    xw = R00 * Yx + R10 * Yy + R20 * Yz
    yw = R01 * Yx + R11 * Yy + R21 * Yz
    zw = R02 * Yx + R12 * Yy + R22 * Yz

    # ---- Store outputs --------------------------------------------------
    out_off = pid_b * s_xyzw_b + n_offs * s_xyzw_n
    tl.store(XYZW_ptr + out_off + 0, xw, mask=n_mask)
    tl.store(XYZW_ptr + out_off + 1, yw, mask=n_mask)
    tl.store(XYZW_ptr + out_off + 2, zw, mask=n_mask)
    # xyz_cam NOT stored — see kernel-signature comment.


@triton.jit
def _unproject_bwd_kernel(
    XY_ptr,  # (B, N, 2)
    DEPTH_ptr,  # (B, N)
    K_ptr,  # (B, 3, 3)
    P_ptr,  # (B, 4, 4)
    GXYZW_ptr,  # (B, N, 3) — upstream gradient
    GDEPTH_ptr,  # (B, N)    — output: grad_depth (per-point)
    PART_ptr,  # (B, n_tiles, 16) — per-tile partials for grad_R, total_gxyzw, grad_K
    K1D_ptr,  # (B,) radial k1 (HAS_DIST only; dummy otherwise)
    PK1_ptr,  # (B, n_tiles) per-tile k1-grad partials (HAS_DIST only)
    s_pk1_b,
    B,
    N,
    s_xy_b,
    s_xy_n,
    s_d_b,
    s_K_b,
    s_P_b,
    s_gxyzw_b,
    s_gxyzw_n,
    s_part_b,
    s_part_t,
    BLOCK_N: tl.constexpr,
    HAS_DIST: tl.constexpr,
):
    """Fused per-point bwd + per-tile reductions.

    ``HAS_DIST`` (SIMPLE_RADIAL): the chain also runs through the
    undistortion ``x_u = x_d / s(k1 r_d^2)``; the focal / principal-point
    partials are taken w.r.t. the distorted normalised pixel ``x_d`` (so the
    combine step is unchanged) and a 17th partial collects ``d / d k1``.

    Per point: emits grad_depth (the only true per-point output now —
    grad_xyz_cam is purely intermediate and stays in registers).

    Per tile: writes 16 partial sums to ``PART_ptr[b, pid_n, :]`` —
      [0..9)   pR[i, k] = Σ Y[i] · grad_xyz_world[k]  (grad_R partials)
      [9..12)  pT[k]    = Σ grad_xyz_world[k]         (for grad_t = -R·pT)
      [12..16) pK = [Σ gxc·xc, Σ gyc·yc, Σ gxc·depth, Σ gyc·depth]
                                                       (for grad_K)

    A small ``_unproject_combine_kernel`` (grid (B,)) sequentially sums
    these across tiles. Per-tile ``tl.sum`` operand order matches the
    PyTorch reductions' tile-block decomposition closely enough that
    AUC drift is bounded by the same FP-order envelope as on ``project_sample``.
    project_sample.

    Grid layout ``(ceil(N / BLOCK_N), B)`` — same locality argument as
    fwd; pid_n is fast-varying so consecutive blocks share batch-row
    data in L1.
    """
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    # ---- Re-load static inputs -----------------------------------------
    xy_row = pid_b * s_xy_b + n_offs * s_xy_n
    u = tl.load(XY_ptr + xy_row + 0, mask=n_mask, other=0.0)
    v = tl.load(XY_ptr + xy_row + 1, mask=n_mask, other=0.0)
    z = tl.load(DEPTH_ptr + pid_b * s_d_b + n_offs, mask=n_mask, other=0.0)

    Kb = K_ptr + pid_b * s_K_b
    fx = tl.load(Kb + 0)
    cx = tl.load(Kb + 2)
    fy = tl.load(Kb + 4)
    cy = tl.load(Kb + 5)
    inv_fx = 1.0 / fx
    inv_fy = 1.0 / fy

    Pb = P_ptr + pid_b * s_P_b
    R00 = tl.load(Pb + 0)
    R01 = tl.load(Pb + 1)
    R02 = tl.load(Pb + 2)
    t0 = tl.load(Pb + 3)
    R10 = tl.load(Pb + 4)
    R11 = tl.load(Pb + 5)
    R12 = tl.load(Pb + 6)
    t1 = tl.load(Pb + 7)
    R20 = tl.load(Pb + 8)
    R21 = tl.load(Pb + 9)
    R22 = tl.load(Pb + 10)
    t2 = tl.load(Pb + 11)

    # ---- Recompute xyz_cam (matches fwd exactly) ------------------------
    if HAS_DIST:
        k1 = tl.load(K1D_ptr + pid_b)
        xd = (u - cx) * inv_fx
        yd = (v - cy) * inv_fy
        rd2 = xd * xd + yd * yd
        c_raw = k1 * rd2
        sc = _undistort_scale(c_raw)
        xc = z * (xd / sc)
        yc = z * (yd / sc)
    else:
        xc = z * (u - cx) * inv_fx
        yc = z * (v - cy) * inv_fy
    zc = z

    # ---- Upstream gradient ---------------------------------------------
    g_row = pid_b * s_gxyzw_b + n_offs * s_gxyzw_n
    gxw = tl.load(GXYZW_ptr + g_row + 0, mask=n_mask, other=0.0)
    gyw = tl.load(GXYZW_ptr + g_row + 1, mask=n_mask, other=0.0)
    gzw = tl.load(GXYZW_ptr + g_row + 2, mask=n_mask, other=0.0)

    # ---- grad through xyz_world = R^T · Y -------------------------------
    gYx = R00 * gxw + R01 * gyw + R02 * gzw
    gYy = R10 * gxw + R11 * gyw + R12 * gzw
    gYz = R20 * gxw + R21 * gyw + R22 * gzw

    grad_xc = gYx
    grad_yc = gYy
    grad_zc = gYz

    # ---- grad_depth per-point output ------------------------------------
    if HAS_DIST:
        grad_z = grad_xc * (xd / sc) + grad_yc * (yd / sc) + grad_zc
        # Through the undistortion: xc = z x_d / s, s(c), c = k1 r_d^2
        # (floored at -0.14, where its gradient is 0), ds/dc = 1/(3s^2 - 2s).
        g_c = -(grad_xc * xc + grad_yc * yc) / (sc * (3.0 * sc * sc - 2.0 * sc))
        g_c = tl.where(c_raw > -0.14, g_c, 0.0)
        g_xd = grad_xc * z / sc + 2.0 * k1 * xd * g_c
        g_yd = grad_yc * z / sc + 2.0 * k1 * yd * g_c
    else:
        grad_z = grad_xc * (u - cx) * inv_fx + grad_yc * (v - cy) * inv_fy + grad_zc
    tl.store(GDEPTH_ptr + pid_b * s_d_b + n_offs, grad_z, mask=n_mask)

    # ---- Y = xyz_cam - t (per-point, kept in registers) -----------------
    Yx = xc - t0
    Yy = yc - t1
    Yz = zc - t2

    # ---- Per-tile partials ---------------------------------------------
    # grad_R[i, k] = Σ Y[i] · grad_xyz_world[k] — 9 outputs
    pR00 = tl.sum(Yx * gxw, axis=0)
    pR01 = tl.sum(Yx * gyw, axis=0)
    pR02 = tl.sum(Yx * gzw, axis=0)
    pR10 = tl.sum(Yy * gxw, axis=0)
    pR11 = tl.sum(Yy * gyw, axis=0)
    pR12 = tl.sum(Yy * gzw, axis=0)
    pR20 = tl.sum(Yz * gxw, axis=0)
    pR21 = tl.sum(Yz * gyw, axis=0)
    pR22 = tl.sum(Yz * gzw, axis=0)

    # total_gxyzw[k] = Σ grad_xyz_world[k] — 3 outputs (for grad_t)
    pT0 = tl.sum(gxw, axis=0)
    pT1 = tl.sum(gyw, axis=0)
    pT2 = tl.sum(gzw, axis=0)

    # grad_K raw sums — 4 outputs (post-combine: multiplied by -inv_fx/fy)
    if HAS_DIST:
        # x_d = (u - cx) / fx: d/dfx = -x_d / fx, d/dcx = -1 / fx.
        pKfx = tl.sum(g_xd * xd, axis=0)
        pKfy = tl.sum(g_yd * yd, axis=0)
        pKcx = tl.sum(g_xd, axis=0)
        pKcy = tl.sum(g_yd, axis=0)
        tl.store(PK1_ptr + pid_b * s_pk1_b + pid_n, tl.sum(g_c * rd2, axis=0))
    else:
        pKfx = tl.sum(grad_xc * xc, axis=0)
        pKfy = tl.sum(grad_yc * yc, axis=0)
        pKcx = tl.sum(grad_xc * z, axis=0)
        pKcy = tl.sum(grad_yc * z, axis=0)

    part_base = pid_b * s_part_b + pid_n * s_part_t
    tl.store(PART_ptr + part_base + 0, pR00)
    tl.store(PART_ptr + part_base + 1, pR01)
    tl.store(PART_ptr + part_base + 2, pR02)
    tl.store(PART_ptr + part_base + 3, pR10)
    tl.store(PART_ptr + part_base + 4, pR11)
    tl.store(PART_ptr + part_base + 5, pR12)
    tl.store(PART_ptr + part_base + 6, pR20)
    tl.store(PART_ptr + part_base + 7, pR21)
    tl.store(PART_ptr + part_base + 8, pR22)
    tl.store(PART_ptr + part_base + 9, pT0)
    tl.store(PART_ptr + part_base + 10, pT1)
    tl.store(PART_ptr + part_base + 11, pT2)
    tl.store(PART_ptr + part_base + 12, pKfx)
    tl.store(PART_ptr + part_base + 13, pKfy)
    tl.store(PART_ptr + part_base + 14, pKcx)
    tl.store(PART_ptr + part_base + 15, pKcy)


@triton.jit
def _unproject_combine_kernel(
    PART_ptr,  # (B, n_tiles, 16)
    GR_ptr,  # (B, 9) — final flat grad_R
    GT_ptr,  # (B, 3) — total_gxyzw (will be -R @ gt in post-kernel)
    GK_ptr,  # (B, 4) — raw grad_K sums (post-kernel: × -inv_fx/fy)
    N_TILES,
    s_part_b,
    s_part_t,
    s_gr_b,
    s_gt_b,
    s_gk_b,
):
    """Combine per-tile partials into final per-batch vectors.

    Grid ``(B,)``; each program loops over n_tiles sequentially, matching
    the left-associative FP order used by the project_sample combine.
    """
    pid_b = tl.program_id(0)
    a0 = 0.0
    a1 = 0.0
    a2 = 0.0
    a3 = 0.0
    a4 = 0.0
    a5 = 0.0
    a6 = 0.0
    a7 = 0.0
    a8 = 0.0
    a9 = 0.0
    a10 = 0.0
    a11 = 0.0
    a12 = 0.0
    a13 = 0.0
    a14 = 0.0
    a15 = 0.0
    for t_idx in range(N_TILES):
        base = pid_b * s_part_b + t_idx * s_part_t
        a0 += tl.load(PART_ptr + base + 0)
        a1 += tl.load(PART_ptr + base + 1)
        a2 += tl.load(PART_ptr + base + 2)
        a3 += tl.load(PART_ptr + base + 3)
        a4 += tl.load(PART_ptr + base + 4)
        a5 += tl.load(PART_ptr + base + 5)
        a6 += tl.load(PART_ptr + base + 6)
        a7 += tl.load(PART_ptr + base + 7)
        a8 += tl.load(PART_ptr + base + 8)
        a9 += tl.load(PART_ptr + base + 9)
        a10 += tl.load(PART_ptr + base + 10)
        a11 += tl.load(PART_ptr + base + 11)
        a12 += tl.load(PART_ptr + base + 12)
        a13 += tl.load(PART_ptr + base + 13)
        a14 += tl.load(PART_ptr + base + 14)
        a15 += tl.load(PART_ptr + base + 15)
    base_r = pid_b * s_gr_b
    tl.store(GR_ptr + base_r + 0, a0)
    tl.store(GR_ptr + base_r + 1, a1)
    tl.store(GR_ptr + base_r + 2, a2)
    tl.store(GR_ptr + base_r + 3, a3)
    tl.store(GR_ptr + base_r + 4, a4)
    tl.store(GR_ptr + base_r + 5, a5)
    tl.store(GR_ptr + base_r + 6, a6)
    tl.store(GR_ptr + base_r + 7, a7)
    tl.store(GR_ptr + base_r + 8, a8)
    base_t = pid_b * s_gt_b
    tl.store(GT_ptr + base_t + 0, a9)
    tl.store(GT_ptr + base_t + 1, a10)
    tl.store(GT_ptr + base_t + 2, a11)
    base_k = pid_b * s_gk_b
    tl.store(GK_ptr + base_k + 0, a12)
    tl.store(GK_ptr + base_k + 1, a13)
    tl.store(GK_ptr + base_k + 2, a14)
    tl.store(GK_ptr + base_k + 3, a15)


class _UnprojectTriton(torch.autograd.Function):
    """Fused unproject with analytical gradients.

    Forward: ``xyz_world`` from ``(xy0, depth, K, P)``.
    Backward: ``grad_depth, grad_K, grad_P`` (``xy0`` has no grad).
    """

    @staticmethod
    def forward(ctx, xy0, depth, K, P, k1=None):
        """Forward: lift pixel coords + depth to world via ``K`` and ``P``.

        Args:
            ctx: autograd context for saving tensors for backward.
            xy0: ``(B, N, 2)`` pixel coordinates (integer-center convention).
            depth: ``(B, N)`` per-pixel depth.
            K: ``(B, 3, 3)`` intrinsics.
            P: ``(B, 4, 4)`` world-to-cam extrinsics.
            k1: optional ``(B,)`` radial distortion (SIMPLE_RADIAL); the
                pixels are undistorted in-kernel.

        Returns:
            ``(B, N, 3)`` world-space points.
        """
        assert xy0.is_cuda and depth.is_cuda and K.is_cuda and P.is_cuda
        assert xy0.dim() == 3 and xy0.shape[-1] == 2, f"bad xy0 shape: {xy0.shape}"
        assert depth.dim() == 2, f"depth must be (B, N), got {depth.shape}"

        xy_c = xy0.contiguous()
        d_c = depth.contiguous()
        K_c = K.contiguous()
        P_c = P.contiguous()

        B, N, _ = xy_c.shape
        device, dtype = xy_c.device, xy_c.dtype

        xyz_world = torch.empty((B, N, 3), device=device, dtype=dtype)
        # xyz_cam allocation dropped: bwd recomputes it from
        # (xy, K, depth) inside the kernel.
        has_dist = k1 is not None
        k1_c = k1.contiguous().to(dtype) if has_dist else K_c  # dummy if pinhole

        BLOCK_N = 256
        # Axis 0 = fast-varying ⇒ ``pid_n`` first so consecutive blocks share
        # ``pid_b`` and keep K/P/(B,N) row data hot in L1 across batch-row tiles.
        grid = (triton.cdiv(N, BLOCK_N), B)
        with torch.cuda.device(device):
            _unproject_fwd_kernel[grid](
                xy_c,
                d_c,
                K_c,
                P_c,
                k1_c,
                xyz_world,
                B,
                N,
                xy_c.stride(0),
                xy_c.stride(1),
                d_c.stride(0),
                K_c.stride(0),
                P_c.stride(0),
                xyz_world.stride(0),
                xyz_world.stride(1),
                BLOCK_N=BLOCK_N,
                HAS_DIST=has_dist,
                # Unproject is a simpler kernel than project+sample (no DT
                # gather), so 4 warps is enough and 8 over-provisions
                # One extra pipeline stage on top of
                # the default (3) helps overlap the short load chain
                # (xy + depth + K + P) with the projection FMAs.
                num_warps=4,
                num_stages=4,
            )

        ctx.has_dist = has_dist
        ctx.save_for_backward(xy_c, d_c, K_c, P_c, k1_c)
        return xyz_world

    @staticmethod
    def backward(ctx, grad_xyz_world):
        """Analytical backward for the fused unproject op.

        Returns gradients w.r.t. ``(depth, K, P)``; ``xy0`` is a non-grad
        input and yields ``None``. All reductions over N (grad_R, grad_t,
        grad_K) are done inside the fused bwd kernel + combine kernel.
        """
        xy0, depth, K, P, k1 = ctx.saved_tensors
        B, N, _ = xy0.shape
        device, dtype = xy0.device, xy0.dtype

        gr = grad_xyz_world.contiguous()
        grad_depth = torch.empty_like(depth)

        BLOCK_N = 256
        n_tiles = triton.cdiv(N, BLOCK_N)
        # 16 partials per tile: 9 grad_R + 3 total_gxyzw + 4 grad_K-raw.
        partials = torch.empty((B, n_tiles, 16), device=device, dtype=dtype)
        partials_k1 = (
            torch.empty((B, n_tiles), device=device, dtype=dtype)
            if ctx.has_dist
            else grad_depth  # dummy pointer — never written (HAS_DIST=False)
        )

        # Axis 0 = fast-varying ⇒ ``pid_n`` first so consecutive blocks share
        # ``pid_b`` and keep K/P/(B,N) row data hot in L1.
        grid = (n_tiles, B)
        with torch.cuda.device(device):
            _unproject_bwd_kernel[grid](
                xy0,
                depth,
                K,
                P,
                gr,
                grad_depth,
                partials,
                k1,
                partials_k1,
                partials_k1.stride(0),
                B,
                N,
                xy0.stride(0),
                xy0.stride(1),
                depth.stride(0),
                K.stride(0),
                P.stride(0),
                gr.stride(0),
                gr.stride(1),
                partials.stride(0),
                partials.stride(1),
                BLOCK_N=BLOCK_N,
                HAS_DIST=ctx.has_dist,
                # 16 reduction accumulators add register pressure on top of the
                # existing per-point chain, so use num_stages=3.
                num_warps=4,
                num_stages=3,
            )

        # ---- Combine per-tile partials into final per-batch vectors -----
        grad_R_flat = torch.empty((B, 9), device=device, dtype=dtype)
        total_gxyzw = torch.empty((B, 3), device=device, dtype=dtype)
        grad_K_raw = torch.empty((B, 4), device=device, dtype=dtype)
        with torch.cuda.device(device):
            _unproject_combine_kernel[(B,)](
                partials,
                grad_R_flat,
                total_gxyzw,
                grad_K_raw,
                n_tiles,
                partials.stride(0),
                partials.stride(1),
                grad_R_flat.stride(0),
                total_gxyzw.stride(0),
                grad_K_raw.stride(0),
            )

        # ---- Tiny per-batch post-processing (B is small) ----------------
        R = P[:, :3, :3]
        grad_R = grad_R_flat.view(B, 3, 3)
        grad_t = -torch.bmm(R, total_gxyzw.unsqueeze(-1)).squeeze(-1)
        grad_P = torch.zeros_like(P)
        grad_P[:, :3, :3] = grad_R
        grad_P[:, :3, 3] = grad_t

        inv_fx_b = 1.0 / K[:, 0, 0]
        inv_fy_b = 1.0 / K[:, 1, 1]
        grad_K = torch.zeros_like(K)
        grad_K[:, 0, 0] = -grad_K_raw[:, 0] * inv_fx_b
        grad_K[:, 1, 1] = -grad_K_raw[:, 1] * inv_fy_b
        grad_K[:, 0, 2] = -grad_K_raw[:, 2] * inv_fx_b
        grad_K[:, 1, 2] = -grad_K_raw[:, 3] * inv_fy_b

        grad_k1 = partials_k1.sum(dim=1) if ctx.has_dist else None
        return None, grad_depth, grad_K, grad_P, grad_k1


def unproject_2D_to_world_triton(
    xy0: torch.Tensor,
    K0: torch.Tensor,
    depth0: torch.Tensor,
    P0: torch.Tensor,
    k1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused pixel → world projection (Triton).

    Drop-in replacement for :func:`helpers.reprojection.unproject_2D_to_world`.

    Args:
        xy0: ``(B, N, 2)`` pixel coordinates (no grad).
        K0: ``(B, 3, 3)`` intrinsics (only the pinhole entries are read).
        depth0: ``(B, N)`` per-pixel depth.
        P0: ``(B, 4, 4)`` world-to-camera extrinsics.
        k1: optional ``(B,)`` radial distortion (SIMPLE_RADIAL).

    Returns:
        ``(B, N, 3)`` 3D points in world coordinates.
    """
    return _UnprojectTriton.apply(xy0, depth0, K0, P0, k1)
