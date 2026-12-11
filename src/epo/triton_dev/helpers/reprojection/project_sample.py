"""Fused project + bilinear distance-field sample, with an analytical backward.

Used by :func:`helpers.reprojection.project_and_sample_logic` and, as the
loss-fused variants (:func:`project_sample_huber_triton`,
:func:`project_sample_huber_sum_triton`), by the GD loop in ``epo.py``.
Replaces the chain ``xyz_world @ R^T + t -> K @ xyz_cam / z ->
F.grid_sample(dt_field, uv)`` with a single Triton kernel.

Why a custom autograd Function: the reference chain expands into 4-6
PyTorch ops, every one adding an autograd node and an intermediate tensor;
the Function collapses it to one node, and the non-grad inputs (the DT
field, the pixel coordinates) become pure gathers in the backward, with no
scatter / atomic accumulation.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Triton forward kernel
# ---------------------------------------------------------------------------


@triton.jit
def _project_sample_fwd_kernel(
    XYZ_ptr,  # (B, N, 3) float — or (N_img, N, 3) source when XYZ_GATHER
    XYZ_IDX_ptr,  # (B,) int64 — batch row → image index (XYZ_GATHER only)
    K_ptr,  # (B, 3, 3) float
    P_ptr,  # (B, 4, 4) float
    K1D_ptr,  # (B,) float — target radial k1 (HAS_DIST only; dummy otherwise)
    DT_ptr,  # (N_img, H, W) float — *source* DT tensor (not gathered)
    DT_IDX_ptr,  # (B,) int64 — maps batch row → image index in DT_ptr
    IMG_HW_ptr,  # (B, 2) int32 — per-row real (H, W) of the target image
    OUT_ptr,  # (B, N) float — residuals
    MASK_ptr,  # (B, N) uint8 — 1 if inside (FUSE_LOSS: 1 if inside & pad-valid)
    # Saved intermediates for backward. xc/yc/zc are NOT saved — the fused
    # bwd kernel re-derives them from (xyz_world, P) using the same source
    # expression, then uses them for both the per-point grad and the per-tile
    # K/R/t partial sums within one program, avoiding cross-kernel FP drift.
    DSDU_ptr,
    DSDV_ptr,
    # Loss-epilogue fusion — only touched when FUSE_LOSS (dummy ptrs otherwise)
    PAD_ptr,  # (B, N) uint8 — pad mask; (N_img, N) source when XYZ_GATHER
    RHO_ptr,  # (B, N) float — robustified residual (clamp → Huber → mask)
    clamp_max,  # float — per-sample upper bound on the raw residual
    huber_delta,  # float — Huber quadratic/linear transition
    # Reduction fusion — only touched when FUSE_REDUCE (dummy ptrs otherwise)
    RSUM_ptr,  # (B, n_tiles) float — per-tile partial sums of rho
    CNT_ptr,  # (B, n_tiles) float — per-tile partial counts of valid
    s_rsum_b,  # stride between batch rows of the (B, n_tiles) partials
    # Sizes — H, W here are the *padded* canvas (DT memory layout)
    B,
    N,
    H,
    W,
    # Strides (all element-wise)
    s_xyz_b,
    s_xyz_n,
    s_K_b,
    s_P_b,
    s_dt_b,
    s_dt_h,
    s_hw_b,
    s_out_b,
    BLOCK_N: tl.constexpr,
    FUSE_LOSS: tl.constexpr,
    FUSE_REDUCE: tl.constexpr,
    XYZ_GATHER: tl.constexpr,
    HAS_DIST: tl.constexpr,
):
    """Forward: project xyz_world → pixel → bilinear-sample dt_field.

    ``HAS_DIST``: the target camera is SIMPLE_RADIAL, ``(u, v) = c + f s
    (x, y)`` with ``s = 1 + k1 r^2`` on the normalised point ``(x, y)``.
    Without it the pinhole path compiles exactly as before.

    Grid layout: ``(ceil(N / BLOCK_N), B)``. ``pid_n`` is the fast-varying
    axis (axis 0 = CUDA ``blockIdx.x``), so the hardware dispatches
    consecutive blocks with the same ``pid_b`` — i.e. they all sample the
    same DT image. The 1 MB DT field for that image stays hot in L2 across
    the ~ceil(N / BLOCK_N) tiles of a single batch row. The original layout
    ``(B, N / BLOCK_N)`` put ``pid_b`` on the fast-varying axis, so
    consecutive blocks hit different DT images and L2 went cold on the
    dominant memory bottleneck of this kernel.

    DT_ptr is the *source* tensor — same memory for every program; ``DT_IDX_ptr``
    tells this program which image's DT field to sample. This avoids
    materialising a per-batch ``(B, H, W)`` copy, which on 518² fields is a
    ~550 MB gather per mini-batch.
    """
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)

    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    # ---- Load xyz_world (B, N, 3) -----------------------------------------
    # XYZ_GATHER: XYZ_ptr is the *source* (N_img, N, 3) tensor and this row
    # reads image XYZ_IDX[pid_b] — same trick as DT_IDX, and it avoids
    # materialising a ~300 MB per-batch gather (plus its sort-based
    # index_put backward).
    if XYZ_GATHER:
        src_b = tl.load(XYZ_IDX_ptr + pid_b).to(tl.int32)
    else:
        src_b = pid_b.to(tl.int32)

    if FUSE_LOSS:
        # Edges are padded up to a common N, so the tail tiles of most images
        # are entirely invalid (~8% of tiles on a 106-image scene, more on
        # sparser ones). Their outputs are all zero by construction, so read
        # the 1-byte-per-point mask first and skip the projection, the four
        # random DT taps and the epilogue for those tiles.
        if XYZ_GATHER:
            pad_pre = tl.load(PAD_ptr + src_b * s_out_b + n_offs, mask=n_mask, other=0)
        else:
            pad_pre = tl.load(PAD_ptr + pid_b * s_out_b + n_offs, mask=n_mask, other=0)
        if tl.max(pad_pre) == 0:
            zero = tl.zeros([BLOCK_N], tl.float32)
            out_pre = pid_b * s_out_b + n_offs
            tl.store(OUT_ptr + out_pre, zero, mask=n_mask)
            tl.store(DSDU_ptr + out_pre, zero, mask=n_mask)
            tl.store(DSDV_ptr + out_pre, zero, mask=n_mask)
            if FUSE_REDUCE:
                tl.store(RSUM_ptr + pid_b * s_rsum_b + pid_n, 0.0)
                tl.store(CNT_ptr + pid_b * s_rsum_b + pid_n, 0.0)
            else:
                tl.store(RHO_ptr + out_pre, zero, mask=n_mask)
                tl.store(
                    MASK_ptr + out_pre,
                    tl.zeros([BLOCK_N], tl.uint8),
                    mask=n_mask,
                )
            return

    xyz_row = src_b * s_xyz_b + n_offs * s_xyz_n
    x = tl.load(XYZ_ptr + xyz_row + 0, mask=n_mask, other=0.0)
    y = tl.load(XYZ_ptr + xyz_row + 1, mask=n_mask, other=0.0)
    z = tl.load(XYZ_ptr + xyz_row + 2, mask=n_mask, other=0.0)

    # ---- Load P[b] (4x4, row-major) ---------------------------------------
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

    # ---- Load K[b] (only fx, fy, cx, cy) ----------------------------------
    Kb = K_ptr + pid_b * s_K_b
    fx = tl.load(Kb + 0)  # K[0,0]
    cx = tl.load(Kb + 2)  # K[0,2]
    fy = tl.load(Kb + 4)  # K[1,1]
    cy = tl.load(Kb + 5)  # K[1,2]

    # ---- xyz_cam = R @ xyz + t -------------------------------------------
    xc = R00 * x + R01 * y + R02 * z + t0
    yc = R10 * x + R11 * y + R12 * z + t1
    zc = R20 * x + R21 * y + R22 * z + t2

    # ---- Perspective divide ----------------------------------------------
    # Guard against divide-by-zero: if zc is ~0 we mark as outside below.
    inv_z = 1.0 / zc
    if HAS_DIST:
        # Radial distortion of the normalised point. Beyond the branch where
        # the distortion is monotonic (1 + 3 k1 r^2 <= 0) two rays share a
        # pixel; such points are treated as outside, as in EPO-LM.
        k1 = tl.load(K1D_ptr + pid_b)
        xn = xc * inv_z
        yn = yc * inv_z
        r2 = xn * xn + yn * yn
        sd = 1.0 + k1 * r2
        u = fx * (sd * xn) + cx
        v = fy * (sd * yn) + cy
        mono = (1.0 + 3.0 * k1 * r2) > 0.0
    else:
        u = fx * xc * inv_z + cx
        v = fy * yc * inv_z + cy

    # ---- Bounds + numerical-validity check ---------------------------
    # Inside iff u, v are inside the *real* (unpadded) target image *and*
    # zc > 0 *and* u/v are finite. The finiteness check guards against
    # zc ⇒ 0⁺ producing ±Inf/NaN in u, v (which the comparison-based bounds
    # test alone would reject, but only by accident — being explicit makes
    # the intent obvious).
    #
    # IMG_HW_ptr is (B, 2) int32 with (H_real, W_real) per row. Using the
    # padded canvas H, W here would let projections that land in the padded
    # zone count as "inside" on mixed-resolution datasets (mipnerf360).
    hw_off = pid_b * s_hw_b
    H_real = tl.load(IMG_HW_ptr + hw_off + 0)
    W_real = tl.load(IMG_HW_ptr + hw_off + 1)
    Wf = tl.cast(W_real, tl.float32)
    Hf = tl.cast(H_real, tl.float32)
    finite_uv = (u == u) & (v == v) & (u * 0.0 == 0.0) & (v * 0.0 == 0.0)
    inside = (u >= 0.0) & (u < Wf) & (v >= 0.0) & (v < Hf) & (zc > 0.0) & finite_uv
    if HAS_DIST:
        inside = inside & mono

    # ---- Bilinear sample (with border-padding semantics) -----------------
    # Clamp corner indices to [0, W-1] / [0, H-1] to mimic padding_mode='border'.
    u_safe = tl.where(inside, u, 0.0)
    v_safe = tl.where(inside, v, 0.0)
    u0 = tl.floor(u_safe).to(tl.int32)
    v0 = tl.floor(v_safe).to(tl.int32)
    du = u_safe - tl.cast(u0, tl.float32)
    dv = v_safe - tl.cast(v0, tl.float32)
    u1 = tl.minimum(u0 + 1, W - 1)
    v1 = tl.minimum(v0 + 1, H - 1)
    u0c = tl.maximum(u0, 0)
    v0c = tl.maximum(v0, 0)

    # Look up which image this batch row reads from. The source DT tensor is
    # shared across batches; no per-batch (B, H, W) copy needed.
    img_idx = tl.load(DT_IDX_ptr + pid_b)
    base = img_idx * s_dt_b
    load_mask = inside & n_mask
    d00 = tl.load(DT_ptr + base + v0c * s_dt_h + u0c, mask=load_mask, other=0.0)
    d01 = tl.load(DT_ptr + base + v0c * s_dt_h + u1, mask=load_mask, other=0.0)
    d10 = tl.load(DT_ptr + base + v1 * s_dt_h + u0c, mask=load_mask, other=0.0)
    d11 = tl.load(DT_ptr + base + v1 * s_dt_h + u1, mask=load_mask, other=0.0)

    w00 = (1.0 - du) * (1.0 - dv)
    w01 = du * (1.0 - dv)
    w10 = (1.0 - du) * dv
    w11 = du * dv
    sampled = d00 * w00 + d01 * w01 + d10 * w10 + d11 * w11
    sampled = tl.where(inside, sampled, 0.0)

    # ---- Bilinear gradient (saved for bwd — avoids re-gather in bwd) ----
    # ds_du, ds_dv depend on the 4 DT corners that are already loaded here.
    # Computing in fwd eliminates the 4 random DT gathers + bilinear-grad
    # compute in bwd, at a cost of 2 extra (B, N) stores in fwd.
    ds_du_val = (d01 - d00) * (1.0 - dv) + (d11 - d10) * dv
    ds_dv_val = (d10 - d00) * (1.0 - du) + (d11 - d01) * du
    ds_du_val = tl.where(inside, ds_du_val, 0.0)
    ds_dv_val = tl.where(inside, ds_dv_val, 0.0)

    # ---- Store outputs ---------------------------------------------------
    out_off = pid_b * s_out_b + n_offs
    # Defensive: ensure residual is finite even though the math above should
    # already guarantee it (sampled = 0 for !inside via tl.where).
    sampled = tl.where(sampled == sampled, sampled, 0.0)  # NaN ⇒ 0
    if not FUSE_LOSS:
        tl.store(OUT_ptr + out_off, sampled, mask=n_mask)
    if FUSE_LOSS:
        # Loss epilogue fused in-register: replicate the torch chain
        # ``pad & inside → clamp(max) → Huber(δ) → where(valid, ·, 0)``
        # op-for-op (compute_chunk_loss_logic) so the stored rho is
        # bit-identical to the unfused path. ``(0.5 * r) * r`` keeps torch's
        # left-associative order; ``0.5 * huber_delta`` is hoisted so no
        # per-element mul can be FMA-contracted into the subtraction.
        # The pad mask is a per-*image* property, so under XYZ_GATHER it is
        # read from the same source row as the points — one less (B, N)
        # gather per step.
        if XYZ_GATHER:
            pad_off = src_b * s_out_b + n_offs
        else:
            pad_off = out_off
        pad = tl.load(PAD_ptr + pad_off, mask=n_mask, other=0)
        valid = inside & (pad != 0)
        r_c = tl.minimum(sampled, clamp_max)
        half_delta = 0.5 * huber_delta
        rho = tl.where(
            r_c <= huber_delta,
            (0.5 * r_c) * r_c,
            huber_delta * (r_c - half_delta),
        )
        rho = tl.where(valid, rho, 0.0)
        # What the backward actually needs from the raw residual is only the
        # clamp/Huber derivative factor, and multiplying by it is the same
        # op as zeroing an invalid point — so store the *folded* factor in
        # the residual slot (m == 0 ⇔ invalid). The bwd then needs neither
        # the uint8 mask nor the clamp/Huber recompute, which drops a
        # (B, N) store and its matching load per step.
        m = tl.where(r_c <= huber_delta, r_c, huber_delta)
        m = tl.where(sampled <= clamp_max, m, 0.0)
        m = tl.where(valid, m, 0.0)
        tl.store(OUT_ptr + out_off, m, mask=n_mask)
        if FUSE_REDUCE:
            # Per-tile partial reductions instead of the (B, N) rho store;
            # the (B, n_tiles) partials are summed in torch. NOT bit-equal
            # to torch's row-sum (different accumulation order). Ghost
            # lanes contribute exact 0 (valid=0 ⇒ rho=0).
            part_off = pid_b * s_rsum_b + pid_n
            tl.store(RSUM_ptr + part_off, tl.sum(rho, axis=0))
            tl.store(CNT_ptr + part_off, tl.sum(valid.to(tl.float32), axis=0))
        else:
            # The mask is only stored when it is actually returned to the
            # caller; under FUSE_REDUCE the count comes from CNT_ptr and the
            # backward reads validity off ``m``.
            tl.store(RHO_ptr + out_off, rho, mask=n_mask)
            tl.store(MASK_ptr + out_off, valid.to(tl.uint8), mask=n_mask)
    else:
        tl.store(MASK_ptr + out_off, inside.to(tl.uint8), mask=n_mask)
    # xc/yc/zc are NOT stored — see kernel-signature comment. The fused bwd
    # kernel reads xyz_world+P and recomputes them. ds_du/ds_dv ARE stored
    # because recomputing them in bwd would re-do the 4 random DT gathers,
    # which are the dominant memory cost.
    tl.store(DSDU_ptr + out_off, ds_du_val, mask=n_mask)
    tl.store(DSDV_ptr + out_off, ds_dv_val, mask=n_mask)


# ---------------------------------------------------------------------------
# Fused backward + per-tile reduction kernel
# ---------------------------------------------------------------------------
#
# One kernel does both per-point grad_xyz_world and per-tile reductions:
#   1. Re-derive xc/yc/zc from xyz_world + P (same source expression as fwd,
#      bit-identical FP since it's compiled in the same kernel context).
#   2. Compute grad_xyz_world per point → write to GMEM.
#   3. Accumulate 9 K-grad + 9 R-grad + 3 t-grad partial sums over the tile
#      via `tl.sum(axis=0)` → write 21 scalars to per-tile partial buffers.
#
# A small `_combine_partials_kernel` (grid (B,)) then sequentially sums the
# partials into final grad_K / grad_R / grad_t with left-associative outer-loop
# accumulation order. Doing both in one kernel avoids saving xc/yc/zc in fwd
# while keeping them bit-identical between per-point grad and per-tile reduce.


@triton.jit
def _project_sample_bwd_kernel(
    XYZW_ptr,  # (B, N, 3) world points — used for xc/yc/zc derive + grad_R
    XYZ_IDX_ptr,  # (B,) int64 — batch row → image index (XYZ_GATHER only)
    DSDU_ptr,  # (B, N) fwd-saved bilinear gradient
    DSDV_ptr,
    MASK_ptr,  # (B, N) uint8 — inside mask (FUSE_LOSS: inside & pad-valid)
    GR_ptr,  # (B, N) grad_residuals / grad_rho; FUSE_REDUCE: (B, n_tiles)
    K_ptr,  # (B, 3, 3)
    P_ptr,  # (B, 4, 4)
    K1D_ptr,  # (B,) target radial k1 (HAS_DIST only; dummy otherwise)
    # Loss-epilogue fusion — only read when FUSE_LOSS (dummy ptr otherwise)
    RES_ptr,  # (B, N) float — fwd-saved raw residuals
    clamp_max,
    huber_delta,
    s_gr_b,  # batch stride of GR_ptr when FUSE_REDUCE ((B, n_tiles) layout)
    # Outputs
    GXYZ_ptr,  # (B, N, 3) grad_xyz_world (per-point)
    PK_ptr,  # (B, n_groups, 9) per-group K-grad partials
    PR_ptr,  # (B, n_groups, 9) per-group R-grad partials
    PT_ptr,  # (B, n_groups, 3) per-group t-grad partials
    PK1_ptr,  # (B, n_groups) per-group k1-grad partials (HAS_DIST only)
    # Sizes
    B,
    N,
    N_TILES,  # ceil(N / BLOCK_N) — bounds the inner tile loop
    # Strides
    s_xyzw_b,
    s_xyzw_n,
    s_dsdu_b,  # stride between batches in (B, N) scalar tensors
    s_gxyz_b,
    s_gxyz_n,
    s_K_b,
    s_P_b,
    s_pk_b,
    s_pk_t,
    s_pr_b,
    s_pr_t,
    s_pt_b,
    s_pt_t,
    s_pk1_b,
    BLOCK_N: tl.constexpr,
    FUSE_LOSS: tl.constexpr,
    FUSE_REDUCE: tl.constexpr,
    TILES: tl.constexpr,
    XYZ_GATHER: tl.constexpr,
    HAS_DIST: tl.constexpr,
):
    """Fused per-point bwd + per-group K/R/t partial reductions.

    ``HAS_DIST`` (SIMPLE_RADIAL target): the chain through the distortion
    ``s = 1 + k1 r^2`` replaces the pinhole one, the focal partials use the
    distorted point, and a 22nd partial collects ``d loss / d k1``. Only
    ``grad_K``'s (0,0), (1,1), (0,2), (1,2) entries are meaningful then (the
    others have no SIMPLE_RADIAL counterpart and no consumer).

    Grid layout: ``(ceil(N_TILES / TILES), B)``. ``pid_g`` is fast-varying
    (axis 0 = CUDA ``blockIdx.x``) so consecutive blocks share ``pid_b``
    and reuse the per-batch K/P scalars and per-row (B, N) tensors in L1.

    Each program walks ``TILES`` consecutive tiles of BLOCK_N points and
    keeps the 21 K/R/t reduction operands in *vector* registers across
    those tiles, so the 21 cross-lane ``tl.sum`` reductions run once per
    program instead of once per tile. With one element per thread the
    reductions are pure shuffle + shared-memory traffic (no serial
    in-register accumulation to amortise them), and they dominated the
    kernel: amortising them over TILES tiles measured ~1.5x on the kernel
    in isolation. The win comes from doing less work, not from a
    hardware-specific launch config, so it carries to other GPUs.
    """
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(1)

    # ---- Load P (R + t) once; reused for xc/yc/zc + grad_xyz_world -----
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

    # ---- K (fx, fy, cx, cy) -------------------------------------------
    Kb = K_ptr + pid_b * s_K_b
    fx = tl.load(Kb + 0)
    cx = tl.load(Kb + 2)
    fy = tl.load(Kb + 4)
    cy = tl.load(Kb + 5)

    # ---- Vector accumulators for the 21 partials -----------------------
    aK00 = tl.zeros([BLOCK_N], tl.float32)
    aK01 = tl.zeros([BLOCK_N], tl.float32)
    aK02 = tl.zeros([BLOCK_N], tl.float32)
    aK10 = tl.zeros([BLOCK_N], tl.float32)
    aK11 = tl.zeros([BLOCK_N], tl.float32)
    aK12 = tl.zeros([BLOCK_N], tl.float32)
    aK20 = tl.zeros([BLOCK_N], tl.float32)
    aK21 = tl.zeros([BLOCK_N], tl.float32)
    aK22 = tl.zeros([BLOCK_N], tl.float32)
    aR00 = tl.zeros([BLOCK_N], tl.float32)
    aR01 = tl.zeros([BLOCK_N], tl.float32)
    aR02 = tl.zeros([BLOCK_N], tl.float32)
    aR10 = tl.zeros([BLOCK_N], tl.float32)
    aR11 = tl.zeros([BLOCK_N], tl.float32)
    aR12 = tl.zeros([BLOCK_N], tl.float32)
    aR20 = tl.zeros([BLOCK_N], tl.float32)
    aR21 = tl.zeros([BLOCK_N], tl.float32)
    aR22 = tl.zeros([BLOCK_N], tl.float32)
    aT0 = tl.zeros([BLOCK_N], tl.float32)
    aT1 = tl.zeros([BLOCK_N], tl.float32)
    aT2 = tl.zeros([BLOCK_N], tl.float32)
    if HAS_DIST:
        k1 = tl.load(K1D_ptr + pid_b)
        aK1 = tl.zeros([BLOCK_N], tl.float32)

    # Source row for the world points (see XYZ_GATHER in the fwd kernel).
    if XYZ_GATHER:
        src_b = tl.load(XYZ_IDX_ptr + pid_b).to(tl.int32)
    else:
        src_b = pid_b.to(tl.int32)

    for it in tl.range(0, TILES):
        pid_n = pid_g * TILES + it
        # N_TILES need not divide evenly by TILES; the tail programs run
        # with every lane masked off (and a masked GR load, which is a
        # scalar and therefore not covered by ``n_mask``).
        tile_ok = pid_n < N_TILES
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        # ---- Load xyz_world (xc/yc/zc derive AND grad_R sums) ----------
        xyzw_row = src_b * s_xyzw_b + n_offs * s_xyzw_n
        x_w = tl.load(XYZW_ptr + xyzw_row + 0, mask=n_mask, other=0.0)
        y_w = tl.load(XYZW_ptr + xyzw_row + 1, mask=n_mask, other=0.0)
        z_w = tl.load(XYZW_ptr + xyzw_row + 2, mask=n_mask, other=0.0)

        # ---- Recompute xc/yc/zc (same source expression as fwd) --------
        xc = R00 * x_w + R01 * y_w + R02 * z_w + t0
        yc = R10 * x_w + R11 * y_w + R12 * z_w + t1
        zc = R20 * x_w + R21 * y_w + R22 * z_w + t2

        # ---- Mask + zc !inside-safe substitution -----------------------
        # FUSE_LOSS: RES_ptr holds the folded clamp/Huber/validity factor
        # written by the fwd kernel, so it doubles as the validity mask.
        row = pid_b * s_dsdu_b + n_offs
        if FUSE_LOSS:
            m = tl.load(RES_ptr + row, mask=n_mask, other=0.0)
            inside = m != 0.0
        else:
            inside_u8 = tl.load(MASK_ptr + row, mask=n_mask, other=0)
            inside = inside_u8 != 0
        # zc needs the substitution so 1/zc stays finite. The other operands
        # of the K/R/t partial sums are zeroed too: a non-finite world point
        # (it is !inside, gr = 0) would otherwise turn 0 * NaN into NaN and
        # poison the whole row's grad_K / grad_P. Bit-exact for finite inputs.
        zc = tl.where(inside, zc, 1.0)
        xc = tl.where(inside, xc, 0.0)
        yc = tl.where(inside, yc, 0.0)
        x_w = tl.where(inside, x_w, 0.0)
        y_w = tl.where(inside, y_w, 0.0)
        z_w = tl.where(inside, z_w, 0.0)

        # ---- Load grad_residuals + ds_du/ds_dv → grad_u/grad_v ---------
        if FUSE_REDUCE:
            # Upstream cotangent is per-tile (sum backward = broadcast): one
            # scalar per tile instead of a (B, N) load.
            gr_tile = tl.load(GR_ptr + pid_b * s_gr_b + pid_n, mask=tile_ok, other=0.0)
            gr = gr_tile if FUSE_LOSS else tl.where(inside, gr_tile, 0.0)
        else:
            gr = tl.load(GR_ptr + row, mask=n_mask, other=0.0)
            if not FUSE_LOSS:
                gr = tl.where(inside, gr, 0.0)
        if FUSE_LOSS:
            # Backward of the fused loss epilogue. ``m`` already carries
            # autograd's tie rules (quadratic branch at r_c == δ, gradient
            # passed at r == clamp_max) and the validity zeroing, and
            # ``gr · m`` is the same product the unfolded chain formed.
            gr = gr * m
        ds_du = tl.load(DSDU_ptr + row, mask=n_mask, other=0.0)
        ds_dv = tl.load(DSDV_ptr + row, mask=n_mask, other=0.0)
        grad_u = gr * ds_du
        grad_v = gr * ds_dv

        inv_z = 1.0 / zc

        # ---- grad_xc/yc/zc — used for BOTH per-point AND partial sums --
        if HAS_DIST:
            # (u, v) = c + f s (xn, yn), s = 1 + k1 r^2, (xn, yn) = (xc, yc)/zc:
            # d(u, v)/d(xn, yn) = f (s I + 2 k1 [xn, yn]^T [xn, yn]).
            xn = xc * inv_z
            yn = yc * inv_z
            r2 = xn * xn + yn * yn
            sd = 1.0 + k1 * r2
            ga = grad_u * fx
            gb = grad_v * fy
            gp = ga * xn + gb * yn
            g_xn = sd * ga + 2.0 * k1 * xn * gp
            g_yn = sd * gb + 2.0 * k1 * yn * gp
            grad_xc = g_xn * inv_z
            grad_yc = g_yn * inv_z
            grad_zc = -(g_xn * xn + g_yn * yn) * inv_z
            aK1 += r2 * gp  # d(u, v)/d k1 = f r^2 (xn, yn)
        else:
            grad_xc = grad_u * fx * inv_z
            grad_yc = grad_v * fy * inv_z
            grad_zc = -(grad_u * fx * xc + grad_v * fy * yc) * inv_z * inv_z

        # ---- grad_xyz_world = R^T @ grad_xyz_cam (per-point output) ----
        g_x = R00 * grad_xc + R10 * grad_yc + R20 * grad_zc
        g_y = R01 * grad_xc + R11 * grad_yc + R21 * grad_zc
        g_z = R02 * grad_xc + R12 * grad_yc + R22 * grad_zc

        # Defensive: mathematically zero for !inside (gr=0), but tl.where
        # guards against any stray NaN coming through.
        g_x = tl.where(inside, g_x, 0.0)
        g_y = tl.where(inside, g_y, 0.0)
        g_z = tl.where(inside, g_z, 0.0)

        gxyz_row = pid_b * s_gxyz_b + n_offs * s_gxyz_n
        tl.store(GXYZ_ptr + gxyz_row + 0, g_x, mask=n_mask)
        tl.store(GXYZ_ptr + gxyz_row + 1, g_y, mask=n_mask)
        tl.store(GXYZ_ptr + gxyz_row + 2, g_z, mask=n_mask)

        # ---- Accumulate the 21 reduction operands in registers ---------
        if HAS_DIST:
            # Focal partials: d u / d fx = s xn, d v / d fy = s yn.
            X0 = sd * xn
            X1 = sd * yn
            X2 = zc * inv_z
            u = fx * X0 + cx
            v = fy * X1 + cy
        else:
            X0 = xc * inv_z
            X1 = yc * inv_z
            X2 = zc * inv_z
            u = fx * xc * inv_z + cx
            v = fy * yc * inv_z + cy
        guv = -(grad_u * u + grad_v * v)

        aK00 += grad_u * X0
        aK01 += grad_u * X1
        aK02 += grad_u * X2
        aK10 += grad_v * X0
        aK11 += grad_v * X1
        aK12 += grad_v * X2
        aK20 += guv * X0
        aK21 += guv * X1
        aK22 += guv * X2

        aR00 += grad_xc * x_w
        aR01 += grad_xc * y_w
        aR02 += grad_xc * z_w
        aR10 += grad_yc * x_w
        aR11 += grad_yc * y_w
        aR12 += grad_yc * z_w
        aR20 += grad_zc * x_w
        aR21 += grad_zc * y_w
        aR22 += grad_zc * z_w

        aT0 += grad_xc
        aT1 += grad_yc
        aT2 += grad_zc

    # ---- Store the 21 partials at slot (pid_b, pid_g, k) ---------------
    pk_base = pid_b * s_pk_b + pid_g * s_pk_t
    tl.store(PK_ptr + pk_base + 0, tl.sum(aK00, axis=0))
    tl.store(PK_ptr + pk_base + 1, tl.sum(aK01, axis=0))
    tl.store(PK_ptr + pk_base + 2, tl.sum(aK02, axis=0))
    tl.store(PK_ptr + pk_base + 3, tl.sum(aK10, axis=0))
    tl.store(PK_ptr + pk_base + 4, tl.sum(aK11, axis=0))
    tl.store(PK_ptr + pk_base + 5, tl.sum(aK12, axis=0))
    tl.store(PK_ptr + pk_base + 6, tl.sum(aK20, axis=0))
    tl.store(PK_ptr + pk_base + 7, tl.sum(aK21, axis=0))
    tl.store(PK_ptr + pk_base + 8, tl.sum(aK22, axis=0))

    pr_base = pid_b * s_pr_b + pid_g * s_pr_t
    tl.store(PR_ptr + pr_base + 0, tl.sum(aR00, axis=0))
    tl.store(PR_ptr + pr_base + 1, tl.sum(aR01, axis=0))
    tl.store(PR_ptr + pr_base + 2, tl.sum(aR02, axis=0))
    tl.store(PR_ptr + pr_base + 3, tl.sum(aR10, axis=0))
    tl.store(PR_ptr + pr_base + 4, tl.sum(aR11, axis=0))
    tl.store(PR_ptr + pr_base + 5, tl.sum(aR12, axis=0))
    tl.store(PR_ptr + pr_base + 6, tl.sum(aR20, axis=0))
    tl.store(PR_ptr + pr_base + 7, tl.sum(aR21, axis=0))
    tl.store(PR_ptr + pr_base + 8, tl.sum(aR22, axis=0))

    pt_base = pid_b * s_pt_b + pid_g * s_pt_t
    tl.store(PT_ptr + pt_base + 0, tl.sum(aT0, axis=0))
    tl.store(PT_ptr + pt_base + 1, tl.sum(aT1, axis=0))
    tl.store(PT_ptr + pt_base + 2, tl.sum(aT2, axis=0))
    if HAS_DIST:
        tl.store(PK1_ptr + pid_b * s_pk1_b + pid_g, tl.sum(aK1, axis=0))


@triton.jit
def _combine_partials_kernel(
    PK_ptr,  # (B, n_tiles, 9)
    PR_ptr,  # (B, n_tiles, 9)
    PT_ptr,  # (B, n_tiles, 3)
    GK_ptr,  # (B, 9) — final flat grad_K
    GR_ptr,  # (B, 9) — final flat grad_R
    GT_ptr,  # (B, 3) — final grad_t
    N_TILES,
    s_pk_b,
    s_pk_t,
    s_pr_b,
    s_pr_t,
    s_pt_b,
    s_pt_t,
    s_gk_b,
    s_gr_b,
    s_gt_b,
):
    """Combine per-tile partial sums into final grad_K / grad_R / grad_t.

    Grid: ``(B,)``. Each program loops over ``N_TILES`` sequentially,
    accumulating left-associatively — matches the old reduce kernel's
    outer-loop FP order exactly. Per-tile partial sums and the cross-tile
    combine together reproduce the old reduce kernel bit-for-bit:
      ``((((0 + S_0) + S_1) + S_2) + ...) + S_{n_tiles-1}``.
    """
    pid_b = tl.program_id(0)
    aK00 = 0.0
    aK01 = 0.0
    aK02 = 0.0
    aK10 = 0.0
    aK11 = 0.0
    aK12 = 0.0
    aK20 = 0.0
    aK21 = 0.0
    aK22 = 0.0
    aR00 = 0.0
    aR01 = 0.0
    aR02 = 0.0
    aR10 = 0.0
    aR11 = 0.0
    aR12 = 0.0
    aR20 = 0.0
    aR21 = 0.0
    aR22 = 0.0
    aT0 = 0.0
    aT1 = 0.0
    aT2 = 0.0

    for t_idx in range(N_TILES):
        pk_b = pid_b * s_pk_b + t_idx * s_pk_t
        aK00 += tl.load(PK_ptr + pk_b + 0)
        aK01 += tl.load(PK_ptr + pk_b + 1)
        aK02 += tl.load(PK_ptr + pk_b + 2)
        aK10 += tl.load(PK_ptr + pk_b + 3)
        aK11 += tl.load(PK_ptr + pk_b + 4)
        aK12 += tl.load(PK_ptr + pk_b + 5)
        aK20 += tl.load(PK_ptr + pk_b + 6)
        aK21 += tl.load(PK_ptr + pk_b + 7)
        aK22 += tl.load(PK_ptr + pk_b + 8)
        pr_b = pid_b * s_pr_b + t_idx * s_pr_t
        aR00 += tl.load(PR_ptr + pr_b + 0)
        aR01 += tl.load(PR_ptr + pr_b + 1)
        aR02 += tl.load(PR_ptr + pr_b + 2)
        aR10 += tl.load(PR_ptr + pr_b + 3)
        aR11 += tl.load(PR_ptr + pr_b + 4)
        aR12 += tl.load(PR_ptr + pr_b + 5)
        aR20 += tl.load(PR_ptr + pr_b + 6)
        aR21 += tl.load(PR_ptr + pr_b + 7)
        aR22 += tl.load(PR_ptr + pr_b + 8)
        pt_b = pid_b * s_pt_b + t_idx * s_pt_t
        aT0 += tl.load(PT_ptr + pt_b + 0)
        aT1 += tl.load(PT_ptr + pt_b + 1)
        aT2 += tl.load(PT_ptr + pt_b + 2)

    base_k = pid_b * s_gk_b
    tl.store(GK_ptr + base_k + 0, aK00)
    tl.store(GK_ptr + base_k + 1, aK01)
    tl.store(GK_ptr + base_k + 2, aK02)
    tl.store(GK_ptr + base_k + 3, aK10)
    tl.store(GK_ptr + base_k + 4, aK11)
    tl.store(GK_ptr + base_k + 5, aK12)
    tl.store(GK_ptr + base_k + 6, aK20)
    tl.store(GK_ptr + base_k + 7, aK21)
    tl.store(GK_ptr + base_k + 8, aK22)
    base_r = pid_b * s_gr_b
    tl.store(GR_ptr + base_r + 0, aR00)
    tl.store(GR_ptr + base_r + 1, aR01)
    tl.store(GR_ptr + base_r + 2, aR02)
    tl.store(GR_ptr + base_r + 3, aR10)
    tl.store(GR_ptr + base_r + 4, aR11)
    tl.store(GR_ptr + base_r + 5, aR12)
    tl.store(GR_ptr + base_r + 6, aR20)
    tl.store(GR_ptr + base_r + 7, aR21)
    tl.store(GR_ptr + base_r + 8, aR22)
    base_t = pid_b * s_gt_b
    tl.store(GT_ptr + base_t + 0, aT0)
    tl.store(GT_ptr + base_t + 1, aT1)
    tl.store(GT_ptr + base_t + 2, aT2)


# ---------------------------------------------------------------------------
# Autograd Function
# ---------------------------------------------------------------------------


class _ProjectAndSampleTriton(torch.autograd.Function):
    """Fused project+sample with analytical gradients.

    Forward (Triton): residuals, inside_mask.
    Backward (PyTorch, gather-only): grad wrt xyz_world, K, P. dt_fields is
    assumed to not require gradients.
    """

    @staticmethod
    def forward(
        ctx,
        xyz_world,
        K,
        P,
        dt_fields_src,
        dt_indices,
        img_hw,
        pad_mask=None,
        clamp_max=None,
        huber_delta=None,
        fuse_reduce=False,
        xyz_indices=None,
        k1=None,
    ):
        """Args
        xyz_world: (B, N, 3)
        K: (B, 3, 3), P: (B, 4, 4)
        dt_fields_src: (N_img, 1, H, W) or (N_img, H, W) — the *source*
            DT tensor (not gathered per batch).
        dt_indices: (B,) int64 — for each batch row, the image index to
            read from in ``dt_fields_src``.
        img_hw: (B, 2) — per-row real (H, W) of the target image, used
            to gate the inside-mask against the unpadded image extent
            rather than the padded DT canvas. Accepts any numeric dtype;
            cast to int32 internally.
        pad_mask: optional (B, N) bool — edge-padding validity. When given,
            the loss epilogue (clamp → Huber → mask-zeroing) is fused into
            the kernel and the op returns ``(rho, valid_mask)`` instead of
            ``(residuals, inside_mask)``; ``clamp_max``/``huber_delta``
            must then be provided.
        clamp_max: per-sample residual upper bound (fused mode only).
        huber_delta: Huber transition point (fused mode only).
        xyz_indices: optional ``(B,)`` int64 — when given, ``xyz_world`` is
            the *source* ``(N_img, N, 3)`` tensor and row ``b`` reads image
            ``xyz_indices[b]``, exactly like ``dt_indices`` does for the DT
            fields. Saves materialising the per-pair gather (and its
            sort-based index_put backward); the values read are identical.
        fuse_reduce: also fuse the row reduction (requires ``pad_mask``).
            The op then returns per-tile partials ``(rho_partials,
            cnt_partials)`` of shape ``(B, n_tiles)`` to be row-summed by
            the caller. NOT bit-equal to ``rho.sum(dim=1)`` (different
            fp accumulation order), but deterministic run-to-run.
        k1: optional ``(B,)`` radial distortion of each row's target camera
            (SIMPLE_RADIAL). ``None`` runs the pinhole kernels unchanged.
        """
        assert xyz_world.is_cuda and K.is_cuda and P.is_cuda
        assert dt_fields_src.is_cuda and dt_indices.is_cuda
        assert img_hw.is_cuda
        # The second output never gets a gradient; without this autograd
        # allocates and zero-fills one for it on every backward.
        ctx.set_materialize_grads(False)
        if dt_fields_src.dim() == 4:
            dt_fields_src = dt_fields_src.squeeze(1)
        assert dt_fields_src.dim() == 3, (
            f"dt_fields_src must be (N_img, H, W) or (N_img, 1, H, W), "
            f"got {dt_fields_src.shape}"
        )

        xyz_c = xyz_world.contiguous()
        K_c = K.contiguous()
        P_c = P.contiguous()
        dt_c = dt_fields_src.contiguous()
        idx_c = dt_indices.contiguous().to(torch.int64)

        xyz_gather = xyz_indices is not None
        if xyz_gather:
            xyz_idx_c = xyz_indices.contiguous().to(torch.int64)
            B, N = xyz_idx_c.shape[0], xyz_c.shape[1]
        else:
            xyz_idx_c = idx_c  # dummy pointer — never read (XYZ_GATHER=False)
            B, N, _ = xyz_c.shape
        _, H, W = dt_c.shape
        assert idx_c.shape == (B,), f"dt_indices shape ({B},), got {idx_c.shape}"
        assert img_hw.shape == (
            B,
            2,
        ), f"img_hw must be shape ({B}, 2), got {tuple(img_hw.shape)}"
        hw_c = img_hw.contiguous().to(torch.int32)
        device = xyz_c.device
        dtype = xyz_c.dtype
        has_dist = k1 is not None
        if has_dist:
            k1_c = k1.contiguous().to(dtype)
            assert k1_c.shape == (B,), f"k1 must be ({B},), got {tuple(k1_c.shape)}"
        else:
            k1_c = K_c  # dummy pointer — never read (HAS_DIST=False)

        residuals = torch.empty((B, N), device=device, dtype=dtype)
        mask = torch.empty((B, N), device=device, dtype=torch.uint8)
        # xc/yc/zc are not saved; the fused bwd kernel recomputes them.
        ds_du = torch.empty((B, N), device=device, dtype=dtype)
        ds_dv = torch.empty((B, N), device=device, dtype=dtype)

        fuse_loss = pad_mask is not None
        assert not (fuse_reduce and not fuse_loss), "fuse_reduce requires pad_mask"
        if fuse_loss:
            pad_c = pad_mask.contiguous()
            # bool and uint8 share itemsize — reinterpret instead of copying.
            pad_u8 = (
                pad_c.view(torch.uint8)
                if pad_c.dtype == torch.bool
                else pad_c.to(torch.uint8)
            )
            if xyz_gather:
                assert pad_u8.shape == (xyz_c.shape[0], N), (
                    f"with xyz_indices the pad mask is the source "
                    f"({xyz_c.shape[0]}, {N}), got {tuple(pad_u8.shape)}"
                )
            else:
                assert pad_u8.shape == (B, N), f"pad_mask must be ({B}, {N})"
            rho = (
                residuals  # dummy — FUSE_REDUCE keeps rho in-register
                if fuse_reduce
                else torch.empty((B, N), device=device, dtype=dtype)
            )
        else:
            # Dummy pointers — the kernel never touches them (FUSE_LOSS=False
            # dead-code-eliminates every PAD/RHO access at compile time).
            pad_u8 = mask
            rho = residuals

        BLOCK_N = 256
        # Grid axes order matters: axis 0 (CUDA blockIdx.x) varies fastest in
        # hardware dispatch, so we put ``N / BLOCK_N`` first and ``B`` second.
        # Consecutive blocks then share ``pid_b`` (and DT image), keeping the
        # 1 MB DT field hot in L2 across the ~48 tiles of one batch row.
        grid = (triton.cdiv(N, BLOCK_N), B)
        if fuse_reduce:
            n_tiles_fwd = grid[0]
            rho_partials = torch.empty((B, n_tiles_fwd), device=device, dtype=dtype)
            cnt_partials = torch.empty((B, n_tiles_fwd), device=device, dtype=dtype)
        else:
            # Dummy pointers — never touched when FUSE_REDUCE=False.
            rho_partials = residuals
            cnt_partials = residuals
        # Triton launches against the current CUDA device, not the tensors'
        # device — pin it so multi-GPU callers (e.g. ``device="cuda:4"``) work.
        with torch.cuda.device(device):
            _project_sample_fwd_kernel[grid](
                xyz_c,
                xyz_idx_c,
                K_c,
                P_c,
                k1_c,
                dt_c,
                idx_c,
                hw_c,
                residuals,
                mask,
                ds_du,
                ds_dv,
                pad_u8,
                rho,
                float(clamp_max) if fuse_loss else 0.0,
                float(huber_delta) if fuse_loss else 1.0,
                rho_partials,
                cnt_partials,
                rho_partials.stride(0),
                B,
                N,
                H,
                W,
                xyz_c.stride(0),
                xyz_c.stride(1),
                K_c.stride(0),
                P_c.stride(0),
                dt_c.stride(0),
                dt_c.stride(1),
                hw_c.stride(0),
                residuals.stride(0),
                BLOCK_N=BLOCK_N,
                FUSE_LOSS=fuse_loss,
                FUSE_REDUCE=fuse_reduce,
                XYZ_GATHER=xyz_gather,
                HAS_DIST=has_dist,
                # Single fixed launch config (no autotune dispatch overhead).
                # ``num_warps=8`` matches BLOCK_N=256 → 1 element/thread (vs
                # default 4 warps × 32 threads = 128 threads, 2 elements each).
                # ``num_stages=4`` lets the Triton pipeline-pass overlap the
                # heavy load chain (xyz_world + K + P + IMG_HW + 4 DT taps)
                # with the per-point FMAs across one extra stage — fwd is
                # memory-bound on the random DT bilinear gathers.
                num_warps=8,
                num_stages=4,
            )

        # Save references for backward. Neither u/v nor xc/yc/zc are saved —
        # the fused bwd kernel derives all of them once per point from (xyz_world, P) and uses them for both the per-point
        # grad_xyz_world and the per-tile K/R/t partial reductions. Fused
        # mode additionally saves the raw residuals — the bwd kernel
        # re-derives the Huber/clamp selectors from them.
        ctx.fuse_loss = fuse_loss
        ctx.fuse_reduce = fuse_reduce
        ctx.xyz_gather = xyz_gather
        ctx.has_dist = has_dist
        ctx.batch = B
        if fuse_loss:
            ctx.clamp_max = float(clamp_max)
            ctx.huber_delta = float(huber_delta)
            ctx.save_for_backward(
                xyz_c, K_c, P_c, ds_du, ds_dv, mask, residuals, xyz_idx_c, k1_c
            )
        else:
            ctx.save_for_backward(xyz_c, K_c, P_c, ds_du, ds_dv, mask, xyz_idx_c, k1_c)
        if fuse_reduce:
            ctx.mark_non_differentiable(cnt_partials)
            return rho_partials, cnt_partials
        # uint8 and bool share itemsize and the kernel only writes 0/1, so
        # reinterpreting is free — `.bool()` would materialise a second
        # full (B, N) tensor per call.
        if fuse_loss:
            return rho, mask.view(torch.bool)
        return residuals, mask.view(torch.bool)

    @staticmethod
    def backward(ctx, grad_residuals, grad_mask_unused):
        """Analytical backward for the fused project+sample op.

        Returns gradients w.r.t. ``(xyz_world, K, P)``; the DT field, dt
        indices, ``img_hw``, and the loss-fusion inputs are non-grad and
        yield ``None``.
        """
        if ctx.fuse_loss:
            xyz_world, K, P, ds_du, ds_dv, mask, residuals, xyz_idx, k1 = (
                ctx.saved_tensors
            )
        else:
            xyz_world, K, P, ds_du, ds_dv, mask, xyz_idx, k1 = ctx.saved_tensors
            residuals = ds_du  # dummy pointer — never read (FUSE_LOSS=False)
        B, N = ctx.batch, xyz_world.shape[1]
        device, dtype = xyz_world.device, xyz_world.dtype

        gr = grad_residuals.contiguous()

        # Per-point grad_xyz_world. xc/yc/zc are re-derived in the fused
        # kernel from (xyz_world, P) — no save/load round-trip.
        grad_xyz_world = torch.empty((B, N, 3), device=device, dtype=dtype)

        BLOCK_N = 256
        n_tiles = triton.cdiv(N, BLOCK_N)
        # Each bwd program covers TILES_PER_PROG tiles so the 21 cross-lane
        # reductions are paid once per group instead of once per tile. The
        # kernel-isolated speedup saturates at 2 (measured flat from 2 to
        # 12), so 2 keeps the most independent programs — the safest choice
        # on a GPU with more SMs than this one.
        TILES_PER_PROG = 2
        n_groups = triton.cdiv(n_tiles, TILES_PER_PROG)
        # Per-group K/R/t partial reductions, combined sequentially below.
        # Total partial buffer: 21 × B × n_groups ≈ 2 MB at B=1024,
        # n_groups=24 — trivial vs the 250 MB of save-intermediates dropped.
        partials_K = torch.empty((B, n_groups, 9), device=device, dtype=dtype)
        partials_R = torch.empty((B, n_groups, 9), device=device, dtype=dtype)
        partials_t = torch.empty((B, n_groups, 3), device=device, dtype=dtype)
        partials_k1 = (
            torch.empty((B, n_groups), device=device, dtype=dtype)
            if ctx.has_dist
            else partials_t  # dummy pointer — never written (HAS_DIST=False)
        )

        # Match fwd kernel grid order: pid_g (axis 0) varies fastest so
        # consecutive blocks share a batch row and reuse per-row data in L1.
        grid = (n_groups, B)
        with torch.cuda.device(device):
            _project_sample_bwd_kernel[grid](
                xyz_world,
                xyz_idx,
                ds_du,
                ds_dv,
                mask,
                gr,
                K,
                P,
                k1,
                residuals,
                ctx.clamp_max if ctx.fuse_loss else 0.0,
                ctx.huber_delta if ctx.fuse_loss else 1.0,
                gr.stride(0) if ctx.fuse_reduce else 0,
                grad_xyz_world,
                partials_K,
                partials_R,
                partials_t,
                partials_k1,
                B,
                N,
                n_tiles,
                xyz_world.stride(0),
                xyz_world.stride(1),
                ds_du.stride(0),
                grad_xyz_world.stride(0),
                grad_xyz_world.stride(1),
                K.stride(0),
                P.stride(0),
                partials_K.stride(0),
                partials_K.stride(1),
                partials_R.stride(0),
                partials_R.stride(1),
                partials_t.stride(0),
                partials_t.stride(1),
                partials_k1.stride(0),
                BLOCK_N=BLOCK_N,
                FUSE_LOSS=ctx.fuse_loss,
                FUSE_REDUCE=ctx.fuse_reduce,
                TILES=TILES_PER_PROG,
                XYZ_GATHER=ctx.xyz_gather,
                HAS_DIST=ctx.has_dist,
                # Load chain grows by xyz_world (3 loads) vs dropped xc/yc/zc
                # (also 3). num_stages=3 leaves more registers for the
                # 21 reduction accumulators.
                num_warps=8,
                num_stages=3,
            )

        # ---- Combine per-tile partials into final grad_K/grad_R/grad_t ---
        # Grid (B,); sequential left-associative accumulation per program,
        # matching the old reduce kernel's outer-loop FP order. Per-tile
        # partial sums use the same BLOCK_N=256 operand sequence as the
        # old per-tile tl.sum.
        grad_K_flat = torch.empty((B, 9), device=device, dtype=dtype)
        grad_R_flat = torch.empty((B, 9), device=device, dtype=dtype)
        grad_t = torch.empty((B, 3), device=device, dtype=dtype)
        with torch.cuda.device(device):
            _combine_partials_kernel[(B,)](
                partials_K,
                partials_R,
                partials_t,
                grad_K_flat,
                grad_R_flat,
                grad_t,
                n_groups,
                partials_K.stride(0),
                partials_K.stride(1),
                partials_R.stride(0),
                partials_R.stride(1),
                partials_t.stride(0),
                partials_t.stride(1),
                grad_K_flat.stride(0),
                grad_R_flat.stride(0),
                grad_t.stride(0),
            )
        grad_K = grad_K_flat.view(B, 3, 3)
        grad_R = grad_R_flat.view(B, 3, 3)
        grad_P = torch.zeros_like(P)
        grad_P[:, :3, :3] = grad_R
        grad_P[:, :3, 3] = grad_t

        if ctx.xyz_gather:
            # Scatter the per-pair point grads back onto the source rows.
            # ``index_put_(accumulate=True)`` is exactly the op autograd ran
            # for the gather this replaces, so the result is bit-equal.
            grad_src = torch.zeros(
                (xyz_world.shape[0], N, 3), device=device, dtype=dtype
            )
            grad_src.index_put_((xyz_idx,), grad_xyz_world, accumulate=True)
            grad_xyz_world = grad_src

        grad_k1 = partials_k1.sum(dim=1) if ctx.has_dist else None

        # dt_fields_src, dt_indices, img_hw, pad_mask, clamp_max, huber_delta,
        # fuse_reduce, xyz_indices do not require gradients.
        return (
            grad_xyz_world,
            grad_K,
            grad_P,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            grad_k1,
        )


def project_and_sample_triton(
    xyz_world: torch.Tensor,
    K1: torch.Tensor,
    P1: torch.Tensor,
    dt_fields_src: torch.Tensor,
    dt_indices: torch.Tensor,
    img_hw: torch.Tensor,
    xyz_indices: torch.Tensor | None = None,
    k1: torch.Tensor | None = None,
):
    """Fused project + bilinear DT sample (no per-batch DT gather).

    Args:
        xyz_world: ``(B, N, 3)`` 3D points in world coords.
        K1: ``(B, 3, 3)`` intrinsics.
        P1: ``(B, 4, 4)`` world-to-camera extrinsics.
        dt_fields_src: ``(N_img, 1, H, W)`` or ``(N_img, H, W)`` *source*
            distance fields — the underlying ``self.dt_fields.params`` tensor,
            not a per-batch copy.
        dt_indices: ``(B,)`` int64 — for each batch row, the image index to
            sample from in ``dt_fields_src``. Avoids materialising the
            ``(B, H, W)`` gather PyTorch would otherwise produce.
        img_hw: ``(B, 2)`` — per-row real ``(H, W)`` of the target image.
            Gates the inside-mask against the unpadded image extent so
            projections that land in the padded zone of the DT canvas are
            correctly rejected on mixed-resolution datasets.
        xyz_indices: optional ``(B,)`` int64 — when given, ``xyz_world`` is
            the *source* ``(N_img, N, 3)`` tensor and row ``b`` reads image
            ``xyz_indices[b]``, so the per-pair gather is never materialised.
        k1: optional ``(B,)`` radial distortion of each row's target camera
            (SIMPLE_RADIAL); ``None`` is the pinhole camera.

    Returns:
        ``(residuals, inside_mask)`` of shapes ``(B, N)`` and ``(B, N)`` bool.
        Outside points get residual ``0.0``; the mask is ``True`` for inside.
    """
    return _ProjectAndSampleTriton.apply(
        xyz_world,
        K1,
        P1,
        dt_fields_src,
        dt_indices,
        img_hw,
        None,
        None,
        None,
        False,
        xyz_indices,
        k1,
    )


def project_sample_huber_triton(
    xyz_world: torch.Tensor,
    K1: torch.Tensor,
    P1: torch.Tensor,
    dt_fields_src: torch.Tensor,
    dt_indices: torch.Tensor,
    img_hw: torch.Tensor,
    pad_mask: torch.Tensor,
    clamp_max: float,
    huber_delta: float = 1.0,
    xyz_indices: torch.Tensor | None = None,
    k1: torch.Tensor | None = None,
):
    """Project + DT sample with the loss epilogue fused into the kernel.

    Same projection/sampling as :func:`project_and_sample_triton`, but the
    per-point chain ``valid = pad_mask & inside → clamp(max=clamp_max) →
    Huber(huber_delta) → zero-where-invalid`` runs in-register instead of as
    separate torch elementwise kernels. Forward values and all gradients are
    bit-identical to composing the unfused op with
    :func:`losses.dt_loss.compute_chunk_loss_logic` (tie rules included);
    only the reductions stay outside.

    Args:
        xyz_world: ``(B, N, 3)`` 3D points in world coords.
        K1: ``(B, 3, 3)`` intrinsics.
        P1: ``(B, 4, 4)`` world-to-camera extrinsics.
        dt_fields_src: ``(N_img, [1,] H, W)`` *source* distance fields.
        dt_indices: ``(B,)`` int64 image index per batch row.
        img_hw: ``(B, 2)`` per-row real ``(H, W)`` of the target image.
        pad_mask: ``(B, N)`` bool — edge-padding validity per point; the
            ``(N_img, N)`` source when ``xyz_indices`` is given.
        clamp_max: per-sample upper bound on the raw DT residual (pixels).
        huber_delta: Huber quadratic/linear transition point.
        xyz_indices: optional ``(B,)`` int64 — when given, ``xyz_world`` is
            the *source* ``(N_img, N, 3)`` tensor and row ``b`` reads image
            ``xyz_indices[b]``, so the per-pair gather is never materialised.
        k1: optional ``(B,)`` radial distortion of each row's target camera
            (SIMPLE_RADIAL); ``None`` is the pinhole camera.

    Returns:
        ``(rho, valid_mask)``: ``(B, N)`` robustified residuals (zero at
        invalid/padded points) and the combined ``(B, N)`` bool mask.
        ``rho.sum(dim=1)`` and ``valid_mask.sum(dim=1)`` reproduce the
        ``(sum_val, count_val)`` of ``compute_chunk_loss_logic``.
    """
    return _ProjectAndSampleTriton.apply(
        xyz_world,
        K1,
        P1,
        dt_fields_src,
        dt_indices,
        img_hw,
        pad_mask,
        clamp_max,
        huber_delta,
        False,
        xyz_indices,
        k1,
    )


def project_sample_huber_sum_triton(
    xyz_world: torch.Tensor,
    K1: torch.Tensor,
    P1: torch.Tensor,
    dt_fields_src: torch.Tensor,
    dt_indices: torch.Tensor,
    img_hw: torch.Tensor,
    pad_mask: torch.Tensor,
    clamp_max: float,
    huber_delta: float = 1.0,
    xyz_indices: torch.Tensor | None = None,
    k1: torch.Tensor | None = None,
):
    """Like :func:`project_sample_huber_triton` but with the row reduction
    fused too: the per-point rho never leaves registers; the kernel emits
    ``(B, n_tiles)`` partial sums that are row-summed here.

    Args: same as :func:`project_sample_huber_triton`.

    Returns:
        ``(total_sum, total_count)`` of shape ``(B,)`` — the masked Huber sum
        and valid count per row (``count`` is float32). **Not bit-equal** to
        ``rho.sum(dim=1)`` / ``valid.sum(dim=1)`` of the unfused-reduction
        path (different fp accumulation order), but deterministic
        run-to-run. Expect a one-time per-scene benchmark reshuffle when
        switching.
    """
    rho_partials, cnt_partials = _ProjectAndSampleTriton.apply(
        xyz_world,
        K1,
        P1,
        dt_fields_src,
        dt_indices,
        img_hw,
        pad_mask,
        clamp_max,
        huber_delta,
        True,
        xyz_indices,
        k1,
    )
    return rho_partials.sum(dim=1), cnt_partials.sum(dim=1)
