"""Exact L2 distance transform on the GPU, forward only.

Used by :func:`losses.dt_loss.compute_distance_field`; bit-equal to
``cv2.distanceTransform(mask, DIST_L2, DIST_MASK_PRECISE)``
(``tests/test_triton_distance_transform.py``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Exact L2 Euclidean Distance Transform (Felzenszwalb-Huttenlocher 2004)
# ---------------------------------------------------------------------------
#
# Replaces ``cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)``.
# OpenCV's precise path implements the same algorithm; running it as a Triton
# kernel keeps the DT field on-GPU (no cpu round-trip) and parallelises the
# per-row 1D pass over the lanes of CUDA programs (one line per lane).
#
# 2D EDT is the separable composition of two 1D passes:
#   pass 1: 1D EDT along each row     → squared horizontal dist to nearest edge
#   pass 2: 1D EDT along each column  → final squared 2D dist
# The 1D EDT itself is the FH lower-envelope-of-parabolas algorithm — O(N) per
# row, sequential within a row but trivially parallel across rows.
#
# Non-edge pixels are seeded with ``LARGE = H*H + W*W`` (a finite upper bound
# on any squared 2D distance in the image), not +Inf — this keeps the parabola
# intersection arithmetic ``(f[q]+q² - f[v]-v²) / (2(q-v))`` strictly finite,
# while still ensuring those parabolas never appear in any lower envelope when
# at least one real edge exists in the row/column.

_INF = tl.constexpr(float("inf"))  # a constant of the kernel, not an argument


@triton.jit
def _edt_1d_sq_kernel(
    F_ptr,  # input function values (0 at edges, LARGE elsewhere), float32
    OUT_ptr,  # output squared distances, float32, same layout as F
    V_ptr,  # (N, L) int32 workspace: envelope parabola centres
    Z_ptr,  # (N + 1, L) float32 workspace: envelope boundaries
    line0,  # first line of this launch
    n_lines,  # lines in this launch
    L,  # workspace lines (its row stride)
    N,  # line length
    inner,  # lines per outer block (see the address rule below)
    s_outer,
    s_inner,
    s_q,
    LARGE,
    BLOCK: tl.constexpr,
    HAS_LARGE: tl.constexpr,
):
    """One line per lane; each lane runs FH 1D EDT on its line.

    Line ``l`` starts at ``(l // inner) s_outer + (l % inner) s_inner`` and
    steps by ``s_q``: the image rows (``s_q = 1``) or, without a transpose,
    its columns (``s_q = W``). The workspace is lane-interleaved (entry ``k``
    of line ``l`` at ``k L + l``), so the lanes of a warp touch neighbouring
    words. Every lane performs the scalar algorithm's operations in its
    order; the loops run while any lane of the program still needs them.
    """
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    on = lane < n_lines
    ln = (line0 + lane).to(tl.int64)
    base = (ln // inner) * s_outer + (ln % inner) * s_inner
    f_row = F_ptr + base
    o_row = OUT_ptr + base
    v_col = V_ptr + lane.to(tl.int64)
    z_col = Z_ptr + lane.to(tl.int64)
    zero = tl.zeros([BLOCK], dtype=tl.int32)

    # Init lower envelope with parabola at index 0
    tl.store(v_col, zero, mask=on)
    tl.store(z_col, tl.full([BLOCK], -_INF, tl.float32), mask=on)
    tl.store(z_col + L, tl.full([BLOCK], _INF, tl.float32), mask=on)
    k = zero

    # Forward sweep: build lower envelope of parabolas rooted at f[q]+q²
    s = tl.zeros([BLOCK], dtype=tl.float32)
    for q in range(1, N):
        fq = tl.load(f_row + q * s_q, mask=on, other=0.0)
        active = on & (fq < LARGE) if HAS_LARGE else on
        if tl.max(active.to(tl.int32), 0) > 0:
            q_f = q.to(tl.float32)
            qq = q_f * q_f
            # Pop dominated parabolas; stop at k == 0 (never below the
            # workspace row).
            pop = active
            while tl.max(pop.to(tl.int32), 0) > 0:
                kk = k.to(tl.int64) * L
                vk = tl.load(v_col + kk, mask=pop, other=0)
                fvk = tl.load(f_row + vk * s_q, mask=pop, other=0.0)
                vk_f = vk.to(tl.float32)
                s_new = (fq + qq - fvk - vk_f * vk_f) / (2.0 * (q_f - vk_f))
                zk = tl.load(z_col + kk, mask=pop, other=0.0)
                s = tl.where(pop, s_new, s)
                stop = (s_new > zk) | (k == 0)
                k = tl.where(pop & ~stop, k - 1, k)
                pop = pop & ~stop
            k = tl.where(active, k + 1, k)
            kk = k.to(tl.int64) * L
            tl.store(v_col + kk, zero + q, mask=active)
            tl.store(z_col + kk, s, mask=active)
            tl.store(z_col + kk + L, tl.full([BLOCK], _INF, tl.float32), mask=active)

    # Backward fill: each output pixel q reads from its dominating parabola
    k = zero
    for q in range(N):
        q_f = q.to(tl.float32)
        adv = on
        while tl.max(adv.to(tl.int32), 0) > 0:
            zk1 = tl.load(z_col + (k + 1).to(tl.int64) * L, mask=adv, other=_INF)
            adv = adv & (zk1 < q_f)
            k = tl.where(adv, k + 1, k)
        vk = tl.load(v_col + k.to(tl.int64) * L, mask=on, other=0)
        fvk = tl.load(f_row + vk * s_q, mask=on, other=0.0)
        vk_f = vk.to(tl.float32)
        dq = q_f - vk_f
        val = dq * dq + fvk
        if HAS_LARGE:
            val = tl.where(fvk < LARGE, val, LARGE)
        tl.store(o_row + q * s_q, val, mask=on)


def _edt_1d_sq_triton(f, out, n_lines, N, inner, s_outer, s_inner, s_q, large=None):
    """Squared 1D EDT of the ``n_lines`` lines of ``f`` (address rule of
    :func:`_edt_1d_sq_kernel`) into ``out``, at most ``_EDT_LINES`` lines
    per launch (the workspace is per line).

    32 lines per program (one warp): the lanes of a warp follow different
    envelopes, and wider programs only wait longer for their slowest lane.
    """
    cap = min(n_lines, _EDT_LINES)
    v = torch.empty((N, cap), dtype=torch.int32, device=f.device)
    z = torch.empty((N + 1, cap), dtype=torch.float32, device=f.device)
    has_large = large is not None
    large_f = float(large) if has_large else 0.0
    with torch.cuda.device(f.device):
        for line0 in range(0, n_lines, cap):
            n = min(cap, n_lines - line0)
            _edt_1d_sq_kernel[(triton.cdiv(n, 32),)](
                f, out, v, z, line0, n, cap, N, inner, s_outer, s_inner, s_q,
                large_f, BLOCK=32, HAS_LARGE=has_large, num_warps=1,
            )  # fmt: skip


_EDT_LINES = 1 << 16  # lines per launch: ~400 MB of workspace at N = 777


@triton.jit
def _max_i32(a, b):
    return tl.maximum(a, b)


@triton.jit
def _min_i32(a, b):
    return tl.minimum(a, b)


@triton.jit
def _edt_rows_binary_kernel(F_ptr, OUT_ptr, W, LARGE, BLOCK: tl.constexpr):
    """Pass 1 of the EDT on binary seeds, one program per row: the squared
    distance to the row's nearest edge (``LARGE`` in a row without one),
    from a prefix max / suffix min of the edge columns.
    """
    row = tl.program_id(0).to(tl.int64)
    q = tl.arange(0, BLOCK)
    m = q < W
    e = (tl.load(F_ptr + row * W + q, mask=m, other=1.0) == 0) & m
    far = 1 << 24
    left = tl.associative_scan(tl.where(e, q, -far), 0, _max_i32)
    right = tl.associative_scan(tl.where(e, q, far), 0, _min_i32, reverse=True)
    d = tl.minimum(q - left, right - q).to(tl.float32)
    has = tl.max(e.to(tl.int32), 0) > 0
    tl.store(OUT_ptr + row * W + q, tl.where(has, d * d, LARGE), mask=m)


def distance_transform_l2_triton(
    edges_map: torch.Tensor, squared: bool = False
) -> torch.Tensor:
    """Exact Euclidean distance transform via Felzenszwalb-Huttenlocher (Triton).

    Drop-in replacement for ``cv2.distanceTransform(mask, DIST_L2, DIST_MASK_PRECISE)``
    where ``mask`` is built with edge pixels = 0 and background = 1 (i.e. distance
    is measured to the *edge* pixels of ``edges_map``).

    Args:
        edges_map: (..., H, W) tensor. Values > 0 are treated as edges
            (distance 0). Leading dims are a batch of images of one size:
            their rows join a single launch per pass, each computed exactly
            as for one image.
        squared: Return squared Euclidean distances (skipping the final
            ``sqrt``) instead of distances.

    Returns:
        (..., H, W) float32 tensor of Euclidean (or squared) distances to the
        nearest edge, on the same device as ``edges_map``.
    """
    assert edges_map.is_cuda, "Triton EDT requires a CUDA tensor"
    H, W = edges_map.shape[-2:]

    # Seed: 0 at edge pixels, LARGE elsewhere. LARGE is a finite upper bound on
    # the squared 2D distance, so the FH arithmetic stays in-range and parabolas
    # rooted at non-edge pixels are dominated wherever any edge exists.
    LARGE = float(H * H + W * W)
    # Python scalars: a device scalar built from a float is a synchronising copy.
    f = torch.where(edges_map > 0, 0.0, LARGE).to(torch.float32).contiguous()
    lead = f.shape[:-2]
    f = f.view(-1, H, W)
    B = f.shape[0]

    # Pass 1: 1D EDT along rows → squared horizontal distances. On binary
    # seeds the lower envelope picks the nearest edge (ties between two
    # edges give the same value; a row without one gives LARGE), so a scan
    # gives the FH pass's values, while its arithmetic stays exact (below
    # 2^24, as every image EPO handles).
    g = torch.empty_like(f)
    if LARGE + max(H, W) ** 2 < 2**24:
        _edt_rows_binary_kernel[(B * H,)](
            f, g, W, LARGE, BLOCK=triton.next_power_of_2(W),
            num_warps=max(1, min(16, triton.next_power_of_2(W) // 128)),
        )  # fmt: skip
    else:
        _edt_1d_sq_triton(f, g, B * H, W, 1, W, 0, 1, large=LARGE)

    # Pass 2: 1D EDT along columns, read in place (stride W): no transpose.
    _edt_1d_sq_triton(g, f, B * W, H, W, H * W, 1, W, large=LARGE)

    out = f if squared else torch.sqrt(f)
    return out.view(*lead, H, W)
