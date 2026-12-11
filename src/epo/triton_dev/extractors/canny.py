"""Canny hysteresis by raster sweeps.

Used by :class:`extractors.canny.CannyEdgeDetector` on CUDA; the same map as
kornia's iterative hysteresis (``tests/test_canny_hysteresis.py``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------------------
# Canny hysteresis by raster sweeps
# ---------------------------------------------------------------------------
#
# The hysteresis result is a least fixed point: the strong pixels plus every
# weak pixel 8-connected to one through weak pixels. Promotion is monotone,
# so any order of promotions that runs until nothing changes reaches that
# same set. A down sweep and an up sweep take each row in turn: a weak pixel
# is promoted when the (already swept) previous row has a strong pixel among
# its three upper / lower neighbours, or when its run of weak / strong pixels
# along the row holds a promoted one (a segmented scan). A chain along the
# sweep direction is done in one pass; the passes repeat until one changes
# nothing, which every 8-neighbourhood test then passes.


@triton.jit
def _bool_link(a1, b1, a2, b2):
    """Compose ``f -> a1 | (b1 & f)`` with ``f -> a2 | (b2 & f)``."""
    return a2 | (b2 & a1), b2 & b1


@triton.jit
def _hysteresis_sweep_kernel(
    S_ptr, Wk_ptr, flag_ptr, H, W, DOWN: tl.constexpr, BLOCK: tl.constexpr
):
    """One image per program, its rows in sweep order (int8 maps: ``S``
    strong, updated in place; ``Wk`` weak). Sets ``flag`` if any pixel was
    promoted.
    """
    base = tl.program_id(0).to(tl.int64) * H * W
    x = tl.arange(0, BLOCK)
    m = x < W
    has_l, has_r = m & (x > 0), m & (x + 1 < W)
    changed = tl.zeros([BLOCK], dtype=tl.int32)
    for i in range(H):
        r = i if DOWN else H - 1 - i
        row, weak = S_ptr + base + r * W, Wk_ptr + base + r * W
        s = tl.load(row + x, mask=m, other=0).to(tl.int32)
        w = tl.load(weak + x, mask=m, other=0).to(tl.int32)
        # The previous row of the sweep: its strong pixels above / below.
        hp = m & (i > 0)
        prev = row - W if DOWN else row + W
        p = tl.load(prev + x, mask=hp, other=0).to(tl.int32)
        p = p | tl.load(prev + x - 1, mask=hp & (x > 0), other=0).to(tl.int32)
        p = p | tl.load(prev + x + 1, mask=hp & (x + 1 < W), other=0).to(tl.int32)
        seed = s | (w & p)
        # Along the row: a run of weak / strong pixels holding a seed.
        run = s | w
        lft = tl.load(row + x - 1, mask=has_l, other=0).to(tl.int32)
        lft = lft | tl.load(weak + x - 1, mask=has_l, other=0).to(tl.int32)
        rgt = tl.load(row + x + 1, mask=has_r, other=0).to(tl.int32)
        rgt = rgt | tl.load(weak + x + 1, mask=has_r, other=0).to(tl.int32)
        fwd, _ = tl.associative_scan((seed, run & lft), 0, _bool_link)
        bwd, _ = tl.associative_scan((seed, run & rgt), 0, _bool_link, reverse=True)
        new = s | (w & (fwd | bwd))
        changed = changed | (new ^ s)
        tl.debug_barrier()  # every lane has read this row before it changes
        tl.store(row + x, new.to(tl.int8), mask=m)
        tl.debug_barrier()  # and sees it changed as the next row's previous
    tl.atomic_max(flag_ptr, tl.max(changed, 0))


def hysteresis_triton(edges: torch.Tensor) -> torch.Tensor:
    """Canny hysteresis of a CUDA ``(..., H, W)`` map with 1 (strong), 0.5
    (weak) and 0: the binary map, in ``edges``' dtype, of the strong pixels
    and the weak ones 8-connected to them (the raster sweeps above; one host
    read per down + up pass, typically three).
    """
    H, W = edges.shape[-2:]
    strong = (edges == 1).to(torch.int8).reshape(-1, H, W).contiguous()
    weak = (edges == 0.5).to(torch.int8).reshape(-1, H, W).contiguous()
    flag = torch.zeros(1, dtype=torch.int32, device=edges.device)
    block = triton.next_power_of_2(W)
    kw = {"BLOCK": block, "num_warps": max(1, min(16, block // 128))}
    with torch.cuda.device(edges.device):
        while True:
            flag.zero_()
            for down in (True, False):
                _hysteresis_sweep_kernel[(strong.shape[0],)](
                    strong, weak, flag, H, W, DOWN=down, **kw
                )
            if not int(flag):
                return strong.to(edges.dtype).view(edges.shape)
