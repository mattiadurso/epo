"""Photometric shifts: the fused Triton pass vs the torch reference (needs a GPU)."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.lm_helpers.photo import (
    PHOTOMETRIC,
    photo_shifts,
    source_profiles,
    weight_form,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernels need a GPU"
)


@pytest.mark.parametrize(("seed", "packed"), [(31, False), (32, False), (31, True)])
@pytest.mark.parametrize("weight", [None, "peak", "lin", "half", (0, 0.25)])
def test_triton_shifts_match_reference(seed, packed, weight):
    """Same lanes get a shift, and the shifts agree to float rounding on
    nearly all of them (a near-tie of the search may resolve differently).
    """
    import torch.nn.functional as F
    from test_lm_jacobian import CLAMP, MIN_DEPTH
    from test_lm_oriented import _binned
    from test_lm_tangent import _line_site
    from test_lm_triton import _cuda_problem

    base, geo, rows, _ = _cuda_problem(seed=seed, canvas=64)
    if packed:
        geo = _binned(geo, rows, K=4, packed=True)
    N, P = geo["edges"].shape[:2]
    geo["site"] = _line_site(64, 30.4, N).cuda()
    gen = torch.Generator().manual_seed(seed)
    grey = torch.rand(N, 1, 64, 64, generator=gen) * 255
    grey = F.avg_pool2d(grey, 5, stride=1, padding=2)[:, 0].cuda()  # smooth texture
    grey[..., 30:] += 60.0  # a step at the line sites
    prof, pok = source_profiles(
        grey, geo["site"], geo["edges"], geo["pad"], PHOTOMETRIC["half"]
    )
    cfg = {**PHOTOMETRIC, "weight": weight}
    ctx = {"grey": grey, "prof": prof, "pok": pok, "cfg": cfg}
    M = rows["src"].shape[0]
    out0 = torch.zeros(M, P, device="cuda")
    out1 = torch.zeros(M, P, device="cuda")
    w0 = w1 = None
    if weight:
        w0 = torch.zeros(M, P, device="cuda")
        w1 = torch.zeros(M, P, device="cuda")
    photo_shifts(base, geo, rows, ctx, CLAMP, MIN_DEPTH, 512, out0, "torch", w0)
    photo_shifts(base, geo, rows, ctx, CLAMP, MIN_DEPTH, 512, out1, "triton", w1)
    n0, n1 = int((out0 != 0).sum()), int((out1 != 0).sum())
    assert n0 > 50, "no lane got a shift"
    assert abs(n1 - n0) <= max(2, n0 // 100)
    close = ((out1 - out0).abs() < 1e-3).float().mean()
    assert close > 0.99, f"agree on {float(close):.4f} of the lanes"
    if weight:  # peak^power where used, the floor at an unmatched site, 1 elsewhere
        floor = weight_form(weight)[1]
        assert (
            bool(((w0 < 1) == (out0 != 0) | (w0 == floor)).all())
            or weight_form(weight)[0] == 0
        )
        assert (w0 == floor).any() and (w0 == 1).any()
        close = ((w1 - w0).abs() < 1e-3).float().mean()
        assert close > 0.99, f"weights agree on {float(close):.4f} of the lanes"
