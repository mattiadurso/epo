"""The fused mutual check (``triton_dev.lm_helpers.mutual``) vs its torch path.

Every batch of ``mutual_drop`` runs both ``_chunk_votes`` and
``_chunk_votes_fused``; their ``(bad, ok)`` must be identical, bit for bit
(a flipped vote changes the dropped edges, and with them the trajectory).
Covered: one and two radial terms, square and anisotropic pixels, plain and
oriented (binned) fields, invalid target depths.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_lm_jacobian import ASPECT, MIN_DEPTH
from test_lm_oriented import _binned
from test_lm_triton import _cuda_problem

import epo.lm_helpers.mutual as mu

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernels need a GPU"
)


def _depth_maps(geo, g):
    """Per-image 3DFM depth maps at each image's size, ~5 % NaN or negative."""
    maps = []
    for h, w in geo["hw"].tolist():
        m = 1.0 + 2.0 * torch.rand(h, w, generator=g, device="cuda")
        bad = torch.rand(h, w, generator=g, device="cuda")
        m[bad < 0.03] = torch.nan
        m[(bad >= 0.03) & (bad < 0.05)] = -1.0
        maps.append(m)
    return maps


@pytest.mark.parametrize("k2", [False, True])
@pytest.mark.parametrize("aspect", [None, ASPECT])
@pytest.mark.parametrize("bins", [None, "float32", "int16"])
def test_fused_votes_match_torch(k2, aspect, bins, monkeypatch):
    base, geo, rows, _ = _cuda_problem(seed=5, canvas=64, aspect=aspect)
    if bins:
        geo = _binned(geo, rows, packed=bins == "int16")
    g = torch.Generator(device="cuda").manual_seed(7)
    C = base["alpha"].shape[0]
    params = {**base, "k1": 0.3 * (torch.rand(C, generator=g, device="cuda") - 0.5)}
    if k2:
        params["k1"] = torch.tensor([-0.2, 0.1], device="cuda")
        params["k2"] = torch.tensor([0.15, -0.05], device="cuda")
    fused, seen = mu._chunk_votes_fused, []

    def both(*args):
        ref, new = mu._chunk_votes(*args), fused(*args)
        seen.append((ref, new))
        return new

    monkeypatch.setattr(mu, "_chunk_votes_fused", both)
    mu.mutual_drop(params, geo, rows, _depth_maps(geo, g), MIN_DEPTH, chunk=5)
    assert len(seen) > 1
    for (bad0, ok0), (bad1, ok1) in seen:
        assert torch.equal(ok0, ok1)
        assert torch.equal(bad0, bad1)
    assert (
        0
        < sum(int(b.sum()) for (b, _), _ in seen)
        < sum(int(o.sum()) for (_, o), _ in seen)
    ), "the check should pass some edges and fail others"


def test_fused_mutual_saturated_vs_empty(monkeypatch):
    """Fused kernel matches torch bit-for-bit on saturated (65534) vs empty (65535)."""
    from epo.lm_helpers.layout import DT_PACK_EMPTY_I16, DT_PACK_SAT_I16
    from epo.lm_helpers.residuals import pack_dt

    base, geo, rows, _ = _cuda_problem(seed=6, canvas=64)
    N = geo["edges"].shape[0]
    m, P = rows["src"].shape[0], geo["edges"].shape[1]
    Hc, Wc = geo["dt_fields"].shape[-2:]
    fields = torch.empty(N * 3, 1, Hc, Wc, device="cuda", dtype=torch.int16)
    fields[0::3] = pack_dt(geo["dt_fields"].square())
    fields[1::3] = DT_PACK_SAT_I16
    fields[2::3] = DT_PACK_EMPTY_I16
    bins = (
        (torch.arange(P, device="cuda") % 3).to(torch.uint8).expand(m, P).contiguous()
    )
    geo_p = {**geo, "dt_fields": fields, "dt_bins": bins, "dt_k": 3}
    g = torch.Generator(device="cuda").manual_seed(8)
    d_maps = _depth_maps(geo, g)
    fused, seen = mu._chunk_votes_fused, []

    def both(*args):
        ref, new = mu._chunk_votes(*args), fused(*args)
        seen.append((ref, new))
        return new

    monkeypatch.setattr(mu, "_chunk_votes_fused", both)
    mu.mutual_drop(base, geo_p, rows, d_maps, MIN_DEPTH, chunk=5)
    assert len(seen) > 1
    for (bad0, ok0), (bad1, ok1) in seen:
        assert torch.equal(ok0, ok1) and torch.equal(bad0, bad1)
        # Every checked lane in saturated bin 1 (edge index 1 mod 3) must fail.
        assert torch.equal(bad1[:, 1::3], ok1[:, 1::3])
