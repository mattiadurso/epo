"""Combined last-stage options: level rows x oriented fields.

``magnified_attach`` rows sample a pyramid-level field (``rows["dt_idx"]``,
``rows["lvl"]``, ``rows["hw_t"]``); with ``oriented`` every slot (image or
level) holds ``K`` fields and an edge samples ``dt_idx K + bin``. The Triton
kernels must match the torch reference with both on, and ``build_rows`` must
keep ``row_tag`` with its rows.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_lm_jacobian import CLAMP, DELTA, MIN_DEPTH

from epo.lm_helpers import lm_system
from epo.lm_helpers.rows import build_rows

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def _full_fp32_matmul():
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(prev)


def _level_problem(K, **problem_kw):
    """``_cuda_problem`` with every 3rd row moved to a level-1 field of its target."""
    from test_lm_triton import _cuda_problem

    base, geo, rows, num_pairs = _cuda_problem(**problem_kw)
    N = geo["dt_fields"].shape[0]
    Hc, Wc = geo["dt_fields"].shape[-2:]
    M = rows["src"].shape[0]
    lvl_rows = torch.arange(M, device="cuda") % 3 == 0
    pooled = torch.nn.functional.avg_pool2d(geo["dt_fields"], 2) * 0.5
    level = torch.zeros(N, 1, Hc, Wc, device="cuda")
    level[..., : Hc // 2, : Wc // 2] = pooled  # level slot n = image n at level 1
    tgt = rows["tgt"]
    rows = dict(rows)
    rows["lvl"] = lvl_rows.long()
    rows["dt_idx"] = torch.where(lvl_rows, N + tgt, tgt)
    rows["hw_t"] = torch.where(lvl_rows[:, None], geo["hw"][tgt] // 2, geo["hw"][tgt])
    fields = torch.cat([geo["dt_fields"], level])  # (2N, 1, Hc, Wc)
    g = torch.Generator(device="cpu").manual_seed(5)
    scale = 1 + 0.5 * torch.rand(2 * N, K, 1, 1, 1, generator=g).cuda() * (K > 1)
    fields_k = (fields[:, None] * scale).reshape(2 * N * K, 1, Hc, Wc).contiguous()
    P = geo["edges"].shape[1]
    bins = torch.randint(0, K, (M, P), generator=g).to(torch.uint8).cuda()
    geo = {**geo, "dt_fields": fields_k, "dt_bins": bins, "dt_k": K}
    return base, geo, rows, num_pairs


@cuda
@pytest.mark.parametrize("K", [1, 4])
def test_level_rows_with_oriented_bins_match_reference(K):
    """Triton == torch with level rows and per-edge oriented field indices."""
    base, geo, rows, num_pairs = _level_problem(K)
    n = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = dict(need_jac=True, clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)
    out_t = lm_system(base, geo, rows, n, num_pairs, backend="triton", **kw)
    out_r = lm_system(base, geo, rows, n, num_pairs, backend="torch", **kw)
    assert torch.allclose(out_t[0], out_r[0], rtol=1e-5, atol=1e-7)
    assert (out_t[1] - out_r[1]).abs().max() < 1e-4 * out_r[1].abs().max()
    assert (out_t[2] - out_r[2]).abs().max() < 1e-4 * out_r[2].abs().max()


def test_build_rows_tags_follow_their_rows():
    """``row_tag`` follows the rows through the source filter and the sort."""
    vg = torch.tensor([[0, 1, 0, 0], [1, 2, 0, 1], [2, 3, 1, 1]])
    extra = torch.tensor([[3, 0, 1, 0, 0], [0, 2, 0, 1, 1]])
    src_ok = torch.tensor([True, True, False, True])
    rows = build_rows(vg, 4, 2, "cpu", extra=extra, src_ok=src_ok)
    tag, src, tgt = rows["row_tag"], rows["src"].tolist(), rows["tgt"].tolist()
    assert src == sorted(src) and 2 not in src
    pairs = {tuple(p) for p in vg[:, :2].tolist()}
    for r, t in enumerate(tag.tolist()):
        if t < 0:
            assert (src[r], tgt[r]) in pairs or (tgt[r], src[r]) in pairs
        else:
            assert [src[r], tgt[r]] == extra[t, :2].tolist()
    assert (tag >= 0).sum() == 2 and (tag < 0).sum() == 4
    assert "row_tag" not in build_rows(vg, 4, 2, "cpu")


@cuda
def test_fast_paths_are_bitwise_with_all_options(monkeypatch):
    """With level rows and oriented bins: the one-launch
    cost-only pass gives the Jacobian passes' costs bit for bit (in
    ``chunk_rows`` chunks without the landmark terms, in the landmark groups
    with them), a Jacobian pass reusing the probe's row costs gives the same
    cost and system, and the probe replayed from a CUDA graph the eager one.
    """
    from test_lm_triton import _sparse_kw

    from epo.lm_helpers import system
    from epo.lm_helpers.graph import ReplayGraph

    kw = {"n_img": 40, "p_pair": 0.5, "rows_kw": _sparse_kw(40), "seed": 12}
    base, geo, rows, num_pairs = _level_problem(4, **kw)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    kw["chunk_rows"] = 64
    args = (base, geo, rows, n_c, num_pairs)
    probe = {}
    cost = lm_system(*args, need_jac=False, row_cost=probe, **kw)[0]
    assert torch.equal(cost, lm_system(*args, landmarks=False, **kw)[0])
    assert torch.equal(cost, lm_system(*args, **kw)[0])
    calls, score = [], system.lm_rows_cost_triton
    monkeypatch.setattr(
        system, "lm_rows_cost_triton", lambda *a, **k: calls.append(1) or score(*a, **k)
    )
    for land in (False, True):
        ref = lm_system(*args, landmarks=land, **kw)
        out = lm_system(*args, landmarks=land, row_cost=probe, **kw)
        assert len(calls) == 1  # ref's only
        calls.clear()
        for a, b in zip(out[:3], ref[:3], strict=True):
            assert torch.equal(a, b)
    keys = sorted(base)

    def fn(*xs):
        rc = {}
        c = lm_system(
            dict(zip(keys, xs, strict=False)),
            *args[1:],
            need_jac=False,
            row_cost=rc,
            **kw,
        )
        return c[0], rc["c"], rc["cnt"]

    graph = ReplayGraph(fn, [base[k] for k in keys])
    p = [base[k] * 1.001 for k in keys]
    for a, b in zip(graph(*p), fn(*p), strict=True):
        assert torch.equal(a, b)


def test_address_key_sees_replaced_not_edited_tensors():
    """A tensor added to or replaced in a dict changes the probe graph's key
    (the graph would read stale memory); an in-place edit does not (the
    replay reads it)."""
    from epo.lm_helpers.graph import address_key

    rows = {"src": torch.arange(4), "groups": [(slice(0, 4), 0, 2, True)], "n": 3}
    rows["plans"] = {}  # a cache: skipped
    key = address_key(rows)
    rows["src"][0] = 7
    rows["plans"]["H"] = torch.ones(2)
    assert address_key(rows) == key
    rows["w"] = torch.ones(4)
    assert address_key(rows) != key
    key = address_key(rows)
    rows["w"] = torch.ones(5)
    assert address_key(rows) != key
