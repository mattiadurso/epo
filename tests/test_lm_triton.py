"""Triton LM kernels vs the PyTorch reference path (needs a GPU).

``triton_dev.lm_helpers.system`` fuses the residual, the analytic Jacobian and the
per-row Gauss-Newton reduction into two kernels. They must produce the same
normal equations as ``lm_helpers.residuals.lm_row_blocks``, which is itself
gated against autograd in float64 by ``test_lm_jacobian.py``.

The comparison runs with ``float32_matmul_precision("highest")``: EPO turns
TF32 matmuls on, which would put ~1e-4 relative error on any matmul in the
reference chain, larger than the gap being tested.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_lm_jacobian import ASPECT, CLAMP, DELTA, MIN_DEPTH, _make_problem, _sparse_kw

from epo.lm_helpers import N_CAM_LOCAL, lm_row_blocks, lm_system
from epo.lm_helpers.system import _row_aspect, _row_inputs, _triton_row_args
from epo.triton_dev.lm_helpers.system.blocks import lm_rows_blocks_triton
from epo.triton_dev.lm_helpers.system.cost import lm_rows_cost_triton

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernels need a GPU"
)


@pytest.fixture(autouse=True)
def _full_fp32_matmul():
    """Compare in full fp32 (see the module docstring), then restore."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(prev)


def _cuda_problem(seed=11, n_img=4, n_pts=1024, canvas=64, **kw):
    """The float64 CPU problem of ``test_lm_jacobian`` as float32 on the GPU."""
    base, geo, rows, num_pairs = _make_problem(
        seed=seed, n_img=n_img, n_pts=n_pts, canvas=canvas, per_pixel=True, **kw
    )

    def to_cuda(x):
        if x.dtype == torch.float64:
            x = x.float()
        return x.cuda().contiguous()

    base = {k: to_cuda(v) for k, v in base.items()}
    geo = {k: to_cuda(v) for k, v in geo.items()}
    rows = {k: to_cuda(v) if torch.is_tensor(v) else v for k, v in rows.items()}
    return base, geo, rows, num_pairs


def _aspect_kw(geo, rows, M):
    """Per-row ``asp_s`` / ``asp_t`` of the first ``M`` rows."""
    return dict(
        zip(("asp_s", "asp_t"), _row_aspect(geo, rows, slice(0, M)), strict=True)
    )


def _reference_blocks(base, geo, rows, M):
    from epo.lm_helpers import quat_to_rotmat

    R = quat_to_rotmat(base["q"])
    return lm_row_blocks(
        *_row_inputs(base, geo, rows, slice(0, M), R, base["t"]),
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH, need_land=True,
        **_aspect_kw(geo, rows, M),
    )  # fmt: skip


@pytest.mark.parametrize("aspect", [None, ASPECT])
def test_kernels_match_reference_rows(aspect):
    """Per-row cost, validity count, block and gradient match the torch path,
    with square and with anisotropic pixels (``f_y = f aspect``).

    The per-edge depth terms are written into the landmark storage rather
    than returned, so they are covered by ``test_system_matches_reference``.
    """
    base, geo, rows, _ = _cuda_problem(aspect=aspect)
    M = rows["src"].shape[0]
    from epo.lm_helpers import quat_to_rotmat

    c_ref, nv_ref, Hb_ref, gb_ref, _, _, _ = _reference_blocks(base, geo, rows, M)
    args = _triton_row_args(
        base, geo, rows, slice(0, M), quat_to_rotmat(base["q"]), base["t"]
    )
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    kw.update(_aspect_kw(geo, rows, M))
    cost, cnt = lm_rows_cost_triton(*args, **kw)
    assert torch.equal(cnt.long(), nv_ref), "validity masks differ"
    inv_n = 1.0 / cnt.clamp(min=1).float()
    Hb, gb = lm_rows_blocks_triton(*args, inv_n, **kw)
    assert torch.allclose(cost, c_ref, rtol=1e-5, atol=1e-6)
    # The kernel reduces the camera columns only (the depth goes to ``land``).
    Hb_ref, gb_ref = Hb_ref[:, :N_CAM_LOCAL, :N_CAM_LOCAL], gb_ref[:, :N_CAM_LOCAL]
    assert (Hb - Hb_ref).abs().max() < 1e-4 * Hb_ref.abs().max()
    assert (gb - gb_ref).abs().max() < 1e-4 * gb_ref.abs().max()


def test_system_matches_reference():
    """The assembled system and landmark terms match through ``lm_system``."""
    base, geo, rows, num_pairs = _cuda_problem(seed=12)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {
        "clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH,
        "need_jac": True,
    }  # fmt: skip
    c0, H0, g0, l0 = lm_system(base, geo, rows, n_c, num_pairs, backend="torch", **kw)
    c1, H1, g1, l1 = lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)
    assert abs(float(c1 - c0)) < 1e-5 * abs(float(c0))
    assert (H1 - H0).abs().max() < 1e-4 * H0.abs().max()
    assert (g1 - g0).abs().max() < 1e-4 * g0.abs().max()
    for k in ("h", "g", "V"):
        assert (l1[k] - l0[k]).abs().max() < 1e-4 * l0[k].abs().max(), k


def test_distorted_system_matches_float64_reference():
    """With radial distortion the kernels match the float64 torch system.

    The source focal / k1 columns sum terms that cancel; in float32 both the
    torch chain and the kernels carry ~0.5% error on those entries (the
    kernels slightly less), so the reference is float64 and the tolerance on
    the four intrinsics rows/columns is float32-sized.
    """
    base, geo, rows, num_pairs = _cuda_problem(seed=12)
    base["k1"] = torch.tensor((0.08, -0.05), device="cuda")
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    kw = {
        "clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH,
        "need_jac": True,
    }  # fmt: skip
    b64 = {k: v.double() for k, v in base.items()}
    g64 = {k: v.double() if v.dtype == torch.float32 else v for k, v in geo.items()}
    c0, H0, g0, l0 = lm_system(b64, g64, rows, n_c, num_pairs, backend="torch", **kw)
    c1, H1, g1, l1 = lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)
    assert abs(float(c1 - c0)) < 1e-5 * abs(float(c0))
    pose = slice(0, 6 * N)
    # float32 against float64: ~1e-4 relative rounding on the sums.
    assert (H1 - H0)[pose, pose].abs().max() < 1e-3 * H0.abs().max()
    assert (g1 - g0)[pose].abs().max() < 1e-3 * g0.abs().max()
    assert (H1 - H0).abs().max() < 1e-2 * H0.abs().max()
    assert (g1 - g0).abs().max() < 2e-2 * g0.abs().max()
    # Per-edge terms: a few edges may sit on a DT cell boundary (see
    # test_landmarks_match_reference_sparse), so count the entries that differ.
    for k, tol in (("h", 1e-4), ("g", 1e-3), ("V", 1e-2)):
        bad = (l1[k] - l0[k]).abs() > tol * l0[k].abs().max()
        assert bad.float().mean() < 1e-3, k


@pytest.mark.parametrize("k1", [(0.08, -0.05), (0.06, 0.0)])
def test_k2_system_matches_float64_reference(k1):
    """A fixed second radial term: kernels vs the float64 torch system, with
    the tolerances of :func:`test_distorted_system_matches_float64_reference`."""
    base, geo, rows, num_pairs = _cuda_problem(seed=12)
    base["k1"] = torch.tensor(k1, device="cuda")
    base["k2"] = torch.tensor((-0.08, 0.05), device="cuda")
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    kw = {
        "clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH,
        "need_jac": True,
    }  # fmt: skip
    b64 = {k: v.double() for k, v in base.items()}
    g64 = {k: v.double() if v.dtype == torch.float32 else v for k, v in geo.items()}
    c0, H0, g0, l0 = lm_system(b64, g64, rows, n_c, num_pairs, backend="torch", **kw)
    c1, H1, g1, l1 = lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)
    assert abs(float(c1 - c0)) < 1e-5 * abs(float(c0))
    pose = slice(0, 6 * N)
    assert (H1 - H0)[pose, pose].abs().max() < 1e-3 * H0.abs().max()
    assert (g1 - g0)[pose].abs().max() < 1e-3 * g0.abs().max()
    assert (H1 - H0).abs().max() < 1e-2 * H0.abs().max()
    assert (g1 - g0).abs().max() < 2e-2 * g0.abs().max()
    for k, tol in (("h", 1e-4), ("g", 1e-3), ("V", 1e-2)):
        bad = (l1[k] - l0[k]).abs() > tol * l0[k].abs().max()
        assert bad.float().mean() < 1e-3, k


@pytest.mark.parametrize("k2", [None, (-0.06, 0.04)])
def test_extended_system_matches_float64_reference(k2):
    """Extended layout (k2 and principal-point columns): kernels vs the
    float64 torch system, with the tolerances of
    :func:`test_distorted_system_matches_float64_reference`."""
    base, geo, rows, num_pairs = _cuda_problem(seed=12, rows_kw={"ext": True})
    base["k1"] = torch.tensor((0.08, -0.05), device="cuda")
    if k2 is not None:
        base["k2"] = torch.tensor(k2, device="cuda")
    base["c"] = geo["k_params"][:, 1:3] + torch.tensor(
        [[0.7, -0.4], [-0.3, 0.5]], device="cuda"
    )
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    kw = {
        "clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH,
        "need_jac": True,
    }  # fmt: skip
    b64 = {k: v.double() for k, v in base.items()}
    g64 = {k: v.double() if v.dtype == torch.float32 else v for k, v in geo.items()}
    c0, H0, g0, l0 = lm_system(b64, g64, rows, n_c, num_pairs, backend="torch", **kw)
    c1, H1, g1, l1 = lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)
    assert abs(float(c1 - c0)) < 1e-5 * abs(float(c0))
    pose = slice(0, 6 * N)
    assert (H1 - H0)[pose, pose].abs().max() < 1e-3 * H0.abs().max()
    assert (g1 - g0)[pose].abs().max() < 1e-3 * g0.abs().max()
    assert (H1 - H0).abs().max() < 1e-2 * H0.abs().max()
    assert (g1 - g0).abs().max() < 2e-2 * g0.abs().max()
    ext = slice(6 * N + 2 * C, n_c)  # k2, cx, cy blocks
    assert H0[ext, ext].abs().max() > 0, "degenerate: no extended columns"
    for k, tol in (("h", 1e-4), ("g", 1e-3), ("V", 1e-2)):
        bad = (l1[k] - l0[k]).abs() > tol * l0[k].abs().max()
        assert bad.float().mean() < 1e-3, k


@pytest.mark.parametrize("layout", ["pinhole", "k1", "k2", "ext"])
def test_aspect_system_matches_float64_reference(layout):
    """Anisotropic pixels (``f_y = f aspect``): kernels vs the float64 torch
    system for every layout, with the tolerances of
    :func:`test_distorted_system_matches_float64_reference`; the aspect must
    reach the kernels' cost."""
    ext = layout == "ext"
    base, geo, rows, num_pairs = _cuda_problem(
        seed=12, aspect=ASPECT, rows_kw={"ext": ext}
    )
    if layout != "pinhole":
        base["k1"] = torch.tensor((0.08, -0.05), device="cuda")
    if layout in ("k2", "ext"):
        base["k2"] = torch.tensor((-0.06, 0.04), device="cuda")
    if ext:
        base["c"] = geo["k_params"][:, 1:3] + torch.tensor(
            [[0.7, -0.4], [-0.3, 0.5]], device="cuda"
        )
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    kw = {
        "clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH,
        "need_jac": True,
    }  # fmt: skip
    b64 = {k: v.double() for k, v in base.items()}
    g64 = {k: v.double() if v.dtype == torch.float32 else v for k, v in geo.items()}
    c0, H0, g0, l0 = lm_system(b64, g64, rows, n_c, num_pairs, backend="torch", **kw)
    c1, H1, g1, l1 = lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)
    assert abs(float(c1 - c0)) < 1e-5 * abs(float(c0))
    pose = slice(0, 6 * N)
    assert (H1 - H0)[pose, pose].abs().max() < 1e-3 * H0.abs().max()
    assert (g1 - g0)[pose].abs().max() < 1e-3 * g0.abs().max()
    assert (H1 - H0).abs().max() < 1e-2 * H0.abs().max()
    assert (g1 - g0).abs().max() < 2e-2 * g0.abs().max()
    for k, tol in (("h", 1e-4), ("g", 1e-3), ("V", 1e-2)):
        bad = (l1[k] - l0[k]).abs() > tol * l0[k].abs().max()
        assert bad.float().mean() < 1e-3, k
    # Each intrinsic against its own scale: the bounds above are relative to
    # the pose-dominated maximum and would let a wrong f_y in one column pass.
    for j, name in enumerate(("alpha", "k1", "k2", "cx", "cy")):
        sl = slice(6 * N + j * C, 6 * N + (j + 1) * C)
        if H0[sl].abs().max() == 0:  # not in this layout
            continue
        assert (H1 - H0)[sl].abs().max() < 2e-3 * H0[sl].abs().max(), name
        assert (g1 - g0)[sl].abs().max() < 2e-3 * g0[sl].abs().max(), name
    square = {k: v for k, v in geo.items() if k != "aspect"}
    kw["need_jac"] = False
    c_sq = lm_system(base, square, rows, n_c, num_pairs, backend="triton", **kw)[0]
    assert abs(float(c_sq - c1)) > 1e-3 * abs(float(c1)), "aspect unused"


def test_landmarks_match_reference_sparse():
    """Landmark terms on a sparse viewgraph with frozen and depth-less images.

    Uneven row counts put every image's ``V`` rows at a different offset: a
    wrong offset mismatches 0.6% (``vown``) to 41% (``vdst``) of the entries.
    A few entries may still differ legitimately: an edge whose fp32 ``u``
    rounds across a cell boundary of the (non-smooth, random) distance field
    flips its bilinear gradient; seed 12 has one such edge (6e-6 of ``V``).
    """
    kw = {"n_img": 40, "p_pair": 0.25, "rows_kw": _sparse_kw(40)}
    base, geo, rows, num_pairs = _cuda_problem(seed=12, **kw)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    l0 = lm_system(base, geo, rows, n_c, num_pairs, backend="torch", **kw)[3]
    l1 = lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)[3]
    for k in ("h", "g", "V"):
        bad = (l1[k] - l0[k]).abs() > 1e-4 * l0[k].abs().max()
        assert bad.float().mean() < 1e-4, k


@pytest.mark.parametrize("ext", [False, True])
def test_landmarks_need_no_zero_fill(monkeypatch, ext):
    """The Triton pass leaves ``V`` uninitialised but for its padding rows.

    Every ``torch.empty`` buffer is pre-filled with NaN, so a ``V`` row (or a
    partial block) that the kernels do not overwrite would show up against
    the fully zero-filled storage.
    """
    from epo.lm_helpers import system

    kw = {"n_img": 40, "p_pair": 0.25, "rows_kw": _sparse_kw(40) | {"ext": ext}}
    base, geo, rows, num_pairs = _cuda_problem(seed=12, **kw)
    if ext:  # distorted, principal point moved (as test_lm_jacobian._extended)
        base["k1"] = torch.tensor([0.08, -0.05], device="cuda")
        base["k2"] = torch.tensor([-0.06, 0.04], device="cuda")
        shift = torch.tensor([[0.7, -0.4], [-0.3, 0.5]], device="cuda")
        base["c"] = geo["k_params"][:, 1:3] + shift
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    assert rows["land_pad"].numel() > 0, "no padding rows: the test needs some"
    new = system._new_landmarks
    with monkeypatch.context() as m:
        m.setattr(system, "_new_landmarks", lambda *a, **k: new(*a[:6], **k))
        ref = lm_system(base, geo, rows, n_c, num_pairs, **kw)
    empty = torch.empty

    def nan_empty(*a, **k):
        x = empty(*a, **k)
        return x.fill_(float("nan")) if x.is_floating_point() else x

    with monkeypatch.context() as m:
        m.setattr(torch, "empty", nan_empty)
        out = lm_system(base, geo, rows, n_c, num_pairs, **kw)
    for a, b in zip(out[:3], ref[:3], strict=True):
        assert torch.equal(a, b)
    for k in ("h", "g", "V"):
        assert torch.equal(out[3][k].view(torch.int32), ref[3][k].view(torch.int32)), k


@pytest.mark.parametrize("ext", [False, True])
def test_live_bound_skips_bitwise(monkeypatch, ext):
    """``geo["live"]``: the passes skip each image's edge blocks past its last
    valid edge, and the cost, system, landmark terms and Schur step stay the
    same bit for bit. Every ``torch.empty`` buffer is NaN-filled, so a
    skipped block that does not store its zeros shows."""
    from epo.lm_helpers.solve import solve_schur

    kw = {"n_img": 40, "p_pair": 0.25, "rows_kw": _sparse_kw(40) | {"ext": ext}}
    base, geo, rows, num_pairs = _cuda_problem(seed=12, n_pts=2048, **kw)
    if ext:  # distorted, principal point moved (as test_lm_jacobian._extended)
        base["k1"] = torch.tensor([0.08, -0.05], device="cuda")
        base["k2"] = torch.tensor([-0.06, 0.04], device="cuda")
        shift = torch.tensor([[0.7, -0.4], [-0.3, 0.5]], device="cuda")
        base["c"] = geo["k_params"][:, 1:3] + shift
    N, P = geo["pad"].shape
    gen = torch.Generator(device="cpu").manual_seed(3)
    cut = torch.randint(0, P + 1, (N,), generator=gen).cuda()
    cut[:2] = torch.tensor([0, P], device="cuda")
    pad = geo["pad"] & (torch.arange(P, device="cuda") < cut[:, None])
    pos = torch.arange(1, P + 1, device="cuda", dtype=torch.int32)
    live = (pad * pos).amax(1)
    assert (live < P - 256).sum() > N // 2, "too few blocks to skip"
    geo = {**geo, "pad": pad}
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    active = torch.ones(n_c, dtype=torch.bool, device="cuda")

    def run(g):
        cost, H, grad, land = lm_system(base, g, rows, n_c, num_pairs, **kw)
        c_only = lm_system(base, g, rows, n_c, num_pairs, need_jac=False, **kw)[0]
        step = solve_schur(H, grad, land, 1e-2, active)
        return cost, c_only, H, grad, land["h"], land["g"], land["V"], *step

    ref = run(geo)
    empty = torch.empty

    def nan_empty(*a, **k):
        x = empty(*a, **k)
        return x.fill_(float("nan")) if x.is_floating_point() else x

    with monkeypatch.context() as m:
        m.setattr(torch, "empty", nan_empty)
        out = run({**geo, "live": live})
    for a, b in zip(out, ref, strict=True):
        assert torch.equal(a, b)


def test_cost_only_matches_full_pass():
    """The cost kernel agrees with the cost the Jacobian pass reports."""
    base, geo, rows, num_pairs = _cuda_problem(seed=13)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    c_cost = lm_system(base, geo, rows, n_c, num_pairs, need_jac=False, **kw)[0]
    c_jac = lm_system(base, geo, rows, n_c, num_pairs, need_jac=True, **kw)[0]
    assert abs(float(c_cost - c_jac)) < 1e-6 * abs(float(c_jac))


def test_cost_only_reproduces_pass_costs_bitwise():
    """A cost-only pass gives every Jacobian pass's cost bit for bit, with or
    without the landmark terms (whose passes walk landmark groups, not
    ``chunk_rows`` chunks): all of them score the rows in one batch.
    ``EPOLM``'s lazy Jacobian (``_pass_cost``) takes the cost of a pass it
    skips from there.
    """
    kw = {"n_img": 40, "p_pair": 0.5, "rows_kw": _sparse_kw(40)}
    base, geo, rows, num_pairs = _cuda_problem(seed=12, **kw)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    kw["chunk_rows"] = 64  # many chunks, unlike the landmark groups
    assert len(rows["groups"]) > 1 and rows["src"].shape[0] > 2 * 64
    args = (base, geo, rows, n_c, num_pairs)
    cost = lm_system(*args, need_jac=False, **kw)[0]
    assert torch.equal(lm_system(*args, **kw)[0], cost)
    assert torch.equal(lm_system(*args, landmarks=False, **kw)[0], cost)


def test_jacobian_pass_reuses_probe_row_costs(monkeypatch):
    """A Jacobian pass takes the probe's row costs (``row_cost``) without
    scoring the rows again, and gives the same cost and system bit for bit,
    with or without the landmark terms.
    """
    from epo.lm_helpers import system

    kw = {"n_img": 40, "p_pair": 0.5, "rows_kw": _sparse_kw(40)}
    base, geo, rows, num_pairs = _cuda_problem(seed=12, **kw)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    kw["chunk_rows"] = 64
    args = (base, geo, rows, n_c, num_pairs)
    probe = {}
    lm_system(*args, need_jac=False, row_cost=probe, **kw)
    calls, score = [], system.lm_rows_cost_triton
    monkeypatch.setattr(
        system, "lm_rows_cost_triton", lambda *a, **k: calls.append(1) or score(*a, **k)
    )
    for land in (False, True):
        ref = lm_system(*args, landmarks=land, **kw)
        assert calls.pop() and not calls  # one launch for all rows
        out = lm_system(*args, landmarks=land, row_cost=probe, **kw)
        assert not calls
        for a, b in zip(out[:3], ref[:3], strict=True):
            assert torch.equal(a, b)


def test_replayed_cost_pass_is_the_eager_one():
    """The cost-only pass replayed from a CUDA graph (``lm_helpers.graph``)
    gives the eager pass's cost and row costs bit for bit, on new inputs
    every call (``EPOLM`` replays its line-search probes this way).
    """
    from epo.lm_helpers.graph import ReplayGraph

    kw = {"n_img": 40, "p_pair": 0.5, "rows_kw": _sparse_kw(40)}
    base, geo, rows, num_pairs = _cuda_problem(seed=12, **kw)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    kw["chunk_rows"] = 64
    keys = sorted(base)

    def fn(*xs):
        rc, p = {}, dict(zip(keys, xs, strict=True))
        cost = lm_system(
            p, geo, rows, n_c, num_pairs, need_jac=False, row_cost=rc, **kw
        )
        return cost[0], rc["c"], rc["cnt"]

    graph = ReplayGraph(fn, [base[k] for k in keys])
    gen = torch.Generator(device="cuda").manual_seed(0)
    for _ in range(3):
        p = [base[k] + 1e-3 * torch.randn(base[k].shape, device="cuda", generator=gen)
             for k in keys]  # fmt: skip
        for a, b in zip(graph(*p), fn(*p), strict=True):
            assert torch.equal(a, b)


def test_system_and_solve_are_deterministic():
    """Repeated passes give bit-identical systems, landmarks and LM steps.

    LM's accept / stop decisions turn last-bit differences into different
    trajectories, so nothing on the Triton path may sum with float atomics.
    """
    from epo.lm_helpers.solve import solve_schur

    kw = {"n_img": 40, "p_pair": 0.5, "rows_kw": _sparse_kw(40)}
    base, geo, rows, num_pairs = _cuda_problem(seed=12, n_pts=4096, **kw)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    active = torch.ones(n_c, dtype=torch.bool, device="cuda")
    ref = None
    for _ in range(5):
        cost, H, g, land = lm_system(base, geo, rows, n_c, num_pairs, **kw)
        c_only = lm_system(base, geo, rows, n_c, num_pairs, need_jac=False, **kw)[0]
        dc, dl = solve_schur(H, g, land, 1e-2, active)
        out = (cost, c_only, H, g, land["h"], land["g"], land["V"], dc, dl)
        ref = out if ref is None else ref
        assert all(torch.equal(a, b) for a, b in zip(out, ref, strict=False))


if __name__ == "__main__":
    test_kernels_match_reference_rows(None)
    test_kernels_match_reference_rows(ASPECT)
    test_system_matches_reference()
    test_distorted_system_matches_float64_reference()
    test_landmarks_match_reference_sparse()
    test_cost_only_matches_full_pass()
    test_system_and_solve_are_deterministic()
    print("ok")


def _one_row(xy, depth, a, k, alpha, k1, k2, R_ts, t_ts, n):
    """The block kernel on the pair of images 0 and 1, extended layout, over the edges ``xy`` of image 0 (image 1
    has none): ``(H (22, 22), g (22,))`` of the row 0 -> 1 and the depth terms ``{"h", "g" (P,), "V" (rows, P)}``.

    Both images share the camera ``k`` (``[f, cx, cy]``), ``alpha``, ``k1`` and ``k2`` (``None``: one radial term);
    the target is 580 x 1024 with a smooth distance field; ``n`` is the row's count of valid edges.
    """
    from epo.lm_helpers import system

    P, hw = len(xy), (580, 1024)
    _, _, rows, _ = _cuda_problem(seed=1, n_img=2, n_pts=8, rows_kw={"ext": True})
    m, fwd = rows["src"].shape[0], (rows["src"] == 0)[:, None]

    def f32(v):
        return torch.tensor(v, dtype=torch.float32, device="cuda")

    edges, dep = torch.zeros(2, P, 2, device="cuda"), torch.ones(2, P, device="cuda")
    aa, pad = torch.zeros(2, P, device="cuda"), torch.zeros(2, P, dtype=torch.bool)
    edges[0], dep[0], aa[0], pad[0] = f32(xy), f32(depth), f32(a), True
    yy, xx = torch.meshgrid(torch.arange(hw[0]), torch.arange(hw[1]), indexing="ij")
    dt = (2.0 + torch.sin(xx / 37.0) + torch.cos(yy / 23.0)).float().cuda()
    one, cam = torch.ones(m, device="cuda"), f32([k]).expand(m, 3)
    kw = {"k1_s": k1 * one, "k1_t": k1 * one, "ext": True, "min_depth": 1e-3}
    if k2 is not None:
        kw.update(k2_s=k2 * one, k2_t=k2 * one)
    land = system._new_landmarks(rows, 2, P, 6 * 2 + 5, "cuda", torch.float32)
    H, g = lm_rows_blocks_triton(
        edges, dep, aa, pad.cuda(), rows["src"], rows["tgt"], cam, alpha * one,
        cam, alpha * one,
        torch.where(fwd[..., None], f32(R_ts).view(1, 3, 3), torch.eye(3).cuda()),
        torch.where(fwd, f32([t_ts]), torch.zeros(1, 3).cuda()),
        torch.tensor([hw] * m, dtype=torch.int32, device="cuda"),
        dt.expand(2, 1, *hw).contiguous(), one / n, land=land, vdst=rows["vdst"], **kw,
    )  # fmt: skip
    row = int(torch.nonzero(fwd[:, 0])[0])
    return H[row], g[row], {"h": land["h"][0], "g": land["g"][0], "V": land["V"]}


# Ordinary edges of image 0 that land inside image 1 under ``QUARTER_TURN``, after one on its principal plane.
QUARTER_TURN = (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0)
ON_PLANE = [(512.0, 300.0)] + [(60.0 + 20 * i, 250.0 + 9 * i) for i in range(8)]


@pytest.mark.parametrize("k2", [None, -4e-4])
def test_an_edge_on_the_targets_principal_plane_adds_nothing(k2):
    """An edge 1e-12 in front of the target camera's centre plane projects to 1e12: it is invalid, and its
    Jacobian terms are infinite (``f r^4`` for k2; with a k2, the distortion scale itself). Masks multiplied, so
    ``inf * 0`` put NaN in the row's block, and from there in every damping term of the solve. The row must be
    what it is without that edge.
    """
    cam = dict(k=(300.0, 512.0, 290.0), alpha=0.0, k1=0.0, k2=k2)
    row = dict(R_ts=QUARTER_TURN, t_ts=(0.0, 0.0, 1e-12), n=8)
    H, g, land = _one_row(ON_PLANE, [1.0] * 9, [0.0] * 9, **row, **cam)
    H0, g0, land0 = _one_row(ON_PLANE[1:], [1.0] * 8, [0.0] * 8, **row, **cam)
    assert H0.abs().max() > 0 and land0["h"].abs().max() > 0, "no valid edge"
    assert (H - H0).abs().max() <= 1e-5 * H0.abs().max()
    assert (g - g0).abs().max() <= 1e-5 * g0.abs().max()
    for key in ("h", "g", "V"):
        assert torch.equal(land[key][..., 1:], land0[key]), key
        assert not land[key][..., 0].any(), key


def test_the_edge_that_showed_it_leaves_a_finite_block():
    """Replica office0, 150 images, row 35 -> 118, edge 8682, as the kernel was given it (float32 bits): the
    kernel's fused arithmetic puts it 4.7e-10 in front of the target's centre plane, ``r^2 = 7.4e18``, and the
    target k2 column ``f r^4 (g . p)`` was ``inf * 0``. The edge is invalid: it adds nothing.
    """
    R_ts = [
        "0x1.0f7b5p-2", "0x1.fc7f44p-3", "-0x1.dd07c4p-1", "-0x1.9f9c94p-4",
        "0x1.efaa4ep-1", "0x1.d53aa4p-3", "0x1.eaeffap-1", "0x1.14d828p-5",
        "0x1.209e5p-2",
    ]  # fmt: skip
    t_ts = ["-0x1.89c368p-4", "-0x1.aee744p-4", "0x1.765fp-8"]
    k = ["0x1.fbcf1p+8", "0x1.ff5a32p+8", "0x1.221668p+8"]
    hexf = float.fromhex
    H, g, land = _one_row(
        [(351.0, 496.0)], [hexf("0x1.1f601cp+0")], [hexf("-0x1.88c91cp-7")],
        [hexf(v) for v in k], hexf("0x1.dbfadcp-8"), hexf("-0x1.5123e8p-16"),
        hexf("-0x1.a9f854p-12"), [hexf(v) for v in R_ts], [hexf(v) for v in t_ts], 1,
    )  # fmt: skip
    assert not H.any() and not g.any()
    assert not any(land[key].any() for key in ("h", "g", "V"))


@pytest.mark.parametrize("ext", [False, True])
def test_base_layout_radial_fold_lane_stays_finite(ext):
    """An invalid edge hitting ``1 + k1 * r_d^2 == 0`` (e.g. ``x_d=2, k1=-0.25``)
    produces non-finite intermediate terms; ``0 * NaN`` must not poison the
    normal equations in either the base or extended layout.
    """
    from epo.lm_helpers import build_rows

    dev = "cuda"
    params = {
        "q": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, device=dev),
        "t": torch.zeros(2, 3, device=dev),
        "a": torch.zeros(2, 2, device=dev),
        "alpha": torch.zeros(2, device=dev),
        "k1": torch.tensor([-0.25, 0.0], device=dev),
    }
    geo = {
        "k_params": torch.tensor([[2.0, 1.0, 1.0]] * 2, device=dev),
        "edges": torch.tensor([[[5.0, 1.0], [1.5, 1.0]]] * 2, device=dev),
        "depth": torch.ones(2, 2, device=dev),
        "pad": torch.ones(2, 2, dtype=torch.bool, device=dev),
        "hw": torch.tensor([[8, 8]] * 2, dtype=torch.int32, device=dev),
        "dt_fields": torch.arange(8.0, device=dev).expand(2, 1, 8, 8).contiguous(),
    }
    rows = build_rows(torch.tensor([[0, 1, 0, 1]], device=dev), 2, 2, dev, ext=ext)
    c_ref, H_ref, g_ref, l_ref = lm_system(params, geo, rows, 22, 1, backend="torch")
    c_tri, H_tri, g_tri, l_tri = lm_system(params, geo, rows, 22, 1, backend="triton")
    assert torch.isfinite(c_tri) and torch.allclose(c_tri, c_ref, atol=1e-5)
    assert torch.isfinite(H_tri).all() and torch.isfinite(g_tri).all()
    assert torch.isfinite(l_tri["h"]).all() and torch.isfinite(l_tri["g"]).all()
    assert torch.allclose(H_tri, H_ref, atol=1e-4)
    assert torch.allclose(g_tri, g_ref, atol=1e-4)


def test_simple_pinhole_omits_k1_from_lm_params():
    """``SIMPLE_PINHOLE`` omits ``k1`` so ``HAS_K1=False`` in the Triton kernel."""
    from types import SimpleNamespace

    from epo.epolm import EPOLM, _camera_model_specs

    lm = object.__new__(EPOLM)
    lm._n_cam = 1
    lm.intr_optim = {}
    lm.grad_k = True
    lm.intrinsics = SimpleNamespace(
        k_params=torch.tensor([[64.0, 31.5, 31.5]]),
        params=torch.zeros(1, 1),
        image_to_tensor_idx={},
        update_all_matrices=lambda: None,
    )
    lm._camera_geometry = lambda: (
        torch.ones(1),
        torch.ones(1),
        torch.tensor([64.0]),
        torch.tensor([64.0]),
    )
    lm._camera_crop_geometry = lambda: None
    lm.lm_params = {"alpha": torch.zeros(1)}
    specs = {"f": None, "cx": None, "cy": None, "k1": None, "k2": None}

    lm._set_intrinsics(_camera_model_specs("SIMPLE_PINHOLE", specs))
    assert "k1" not in lm.lm_params and "k2" not in lm.lm_params

    lm._set_intrinsics(_camera_model_specs("SIMPLE_RADIAL", specs))
    assert "k1" in lm.lm_params and "k2" not in lm.lm_params
