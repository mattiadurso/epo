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


@pytest.mark.parametrize("ext", [False, True])
def test_scale_only_matches_full_landmarks_and_excludes_frozen(monkeypatch, ext):
    """Triton ``scale_only`` matches legacy ``V.sum(1)`` lens-scale aggregation
    (including shared cameras, ``EXT`` columns, pair weights, dead ``live``
    blocks with NaN-filled ``torch.empty``, and frozen-depth source exclusion)
    without allocating ``V``, while ``backend='torch'`` falls back to full land.
    """
    from epo.lm_helpers.scatter import scatter_add, scatter_plan

    rows_kw = {
        "ext": ext,
        "free_depth": torch.tensor([True, False, True, True, False, True]),
    }
    base, geo, rows, num_pairs = _cuda_problem(
        seed=23, n_img=6, n_pts=280, rows_kw=rows_kw
    )
    if ext:
        base["k2"] = torch.tensor((-0.04, 0.03), device="cuda")
        base["c"] = geo["k_params"][:, 1:3] + torch.tensor(
            [[0.5, -0.3], [-0.2, 0.4]], device="cuda"
        )
    N, C_cam = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C_cam
    # Non-trivial live bounds (exercises _dead_block zeroing of scale partials)
    live = torch.tensor([128, 280, 0, 200, 128, 280], device="cuda", dtype=torch.int32)
    for i, lv in enumerate(live.tolist()):
        geo["pad"][i, lv:] = False
    geo["live"] = live
    rows["w"] = torch.linspace(0.5, 1.5, rows["src"].shape[0], device="cuda")
    cams = torch.tensor([0, 1, 0, 1, 0, 1], device="cuda", dtype=torch.long)
    C = 2
    kw = {
        "clamp_max": CLAMP,
        "huber_delta": DELTA,
        "min_depth": MIN_DEPTH,
        "chunk_rows": 10,
    }

    c_full, H_full, g_full, land_full = lm_system(
        base, geo, rows, n_c, num_pairs, landmarks=True, backend="triton", **kw
    )
    onehot = torch.nn.functional.one_hot(cams, C).double()
    h_s_ref = land_full["h"].sum(1).double() @ onehot
    g_s_ref = land_full["g"].sum(1).double() @ onehot
    row_img = torch.cat(
        [idx.repeat_interleave(w) for idx, w, _ in land_full["buckets"]]
    )
    plan = scatter_plan(land_full["gidx"] * C + cams[row_img])
    V = land_full["V"]
    Hcs_ref = torch.zeros((n_c + 1) * C, device="cuda", dtype=V.dtype)
    scatter_add(Hcs_ref, plan, V.sum(1) * land_full["v_scale"])
    Hcs_ref = Hcs_ref.view(n_c + 1, C)[:n_c].double()

    # Poison torch.empty to catch any uninitialized scale partials in _dead_block.
    orig_empty = torch.empty

    def nan_empty(*size, **ekw):
        t = orig_empty(*size, **ekw)
        if t.is_floating_point():
            t.fill_(float("nan"))
        return t

    monkeypatch.setattr(torch, "empty", nan_empty)
    c_sc, H_sc, g_sc, land_sc = lm_system(
        base, geo, rows, n_c, num_pairs, landmarks=False,
        scale_only=True, scale_lens=(cams, C), backend="triton", **kw,
    )  # fmt: skip
    monkeypatch.setattr(torch, "empty", orig_empty)

    assert "V" not in land_sc and set(land_sc) == {"h_s", "g_s", "Hcs"}
    assert torch.isfinite(land_sc["h_s"]).all()
    assert torch.isfinite(land_sc["g_s"]).all()
    assert torch.isfinite(land_sc["Hcs"]).all()
    assert torch.equal(c_sc, c_full)
    assert (H_sc - H_full).abs().max() < 1e-5 * H_full.abs().max()
    assert (g_sc - g_full).abs().max() < 1e-5 * g_full.abs().max()
    assert (land_sc["h_s"] - h_s_ref).abs().max() < 1e-5 * h_s_ref.abs().max()
    assert (land_sc["g_s"] - g_s_ref).abs().max() < 1e-5 * g_s_ref.abs().max()
    assert (land_sc["Hcs"] - Hcs_ref).abs().max() < 1e-5 * Hcs_ref.abs().max()

    # Torch backend fallback must transparently build full landmarks.
    _, _, _, land_tb = lm_system(
        base, geo, rows, n_c, num_pairs, landmarks=False,
        scale_only=True, scale_lens=(cams, C), backend="torch", **kw,
    )  # fmt: skip
    assert "V" in land_tb and "h" in land_tb

    # Plan cache invalidation: both a new lens tensor and in-place mutation must
    # rebuild the scatter plan and produce the updated lens sums.
    cams_swap = 1 - cams
    _, _, _, land_sw = lm_system(
        base, geo, rows, n_c, num_pairs, landmarks=False,
        scale_only=True, scale_lens=(cams_swap, C), backend="triton", **kw,
    )  # fmt: skip
    assert torch.allclose(land_sw["h_s"], land_sc["h_s"].flip(0), rtol=1e-6, atol=1e-6)
    cams_mut = cams.clone()
    _, _, _, land_m0 = lm_system(
        base, geo, rows, n_c, num_pairs, landmarks=False,
        scale_only=True, scale_lens=(cams_mut, C), backend="triton", **kw,
    )  # fmt: skip
    cams_mut.copy_(cams_swap)  # bumps _version in place
    _, _, _, land_m1 = lm_system(
        base, geo, rows, n_c, num_pairs, landmarks=False,
        scale_only=True, scale_lens=(cams_mut, C), backend="triton", **kw,
    )  # fmt: skip
    assert torch.allclose(land_m1["h_s"], land_m0["h_s"].flip(0), rtol=1e-6, atol=1e-6)

    # All-frozen sources (empty scale_parts) must return exact zeros.
    rows_frz = dict(
        rows, groups=[(sl, i0, i1, False) for sl, i0, i1, _ in rows["groups"]]
    )
    _, _, _, land_frz = lm_system(
        base, geo, rows_frz, n_c, num_pairs, landmarks=False,
        scale_only=True, scale_lens=(cams, C), backend="triton", **kw,
    )  # fmt: skip
    assert float(land_frz["h_s"].abs().max()) == 0.0
    assert float(land_frz["g_s"].abs().max()) == 0.0
    assert float(land_frz["Hcs"].abs().max()) == 0.0


def test_scale_only_epolm_phase_transitions_and_graphs():
    """``EPOLM`` handles ``scale_only`` across ``_scale_direction``, ``_refresh``
    (with/without phase switch), ``_depth_phase`` after a rejected pose step,
    ``keep_h``, and mode-keyed CUDA graph replay with perturbed inputs even when
    ``V`` exceeds 1 GiB.
    """
    from types import SimpleNamespace

    from epo.epolm import EPOLM

    base, geo, rows, num_pairs = _cuda_problem(seed=31, n_img=6, n_pts=128)
    N, C_cam = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C_cam
    cams = torch.tensor([0, 1, 0, 1, 0, 1], device="cuda", dtype=torch.long)

    lm = object.__new__(EPOLM)
    lm.num_images, lm._n_cam, lm.n_params = N, C_cam, n_c
    lm._n_pose, lm.num_pairs, lm.dtype = 6 * N, num_pairs, torch.float32
    lm.depth_mode, lm.lm_backend, lm.lm_compiled = "pixel", "triton", False
    lm._rows = rows
    lm._geo = lambda: geo
    lm.edges_padded = SimpleNamespace(params=geo["edges"])
    lm.pad_masks = SimpleNamespace(params=geo["pad"])
    lm.sampled_depth = SimpleNamespace(min_depth=MIN_DEPTH)
    lm._prior_ref, lm._pp_prior, lm._prior_on, lm._prior_sigma = None, None, False, 0
    lm._hold_intr, lm._fstage, lm._smooth_Q = False, None, None
    lm._cam_scale, lm._n_lens, lm._scale_gauge_cam = True, 2, 0
    lm._img_lens = cams
    lm._lens = torch.tensor([0, 1], device="cuda", dtype=torch.long)
    lm.images_cams_ids = torch.stack([torch.arange(N, device="cuda"), cams], dim=1)
    lm._jac_graphs, lm._solve_graph = {}, None
    lm._depth_free = True
    lm._active_mask = lambda depth=False, fix_first_pose=True: torch.ones(
        n_c, dtype=torch.bool, device="cuda"
    )
    cost_kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "chunk_rows": 512}

    # 1. _phase_land_mode honors keep_h (full landmarks) vs normal pose (scale_only).
    assert lm._phase_land_mode(0, keep_h=False) == (False, True)
    assert lm._phase_land_mode(0, keep_h=True) == (True, False)
    assert lm._phase_land_mode(1, keep_h=False) == (True, False)

    # 2. _scale_direction matches between scale_only payload and full landmarks.
    _, H_f, g_f, l_f = lm._jacobian(base, True, None, cost_kw)
    _, H_s, g_s, l_s = lm._jacobian(base, False, None, cost_kw, scale_only=True)
    assert "V" in l_f and "V" not in l_s and "Hcs" in l_s
    active = torch.ones(n_c, dtype=torch.bool, device="cuda")
    active[:6] = False
    dc_f, da_f = lm._scale_direction(
        {"H": H_f, "g": g_f, "land": l_f, "lam": 1e-2, "params": base}, active
    )
    dc_s, da_s = lm._scale_direction(
        {"H": H_s, "g": g_s, "land": l_s, "lam": 1e-2, "params": base}, active
    )
    assert torch.allclose(dc_s, dc_f, rtol=1e-5, atol=1e-6)
    assert torch.allclose(da_s, da_f, rtol=1e-5, atol=1e-6)

    # 3. _refresh builds scale_only when staying in phase 0, full land on switch.
    st = {"params": base, "cost": torch.tensor(1.0, device="cuda"), "probe": None,
          "H": H_s, "g": g_s, "land": l_s, "_scale_cache": ("stale",)}  # fmt: skip
    lm._refresh(st, phase=0, build=True, switch=False, cost_kw=cost_kw)
    assert "Hcs" in st["land"] and "V" not in st["land"] and "_scale_cache" not in st
    lm._refresh(st, phase=0, build=True, switch=True, cost_kw=cost_kw)
    assert "V" in st["land"] and "Hcs" not in st["land"]

    # 4. _depth_phase after rejected pose step (scale_only payload) rebuilds full V.
    st_rej = {"params": base, "cost": torch.tensor(1.0, device="cuda"), "H": H_s,
              "g": g_s, "land": l_s, "lam": 1e5, "scale": 0.25, "n_small": 0,
              "_scale_cache": ("stale",)}  # fmt: skip
    lm._depth_phase(st_rej, more=True, fix=True, cost_kw=cost_kw, lambda_init=1e-1)
    assert "V" in st_rej["land"] and "_scale_cache" not in st_rej

    # 5. Mode-keyed CUDA graph capture & replay on genuinely perturbed inputs.
    assert (False, True) in lm._jac_graphs and (True, False) in lm._jac_graphs
    assert lm._jac_graphs[(False, True)][1] is not None
    pert = {k: v.clone() for k, v in base.items()}
    pert["a"] = pert["a"] + 0.05
    _, H_g, g_g, l_g = lm._jacobian(pert, False, None, cost_kw, scale_only=True)
    _, H_e, g_e, l_e = lm._evaluate(
        pert, True, landmarks=False, scale_only=True, **cost_kw
    )
    assert not torch.allclose(l_g["Hcs"], l_s["Hcs"], rtol=1e-3, atol=1e-3)
    assert torch.allclose(H_g, H_e, rtol=1e-6, atol=1e-6)
    assert torch.allclose(l_g["h_s"], l_e["h_s"], rtol=1e-6, atol=1e-6)
    assert torch.allclose(l_g["Hcs"], l_e["Hcs"], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("ext", [False, True])
def test_hoist_src_and_bounded_segments_match_unhoisted(ext):
    """Hoisted ``_lift_source`` + bounded segments match unhoisted ``_project``
    across DT camera, ``scale_only``, full landmarks, ``depth_only``, and
    ``HAS_K2`` radial-fold invalid edges, and safely ignore empty segments.
    """
    from epo.lm_helpers.system import _segments
    from epo.triton_dev.lm_helpers.system.blocks import (
        lm_rows_blocks_triton,
        lm_rows_depth_only_triton,
    )

    base, geo, rows, num_pairs = _cuda_problem(
        seed=41, n_img=8, n_pts=256, rows_kw={"ext": ext}
    )
    base["k1"] = torch.tensor((0.08, -0.06), device="cuda")
    if ext:
        # Strong negative k2 guarantees radial-fold rejection (src_ok=False) on some edges.
        base["k2"] = torch.tensor((-1.5, -1.2), device="cuda")
        base["c"] = geo["k_params"][:, 1:3] + torch.tensor(
            [[0.4, -0.3], [-0.2, 0.5]], device="cuda"
        )
    # Non-trivial live bounds to exercise dead-block early exit before hoisted loads.
    live = torch.tensor(
        [128, 256, 0, 200, 128, 256, 64, 256], device="cuda", dtype=torch.int32
    )
    for i, lv in enumerate(live.tolist()):
        geo["pad"][i, lv:] = False
    geo["live"] = live
    N, C_cam = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C_cam
    M = rows["src"].shape[0]

    # Verify bounded _segments partitions every source run into <= max_rows
    # without crossing source boundaries, including lo > 0 and sl.stop > M clamping.
    for sl_test in (slice(0, M), slice(5, M - 3), slice(M - 7, M + 20)):
        seg_b = _segments(rows, sl_test, max_rows=4)
        bounds = seg_b.tolist()
        lo, hi = sl_test.start, min(sl_test.stop, M)
        assert bounds[0] == 0 and bounds[-1] == hi - lo
        src_cpu = rows["src"][lo:hi].tolist()
        for a, b in zip(bounds, bounds[1:], strict=False):
            assert 1 <= b - a <= 4
            assert len(set(src_cpu[a:b])) == 1

    # Direct kernel parity: hoisted vs unhoisted (camera, scale_only, landmarks).
    from epo.lm_helpers.rotations import quat_to_rotmat, relative_pose
    from epo.lm_helpers.system import _kernel_args, _new_landmarks, _triton_cost

    R, t = quat_to_rotmat(base["q"]), base["t"]
    rel = relative_pose(R[rows["src"]], t[rows["src"]], R[rows["tgt"]], t[rows["tgt"]])
    rc = _triton_cost(base, geo, rows, rel, None, CLAMP, DELTA, MIN_DEPTH)
    sl = slice(0, M)
    targs, kw = _kernel_args(
        base, geo, rows, sl, None, None, MIN_DEPTH, CLAMP, DELTA, rel
    )
    inv_n = 1.0 / rc["cnt"].clamp(min=1).float()
    seg_w = _segments(rows, sl)
    seg_8 = _segments(rows, sl, max_rows=8)

    Hb0, gb0, sc0 = lm_rows_blocks_triton(
        *targs, inv_n, ext=ext, scale_only=True, seg=None, hoist_src=False, **kw
    )
    Hb1, gb1, sc1 = lm_rows_blocks_triton(
        *targs, inv_n, ext=ext, scale_only=True, seg=seg_8, hoist_src=True, **kw
    )
    assert (Hb1 - Hb0).abs().max() <= 1e-6 * Hb0.abs().max()
    assert (gb1 - gb0).abs().max() <= 1e-6 * gb0.abs().max()
    for a, b in zip(sc0, sc1, strict=True):
        assert (b - a).abs().max() <= 1e-6 * a.abs().max().clamp(min=1.0)

    # Full landmarks (whole-source seg) hoisted vs unhoisted
    P = base["a"].shape[1]
    l0 = _new_landmarks(rows, N, P, n_c, "cuda", torch.float32, overwrite=True)
    l1 = _new_landmarks(rows, N, P, n_c, "cuda", torch.float32, overwrite=True)
    H0, g0 = lm_rows_blocks_triton(
        *targs, inv_n, land=l0, vdst=rows["vdst"], ext=ext, seg=seg_w,
        hoist_src=False, **kw,
    )  # fmt: skip
    H1, g1 = lm_rows_blocks_triton(
        *targs, inv_n, land=l1, vdst=rows["vdst"], ext=ext, seg=seg_w,
        hoist_src=True, **kw,
    )  # fmt: skip
    assert (H1 - H0).abs().max() <= 1e-6 * H0.abs().max()
    assert (g1 - g0).abs().max() <= 1e-6 * g0.abs().max()
    assert (l1["h"] - l0["h"]).abs().max() <= 1e-6 * l0["h"].abs().max().clamp(min=1.0)
    assert (l1["g"] - l0["g"]).abs().max() <= 1e-6 * l0["g"].abs().max().clamp(min=1.0)
    assert (l1["V"] - l0["V"]).abs().max() <= 1e-6 * l0["V"].abs().max().clamp(min=1.0)

    # FEAT mode hoisted vs unhoisted
    Hc, Wc = geo["dt_fields"].shape[-2:]
    maps = torch.randn(N, Hc, Wc, 8, device="cuda", dtype=torch.float16)
    srcf = torch.randn(N, P, 8, device="cuda", dtype=torch.float32)
    feat = {
        "maps": maps, "src": srcf, "tgt": rows["tgt"].to(torch.int32),
        "scale": torch.ones(M, 2, device="cuda", dtype=torch.float32),
        "cutoff": 1.0, "list": None,
    }  # fmt: skip
    lf0 = _new_landmarks(rows, N, P, n_c, "cuda", torch.float32, overwrite=True)
    lf1 = _new_landmarks(rows, N, P, n_c, "cuda", torch.float32, overwrite=True)
    Hf0, gf0 = lm_rows_blocks_triton(
        *targs, inv_n, land=lf0, vdst=rows["vdst"], ext=ext, feat=feat, seg=seg_w,
        hoist_src=False, **kw,
    )  # fmt: skip
    Hf1, gf1 = lm_rows_blocks_triton(
        *targs, inv_n, land=lf1, vdst=rows["vdst"], ext=ext, feat=feat, seg=seg_w,
        hoist_src=True, **kw,
    )  # fmt: skip
    assert (Hf1 - Hf0).abs().max() <= 1e-5 * Hf0.abs().max().clamp(min=1.0)
    assert (gf1 - gf0).abs().max() <= 1e-5 * gf0.abs().max().clamp(min=1.0)
    assert (lf1["V"] - lf0["V"]).abs().max() <= 1e-5 * lf0["V"].abs().max().clamp(
        min=1.0
    )

    # Depth-only hoisted matches full-landmark h, g within 1 ULP.
    ld = {
        "h": torch.zeros(N, P, device="cuda"),
        "g": torch.zeros(N, P, device="cuda"),
    }
    lm_rows_depth_only_triton(*targs, inv_n, ld, ext=ext, seg=seg_w, **kw)
    assert (ld["h"] - l0["h"]).abs().max() <= 1e-6 * l0["h"].abs().max().clamp(min=1.0)
    assert (ld["g"] - l0["g"]).abs().max() <= 1e-6 * l0["g"].abs().max().clamp(min=1.0)

    # Empty segment (r0 == r1) in seg must not read out of bounds in either kernel.
    seg_empty = torch.cat([seg_w, seg_w[-1:]])
    lm_rows_depth_only_triton(*targs, inv_n, ld, ext=ext, seg=seg_empty, **kw)
    assert (ld["h"] - l0["h"]).abs().max() <= 1e-6 * l0["h"].abs().max().clamp(min=1.0)
    He, ge = lm_rows_blocks_triton(
        *targs, inv_n, ext=ext, seg=seg_empty, hoist_src=True, **kw
    )
    assert (He - Hb0).abs().max() <= 1e-6 * Hb0.abs().max()
    assert (ge - gb0).abs().max() <= 1e-6 * gb0.abs().max()

    # End-to-end lm_system with default bounded segmentation matches full landmarks.
    _, Hs_c, gs_c, _ = lm_system(
        base, geo, rows, n_c, num_pairs, landmarks=False, backend="triton",
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH, chunk_rows=10,
    )  # fmt: skip
    _, Hs_f, gs_f, _ = lm_system(
        base, geo, rows, n_c, num_pairs, landmarks=True, backend="triton",
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH, chunk_rows=10,
    )  # fmt: skip
    assert (Hs_c - Hs_f).abs().max() <= 1e-5 * Hs_f.abs().max()
    assert (gs_c - gs_f).abs().max() <= 1e-5 * gs_f.abs().max()


@pytest.mark.parametrize(
    ("ext", "pose_only"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_dt_tgt_adjoint_parity_and_reused_v(monkeypatch, ext, pose_only):
    """Target-major DT adjoint kernel matches torch reference across non-EXT,
    EXT, pose_only, scale_only, packed oriented fields, tangent sites, photo
    shifts/weights, edge/pair weights, live bounds, forced multi-chunk plans,
    NaN-filled scratch, and poisoned reused ``land_buf['V']``.
    """
    from epo.lm_helpers import system as lms
    from epo.lm_helpers.residuals import pack_dt

    base, geo, rows, num_pairs = _cuda_problem(
        seed=53, n_img=8, n_pts=256, p_pair=0.6, aspect=ASPECT, rows_kw={"ext": ext}
    )
    N, P = geo["depth"].shape
    M = rows["src"].shape[0]
    C = base["alpha"].shape[0]
    n_pose, n_c = 6 * N, 6 * N + 5 * C
    vw = 11 if ext else 8
    assert (rows["vdst"][:, 6] < 0).any() and (rows["vdst"][:, 6] >= 0).any()

    base["k1"] = torch.tensor((0.08, -0.05), device="cuda")
    if ext:
        base["k2"] = torch.tensor((-0.06, 0.04), device="cuda")
        base["c"] = geo["k_params"][:, 1:3] + torch.tensor(
            [[0.6, -0.3], [-0.2, 0.4]], device="cuda"
        )
    # Packed oriented fields (K=4), tangent sites, photo shifts/weights, ew, w, live.
    g_cpu = torch.Generator(device="cpu").manual_seed(53)
    K = 4
    dt0 = geo["dt_fields"]
    sc = 1.0 + 0.4 * torch.rand(N, K, 1, 1, 1, generator=g_cpu).cuda()
    dt_p = pack_dt((dt0[:, None] * sc).reshape(N * K, 1, *dt0.shape[-2:]).square())
    bins = torch.randint(0, K, (M, P), generator=g_cpu).to(torch.uint8).cuda()
    Hc, Wc = dt0.shape[-2:]
    site = torch.zeros(N, Hc, Wc, 3, device="cuda", dtype=torch.float32)
    ang = torch.rand(N, Hc, Wc, generator=g_cpu).cuda() * 6.283185
    has_s = (dt0[:, 0] < 0.5).float()
    site[..., 0] = torch.cos(ang) * has_s
    site[..., 1] = torch.sin(ang) * has_s
    site[..., 2] = (torch.rand(N, Hc, Wc, generator=g_cpu).cuda() - 0.5) * 0.4 * has_s
    ph = (torch.rand(M, P, generator=g_cpu).cuda() - 0.5) * 0.3
    pw = 0.5 + torch.rand(M, P, generator=g_cpu).cuda()
    ew = 0.5 + torch.rand(N, P, generator=g_cpu).cuda()
    live = torch.full((N,), P, device="cuda", dtype=torch.int32)
    live[0] = 128
    live[3] = 0
    pad = geo["pad"].clone()
    pad[0, 128:] = False
    pad[3, :] = False
    geo = {
        **geo,
        "dt_fields": dt_p,
        "dt_bins": bins,
        "dt_k": K,
        "site": site,
        "ph": ph,
        "pw": pw,
        "ew": ew,
        "pad": pad,
        "live": live,
    }
    rows = {**rows, "w": 0.5 + torch.rand(M, generator=g_cpu).cuda(), "land_buf": {}}
    rows["land_buf"]["V"] = torch.full(
        (rows["land_gidx"].shape[0], P), 999.0, device="cuda", dtype=torch.float32
    )
    rows["land_buf"]["pad_zero"] = False
    rows["land_buf"]["intr_zero"] = False

    kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)
    c_ref, H_ref, g_ref, l_ref = lm_system(
        base, geo, rows, n_c, num_pairs, backend="torch", **kw
    )
    # Clone reference V before poisoning/overwriting the shared land_buf['V'].
    l_ref = {**l_ref, "V": l_ref["V"].clone()}

    # Force dt_tgt on the small synthetic grid + multi-chunk target plan (~4 rows/chunk)
    # AND poison torch.empty with NaN; spy on lm_rows_dt_tgt_triton to assert coverage.
    monkeypatch.setattr(lms, "_DT_TGT_MIN_TARGET_BYTES", 0)
    monkeypatch.setattr(lms, "_DT_TGT_CAP_BYTES", 4 * 7 * P * 4)
    dt_tgt_calls = 0
    orig_dt_tgt = lms.lm_rows_dt_tgt_triton

    def spy_dt_tgt(*a, **k):
        nonlocal dt_tgt_calls
        dt_tgt_calls += 1
        return orig_dt_tgt(*a, **k)

    monkeypatch.setattr(lms, "lm_rows_dt_tgt_triton", spy_dt_tgt)
    real_empty = torch.empty

    def nan_empty(*a, **k):
        x = real_empty(*a, **k)
        return x.fill_(float("nan")) if x.is_floating_point() else x

    rows["land_buf"]["V"].fill_(999.0)
    rows["land_buf"]["pad_zero"] = False
    rows["land_buf"]["intr_zero"] = False
    with monkeypatch.context() as mp:
        mp.setattr(torch, "empty", nan_empty)
        c_tri, H_tri, g_tri, l_tri = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton",
            pose_only=pose_only, **kw,
        )  # fmt: skip
        _, H_nl, g_nl, l_nl = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton",
            landmarks=False, pose_only=pose_only, **kw,
        )  # fmt: skip
        cams = torch.tensor([i % C for i in range(N)], device="cuda", dtype=torch.long)
        _, H_sc, g_sc, l_sc = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton",
            landmarks=False, pose_only=pose_only, scale_only=True,
            scale_lens=(cams, C), **kw,
        )  # fmt: skip

    assert dt_tgt_calls == 3

    assert l_tri["V"].data_ptr() != l_ref["V"].data_ptr()
    assert abs(float(c_tri - c_ref)) < 1e-4 * abs(float(c_ref))
    assert l_nl is None
    assert (H_nl - H_tri).abs().max() <= 1e-5 * H_tri.abs().max()
    assert (g_nl - g_tri).abs().max() <= 1e-5 * g_tri.abs().max()
    assert (H_sc - H_tri).abs().max() <= 1e-5 * H_tri.abs().max()
    assert (g_sc - g_tri).abs().max() <= 1e-5 * g_tri.abs().max()
    assert torch.isfinite(H_tri).all() and torch.isfinite(g_tri).all()
    assert torch.isfinite(l_tri["V"]).all()
    assert rows["land_pad"].numel() > 0
    assert float(l_tri["V"][rows["land_pad"]].abs().max()) == 0.0
    # Own V rows past live[0] (pose AND intrinsic) must be exact 0.0 (not 999/NaN).
    vown0 = int(rows["vown"][0])
    assert float(l_tri["V"][vown0 : vown0 + vw, 128:].abs().max()) == 0.0
    assert torch.allclose(l_tri["h"], l_ref["h"], rtol=1e-3, atol=1e-4)
    assert torch.allclose(l_tri["g"], l_ref["g"], rtol=1e-3, atol=1e-4)

    if pose_only:
        assert torch.allclose(
            H_tri[:n_pose, :n_pose], H_ref[:n_pose, :n_pose], rtol=1e-3, atol=1e-3
        )
        assert torch.allclose(g_tri[:n_pose], g_ref[:n_pose], rtol=1e-3, atol=1e-3)
        assert float(H_tri[n_pose:, :].abs().max()) == 0.0
        assert float(g_tri[n_pose:].abs().max()) == 0.0
        pose_v = l_tri["gidx"] < n_pose
        intr_v = (l_tri["gidx"] >= n_pose) & (l_tri["gidx"] < n_c)
        assert (l_tri["V"][pose_v] - l_ref["V"][pose_v]).abs().max() < 2e-3 * l_ref[
            "V"
        ][pose_v].abs().max()
        assert float(l_tri["V"][intr_v].abs().max()) == 0.0
    else:
        assert (H_tri - H_ref).abs().max() < 2e-3 * H_ref.abs().max()
        assert (g_tri - g_ref).abs().max() < 2e-3 * g_ref.abs().max()
        assert (l_tri["V"] - l_ref["V"]).abs().max() < 2e-3 * l_ref["V"].abs().max()

    # Check scale_only reduction against full landmarks (summed over lens).
    h_s_ref = torch.zeros(C, device="cuda", dtype=torch.float64)
    g_s_ref = torch.zeros(C, device="cuda", dtype=torch.float64)
    Hcs_ref = torch.zeros(n_c, C, device="cuda", dtype=torch.float64)
    for ci in range(C):
        sel = cams == ci
        h_s_ref[ci] = l_tri["h"][sel].double().sum()
        g_s_ref[ci] = l_tri["g"][sel].double().sum()
        for img in sel.nonzero().squeeze(1).tolist():
            vo, di = int(rows["vown"][img]), int(rows["D"][img])
            if di <= 0:
                continue
            gi = l_tri["gidx"][vo : vo + di]
            ok = gi < n_c
            sums = l_tri["V"][vo : vo + di][ok].double().sum(1) * l_tri["v_scale"]
            Hcs_ref[:, ci].index_add_(0, gi[ok], sums)
    assert torch.allclose(l_sc["h_s"], h_s_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(l_sc["g_s"], g_s_ref, rtol=1e-5, atol=1e-5)
    assert torch.allclose(l_sc["Hcs"], Hcs_ref, rtol=1e-5, atol=1e-5)


def test_dt_tgt_adjoint_conditioning_pyramid_empty_and_graphs(monkeypatch):
    """Verify FP64 adjoint conditioning at large outdoor scale and high
    baseline-to-depth ratio, attached pyramid-level rows (``dt_idx``), empty
    ``m=0`` / ``P=0`` calls, and CUDA graph capture/replay.
    """
    from epo.lm_helpers import system as lms
    from epo.lm_helpers.graph import ReplayGraph
    from epo.triton_dev.lm_helpers.system.blocks import lm_rows_dt_tgt_triton

    monkeypatch.setattr(lms, "_DT_TGT_MIN_TARGET_BYTES", 0)
    dt_tgt_calls = 0
    orig_dt_tgt = lms.lm_rows_dt_tgt_triton

    def spy_dt_tgt(*a, **k):
        nonlocal dt_tgt_calls
        dt_tgt_calls += 1
        return orig_dt_tgt(*a, **k)

    monkeypatch.setattr(lms, "lm_rows_dt_tgt_triton", spy_dt_tgt)
    kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)

    # 1. Large outdoor scale (|t| ~ 200m) and large baseline/depth (|t| ~ 20x depth).
    for ext in (False, True):
        for t_scale, d_scale in ((200.0, 200.0), (20.0, 1.0)):
            base, geo, rows, num_pairs = _cuda_problem(
                seed=61, n_img=6, n_pts=256, rows_kw={"ext": ext}
            )
            base["t"] = base["t"] * t_scale
            base["k1"] = torch.tensor((0.05, -0.04), device="cuda")
            if ext:
                base["k2"] = torch.tensor((-0.03, 0.02), device="cuda")
            geo = dict(geo, depth=geo["depth"] * d_scale)
            n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
            _, H0, g0, l0 = lm_system(
                base, geo, rows, n_c, num_pairs, backend="torch", **kw
            )
            _, H1, g1, l1 = lm_system(
                base, geo, rows, n_c, num_pairs, backend="triton", **kw
            )
            assert (H1 - H0).abs().max() < 2e-3 * H0.abs().max()
            assert (g1 - g0).abs().max() < 2e-3 * g0.abs().max()
            assert (l1["V"] - l0["V"]).abs().max() < 2e-3 * l0["V"].abs().max()
    assert dt_tgt_calls == 4

    # 2. Attached pyramid-level rows (dt_idx >= N, lvl > 0, hw_t scaled).
    base, geo, rows, num_pairs = _cuda_problem(
        seed=63, n_img=6, n_pts=256, rows_kw={"ext": True}
    )
    N = base["q"].shape[0]
    M = rows["src"].shape[0]
    Hc, Wc = geo["dt_fields"].shape[-2:]
    dt_extra = torch.cat([geo["dt_fields"], geo["dt_fields"][:2] * 0.5], dim=0)
    geo_p = dict(geo, dt_fields=dt_extra)
    dt_idx = rows["tgt"].clone()
    lvl = torch.zeros(M, device="cuda", dtype=torch.int32)
    hw_t = geo["hw"][rows["tgt"]].clone()
    dt_idx[:2] = torch.tensor([N, N + 1], device="cuda", dtype=dt_idx.dtype)
    lvl[:2] = 1
    hw_t[:2] = torch.tensor([[Hc // 2, Wc // 2]], device="cuda", dtype=hw_t.dtype)
    rows_p = {**rows, "dt_idx": dt_idx, "lvl": lvl, "hw_t": hw_t}
    n_c = 6 * N + 5 * base["alpha"].shape[0]
    c0, H0, g0, l0 = lm_system(
        base, geo_p, rows_p, n_c, num_pairs, backend="torch", **kw
    )
    c1, H1, g1, l1 = lm_system(
        base, geo_p, rows_p, n_c, num_pairs, backend="triton", **kw
    )
    assert abs(float(c1 - c0)) < 1e-4 * abs(float(c0))
    assert (H1 - H0).abs().max() < 2e-3 * H0.abs().max()
    assert (g1 - g0).abs().max() < 2e-3 * g0.abs().max()
    assert (l1["V"] - l0["V"]).abs().max() < 2e-3 * l0["V"].abs().max()
    assert dt_tgt_calls == 5

    # 3. Empty m == 0 / P == 0 guard in lm_rows_dt_tgt_triton.
    z_f = torch.empty(0, device="cuda", dtype=torch.float32)
    z_i = torch.empty(0, device="cuda", dtype=torch.int32)
    H_e, g_e, sc_e = lm_rows_dt_tgt_triton(
        geo["edges"], geo["depth"][:, :0], base["a"][:, :0], geo["pad"][:, :0],
        z_i, z_i, z_f.view(0, 3), z_f, z_f.view(0, 3), z_f, z_f.view(0, 3, 3),
        z_f.view(0, 3), z_i.view(0, 2), geo["dt_fields"], z_f,
        plan=([], z_i, 0), ext=True, scale_only=True,
    )  # fmt: skip
    assert H_e.shape == (0, 22, 22) and g_e.shape == (0, 22)
    assert sc_e[2].shape == (0, 22)

    # 4. CUDA graph capture & replay with reused land_buf and perturbed inputs.
    base, geo, rows, num_pairs = _cuda_problem(
        seed=67, n_img=6, n_pts=256, rows_kw={"ext": True}
    )
    rows["land_buf"] = {}
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    # Prime plans & Triton caches outside capture.
    lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)
    keys = sorted(base)

    def _run(*vals):
        p = dict(zip(keys, vals, strict=True))
        c, H, g, lnd = lm_system(p, geo, rows, n_c, num_pairs, backend="triton", **kw)
        return c, H, g, lnd["h"], lnd["g"], lnd["V"].clone()

    graph = ReplayGraph(_run, [base[k] for k in keys], warmup=1)
    pert = {k: v.clone() for k, v in base.items()}
    pert["a"] = pert["a"] + 0.04
    pert["t"] = pert["t"] + 0.01
    out_g = graph(*[pert[k] for k in keys])
    out_e = _run(*[pert[k] for k in keys])
    for a_t, b_t in zip(out_g, out_e, strict=True):
        assert torch.allclose(a_t, b_t, rtol=1e-6, atol=1e-6)
    assert dt_tgt_calls == 9  # prime + ReplayGraph(warmup + capture) + eager compare
    c_after_4 = dt_tgt_calls

    # 5. Extreme |t|/depth cancellation repro (forward, backward, opposing,
    #    mixed-depth opposing, and behind-target outlier in both DT and FEAT)
    #    + per-camera block parity + inference_mode.
    for rot_diag, tz_val, d_spec in (
        ((1.0, 1.0, 1.0), 100.0, 0.01),
        ((1.0, 1.0, 1.0), -100.0, 100.01),
        ((-1.0, 1.0, -1.0), 100.0, 0.01),
        ((-1.0, 1.0, -1.0), 100.0, 99.99),
        ((-1.0, 1.0, -1.0), 100.0, (99.99, 1.0, 3)),
        ((-1.0, 1.0, -1.0), 100.0, (120.0, 1.0, 1)),
    ):
        b_c, g_c, r_c, np_c = _cuda_problem(
            seed=73, n_img=2, n_pts=32,
            rows_kw={"src_ok": torch.tensor([True, False])},
        )  # fmt: skip
        # Build quaternion for diag(rot_diag): identity or 180-deg around Y.
        q1 = (
            torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
            if rot_diag[0] > 0
            else torch.tensor([0.0, 0.0, 1.0, 0.0], device="cuda")
        )
        b_c["q"][0] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
        b_c["q"][1] = q1
        b_c["t"].zero_()
        b_c["t"][1, 2] = tz_val
        b_c["alpha"].zero_()
        b_c["a"].zero_()
        g_c["k_params"][:] = torch.tensor([500.0, 20.0, 20.0], device="cuda")
        g_c["edges"][:] = 20.0
        if isinstance(d_spec, tuple):
            g_c["depth"][:] = d_spec[1]
            g_c["depth"][:, : d_spec[2]] = d_spec[0]
        else:
            g_c["depth"][:] = d_spec
        g_c["pad"][:] = True
        g_c["dt_fields"].zero_()
        g_c["dt_fields"][:, :, :, 21] = 1.0
        nc_2 = 6 * 2 + 5 * b_c["alpha"].shape[0]
        _, H0_c, g0_c, l0_c = lm_system(
            b_c, g_c, r_c, nc_2, np_c, backend="torch", **kw
        )
        _, H1_c, g1_c, l1_c = lm_system(
            b_c, g_c, r_c, nc_2, np_c, backend="triton", **kw
        )
        # Check each camera's 6x6 pose block against its OWN scale (no global masking).
        for cam_i in (0, 1):
            sl_p = slice(6 * cam_i, 6 * (cam_i + 1))
            sc_b = float(H0_c[sl_p, sl_p].abs().max())
            if sc_b > 0:
                assert (H1_c[sl_p, sl_p] - H0_c[sl_p, sl_p]).abs().max() < 1e-4 * sc_b
                assert (H1_c[sl_p, sl_p].diagonal() >= -1e-12 * sc_b).all()
        assert (l1_c["V"] - l0_c["V"]).abs().max() < 1e-4 * l0_c["V"].abs().max().clamp(
            min=1.0
        )

    # Zero-gradient and tiny-gradient (gx=0.001) valid DT outliers at depth=50
    # with 31 edges at depth=0.012 must not flip pivot to target and cancel H_ss.
    for out_gx in (0.0, 1e-3):
        g_zg = {
            **g_c,
            "depth": g_c["depth"].clone(),
            "edges": g_c["edges"].clone(),
            "dt_fields": g_c["dt_fields"].clone(),
        }
        g_zg["depth"][0, 0] = 50.0
        g_zg["depth"][0, 1:] = 0.012
        g_zg["edges"][0, 0, 0] = 10.0
        if out_gx > 0.0:
            # Put a tiny nonzero x-gradient right where edge 0 projects (u=30)
            g_zg["dt_fields"][:, :, :, 31] = out_gx
        _, Hz0, _, _ = lm_system(b_c, g_zg, r_c, nc_2, np_c, backend="torch", **kw)
        _, Hz1, _, _ = lm_system(b_c, g_zg, r_c, nc_2, np_c, backend="triton", **kw)
        for cam_i in (0, 1):
            sl_p = slice(6 * cam_i, 6 * (cam_i + 1))
            sc_b = float(Hz0[sl_p, sl_p].abs().max())
            if sc_b > 0:
                assert (Hz1[sl_p, sl_p] - Hz0[sl_p, sl_p]).abs().max() < 1e-4 * sc_b
                assert (Hz1[sl_p, sl_p].diagonal() >= -1e-12 * sc_b).all()

    # Verify behind-target outlier AND flat-feature / constant-direction valid
    # FEAT inlier (31 x 0.012 + 1 x 50.0 at flat/radial-scaled feature pixel).
    g_f = {**g_c}
    Hc_f, Wc_f = g_f["dt_fields"].shape[-2:]
    maps_f = torch.zeros(2, Hc_f, Wc_f, 8, device="cuda", dtype=torch.float16)
    xs_f = torch.linspace(-1.0, 1.0, Wc_f, device="cuda", dtype=torch.float16)
    maps_f[..., 0] = 1.0
    maps_f[..., 1] = xs_f[None, None, :]
    ref_f = torch.zeros(2, 32, 8, device="cuda", dtype=torch.float32)
    ref_f[..., 0] = 1.0
    g_f["feat"] = {
        "maps": maps_f,
        "mask": g_f["pad"].clone(),
        "src": ref_f,
        "scale": torch.ones(2, 2, device="cuda", dtype=torch.float32),
        "cutoff": 1.0,
    }
    g_f["pad"] = torch.zeros_like(g_f["pad"])
    _, Hf0, gf0, lf0 = lm_system(b_c, g_f, r_c, nc_2, np_c, backend="torch", **kw)
    _, Hf1, gf1, lf1 = lm_system(
        b_c, g_f, r_c, nc_2, np_c, backend="triton", pose_only=True, **kw
    )
    for cam_i in (0, 1):
        sl_p = slice(6 * cam_i, 6 * (cam_i + 1))
        sc_b = float(Hf0[sl_p, sl_p].abs().max())
        if sc_b > 0:
            assert (Hf1[sl_p, sl_p] - Hf0[sl_p, sl_p]).abs().max() < 1e-4 * sc_b
            assert (Hf1[sl_p, sl_p].diagonal() >= -1e-12 * sc_b).all()

    # Flat-feature & constant-direction-varying-norm valid FEAT inliers at depth=50
    for vary_norm in (False, True):
        maps_fl = maps_f.clone()
        # Edge 0 (x=10, depth=50) projects near u=30; make u in [26..34] flat in direction.
        maps_fl[:, :, 26:35, :] = 0.0
        if vary_norm:
            scales_fl = torch.linspace(0.5, 2.0, 9, device="cuda", dtype=torch.float16)
            maps_fl[:, :, 26:35, 0] = scales_fl[None, None, :]
        else:
            maps_fl[:, :, 26:35, 0] = 1.0
        g_fl = {
            **g_f,
            "depth": g_c["depth"].clone(),
            "edges": g_c["edges"].clone(),
            "feat": {**g_f["feat"], "maps": maps_fl},
        }
        g_fl["depth"][0, 0] = 50.0
        g_fl["depth"][0, 1:] = 0.012
        g_fl["edges"][0, 0, 0] = 10.0
        _, Hfl0, _, _ = lm_system(b_c, g_fl, r_c, nc_2, np_c, backend="torch", **kw)
        _, Hfl1, _, _ = lm_system(
            b_c, g_fl, r_c, nc_2, np_c, backend="triton", pose_only=True, **kw
        )
        for cam_i in (0, 1):
            sl_p = slice(6 * cam_i, 6 * (cam_i + 1))
            sc_b = float(Hfl0[sl_p, sl_p].abs().max())
            if sc_b > 0:
                assert (Hfl1[sl_p, sl_p] - Hfl0[sl_p, sl_p]).abs().max() < 1e-4 * sc_b
                assert (Hfl1[sl_p, sl_p].diagonal() >= -1e-12 * sc_b).all()

    # 90-degree grazing alignment (X_s || R^T g => X_s x s == 0 even when |X_s|==|X_t|)
    # in pure DT, mixed DT, and pure FEAT pose_only.
    b_g, g_g, r_g, np_g = _cuda_problem(
        seed=79, n_img=2, n_pts=32,
        rows_kw={"src_ok": torch.tensor([True, False])},
    )  # fmt: skip
    b_g["q"][0] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
    b_g["q"][1] = torch.full((4,), 0.5, device="cuda")  # cyclic axis perm Z -> X
    b_g["t"].zero_()
    b_g["t"][1] = torch.tensor([-511.0, 0.0, 511.0], device="cuda")
    b_g["alpha"].zero_()
    b_g["a"].zero_()
    g_g["k_params"][:] = torch.tensor([500.0, 20.0, 20.0], device="cuda")
    g_g["edges"][:] = 20.0
    g_g["depth"][:] = 511.0
    g_g["pad"].zero_()
    g_g["pad"][0, 0] = True
    g_g["dt_fields"].zero_()
    g_g["dt_fields"][:, :, :, 21] = 1.0
    nc_g = 6 * 2 + 5 * b_g["alpha"].shape[0]
    _, Hg0, _, _ = lm_system(b_g, g_g, r_g, nc_g, np_g, backend="torch", **kw)
    _, Hg1, _, _ = lm_system(b_g, g_g, r_g, nc_g, np_g, backend="triton", **kw)
    for cam_i in (0, 1):
        sl_p = slice(6 * cam_i, 6 * (cam_i + 1))
        sc_b = float(Hg0[sl_p, sl_p].abs().max())
        if sc_b > 0:
            assert (Hg1[sl_p, sl_p] - Hg0[sl_p, sl_p]).abs().max() < 1e-4 * sc_b
            assert (Hg1[sl_p, sl_p].diagonal() >= -1e-12 * sc_b).all()

    # Pure FEAT 90-degree grazing alignment
    Hc_g, Wc_g = g_g["dt_fields"].shape[-2:]
    maps_g = torch.zeros(2, Hc_g, Wc_g, 8, device="cuda", dtype=torch.float16)
    maps_g[..., 0] = 1.0
    maps_g[:, :, 21, 1] = 1.0
    maps_g[:, :, 19, 1] = -1.0
    ref_g = torch.zeros(2, 32, 8, device="cuda", dtype=torch.float32)
    ref_g[..., 0] = 1.0
    g_gf = {
        **g_g,
        "pad": torch.zeros_like(g_g["pad"]),
        "feat": {
            "maps": maps_g,
            "mask": g_g["pad"].clone(),
            "src": ref_g,
            "scale": torch.ones(2, 2, device="cuda", dtype=torch.float32),
            "cutoff": 1.0,
        },
    }
    _, Hgf0, _, _ = lm_system(b_g, g_gf, r_g, nc_g, np_g, backend="torch", **kw)
    _, Hgf1, _, _ = lm_system(
        b_g, g_gf, r_g, nc_g, np_g, backend="triton", pose_only=True, **kw
    )
    for cam_i in (0, 1):
        sl_p = slice(6 * cam_i, 6 * (cam_i + 1))
        sc_b = float(Hgf0[sl_p, sl_p].abs().max())
        if sc_b > 0:
            assert (Hgf1[sl_p, sl_p] - Hgf0[sl_p, sl_p]).abs().max() < 1e-4 * sc_b
            assert (Hgf1[sl_p, sl_p].diagonal() >= -1e-12 * sc_b).all()

    # Mixed 90-degree grazing DT row (piv == 3)
    b_gm = {k: v.clone() for k, v in b_g.items()}
    b_gm["t"][1] = torch.tensor([-1022.0, 0.0, 511.0], device="cuda")
    dt_gm = torch.zeros(2, 1, Hc_g, 1100, device="cuda", dtype=torch.float32)
    dt_gm[:, :, :, 1021] = 1.0
    dt_gm[:, :, :, :30] = torch.arange(30, device="cuda", dtype=torch.float32) * 1e-6
    g_gm = {
        **g_g,
        "depth": g_g["depth"].clone(),
        "pad": g_g["pad"].clone(),
        "hw": g_g["hw"].clone(),
        "k_params": g_g["k_params"].clone(),
        "dt_fields": dt_gm,
    }
    g_gm["depth"][:] = 1022.0
    g_gm["depth"][0, 1] = 1.0
    g_gm["pad"][0, 1] = True
    g_gm["hw"][:, 1] = 1100
    g_gm["k_params"][1, 1] = 1020.0
    _, Hgm0, _, _ = lm_system(b_gm, g_gm, r_g, nc_g, np_g, backend="torch", **kw)
    _, Hgm1, _, _ = lm_system(b_gm, g_gm, r_g, nc_g, np_g, backend="triton", **kw)
    for cam_i in (0, 1):
        sl_p = slice(6 * cam_i, 6 * (cam_i + 1))
        sc_b = float(Hgm0[sl_p, sl_p].abs().max())
        if sc_b > 0:
            assert (Hgm1[sl_p, sl_p] - Hgm0[sl_p, sl_p]).abs().max() < 1e-4 * sc_b
            assert (Hgm1[sl_p, sl_p].diagonal() >= -1e-12 * sc_b).all()

    # FP32 rank-1 translation-block rounding amplified by |t|^2 (t_xy || g,
    # a = 273/512, D = 1024): triggers a-posteriori certificate + direct fallback
    # so both pose_only=True and pose_only=False stay PSD and match Torch.
    a_r1, D_r1 = 273.0 / 512.0, 1024.0
    for z_off in (0.0, 1.0):
        b_r1 = {k: v.clone() for k, v in b_g.items()}
        b_r1["t"][1] = torch.tensor([-D_r1, -D_r1 * a_r1, 1.0 - z_off], device="cuda")
        dt_r1 = torch.zeros(2, 1, Hc_g, Wc_g, device="cuda", dtype=torch.float32)
        dt_r1[:, :, 20, 21] = 1.0
        dt_r1[:, :, 21, 20] = a_r1
        g_r1 = {
            **g_g,
            "edges": g_g["edges"].clone(),
            "depth": g_g["depth"].clone(),
            "k_params": g_g["k_params"].clone(),
            "dt_fields": dt_r1,
        }
        g_r1["edges"][0, 0, 0] = 20.0 + 16.0 * a_r1
        g_r1["edges"][0, 0, 1] = 20.0 + 16.0 * z_off / D_r1
        g_r1["depth"][:] = D_r1
        g_r1["k_params"][0, 0] = 16.0
        g_r1["k_params"][1, 0] = 500.0
        _, Hr0, _, lr0 = lm_system(b_r1, g_r1, r_g, nc_g, np_g, backend="torch", **kw)
        for po_r1 in (False, True):
            _, Hr1, _, lr1 = lm_system(
                b_r1, g_r1, r_g, nc_g, np_g, backend="triton", pose_only=po_r1, **kw
            )
            for cam_i in (0, 1):
                sl_p = slice(6 * cam_i, 6 * (cam_i + 1))
                sc_b = float(Hr0[sl_p, sl_p].abs().max())
                if sc_b > 0:
                    assert (Hr1[sl_p, sl_p] - Hr0[sl_p, sl_p]).abs().max() < 1e-4 * sc_b
                    assert (Hr1[sl_p, sl_p].diagonal() >= -1e-12 * sc_b).all()
            if not po_r1:
                assert (lr1["V"] - lr0["V"]).abs().max() < 1e-4 * lr0[
                    "V"
                ].abs().max().clamp(min=1.0)

    # Identical principal-point FMA accumulation drift (tz=5.75) at both 128
    # and 65,536 edges: produces a negative off-diagonal eigenvalue (and cross-
    # block FP32 drift) without FP64 fallback, while diagonals stay positive.
    for n_f1 in (128, 65536):
        b_f1, g_f1, r_f1, np_f1 = _cuda_problem(
            seed=83, n_img=2, n_pts=n_f1,
            rows_kw={"src_ok": torch.tensor([True, False])},
        )  # fmt: skip
        b_f1["q"][0] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
        b_f1["q"][1] = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
        b_f1["t"].zero_()
        b_f1["t"][1, 2] = 5.75
        b_f1["alpha"].zero_()
        b_f1["a"].zero_()
        g_f1["k_params"][:] = torch.tensor([352.4052734375, 8.0, 8.0], device="cuda")
        g_f1["edges"][:] = 8.0
        g_f1["depth"][:] = 1.0
        g_f1["pad"][:] = True
        g_f1["dt_fields"].zero_()
        g_f1["dt_fields"][:, :, :, 9] = 1.0
        nc_f1 = 6 * 2 + 5 * b_f1["alpha"].shape[0]
        _, Hf1_ref, _, _ = lm_system(
            b_f1, g_f1, r_f1, nc_f1, np_f1, backend="torch", **kw
        )
        for po_f1 in (False, True):
            _, Hf1_tri, _, _ = lm_system(
                b_f1, g_f1, r_f1, nc_f1, np_f1, backend="triton", pose_only=po_f1, **kw
            )
            for cam_i in (0, 1):
                sl_p = slice(6 * cam_i, 6 * (cam_i + 1))
                sc_b = float(Hf1_ref[sl_p, sl_p].abs().max())
                assert (
                    Hf1_tri[sl_p, sl_p] - Hf1_ref[sl_p, sl_p]
                ).abs().max() < 1e-4 * sc_b
                eigs = torch.linalg.eigvalsh(
                    0.5 * (Hf1_tri[sl_p, sl_p] + Hf1_tri[sl_p, sl_p].T).double()
                )
                assert float(eigs.min()) >= -1e-9 * sc_b

    # Masked infinite depth in SIMPLE_PINHOLE FEAT pose_only must stay finite.
    g_inf = {
        **g_f,
        "depth": g_f["depth"].clone(),
        "feat": {**g_f["feat"], "mask": g_f["feat"]["mask"].clone()},
    }
    g_inf["depth"][0, 0] = float("inf")
    g_inf["feat"]["mask"][0, 0] = False
    _, Hinf, ginf, _ = lm_system(
        b_c, g_inf, r_c, nc_2, np_c, backend="triton", pose_only=True, **kw
    )
    assert torch.isfinite(Hinf).all() and torch.isfinite(ginf).all()

    # Direct certificate edge cases: tiny nonzero scale (1e-34), zero-diag
    # nonzero-off-diagonal corruption, all-zero clean row, and nonfinite t_ts.
    from epo.triton_dev.lm_helpers.system.blocks import _adjoint_bad_rows

    b_ec = torch.eye(6, device="cuda", dtype=torch.float64).repeat(5, 1, 1)
    b_ec[0].zero_()
    b_ec[1, :2, :2] = torch.tensor(
        [[1.0, 1.001], [1.001, 1.0]], device="cuda", dtype=torch.float64
    )
    b_ec[2] = b_ec[1] * 1e-34
    b_ec[3].zero_()
    b_ec[3, 0, 1] = b_ec[3, 1, 0] = 1.0
    t_ec = torch.zeros(5, 3, device="cuda")
    t_ec[4, 0] = float("nan")
    assert _adjoint_bad_rows(b_ec, b_ec, t_ec).tolist() == [0, 1, 1, 1, 1]

    assert dt_tgt_calls > c_after_4
    c_before_inf = dt_tgt_calls
    with torch.inference_mode():
        lm_system(base, geo_p, rows_p, n_c, num_pairs, backend="triton", **kw)
    assert dt_tgt_calls == c_before_inf + 1


def test_schur_reduce_sm75_precision_guard(monkeypatch):
    """Pre-Ampere (SM75) GPUs fall back to ``ieee`` precision in ``schur_reduce_triton``."""
    from epo.lm_helpers.solve import solve_schur
    from epo.triton_dev.lm_helpers import solve as triton_solve

    base, geo, rows, num_pairs = _cuda_problem(seed=71, n_img=6, n_pts=256)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)
    _, H, g, land = lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)
    active = torch.ones(n_c, dtype=torch.bool, device="cuda")
    ref = solve_schur(H, g, land, 1e-2, active)

    seen = []
    orig = triton_solve._schur_reduce_kernel

    class _Spy:
        def __getitem__(self, grid):
            fn = orig[grid]

            def _call(*a, **k):
                seen.append(k.get("PRECISION"))
                return fn(*a, **k)

            return _call

    prev = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda dev=None: (7, 5)
        )
        monkeypatch.setattr(triton_solve, "_schur_reduce_kernel", _Spy())
        out = solve_schur(H, g, land, 1e-2, active)
    finally:
        torch.set_float32_matmul_precision(prev)

    assert seen == ["ieee"]
    for a_t, b_t in zip(out, ref, strict=True):
        assert torch.allclose(a_t, b_t, rtol=1e-5, atol=1e-6)


def test_direct_fallback_sm80_sm90_dispatch(monkeypatch):
    """SM80/SM90 avoid Triton's FP64 MMAv2 largeK assertion via USE_DOT64=False."""
    from epo.lm_helpers import system as lms
    from epo.triton_dev.lm_helpers.system import blocks as tblocks

    base, geo, rows, num_pairs = _cuda_problem(seed=73, n_img=4, n_pts=128)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)

    # Force direct fallback on every row so both USE_DOT64 paths execute on GPU.
    orig_bad = tblocks._adjoint_bad_rows
    monkeypatch.setattr(
        tblocks,
        "_adjoint_bad_rows",
        lambda H_tt, H_ss, t_ts, tol=5e-6: torch.ones(
            H_tt.shape[0], device=H_tt.device, dtype=torch.uint8
        ),
    )
    _, H_ref, g_ref, l_ref = lm_system(
        base, geo, rows, n_c, num_pairs, backend="torch", **kw
    )
    seen = []
    orig_k = tblocks._dt_direct_fallback_kernel

    class _Spy:
        def __getitem__(self, grid):
            fn = orig_k[grid]

            def _call(*a, **k):
                seen.append((k.get("USE_DOT64"), k.get("BLOCK_P")))
                return fn(*a, **k)

            return _call

    # Verify pure dispatch table across architectures without launching unsupported
    # USE_DOT64=True kernels on real SM80/SM90 hardware.
    for cc, expected_dot64 in (
        ((8, 0), False),
        ((9, 0), False),
        ((10, 0), False),
        ((10, 3), False),
        ((7, 5), True),
        ((8, 6), True),
        ((8, 9), True),
        ((12, 0), True),
    ):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda dev=None, c=cc: c
        )
        assert tblocks._fallback_dot64(base["q"].device) is expected_dot64

    monkeypatch.undo()
    real_cc = torch.cuda.get_device_capability(base["q"].device)
    monkeypatch.setattr(lms, "_DT_TGT_MIN_TARGET_BYTES", 0)
    monkeypatch.setattr(
        tblocks,
        "_adjoint_bad_rows",
        lambda H_tt, H_ss, t_ts, tol=5e-6: torch.ones(
            H_tt.shape[0], device=H_tt.device, dtype=torch.uint8
        ),
    )
    monkeypatch.setattr(tblocks, "_dt_direct_fallback_kernel", _Spy())
    exec_cases = [(False, (False, 8))]
    if real_cc not in ((8, 0), (9, 0)):
        exec_cases.append((True, (True, 32)))
    for use_dot64, expected in exec_cases:
        seen.clear()
        monkeypatch.setattr(tblocks, "_fallback_dot64", lambda _dev, v=use_dot64: v)
        _, H_tri, g_tri, l_tri = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", **kw
        )
        assert seen == [expected]
        assert (H_tri - H_ref).abs().max() < 1e-4 * H_ref.abs().max()
        assert (g_tri - g_ref).abs().max() < 1e-4 * g_ref.abs().max()
        assert (l_tri["V"] - l_ref["V"]).abs().max() < 1e-4 * l_ref[
            "V"
        ].abs().max().clamp(min=1.0)
    monkeypatch.setattr(tblocks, "_adjoint_bad_rows", orig_bad)


def test_dt_tgt_byte_gate_dispatch_plans_and_keys(monkeypatch):
    """Per-target byte gate cleanly splits small-canvas direct blocks from large
    target-major DT adjoint, keeps ``_tgt_plan`` safe across ``dt_idx`` swaps,
    and propagates gate/group/level changes into ``_triton_prime_key``,
    ``_prime_oriented``, and ``_reads_key``.
    """
    from types import SimpleNamespace

    import epo.epolm as epo_lm
    from epo.epolm import EPOLM
    from epo.lm_helpers import system as lms

    # 1. Pure byte-gate table (meta tensors: exact boundary + magnified_attach L > 0).
    thr = lms._DT_TGT_MIN_TARGET_BYTES
    assert thr == 8 * 2**20
    cases = [
        # (N_slots, H, W, dtype, dt_k, has_site, expected)
        (20, 128, 416, torch.float32, 1, False, False),  # KITTI 416 iso
        (160, 128, 416, torch.int16, 8, True, False),  # KITTI 416 8-bin+site
        (160, 312, 416, torch.int16, 8, True, False),  # Spires 416 8-bin+site
        (200, 384, 512, torch.int16, 8, True, False),  # 512 4:3 8-bin+site + L slots
        (160, 512, 512, torch.int16, 8, True, False),  # 512 1:1 8-bin+site (7 MiB)
        (80, 480, 640, torch.int16, 8, False, False),  # 640 4:3 8-bin (4.69 MiB)
        (80, 480, 640, torch.int16, 8, True, True),  # 640 4:3 8-bin+site (8.20 MiB)
        (160, 576, 1024, torch.float32, 1, False, False),  # 1024 16:9 iso (2.25 MiB)
        (160, 576, 1024, torch.int16, 8, False, True),  # 1024 16:9 8-bin (9.00 MiB)
        (
            160,
            576,
            1024,
            torch.int16,
            8,
            True,
            True,
        ),  # 1024 16:9 8-bin+site (15.75 MiB)
        (160, 768, 1024, torch.int16, 8, True, True),  # 1024 4:3 8-bin+site (21.00 MiB)
    ]
    for n_slots, h, w, dtype, dt_k, has_site, expected in cases:
        dt_m = torch.empty((n_slots, 1, h, w), device="meta", dtype=dtype)
        site_m = (
            torch.empty(
                (max(1, n_slots // dt_k), h, w, 3), device="meta", dtype=torch.float32
            )
            if has_site
            else None
        )
        assert lms.dt_tgt_eligible(dt_m, dt_k, site_m) is expected
    # Exact boundary: threshold - 1 -> False, threshold -> True; level slots L do not inflate.
    dt_b = torch.empty((10, 1, 1, thr // 4), device="meta", dtype=torch.float32)
    dt_b_m1 = torch.empty((10, 1, 1, thr // 4 - 1), device="meta", dtype=torch.float32)
    dt_b_extra = torch.empty(
        (50, 1, 1, thr // 4 - 1), device="meta", dtype=torch.float32
    )
    assert lms.dt_tgt_eligible(dt_b, 1, None) is True
    assert lms.dt_tgt_eligible(dt_b_m1, 1, None) is False
    assert lms.dt_tgt_eligible(dt_b_extra, 1, None) is False

    # 2. Dispatch & bitwise parity on small canvas: gate OFF bypasses dt_tgt across all modes
    #    and matches explicit _group_triton bitwise; gate ON enters dt_tgt across all modes.
    base, geo, rows, num_pairs = _cuda_problem(seed=79, n_img=6, n_pts=128)
    N = base["q"].shape[0]
    C = base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    cams = torch.tensor([i % C for i in range(N)], device="cuda", dtype=torch.long)
    kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)

    dt_calls = 0
    orig_dt = lms.lm_rows_dt_tgt_triton

    def spy_dt(*a, **k):
        nonlocal dt_calls
        dt_calls += 1
        return orig_dt(*a, **k)

    monkeypatch.setattr(lms, "lm_rows_dt_tgt_triton", spy_dt)
    _, H_off, g_off, l_off = lm_system(
        base, geo, rows, n_c, num_pairs, backend="triton", landmarks=True, **kw
    )
    lm_system(base, geo, rows, n_c, num_pairs, backend="triton", landmarks=False, **kw)
    lm_system(
        base,
        geo,
        rows,
        n_c,
        num_pairs,
        backend="triton",
        landmarks=True,
        pose_only=True,
        **kw,
    )
    lm_system(
        base, geo, rows, n_c, num_pairs, backend="triton", landmarks=False,
        scale_only=True, scale_lens=(cams, C), **kw,
    )  # fmt: skip
    assert dt_calls == 0

    # Compare H_off, g_off bitwise against explicit _group_triton.
    R = lms.quat_to_rotmat(base["q"])
    t_vec = base["t"]
    rel = lms.relative_pose(
        R[rows["src"]], t_vec[rows["src"]], R[rows["tgt"]], t_vec[rows["tgt"]]
    )
    rc = lms._triton_cost(base, geo, rows, rel, None, CLAMP, DELTA, MIN_DEPTH)
    land_ref = lms._new_landmarks(
        rows,
        *base["a"].shape,
        n_c,
        base["q"].device,
        base["q"].dtype,
        True,
        triton=True,
    )
    blocks_ref = [
        lms._group_triton(
            base, geo, rows, grp, rel, land_ref, rc, CLAMP, DELTA, MIN_DEPTH
        )
        for grp in lms._groups(rows, True, 512)
    ]
    H_dir, g_dir = lms._assemble(
        rows, blocks_ref, True, (n_c, base["q"].device, base["q"].dtype), num_pairs
    )
    assert torch.equal(H_off, H_dir)
    assert torch.equal(g_off, g_dir)
    assert torch.equal(l_off["V"], land_ref["V"])

    with monkeypatch.context() as mp:
        mp.setattr(lms, "_DT_TGT_MIN_TARGET_BYTES", 0)
        lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", landmarks=True, **kw
        )
        lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", landmarks=False, **kw
        )
        lm_system(
            base,
            geo,
            rows,
            n_c,
            num_pairs,
            backend="triton",
            landmarks=True,
            pose_only=True,
            **kw,
        )
        lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", landmarks=False,
            scale_only=True, scale_lens=(cams, C), **kw,
        )  # fmt: skip
    assert dt_calls == 4

    # 3. _tgt_plan rebuilds on dt_idx tensor replacement AND on in-place mutation.
    M = rows["src"].shape[0]
    rows_p = {**rows, "plans": {}}
    dt_idx_a = torch.arange(M, device="cuda", dtype=torch.int32)
    rows_p["dt_idx"] = dt_idx_a
    p_a = lms._tgt_plan(rows_p, max_rows=M, use_dt_idx=True)
    assert torch.equal(p_a[0][0][0], torch.arange(M, device="cuda", dtype=torch.int32))
    # Replace with reversed tensor (freeing old reference).
    rows_p["dt_idx"] = torch.arange(M - 1, -1, -1, device="cuda", dtype=torch.int32)
    del dt_idx_a
    p_b = lms._tgt_plan(rows_p, max_rows=M, use_dt_idx=True)
    assert torch.equal(
        p_b[0][0][0], torch.arange(M - 1, -1, -1, device="cuda", dtype=torch.int32)
    )
    # In-place mutation increments _version and rebuilds plan.
    rows_p["dt_idx"].copy_(torch.arange(M, device="cuda", dtype=torch.int32))
    p_c = lms._tgt_plan(rows_p, max_rows=M, use_dt_idx=True)
    assert torch.equal(p_c[0][0][0], torch.arange(M, device="cuda", dtype=torch.int32))

    # 4. _triton_prime_key, _prime_oriented (512 -> 1024), and _reads_key track dt_tgt/groups/lvl.
    lm = EPOLM.__new__(EPOLM)
    lm.lm_backend = "triton"
    lm.depth_mode = "pixel"
    lm.num_pairs = num_pairs
    lm.n_params = n_c
    lm.sampled_depth = SimpleNamespace(depth=geo["depth"], min_depth=MIN_DEPTH)
    lm.intrinsics = SimpleNamespace(k_params=geo["k_params"], aspect=geo.get("aspect"))
    lm.edges_padded = SimpleNamespace(params=geo["edges"])
    lm.pad_masks = SimpleNamespace(params=geo["pad"])
    lm.images_hw = SimpleNamespace(params=geo["hw"])
    lm.dt_fields = SimpleNamespace(params=geo["dt_fields"])
    lm._rows = dict(rows)
    lm._depth_free = True
    lm._on = {
        "fields": torch.empty((N * 8, 1, 384, 512), device="cuda", dtype=torch.int16),
        "bins": torch.zeros(
            (M, geo["depth"].shape[1]), device="cuda", dtype=torch.uint8
        ),
        "k": 8,
    }
    lm._site = None
    lm._fstage = None
    lm._pp_prior = None
    lm._on_primed = False
    lm._on_untimed = 0.0
    lm._live_bound = lambda: None
    lm._sync = lambda: None
    k_512 = lm._triton_prime_key(base)
    rk_512 = lm._reads_key()

    # Switching to 1024x768 oriented changes both _triton_prime_key and _reads_key.
    lm._on = {
        **lm._on,
        "fields": torch.empty((N * 8, 1, 768, 1024), device="cuda", dtype=torch.int16),
    }
    k_1024 = lm._triton_prime_key(base)
    rk_1024 = lm._reads_key()
    assert k_512 != k_1024
    assert rk_512[1][-1] is False and rk_1024[1][-1] is True

    # Mixed free/frozen groups and magnified_attach ("lvl") also change _triton_prime_key.
    lm._rows["groups"] = [
        (slice(0, 1), 0, 1, True),
        (slice(1, M), 1, N, False),
    ]
    k_mixed = lm._triton_prime_key(base)
    assert k_mixed != k_1024
    lm._rows["ext"] = True
    k_ext = lm._triton_prime_key(base)
    lm._rows["lvl"] = torch.zeros(M, device="cuda", dtype=torch.int32)
    k_lvl = lm._triton_prime_key(base)
    assert k_lvl != k_ext

    # _prime_oriented does NOT short-circuit when _on_primed=True but pkey changes (512 -> 1024).
    primed_bak = set(epo_lm._TRITON_PRIMED)
    try:
        epo_lm._TRITON_PRIMED.clear()
        eval_calls = []
        lm._evaluate = lambda *a, **k: eval_calls.append(a[1])
        lm._on_primed = False
        lm._rows["groups"] = rows["groups"]
        lm._rows.pop("lvl", None)
        lm._rows["ext"] = False
        lm._on["fields"] = torch.empty(
            (N * 8, 1, 384, 512), device="cuda", dtype=torch.int16
        )
        lm._prime_oriented(base, {})
        assert len(eval_calls) == 3 and lm._on_primed is True
        # Same pkey -> O(1) skip.
        lm._prime_oriented(base, {})
        assert len(eval_calls) == 3
        # Fine stage 1024 -> new pkey -> MUST prime even without manually clearing _on_primed.
        lm._on["fields"] = torch.empty(
            (N * 8, 1, 768, 1024), device="cuda", dtype=torch.int16
        )
        lm._prime_oriented(base, {})
        assert len(eval_calls) == 6
    finally:
        epo_lm._TRITON_PRIMED.clear()
        epo_lm._TRITON_PRIMED.update(primed_bak)
