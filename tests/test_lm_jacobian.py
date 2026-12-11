"""Analytic LM Jacobian of ``epo.epolm`` vs autograd through the torch reference path.

Synthetic CPU/float64 problem: random poses, two cameras, per-image depth
correction, a random distance field. The gradient assembled by
``lm_system`` (``g = sum w r J``) must match ``d cost / d delta`` obtained by
autograd through ``unproject_2D_to_world`` -> ``project_and_sample_logic``
-> ``compute_chunk_loss_logic`` (the same chain ``EPO.forward`` runs on the
``torch`` backend), block by block: source/target rotation and translation,
both focal scales and the source ``(a, b)``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

from epo.helpers.reprojection import project_and_sample_logic, unproject_2D_to_world
from epo.lm_helpers import (
    build_rows,
    lm_row_terms,
    lm_system,
    quat_mul,
    quat_to_rotmat,
    rotmat_to_quat,
    rotvec_to_quat,
    solve_schur,
)
from epo.lm_helpers.system import _row_inputs, _row_k1, with_principal_point
from epo.losses.dt_loss import compute_chunk_loss_logic

DT = torch.float64
CLAMP, DELTA, MIN_DEPTH = 6.0, 1.0, 1e-3


def _skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack(
        [
            torch.stack([z, -v[..., 2], v[..., 1]], -1),
            torch.stack([v[..., 2], z, -v[..., 0]], -1),
            torch.stack([-v[..., 1], v[..., 0], z], -1),
        ],
        -2,
    )


def _make_problem(
    seed=0, n_img=4, n_pts=96, canvas=40, per_pixel=False, p_pair=1.0, rows_kw=None,
    aspect=None,
):  # fmt: skip
    """Random problem; ``p_pair < 1`` keeps each pair with that probability.

    ``aspect``: per-camera ``f_y / f_x`` (``geo["aspect"]``); ``None`` leaves
    it out (square pixels).
    """
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.rand(*shape, generator=g, dtype=DT)

    def randn(*shape):
        return torch.randn(*shape, generator=g, dtype=DT)

    R0 = torch.linalg.matrix_exp(_skew(0.1 * randn(n_img, 3)))
    base = {
        "q": rotmat_to_quat(R0),
        "t": 0.2 * randn(n_img, 3),
        "alpha": torch.tensor([0.02, -0.03], dtype=DT),
    }
    if per_pixel:
        base["a"] = 0.05 * randn(n_img, n_pts)
    else:
        base["ab"] = 0.05 * randn(n_img, 2)
    hw = torch.full((n_img, 2), canvas, dtype=torch.int32)
    hw[-1, 0] = canvas - 4  # one shorter image on the padded canvas
    geo = {
        "k_params": torch.tensor([[35.0, 19.5, 19.5], [30.0, 19.5, 17.5]], dtype=DT),
        "edges": torch.stack(
            [rnd(n_img, n_pts) * (canvas - 1), rnd(n_img, n_pts) * (canvas - 5)], -1
        ),
        "depth": 1.0 + 2.0 * rnd(n_img, n_pts),
        "pad": rnd(n_img, n_pts) > 0.1,
        "hw": hw,
        "dt_fields": 8.0 * rnd(n_img, 1, canvas, canvas),
    }
    image_cam = torch.arange(n_img) * 2 // n_img  # two cameras
    pairs = [
        (i, j, image_cam[i], image_cam[j])
        for i in range(n_img)
        for j in range(i + 1, n_img)
        if p_pair >= 1.0 or rnd(1).item() < p_pair
    ]
    vg = torch.tensor(pairs, dtype=torch.long)
    rows = build_rows(vg, n_img, 2, torch.device("cpu"), **(rows_kw or {}))
    if aspect is not None:
        geo["aspect"] = torch.tensor(aspect, dtype=DT)
    return base, geo, rows, vg.shape[0]


def _reference(delta, base, geo, rows, num_pairs):
    """EPO loss along the LM tangent step ``delta`` via the torch reference ops.

    EPO's GD camera: ``K[1, 1] = f * geo["aspect"]`` when given, and with
    ``base["k1"]`` its SIMPLE_RADIAL path (the k1 block of ``delta`` then
    moves it; without, the pinhole reference ignores that block).
    """
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    dpose = delta[: 6 * N].reshape(N, 6)
    Rd = torch.linalg.matrix_exp(_skew(dpose[:, :3]))
    R = Rd @ quat_to_rotmat(base["q"])
    t = (Rd @ base["t"][..., None])[..., 0] + dpose[:, 3:]
    alpha = base["alpha"] + delta[6 * N : 6 * N + C]
    k1 = base["k1"] + delta[6 * N + C : 6 * N + 2 * C] if "k1" in base else None
    if "a" in base:  # per-pixel scale
        a = base["a"] + delta[6 * N + 5 * C :].reshape(base["a"].shape)
        ab = (a, torch.zeros_like(a))
    else:
        ab = base["ab"] + delta[6 * N + 5 * C :].reshape(N, 2)
        ab = (ab[:, 0:1], ab[:, 1:2])
    P = torch.eye(4, dtype=DT).repeat(N, 1, 1)
    P[:, :3, :3] = R
    P[:, :3, 3] = t
    k = geo["k_params"]
    f = k[:, 0] * (1 + alpha)
    fy = f * geo["aspect"] if "aspect" in geo else f
    K = torch.zeros(C, 3, 3, dtype=DT)
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = (
        f,
        fy,
        k[:, 1],
        k[:, 2],
        1.0,
    )
    zc = (geo["depth"] * (1 + ab[0]) + ab[1]).clamp(min=MIN_DEPTH)
    src, tgt, cam_s, cam_t = rows["src"], rows["tgt"], rows["cam_s"], rows["cam_t"]
    xyz = unproject_2D_to_world(
        geo["edges"][src], K[cam_s], zc[src], P[src], backend="torch",
        k1=None if k1 is None else k1[cam_s],
    )  # fmt: skip
    res, inside = project_and_sample_logic(
        xyz,
        K[cam_t],
        P[tgt],
        geo["hw"][tgt],
        geo["dt_fields"],
        dt_indices=tgt,
        backend="torch",
        k1=None if k1 is None else k1[cam_t],
    )
    valid = geo["pad"][src] & inside
    s, n = compute_chunk_loss_logic(res, valid, clamp_max=CLAMP, huber_delta=DELTA)
    return (s / n.clamp(min=1)).sum() / num_pairs, res, valid


def test_quaternion_helpers():
    """exp map, matrix round trip and Hamilton product agree with matrix_exp."""
    g = torch.Generator().manual_seed(1)
    v = (
        torch.randn(64, 3, generator=g, dtype=DT)
        * torch.rand(64, 1, generator=g, dtype=DT)
        * 3
    )
    v[0] = 0.0
    v[1] = 1e-8
    R = torch.linalg.matrix_exp(_skew(v))
    assert torch.allclose(quat_to_rotmat(rotvec_to_quat(v)), R, atol=1e-12)
    assert torch.allclose(quat_to_rotmat(rotmat_to_quat(R)), R, atol=1e-12)
    a, b = rotvec_to_quat(v[2:3]), rotvec_to_quat(v[3:4])
    assert torch.allclose(quat_to_rotmat(quat_mul(a, b)), R[2:3] @ R[3:4], atol=1e-12)


def test_cost_and_residuals_match_reference():
    """``lm_system`` cost equals the torch-backend EPO loss at the same point."""
    base, geo, rows, num_pairs = _make_problem()
    n_params = 8 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    cost, _, _, _ = lm_system(
        base,
        geo,
        rows,
        n_params,
        num_pairs,
        need_jac=False,
        clamp_max=CLAMP,
        huber_delta=DELTA,
        min_depth=MIN_DEPTH,
    )
    ref_cost, _, _ = _reference(
        torch.zeros(n_params, dtype=DT), base, geo, rows, num_pairs
    )
    assert torch.allclose(cost, ref_cost.double(), rtol=1e-9, atol=1e-12), (
        cost,
        ref_cost,
    )


def test_gradient_matches_autograd():
    """``g = sum w r J`` matches autograd of the reference loss, block by block."""
    base, geo, rows, num_pairs = _make_problem()
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_params = 8 * N + 5 * C
    _, _, g, _ = lm_system(
        base,
        geo,
        rows,
        n_params,
        num_pairs,
        need_jac=True,
        clamp_max=CLAMP,
        huber_delta=DELTA,
        min_depth=MIN_DEPTH,
    )
    delta = torch.zeros(n_params, dtype=DT, requires_grad=True)
    ref_cost, _, valid = _reference(delta, base, geo, rows, num_pairs)
    assert valid.float().mean() > 0.3, "too few valid residuals for a meaningful check"
    (g_ref,) = torch.autograd.grad(ref_cost, delta)
    scale = g_ref.abs().max()
    blocks = {
        "pose": slice(0, 6 * N),
        "alpha": slice(6 * N, 6 * N + C),
        "ab": slice(6 * N + 5 * C, n_params),
    }
    for name, sl in blocks.items():
        err = (g[sl] - g_ref[sl]).abs().max() / scale
        assert err < 1e-8, f"{name}: rel err {err:.2e}"
    # Per local column family inside the pose block (rotation vs translation).
    pose = (g[: 6 * N] - g_ref[: 6 * N]).reshape(N, 6).abs() / scale
    assert pose[:, :3].max() < 1e-8, "rotation block"
    assert pose[:, 3:].max() < 1e-8, "translation block"


def test_gauss_newton_hessian_is_psd_and_symmetric():
    """``H = sum w J J^T`` is symmetric PSD (float64, before any damping)."""
    base, geo, rows, num_pairs = _make_problem(seed=3)
    n_params = 8 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    _, H, _, _ = lm_system(
        base,
        geo,
        rows,
        n_params,
        num_pairs,
        need_jac=True,
        clamp_max=CLAMP,
        huber_delta=DELTA,
        min_depth=MIN_DEPTH,
    )
    assert torch.allclose(H, H.T, atol=1e-12)
    assert torch.linalg.eigvalsh(H).min() > -1e-10


def test_pixel_gradient_matches_autograd():
    """Per-pixel mode: camera gradient and landmark gradient match autograd."""
    base, geo, rows, num_pairs = _make_problem(per_pixel=True)
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    P = base["a"].shape[1]
    n_c = 6 * N + 5 * C
    _, _, g, land = lm_system(
        base, geo, rows, n_c, num_pairs, need_jac=True,
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
    )  # fmt: skip
    delta = torch.zeros(n_c + N * P, dtype=DT, requires_grad=True)
    ref_cost, _, _ = _reference(delta, base, geo, rows, num_pairs)
    (g_ref,) = torch.autograd.grad(ref_cost, delta)
    scale = g_ref.abs().max()
    cam = slice(0, 6 * N + C)  # poses and focal scales (k1: see below)
    assert (g[cam] - g_ref[cam]).abs().max() / scale < 1e-8, "camera block"
    err_l = (land["g"].reshape(-1) - g_ref[n_c:]).abs().max() / scale
    assert err_l < 1e-8, f"landmark block: rel err {err_l:.2e}"
    assert (land["g"] != 0).any(), "degenerate: no landmark gradient at all"


def _row_k(base, rows):
    """Per-row radial terms of ``base`` for :func:`lm_row_terms`."""
    sl = slice(0, rows["src"].shape[0])
    (k1_s, k1_t), (k2_s, k2_t) = _row_k1(base, rows, sl), _row_k1(base, rows, sl, "k2")
    return {"k1_s": k1_s, "k1_t": k1_t, "k2_s": k2_s, "k2_t": k2_t}


def _dense_system(base, geo, rows, num_pairs, n_c):
    """Full ``(H, g)`` over cameras and every edge, from the explicit Jacobian."""
    N, P = base["a"].shape
    M = rows["src"].shape[0]
    R = quat_to_rotmat(base["q"])
    geo = with_principal_point(base, geo)
    _, _, r, w, J = lm_row_terms(
        *_row_inputs(base, geo, rows, slice(0, M), R, base["t"]),
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH, need_jac=True,
        ext=rows["ext"], **_row_k(base, rows),
    )  # fmt: skip
    Jf = torch.zeros(M * P, n_c + N * P, dtype=DT)
    ridx = torch.arange(M * P)
    nc = rows["n_cam"]
    cam_cols = rows["gidx"][:, None, :nc].expand(M, P, nc).reshape(M * P, nc)
    # accumulate: a pair whose images share a camera maps alpha_s and
    # alpha_t (k1_s and k1_t) to the same column
    Jf.index_put_(
        (ridx[:, None].expand(-1, nc), cam_cols),
        J[..., :nc].reshape(M * P, nc),
        accumulate=True,
    )
    land_cols = (n_c + rows["src"][:, None] * P + torch.arange(P)[None]).reshape(-1)
    Jf[ridx, land_cols] = J[..., nc].reshape(-1)
    W = w.reshape(-1)
    return Jf.T @ (Jf * W[:, None]) / num_pairs, Jf.T @ (W * r.reshape(-1)) / num_pairs


def _check_schur_step(base, geo, rows, num_pairs, active_c, free_l, lam):
    """``solve_schur`` against the damped solve of the full system."""
    N, P = base["a"].shape
    n_c = active_c.shape[0]
    _, H, g, land = lm_system(
        base, geo, rows, n_c, num_pairs, need_jac=True,
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
    )  # fmt: skip
    Hf, gf = _dense_system(base, geo, rows, num_pairs, n_c)
    assert torch.allclose(Hf[:n_c, :n_c], H, atol=1e-12)
    assert torch.allclose(gf[:n_c], g, atol=1e-12)
    assert torch.allclose(Hf.diagonal()[n_c:][free_l], land["h"].reshape(-1)[free_l])
    assert torch.allclose(gf[n_c:][free_l], land["g"].reshape(-1)[free_l])
    # Same damping as solve_schur / solve_damped: lam * diag with floors.
    floor_rel = 1e-5
    diag_c = H.diagonal()
    damp = torch.empty(Hf.shape[0], dtype=DT)
    damp[:n_c] = (lam * diag_c).clamp(min=floor_rel * diag_c[active_c].max())
    damp[n_c:] = lam * Hf.diagonal()[n_c:] + floor_rel * land["h"].max()
    idx = torch.cat([active_c, free_l]).nonzero().squeeze(1)
    ref = torch.zeros(Hf.shape[0], dtype=DT)
    ref[idx] = torch.linalg.solve((Hf + torch.diag(damp))[idx][:, idx], -gf[idx])
    dc, dl = solve_schur(H, g, land, lam, active_c, floor_rel)
    scale = ref.abs().max()
    assert (dc - ref[:n_c]).abs().max() / scale < 1e-9, "camera step"
    assert (dl.reshape(-1) - ref[n_c:]).abs().max() / scale < 1e-9, "depth step"
    return land


def test_schur_step_matches_dense_solve():
    """Schur-reduced LM step equals the step of the full damped system."""
    base, geo, rows, num_pairs = _make_problem(seed=5, per_pixel=True)
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    active_c = torch.ones(6 * N + 5 * C, dtype=torch.bool)
    active_c[:6] = False
    free_l = torch.ones(base["a"].numel(), dtype=torch.bool)
    _check_schur_step(base, geo, rows, num_pairs, active_c, free_l, lam=1e-2)


def _sparse_kw(n_img):
    """Frozen depths on every 4th image, and some images that are no source."""
    i = torch.arange(n_img)
    free = i % 4 != 0
    return {"free_depth": free, "src_ok": ~free | (i % 7 != 3)}


def test_schur_step_sparse_frozen():
    """Same on a sparse viewgraph with frozen depths and depth-less sources.

    The images have uneven row counts, so the landmark layout packs them into
    several buckets, padding the narrower images of each; frozen images and
    images that cannot be a source own no ``V`` rows at all.
    """
    n_img = 40
    kw = _sparse_kw(n_img)
    base, geo, rows, num_pairs = _make_problem(
        seed=7, n_img=n_img, n_pts=12, per_pixel=True, p_pair=0.25, rows_kw=kw
    )
    widths = [{rows["D"][i] for i in idx.tolist()} for idx, _, _ in rows["buckets"]]
    assert len(widths) > 2 and max(map(len, widths)) > 1, "layout not exercised"
    active_c = torch.ones(6 * n_img + 10, dtype=torch.bool)
    active_c[: 6 * n_img].view(n_img, 6)[~kw["free_depth"]] = False
    free_l = kw["free_depth"][:, None].expand(-1, 12).reshape(-1)
    land = _check_schur_step(base, geo, rows, num_pairs, active_c, free_l, lam=1e-3)
    assert not land["h"][~kw["free_depth"]].any(), "frozen depth has terms"


@pytest.mark.parametrize("ext", [False, True])
def test_landmark_layout_sums_shared_intrinsics(ext):
    """A same-camera target's intrinsic ``V`` rows are the source's own.

    Such a row carries only the target pose (``D_i`` grows by 6, by ``W``
    for a cross-camera row), so each pose and the source camera's
    intrinsics appear once in an image's block; the Schur tests above check
    the algebra.
    """
    n_img = 40
    kw = {**_sparse_kw(n_img), "ext": ext}
    rows = _make_problem(seed=7, n_img=n_img, n_pts=12, p_pair=0.25, rows_kw=kw)[2]
    W = len(rows["own"])
    same = (rows["cam_s"] == rows["cam_t"]).long()
    width = torch.zeros(n_img, dtype=torch.long)
    width.index_add_(0, rows["src"], W - (W - 6) * same)
    for idx, Db, off in rows["buckets"]:
        g = rows["land_gidx"][off : off + idx.shape[0] * Db].view(-1, Db)
        for i, gi in zip(idx.tolist(), g, strict=False):
            assert rows["D"][i] == W + width[i] == (gi >= 0).sum(), i
            own = rows["gidx"][rows["starts"][i]][rows["own"]]
            pose = gi[(gi >= 0) & (gi < 6 * n_img)]
            assert pose.unique().shape[0] == pose.shape[0], i
            assert (gi[:, None] == own).sum(0).eq(1).all(), i
    assert 0 < same.sum() < same.shape[0], "both kinds of rows"


def test_pixel_camera_system_without_landmarks():
    """``landmarks=False`` (pose phase) gives the same camera block."""
    base, geo, rows, num_pairs = _make_problem(seed=6, per_pixel=True)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    cost, H, g, land = lm_system(base, geo, rows, n_c, num_pairs, **kw)
    cost2, H2, g2, land2 = lm_system(
        base, geo, rows, n_c, num_pairs, landmarks=False, chunk_rows=3, **kw
    )
    assert land is not None and land2 is None
    assert torch.allclose(cost, cost2, atol=1e-12)
    assert torch.allclose(H, H2, atol=1e-12)
    assert torch.allclose(g, g2, atol=1e-12)


def _distorted(per_pixel, seed=8):
    """A problem with non-zero radial distortion on both cameras."""
    base, geo, rows, num_pairs = _make_problem(seed=seed, per_pixel=per_pixel)
    base["k1"] = torch.tensor([0.08, -0.05], dtype=DT)
    return base, geo, rows, num_pairs


def _lm_cost(delta, base, geo, rows, num_pairs):
    """``lm_system`` cost after the LM's own tangent step (left perturbation)."""
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    dpose = delta[: 6 * N].reshape(N, 6)
    Rd = torch.linalg.matrix_exp(_skew(dpose[:, :3]))
    p = {
        "q": rotmat_to_quat(Rd @ quat_to_rotmat(base["q"])),
        "t": (Rd @ base["t"][..., None])[..., 0] + dpose[:, 3:],
        "alpha": base["alpha"] + delta[6 * N : 6 * N + C],
        "k1": base["k1"] + delta[6 * N + C : 6 * N + 2 * C],
    }
    if "k2" in base:
        p["k2"] = base["k2"] + delta[6 * N + 2 * C : 6 * N + 3 * C]
    if "c" in base:  # principal point (cx | cy blocks)
        p["c"] = base["c"] + delta[6 * N + 3 * C : 6 * N + 5 * C].view(2, C).T
    key = "a" if "a" in base else "ab"
    p[key] = base[key] + delta[6 * N + 5 * C :].reshape(base[key].shape)
    n = 6 * N + 5 * C + (0 if key == "a" else 2 * N)
    return lm_system(
        p, geo, rows, n, num_pairs, need_jac=False,
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
    )[0]  # fmt: skip


def test_distortion_gradient_matches_autograd():
    """With ``k1 != 0`` the analytic gradient (incl. both k1 columns and, per
    pixel, the landmark terms) matches autograd of the distorted cost."""
    for per_pixel in (False, True):
        base, geo, rows, num_pairs = _distorted(per_pixel)
        N, C = base["q"].shape[0], base["alpha"].shape[0]
        n_c = 6 * N + 5 * C
        n = n_c if per_pixel else n_c + 2 * N
        _, _, g, land = lm_system(
            base, geo, rows, n, num_pairs, need_jac=True,
            clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
        )  # fmt: skip
        n_d = base["a"].numel() if per_pixel else 2 * N
        delta = torch.zeros(n_c + n_d, dtype=DT, requires_grad=True)
        (g_ref,) = torch.autograd.grad(
            _lm_cost(delta, base, geo, rows, num_pairs), delta
        )
        scale = g_ref.abs().max()
        k1 = slice(6 * N + C, 6 * N + 2 * C)
        assert g_ref[k1].abs().max() > 1e-3 * scale, "degenerate: k1 has no gradient"
        err_c = (g[:n_c] - g_ref[:n_c]).abs().max() / scale
        assert err_c < 1e-8, f"cameras ({per_pixel})"
        g_d = land["g"].reshape(-1) if per_pixel else g[n_c:]
        assert (g_d - g_ref[n_c:]).abs().max() / scale < 1e-8, f"depth ({per_pixel})"


def test_k2_gradient_matches_autograd():
    """With a fixed second radial term ``k2`` the analytic gradient (both k1
    columns, focal scales, poses and depth) matches autograd."""
    for per_pixel in (False, True):
        base, geo, rows, num_pairs = _distorted(per_pixel, seed=9)
        base["k2"] = torch.tensor([-0.08, 0.05], dtype=DT)
        N, C = base["q"].shape[0], base["alpha"].shape[0]
        n_c = 6 * N + 5 * C
        n = n_c if per_pixel else n_c + 2 * N
        _, _, g, land = lm_system(
            base, geo, rows, n, num_pairs, need_jac=True,
            clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
        )  # fmt: skip
        n_d = base["a"].numel() if per_pixel else 2 * N
        delta = torch.zeros(n_c + n_d, dtype=DT, requires_grad=True)
        (g_ref,) = torch.autograd.grad(
            _lm_cost(delta, base, geo, rows, num_pairs), delta
        )
        scale = g_ref.abs().max()
        b = 6 * N + 2 * C  # base layout: k2 is not a column here (held fixed)
        err_c = (g[:b] - g_ref[:b]).abs().max() / scale
        assert err_c < 1e-8, f"cameras ({per_pixel})"
        g_d = land["g"].reshape(-1) if per_pixel else g[n_c:]
        assert (g_d - g_ref[n_c:]).abs().max() / scale < 1e-8, f"depth ({per_pixel})"


def test_undistort_k2_inverts_distortion():
    """``_undistort`` with ``k2`` inverts ``x_u (1 + k1 r^2 + k2 r^4)`` to
    float64 precision over a phone-like field of view (ScanNet++ iPhone
    radial terms, corner radius ~0.85) and a strong barrel lens."""
    from epo.lm_helpers.residuals import _undistort

    g = torch.Generator().manual_seed(0)
    xu = (torch.rand(2000, generator=g, dtype=DT) - 0.5) * 1.7
    yu = (torch.rand(2000, generator=g, dtype=DT) - 0.5) * 1.3
    for k1, k2 in ((0.065, -0.08), (-0.2, 0.05), (0.0, 0.1)):
        r2 = xu * xu + yu * yu
        s = 1 + k1 * r2 + k2 * r2 * r2
        x, y = _undistort(
            xu * s, yu * s, torch.tensor(k1, dtype=DT), k2=torch.tensor(k2, dtype=DT)
        )
        assert (x - xu).abs().max() < 1e-10 and (y - yu).abs().max() < 1e-10, (k1, k2)


def test_first_branch_rejects_the_far_branch():
    """With ``k1 < 0 < k2`` the slope of ``r s(r^2)`` turns positive again far
    off-axis; those points are not on the first branch. Elsewhere the test is
    the plain slope test."""
    from epo.lm_helpers.residuals import _first_branch

    t = torch.linspace(0, 40, 4001, dtype=DT)
    k1, k2 = torch.tensor(-0.25, dtype=DT), torch.tensor(0.01, dtype=DT)
    g = 1 + 3 * k1 * t + 5 * k2 * t * t
    ok = _first_branch(t, k1, k2)
    t1 = (-3 * k1 - (9 * k1 * k1 - 20 * k2).sqrt()) / (10 * k2)  # first root
    assert bool((g[t > 30] > 0).all()), "setup: slope positive again far out"
    assert torch.equal(ok, t < t1)
    for a, b in ((-0.25, 0.0), (0.1, -0.05), (0.08, 0.02), (-0.05, 0.05)):
        a, b = torch.tensor(a, dtype=DT), torch.tensor(b, dtype=DT)
        expect = (1 + 3 * a * t + 5 * b * t * t > 0).cumprod(0).bool()
        assert torch.equal(_first_branch(t, a, b), expect), (float(a), float(b))


def test_undistort_past_the_fold_is_finite():
    """Past the fold the two-term inverse reports failure and returns a zero
    ray, never NaN / inf (a NaN would poison the whole row block)."""
    from epo.lm_helpers.residuals import _undistort

    rd = torch.linspace(0.0, 3.0, 30001, dtype=torch.float32)
    k1, k2 = torch.tensor(-0.34492629766464233), torch.tensor(0.0)
    x, y, ok = _undistort(rd, torch.zeros_like(rd), k1, k2=k2, return_ok=True)
    assert bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())
    assert bool((x[~ok] == 0).all()) and not bool(ok[-1]) and bool(ok[0])


def test_k2_changes_the_cost():
    """``k2`` reaches the residual (guards against it being dropped)."""
    base, geo, rows, num_pairs = _distorted(True, seed=9)
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    c0 = lm_system(base, geo, rows, 6 * N + 5 * C, num_pairs, need_jac=False, **kw)[0]
    base["k2"] = torch.zeros(C, dtype=DT)
    cz = lm_system(base, geo, rows, 6 * N + 5 * C, num_pairs, need_jac=False, **kw)[0]
    base["k2"] = torch.tensor([-0.08, 0.05], dtype=DT)
    c2 = lm_system(base, geo, rows, 6 * N + 5 * C, num_pairs, need_jac=False, **kw)[0]
    assert abs(float(cz - c0)) < 1e-12 * abs(float(c0))
    assert abs(float(c2 - c0)) > 1e-4 * abs(float(c0))


def test_folded_distortion_is_invalid():
    """With ``k1 < 0`` a point far outside the view whose distorted radius
    folds back into the image is rejected; one inside the view is kept."""
    from epo.lm_helpers.residuals import _reproject_rows

    one = torch.ones(1, dtype=DT)
    k = torch.tensor([[100.0, 50.0, 50.0]], dtype=DT)
    eye = torch.eye(3, dtype=DT)[None]
    zero = torch.zeros(1, 3, dtype=DT)
    # source pixels -> rays (0.2, 0) (in view) and (18.2, 0) (fold: 18.2 *
    # (1 - 0.003 * 18.2^2) ~ 0.11, i.e. pixel ~61 inside a 100 px image)
    xy = torch.tensor([[[70.0, 50.0], [1870.0, 50.0]]], dtype=DT)
    z = torch.ones(1, 2, dtype=DT)
    g = _reproject_rows(
        xy, z, 0 * z, 0 * z, k, 0 * one, k, 0 * one, eye, zero, eye, zero, 1e-3,
        k1_s=0 * one, k1_t=-0.003 * one,
    )  # fmt: skip
    assert bool(g["valid"][0, 0]) and not bool(g["valid"][0, 1])
    assert 0 <= float(g["u"][0, 1]) < 100  # it would have landed in the image


def test_zero_distortion_is_the_pinhole_model():
    """``k1 = 0`` reproduces the pinhole cost and camera gradient exactly."""
    base, geo, rows, num_pairs = _make_problem(seed=9, per_pixel=True)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    c0, H0, g0, _ = lm_system(base, geo, rows, n_c, num_pairs, **kw)
    base["k1"] = torch.zeros(2, dtype=DT)
    c1, H1, g1, _ = lm_system(base, geo, rows, n_c, num_pairs, **kw)
    assert torch.equal(c0, c1) and torch.equal(H0, H1) and torch.equal(g0, g1)


def _extended(per_pixel, seed=10, **kw):
    """Distorted problem in the extended layout: k2 and principal point too."""
    base, geo, rows, num_pairs = _make_problem(
        seed=seed, per_pixel=per_pixel, rows_kw={"ext": True}, **kw
    )
    base["k1"] = torch.tensor([0.08, -0.05], dtype=DT)
    base["k2"] = torch.tensor([-0.06, 0.04], dtype=DT)
    base["c"] = geo["k_params"][:, 1:3] + torch.tensor(
        [[0.7, -0.4], [-0.3, 0.5]], dtype=DT
    )
    return base, geo, rows, num_pairs


def test_extended_gradient_matches_autograd():
    """Extended layout: the analytic gradient of every camera column (incl.
    k2 and the principal point of source and target) and of the depth
    matches autograd."""
    for per_pixel in (False, True):
        base, geo, rows, num_pairs = _extended(per_pixel)
        N, C = base["q"].shape[0], base["alpha"].shape[0]
        n_c = 6 * N + 5 * C
        n = n_c if per_pixel else n_c + 2 * N
        _, _, g, land = lm_system(
            base, geo, rows, n, num_pairs, need_jac=True,
            clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
        )  # fmt: skip
        n_d = base["a"].numel() if per_pixel else 2 * N
        delta = torch.zeros(n_c + n_d, dtype=DT, requires_grad=True)
        (g_ref,) = torch.autograd.grad(
            _lm_cost(delta, base, geo, rows, num_pairs), delta
        )
        scale = g_ref.abs().max()
        for j, name in enumerate(("k2", "cx", "cy")):
            sl = slice(6 * N + (2 + j) * C, 6 * N + (3 + j) * C)
            assert g_ref[sl].abs().max() > 1e-4 * scale, f"degenerate: {name}"
        err_c = (g[:n_c] - g_ref[:n_c]).abs().max() / scale
        assert err_c < 1e-8, f"cameras ({per_pixel}): {err_c:.2e}"
        g_d = land["g"].reshape(-1) if per_pixel else g[n_c:]
        assert (g_d - g_ref[n_c:]).abs().max() / scale < 1e-8, f"depth ({per_pixel})"


def test_extended_keeps_base_columns():
    """The extended layout only adds columns: the 16 base columns' system is
    the base layout's, bit for bit."""
    base, geo, rows_e, num_pairs = _extended(True)
    rows_b = build_rows(*_vg(rows_e), 2, torch.device("cpu"))
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    c_b, H_b, g_b, l_b = lm_system(base, geo, rows_b, n_c, num_pairs, **kw)
    c_e, H_e, g_e, l_e = lm_system(base, geo, rows_e, n_c, num_pairs, **kw)
    b = slice(0, 6 * N + 2 * C)
    assert torch.equal(c_b, c_e)
    assert torch.allclose(H_b[b, b], H_e[b, b], rtol=0, atol=1e-14)
    assert torch.allclose(g_b[b], g_e[b], rtol=0, atol=1e-14)
    assert torch.equal(l_b["h"], l_e["h"]) and torch.equal(l_b["g"], l_e["g"])
    assert (
        H_b[6 * N + 2 * C :].abs().max() == 0 and H_e[6 * N + 2 * C :].abs().max() > 0
    )


def _vg(rows):
    """``(viewgraph_ids, n_images)`` back from a rows dict."""
    pairs = {
        (s, t, cs, ct)
        for s, t, cs, ct in zip(
            rows["src"].tolist(), rows["tgt"].tolist(),
            rows["cam_s"].tolist(), rows["cam_t"].tolist(), strict=False,
        )
        if s < t
    }  # fmt: skip
    vg = torch.tensor(sorted(pairs), dtype=torch.long)
    return vg, len(rows["starts"]) - 1


def test_extended_schur_step_matches_dense_solve():
    """Schur step equals the full damped solve in the extended layout."""
    base, geo, rows, num_pairs = _extended(True, seed=11)
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    active_c = torch.ones(6 * N + 5 * C, dtype=torch.bool)
    active_c[:6] = False
    free_l = torch.ones(base["a"].numel(), dtype=torch.bool)
    _check_schur_step(base, geo, rows, num_pairs, active_c, free_l, lam=1e-2)


# A visible anisotropy: the ~0.3 % of a real 518 px resize is below the
# tolerances of these comparisons.
ASPECT = (0.95, 1.04)


def test_aspect_cost_matches_gd_camera():
    """With ``f_y = f aspect`` the LM cost is EPO's GD loss with ``K[1, 1] = f
    aspect``, pinhole and SIMPLE_RADIAL, and differs from the square-pixel cost."""
    for k1 in (None, (0.08, -0.05)):
        base, geo, rows, num_pairs = _make_problem(seed=4, aspect=ASPECT)
        if k1 is not None:
            base["k1"] = torch.tensor(k1, dtype=DT)
        n = 8 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
        kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
        cost = lm_system(base, geo, rows, n, num_pairs, need_jac=False, **kw)[0]
        ref, _, valid = _reference(torch.zeros(n, dtype=DT), base, geo, rows, num_pairs)
        assert valid.float().mean() > 0.3, "too few valid residuals"
        assert torch.allclose(cost, ref, rtol=1e-9, atol=1e-12), (k1, cost, ref)
        square = {k: v for k, v in geo.items() if k != "aspect"}
        c_sq = lm_system(base, square, rows, n, num_pairs, need_jac=False, **kw)[0]
        assert abs(float(c_sq - cost)) > 1e-3 * abs(float(cost)), "aspect unused"


def test_aspect_gradient_matches_gd_autograd():
    """With ``f_y = f aspect`` the analytic gradient (poses, focal scales, k1,
    depth; per-image and per-pixel) matches autograd of the GD loss."""
    for per_pixel in (False, True):
        for k1 in (None, (0.08, -0.05)):
            base, geo, rows, num_pairs = _make_problem(
                seed=4, per_pixel=per_pixel, aspect=ASPECT
            )
            if k1 is not None:
                base["k1"] = torch.tensor(k1, dtype=DT)
            N, C = base["q"].shape[0], base["alpha"].shape[0]
            n_c = 6 * N + 5 * C
            n = n_c if per_pixel else n_c + 2 * N
            _, _, g, land = lm_system(
                base, geo, rows, n, num_pairs, need_jac=True,
                clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
            )  # fmt: skip
            n_d = base["a"].numel() if per_pixel else 2 * N
            delta = torch.zeros(n_c + n_d, dtype=DT, requires_grad=True)
            ref, _, _ = _reference(delta, base, geo, rows, num_pairs)
            (g_ref,) = torch.autograd.grad(ref, delta)
            scale = g_ref.abs().max()
            cam = slice(0, 6 * N + (2 if k1 else 1) * C)  # poses, alpha (, k1)
            err_c = (g[cam] - g_ref[cam]).abs().max() / scale
            assert err_c < 1e-8, f"cameras ({per_pixel}, {k1}): {err_c:.2e}"
            g_d = land["g"].reshape(-1) if per_pixel else g[n_c:]
            err_d = (g_d - g_ref[n_c:]).abs().max() / scale
            assert err_d < 1e-8, f"depth ({per_pixel}, {k1}): {err_d:.2e}"


def test_aspect_extended_gradient_matches_autograd():
    """Extended layout with ``f_y = f aspect``: every camera column (k1, k2 and
    the principal point of source and target included) and the depth match
    autograd of the LM cost."""
    for per_pixel in (False, True):
        base, geo, rows, num_pairs = _extended(per_pixel, aspect=ASPECT)
        N, C = base["q"].shape[0], base["alpha"].shape[0]
        n_c = 6 * N + 5 * C
        n = n_c if per_pixel else n_c + 2 * N
        _, _, g, land = lm_system(
            base, geo, rows, n, num_pairs, need_jac=True,
            clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
        )  # fmt: skip
        n_d = base["a"].numel() if per_pixel else 2 * N
        delta = torch.zeros(n_c + n_d, dtype=DT, requires_grad=True)
        (g_ref,) = torch.autograd.grad(
            _lm_cost(delta, base, geo, rows, num_pairs), delta
        )
        scale = g_ref.abs().max()
        err_c = (g[:n_c] - g_ref[:n_c]).abs().max() / scale
        assert err_c < 1e-8, f"cameras ({per_pixel}): {err_c:.2e}"
        g_d = land["g"].reshape(-1) if per_pixel else g[n_c:]
        assert (g_d - g_ref[n_c:]).abs().max() / scale < 1e-8, f"depth ({per_pixel})"


def test_unit_aspect_is_the_square_pixel_system():
    """``aspect = 1`` reproduces the square-pixel cost, system and depth terms
    bit for bit (extended layout, k1, k2, principal point, per-pixel depth)."""
    base, geo, rows, num_pairs = _extended(True)
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    c0, H0, g0, l0 = lm_system(base, geo, rows, n_c, num_pairs, **kw)
    geo1 = {**geo, "aspect": torch.ones(2, dtype=DT)}
    c1, H1, g1, l1 = lm_system(base, geo1, rows, n_c, num_pairs, **kw)
    assert torch.equal(c0, c1) and torch.equal(H0, H1) and torch.equal(g0, g1)
    assert all(torch.equal(l0[k], l1[k]) for k in ("h", "g", "V"))


if __name__ == "__main__":
    test_quaternion_helpers()
    test_cost_and_residuals_match_reference()
    test_gradient_matches_autograd()
    test_gauss_newton_hessian_is_psd_and_symmetric()
    test_pixel_gradient_matches_autograd()
    test_schur_step_matches_dense_solve()
    test_schur_step_sparse_frozen()
    test_pixel_camera_system_without_landmarks()
    test_distortion_gradient_matches_autograd()
    test_folded_distortion_is_invalid()
    test_zero_distortion_is_the_pinhole_model()
    print("ok")
