"""Tests for block-sparse normal equations in ``epo.lm_helpers.motion_averaging``."""

import math
import os
import sys

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo import chunks  # noqa: E402
from epo.lm_helpers import motion_averaging as ma  # noqa: E402

DT = ma.DT


def _rand_quat(rng):
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def _dense_rot_problem(edges, rot, fixed):
    """Reference dense-Jacobian rotation problem using ``normal_cholesky``."""
    keep = [e for e in edges if not (e[0] in fixed and e[1] in fixed)]
    slot = {
        i: k for k, i in enumerate(sorted({i for e in keep for i in e[:2]} - fixed))
    }
    n, E = len(slot), len(keep)
    const = {i: torch.tensor(rot[i], dtype=DT) for e in keep for i in e[:2]}
    EI, EJ = [e[0] for e in keep], [e[1] for e in keep]
    q_obs = torch.tensor(np.array([e[2] for e in keep]), dtype=DT).view(-1, 4)
    w = torch.tensor([e[3] for e in keep], dtype=DT)
    jac = torch.func.vmap(torch.func.jacrev(ma.geodesic_residual, argnums=(0, 1)))
    si = torch.tensor([slot.get(i, -1) for i in EI], dtype=torch.long)
    sj = torch.tensor([slot.get(j, -1) for j in EJ], dtype=torch.long)
    mi, mj, rows = si >= 0, sj >= 0, torch.arange(E)

    def evaluate(x):
        Q = x.view(n, 4)
        qi, qj = ma._gather(Q, slot, EI, const), ma._gather(Q, slot, EJ, const)
        res = ma.geodesic_residual(qi, qj, q_obs)
        rho0, rho1 = ma._scaled_huber((res * res).sum(-1), w)
        k = torch.sqrt(rho1)[:, None]
        Ji, Jj = jac(qi, qj, q_obs)
        J = torch.zeros(E, 3, n, 3, dtype=DT)
        J[rows[mi], :, si[mi]] += (Ji @ ma._quat_plus_jacobian(qi))[mi]
        J[rows[mj], :, sj[mj]] += (Jj @ ma._quat_plus_jacobian(qj))[mj]
        J = (J * k[:, :, None, None]).reshape(3 * E, 3 * n)
        rc = (res * k).reshape(-1)
        c = 0.5 * float(rho0.sum())
        return (c if math.isfinite(c) else math.inf), rc, J.T @ rc, J

    def plus(x, d):
        return ma._quat_plus(x.view(n, 4), d.view(n, 3)).reshape(-1)

    x0 = torch.tensor(np.array([rot[i] for i in slot]), dtype=DT).reshape(-1)
    return ma.Problem(evaluate, plus, x0, 3 * n, False, "normal_cholesky"), slot


def _dense_sim_problem(edges, C0, S0, const_c, const_s, bounded):
    """Reference dense-Jacobian similarity problem using ``normal_cholesky``."""
    keep = [
        e
        for e in edges
        if not (e[0] in const_c and e[1] in const_c and e[2] in const_s)
    ]
    cs = sorted({i for e in keep for i in e[:2]} - const_c)
    ss = sorted({e[2] for e in keep} - const_s)
    cs, ss = {i: k for k, i in enumerate(cs)}, {s: k for k, s in enumerate(ss)}
    nc, ns, E = len(cs), len(ss), len(keep)
    EI, EJ, ES = ([e[m] for e in keep] for m in range(3))
    T = torch.tensor(np.array([e[3] for e in keep]), dtype=DT).view(-1, 3)
    w = torch.tensor([e[4] for e in keep], dtype=DT)
    Cc = {i: torch.tensor(C0[i], dtype=DT) for i in EI + EJ}
    Sc = {s: torch.tensor(S0[s], dtype=DT) for s in ES}
    lo = torch.tensor([1e-5 if s in bounded else -math.inf for s in ss], dtype=DT)
    hi = torch.tensor([1e5 if s in bounded else math.inf for s in ss], dtype=DT)
    oh_c = torch.zeros(E, nc, dtype=DT)
    oh_s = torch.zeros(E, ns, dtype=DT)
    for e, (i, j, s) in enumerate(zip(EI, EJ, ES, strict=True)):
        if i in cs:
            oh_c[e, cs[i]] += 1.0
        if j in cs:
            oh_c[e, cs[j]] -= 1.0
        if s in ss:
            oh_s[e, ss[s]] = 1.0
    eye = torch.eye(3, dtype=DT)

    def evaluate(x):
        C, S = x[: 3 * nc].view(nc, 3), x[3 * nc :].view(ns, 1)
        ci, cj = ma._gather(C, cs, EI, Cc), ma._gather(C, cs, EJ, Cc)
        s = ma._gather(S, ss, ES, Sc)
        d = cj - ci
        res = T - s * d
        rho0, rho1 = ma._scaled_huber((res * res).sum(-1), w)
        k = torch.sqrt(rho1)[:, None, None]
        Jc = (s[:, :, None, None] * oh_c[:, None, :, None]) * eye[None, :, None, :]
        Jc = Jc.reshape(E, 3, 3 * nc)
        Js = -d[:, :, None] * oh_s[:, None, :]
        J = (torch.cat([Jc, Js], -1) * k).reshape(3 * E, 3 * nc + ns)
        rc = (res * k[:, :, 0]).reshape(-1)
        c = 0.5 * float(rho0.sum())
        return (c if math.isfinite(c) else math.inf), rc, J.T @ rc, J

    def plus(x, d):
        y = x + d
        y[3 * nc :] = torch.minimum(torch.maximum(y[3 * nc :], lo), hi)
        return y

    x0 = [Cc[i] for i in cs] + [Sc[s] for s in ss]
    x0 = torch.cat(x0) if x0 else torch.zeros(0, dtype=DT)
    constrained = any(s in bounded for s in ss)
    return ma.Problem(evaluate, plus, x0, 3 * nc + ns, constrained, "normal_cholesky")


def _random_rot_graph(seed, n_nodes=24, n_stars=6, include_self_loop=False):
    rng = np.random.default_rng(seed)
    gt_q = {i: _rand_quat(rng) for i in range(n_nodes)}
    init_q = {}
    for i, q in gt_q.items():
        dq = Rotation.from_rotvec(rng.normal(scale=0.12, size=3)).as_quat()[
            [3, 0, 1, 2]
        ]
        init_q[i] = ma.quat_product(
            torch.tensor(dq, dtype=DT), torch.tensor(q, dtype=DT)
        ).numpy()
    edges = []
    for s in range(n_stars):
        centre = s % n_nodes
        nbrs = rng.choice(n_nodes, size=min(10, n_nodes), replace=False)
        for j in nbrs:
            j = int(j)
            if j == centre:
                continue
            qi = torch.tensor(gt_q[centre], dtype=DT)
            qj = torch.tensor(gt_q[j], dtype=DT)
            noise_std = 0.25 if rng.random() < 0.15 else 0.004
            dn = Rotation.from_rotvec(rng.normal(scale=noise_std, size=3)).as_quat()[
                [3, 0, 1, 2]
            ]
            # q_obs = q_j * conj(q_i) * noise so residual ~ 0 at gt
            qi_conj = qi * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=DT)
            q_obs = ma.quat_product(
                torch.tensor(dn, dtype=DT), ma.quat_product(qj, qi_conj)
            ).numpy()
            edges.append((centre, j, q_obs, float(rng.uniform(0.3, 3.0))))
    # Add explicit parallel and reversed edges to stress block collisions
    edges.append((edges[0][0], edges[0][1], edges[0][2], 1.5))
    edges.append((edges[0][1], edges[0][0], edges[0][2], 0.8))
    if include_self_loop:
        edges.append((1, 1, _rand_quat(rng), 1.2))
    return edges, init_q


def _random_sim_graph(seed, n_nodes=24, n_stars=6, include_self_loop=False):
    rng = np.random.default_rng(seed)
    gt_c = {i: rng.normal(scale=2.0, size=3) for i in range(n_nodes)}
    gt_s = [float(rng.uniform(0.5, 2.5)) for _ in range(n_stars)]
    C0 = {i: c + rng.normal(scale=0.3, size=3) for i, c in gt_c.items()}
    S0 = [np.array([s * float(rng.uniform(0.7, 1.4))]) for s in gt_s]
    edges = []
    for s in range(n_stars):
        centre = s % n_nodes
        nbrs = rng.choice(n_nodes, size=min(10, n_nodes), replace=False)
        for j in nbrs:
            j = int(j)
            if j == centre:
                continue
            noise = rng.normal(scale=0.15 if rng.random() < 0.15 else 0.005, size=3)
            t_obs = gt_s[s] * (gt_c[j] - gt_c[centre]) + noise
            edges.append((centre, j, s, t_obs, float(rng.uniform(0.3, 3.0))))
    # Parallel and reversed edges
    e0 = edges[0]
    edges.append((e0[0], e0[1], e0[2], e0[3] + 0.01, 1.3))
    edges.append((e0[1], e0[0], e0[2], -e0[3], 0.9))
    if include_self_loop:
        edges.append((1, 1, 0, rng.normal(size=3), 1.0))
    return edges, C0, S0


def _assert_jacobian_parity(prob_sparse, prob_dense, seed):
    torch.manual_seed(seed)
    x = prob_sparse.x0.clone()
    cs, rs, gs, Js_raw = prob_sparse.evaluate(x)
    cd, rd, gd, Jd = prob_dense.evaluate(x)

    assert not isinstance(Js_raw, torch.Tensor)
    assert isinstance(Jd, torch.Tensor)
    assert cs == pytest.approx(cd, rel=1e-15, abs=1e-15)
    assert torch.allclose(rs, rd, rtol=0.0, atol=1e-15)
    assert torch.allclose(gs, gd, rtol=1e-12, atol=1e-12)

    sq_s = Js_raw.col_sq()
    sq_d = (Jd * Jd).sum(0)
    assert torch.allclose(sq_s, sq_d, rtol=1e-12, atol=1e-12)

    scale = 1.0 / (1.0 + torch.sqrt(sq_s))
    Js = Js_raw.scale(scale)
    Jd_s = Jd * scale

    H_s = Js.normal_matrix()
    H_d = Jd_s.T @ Jd_s
    assert torch.equal(H_s, H_s.T)
    assert torch.allclose(H_s, H_d, rtol=1e-12, atol=1e-12)
    assert torch.allclose(H_s.diagonal(), (Jd_s * Jd_s).sum(0), rtol=1e-12, atol=1e-12)
    assert torch.allclose(gs * scale, Jd_s.T @ rd, rtol=1e-12, atol=1e-12)

    step = torch.randn(prob_sparse.tangent_size, dtype=DT)
    mr_s = Js.matvec(step)
    mr_d = Jd_s @ step
    assert torch.allclose(mr_s, mr_d, rtol=1e-12, atol=1e-12)

    D = torch.sqrt(H_s.diagonal().clamp(1e-6, 1e32) / 1e4)
    H_before = H_s.clone()
    y_s = ma._solve_cholesky(H_s, gs * scale, D)
    assert torch.equal(H_s, H_before)
    y_d = ma._solve_lm_system(Jd_s, rd, D, "normal_cholesky")
    assert torch.allclose(y_s, y_d, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("include_self_loop", [False, True])
def test_rotation_sparse_matches_dense_operators(seed, include_self_loop):
    edges, init_q = _random_rot_graph(seed, include_self_loop=include_self_loop)
    fixed = {0, 3}
    prob_s, slot_s = ma._rotation_problem(edges, init_q, fixed, n_images=200)
    prob_d, slot_d = _dense_rot_problem(edges, init_q, fixed)
    assert slot_s == slot_d
    assert prob_s.solver == "normal_cholesky"
    _assert_jacobian_parity(prob_s, prob_d, seed)


def test_fixed_star_centres_empty_i_and_offdiag_blocks():
    """Single star with fixed centre leaves ei, eij and off-diagonal blocks empty."""
    edges_r, init_q = _random_rot_graph(13, n_nodes=8, n_stars=1)
    # Keep only edges from fixed centre 0 to free leaves
    edges_r = [e for e in edges_r if e[0] == 0]
    prob_rs, _ = ma._rotation_problem(edges_r, init_q, {0}, n_images=200)
    prob_rd, _ = _dense_rot_problem(edges_r, init_q, {0})
    _assert_jacobian_parity(prob_rs, prob_rd, 13)

    edges_s, C0, S0 = _random_sim_graph(13, n_nodes=8, n_stars=1)
    edges_s = [e for e in edges_s if e[0] == 0]
    prob_ss, _, _ = ma._similarity_problem(edges_s, C0, S0, {0}, set(), {0})
    prob_sd = _dense_sim_problem(edges_s, C0, S0, {0}, set(), {0})
    _assert_jacobian_parity(prob_ss, prob_sd, 13)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(
    "const_c,const_s,bounded,self_loop",
    [
        ({0}, {0}, {1, 2, 3, 4, 5}, False),
        ({0, 4}, {0, 1, 2, 3, 4, 5}, set(), False),  # ns == 0 (fixed scales)
        (set(range(24)), {0}, {1, 2, 3, 4, 5}, False),  # nc == 0 (fixed centres)
        ({0}, {0}, {1, 2, 3}, True),  # self-loop edge
    ],
)
def test_similarity_sparse_matches_dense_operators(
    seed, const_c, const_s, bounded, self_loop
):
    edges, C0, S0 = _random_sim_graph(seed, include_self_loop=self_loop)
    prob_s, _, _ = ma._similarity_problem(edges, C0, S0, const_c, const_s, bounded)
    prob_d = _dense_sim_problem(edges, C0, S0, const_c, const_s, bounded)
    _assert_jacobian_parity(prob_s, prob_d, seed)


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_rotation_ceres_lm_sparse_vs_dense(seed):
    edges, init_q = _random_rot_graph(seed, n_nodes=25, n_stars=6)
    fixed = {0}
    prob_s, _ = ma._rotation_problem(edges, init_q, fixed, n_images=200)
    prob_d, _ = _dense_rot_problem(edges, init_q, fixed)

    xs, sums = ma.ceres_lm(prob_s, max_num_iterations=100)
    xd, sumd = ma.ceres_lm(prob_d, max_num_iterations=100)

    assert sums["termination"] == sumd["termination"]
    assert sums["min_cost"] == pytest.approx(sumd["min_cost"], rel=1e-12, abs=1e-14)
    # Stable geodesic angle between quaternion solutions (up to sign)
    qs, qd = xs.view(-1, 4), xd.view(-1, 4)
    qd_conj = qd * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=DT)
    q_rel = ma.quat_product(qs, qd_conj)
    max_angle = float(
        (
            2.0
            * torch.atan2(
                torch.linalg.vector_norm(q_rel[:, 1:], dim=-1), q_rel[:, 0].abs()
            )
        ).max()
    )
    assert max_angle < 1e-12


@pytest.mark.parametrize("seed", [20, 21, 22])
@pytest.mark.parametrize("fix_scales", [False, True])
def test_similarity_ceres_lm_sparse_vs_dense(seed, fix_scales):
    edges, C0, S0 = _random_sim_graph(seed, n_nodes=25, n_stars=6)
    const_c = {edges[0][0]}
    const_s = set(range(6)) if fix_scales else {edges[0][2]}
    bounded = set() if fix_scales else (set(range(6)) - const_s)
    prob_s, _, _ = ma._similarity_problem(edges, C0, S0, const_c, const_s, bounded)
    prob_d = _dense_sim_problem(edges, C0, S0, const_c, const_s, bounded)

    xs, sums = ma.ceres_lm(prob_s, max_num_iterations=100)
    xd, sumd = ma.ceres_lm(prob_d, max_num_iterations=100)

    assert sums["termination"] == sumd["termination"]
    assert sums["min_cost"] == pytest.approx(sumd["min_cost"], rel=1e-11, abs=1e-13)
    assert torch.allclose(xs, xd, rtol=1e-7, atol=1e-7)


def test_similarity_line_search_and_bounds_sparse_vs_dense():
    """Start at bounds with misaligned centres so Armijo backtracking runs."""
    edges, C0, _ = _random_sim_graph(33, n_nodes=18, n_stars=5)
    rng = np.random.default_rng(99)
    C_bad = {i: rng.normal(scale=30.0, size=3) for i in C0}
    S_bad = [np.array([1e-5]) if k % 2 else np.array([1e4]) for k in range(5)]
    const_c, const_s, bounded = {edges[0][0]}, {edges[0][2]}, {1, 2, 3, 4}
    prob_s, _, _ = ma._similarity_problem(
        edges, C_bad, S_bad, const_c, const_s, bounded
    )
    prob_d = _dense_sim_problem(edges, C_bad, S_bad, const_c, const_s, bounded)

    xs, sums = ma.ceres_lm(prob_s, max_num_iterations=60)
    xd, sumd = ma.ceres_lm(prob_d, max_num_iterations=60)

    assert sums["line_search_steps"] >= 5
    assert sums["min_cost"] == pytest.approx(sumd["min_cost"], rel=1e-10, abs=1e-12)
    assert torch.allclose(xs, xd, rtol=1e-6, atol=1e-6)


def test_rotation_small_keeps_dense_qr_path():
    edges, init_q = _random_rot_graph(4, n_nodes=12, n_stars=3)
    prob, _ = ma._rotation_problem(edges, init_q, {0}, n_images=12)
    assert prob.solver == "dense_qr"
    _, _, _, J = prob.evaluate(prob.x0)
    assert isinstance(J, torch.Tensor)
    assert J.shape == (3 * len(edges), prob.tangent_size)


def test_empty_free_parameters_problems_do_not_crash():
    edges, init_q = _random_rot_graph(5, n_nodes=6, n_stars=2)
    prob_r, slot_r = ma._rotation_problem(edges, init_q, set(range(6)), n_images=200)
    assert slot_r == {} and prob_r.tangent_size == 0

    edges_s, C0, S0 = _random_sim_graph(5, n_nodes=6, n_stars=2)
    prob_s, cs, ss = ma._similarity_problem(
        edges_s, C0, S0, set(range(6)), {0, 1}, set()
    )
    assert cs == {} and ss == {} and prob_s.tangent_size == 0


def test_normal_matrix_cached_across_rejected_steps(monkeypatch):
    """Rejected steps and line-search evaluations do not rebuild H."""
    calls = {"rot": 0, "sim": 0}
    orig_rot_nm = ma._RotationJacobian.normal_matrix
    orig_sim_nm = ma._SimilarityJacobian.normal_matrix

    def counted_rot_nm(self):
        calls["rot"] += 1
        return orig_rot_nm(self)

    def counted_sim_nm(self):
        calls["sim"] += 1
        return orig_sim_nm(self)

    monkeypatch.setattr(ma._RotationJacobian, "normal_matrix", counted_rot_nm)
    monkeypatch.setattr(ma._SimilarityJacobian, "normal_matrix", counted_sim_nm)

    edges_r, init_q = _random_rot_graph(7, n_nodes=15, n_stars=4)
    rng = np.random.default_rng(7)
    bad_q = {i: _rand_quat(rng) for i in init_q}
    prob_r, _ = ma._rotation_problem(edges_r, bad_q, {0}, n_images=200)
    _, sum_r = ma.ceres_lm(
        prob_r, max_num_iterations=10, options={"min_relative_decrease": 1.5}
    )
    acc_r = sum(1 for _, ok, _ in sum_r["trace"] if ok)
    rej_r = sum(1 for _, ok, _ in sum_r["trace"] if not ok)
    assert acc_r == 1 and rej_r >= 5
    assert calls["rot"] == acc_r

    edges_s, C0, S0 = _random_sim_graph(7, n_nodes=15, n_stars=4)
    prob_s, _, _ = ma._similarity_problem(
        edges_s, C0, S0, {edges_s[0][0]}, {edges_s[0][2]}, {1, 2, 3}
    )
    _, sum_s = ma.ceres_lm(
        prob_s, max_num_iterations=5, options={"min_relative_decrease": 10.0}
    )
    acc_s = sum(1 for _, ok, _ in sum_s["trace"] if ok)
    rej_s = sum(1 for _, ok, _ in sum_s["trace"] if not ok)
    assert acc_s == 1 and rej_s == 5
    assert calls["sim"] == acc_s

    # Armijo backtracking evaluates prob many times without rebuilding H
    calls["sim"] = 0
    edges_ls, C_ls, _ = _random_sim_graph(33, n_nodes=18, n_stars=5)
    rng_ls = np.random.default_rng(99)
    C_bad = {i: rng_ls.normal(scale=30.0, size=3) for i in C_ls}
    S_bad = [np.array([1e-5]) if k % 2 else np.array([1e4]) for k in range(5)]
    prob_ls, _, _ = ma._similarity_problem(
        edges_ls, C_bad, S_bad, {edges_ls[0][0]}, {edges_ls[0][2]}, {1, 2, 3, 4}
    )
    _, sum_ls = ma.ceres_lm(prob_ls, max_num_iterations=25)
    acc_ls = sum(1 for _, ok, _ in sum_ls["trace"] if ok)
    assert sum_ls["line_search_steps"] >= 5
    assert calls["sim"] == acc_ls


def test_rotation_200_images_uses_sparse_normal_cholesky():
    """Graphs with >= 200 images automatically use the block-sparse Cholesky path."""
    edges, init_q = _random_rot_graph(55, n_nodes=205, n_stars=35)
    prob, _ = ma._rotation_problem(edges, init_q, {0}, n_images=205)
    assert prob.solver == "normal_cholesky"
    assert isinstance(prob.evaluate(prob.x0)[3], ma._RotationJacobian)
    _, summary = ma.ceres_lm(prob, max_num_iterations=20)
    assert summary["min_cost"] < summary["initial_cost"]


def test_solve_cholesky_restores_H_on_failure():
    H = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=DT)  # indefinite
    H_ref = H.clone()
    rhs = torch.tensor([1.0, -1.0], dtype=DT)
    D = torch.tensor([0.1, 0.1], dtype=DT)  # still indefinite after + D^2
    y = ma._solve_cholesky(H, rhs, D)
    assert torch.isnan(y).all()
    assert torch.equal(H, H_ref)


def test_cpu_determinism_across_thread_counts():
    edges, init_q = _random_rot_graph(9, n_nodes=24, n_stars=6)
    prev = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        p1, _ = ma._rotation_problem(edges, init_q, {0}, n_images=200)
        x1, _ = ma.ceres_lm(p1, max_num_iterations=40)
        torch.set_num_threads(min(4, max(1, prev)))
        p2, _ = ma._rotation_problem(edges, init_q, {0}, n_images=200)
        x2, _ = ma.ceres_lm(p2, max_num_iterations=40)
    finally:
        torch.set_num_threads(prev)
    assert torch.equal(x1, x2)


def test_chunks_merge_end_to_end_cpu():
    rng = np.random.default_rng(42)
    n_imgs = 16
    gt = {}
    for i in range(n_imgs):
        T = np.eye(4)
        T[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        T[:3, 3] = rng.normal(scale=2.0, size=3)
        gt[f"0/{i:03d}.jpg"] = T
    keys = list(gt)
    chunk_poses = []
    for start in (0, 5, 10):
        sub = keys[start : start + 7]
        if len(sub) < 4:
            continue
        s = float(rng.uniform(0.6, 1.8))
        G = np.eye(4)
        G[:3, :3] = Rotation.random(random_state=rng).as_matrix()
        G[:3, 3] = rng.normal(scale=1.5, size=3)
        chunk = {}
        for k in sub:
            T = gt[k] @ G
            T[:3, 3] *= s
            chunk[k] = T
        chunk_poses.append(chunk)

    merged, scales, log = chunks.merge(chunk_poses, device="cpu")
    assert set(merged) == set(k for c in chunk_poses for k in c)
    assert len(scales) == len(chunk_poses)
    assert "CONVERGENCE" in log["rotation"]
    assert "CONVERGENCE" in log["similarity"]
    # Check relative pairwise rotations match ground truth
    mkeys = sorted(merged)
    for a, b in zip(mkeys[:-1], mkeys[1:], strict=True):
        dR_m = merged[b][:3, :3] @ merged[a][:3, :3].T
        dR_g = gt[b][:3, :3] @ gt[a][:3, :3].T
        err = np.linalg.norm(Rotation.from_matrix(dR_m @ dR_g.T).as_rotvec())
        assert err < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_determinism_and_cpu_parity():
    edges_r, init_q = _random_rot_graph(77, n_nodes=30, n_stars=6)
    edges_s, C0, S0 = _random_sim_graph(77, n_nodes=30, n_stars=6)
    const_c, const_s, bounded = {edges_s[0][0]}, {edges_s[0][2]}, {1, 2, 3, 4, 5}

    pr_cpu, _ = ma._rotation_problem(edges_r, init_q, {0}, n_images=200)
    xr_cpu, _ = ma.ceres_lm(pr_cpu, max_num_iterations=50)
    ps_cpu, _, _ = ma._similarity_problem(edges_s, C0, S0, const_c, const_s, bounded)
    xs_cpu, _ = ma.ceres_lm(ps_cpu, max_num_iterations=50)

    runs_r, runs_s = [], []
    with torch.device("cuda"):
        for _ in range(3):
            pr, _ = ma._rotation_problem(edges_r, init_q, {0}, n_images=200)
            xr, _ = ma.ceres_lm(pr, max_num_iterations=50)
            runs_r.append(xr.cpu())
            ps, _, _ = ma._similarity_problem(
                edges_s, C0, S0, const_c, const_s, bounded
            )
            xs, _ = ma.ceres_lm(ps, max_num_iterations=50)
            runs_s.append(xs.cpu())

    assert torch.equal(runs_r[0], runs_r[1]) and torch.equal(runs_r[0], runs_r[2])
    assert torch.equal(runs_s[0], runs_s[1]) and torch.equal(runs_s[0], runs_s[2])
    assert torch.allclose(runs_r[0], xr_cpu, rtol=1e-7, atol=1e-7)
    assert torch.allclose(runs_s[0], xs_cpu, rtol=1e-7, atol=1e-7)
