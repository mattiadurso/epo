"""Loop closure for EPO online: retrieval, verification and the Sim(3) pose graph.

1. Retrieval: VGGT-Omega's DINO patch embedding computes a CLS token per frame and drops it; a forward hook keeps it (one per
   keyframe). ``LoopDetector`` ranks old keyframes by CLS similarity against a covisibility reference.
2. Candidate pose: VGGT-Omega on a small batch around the two keyframes gives their relative pose and depths (``epo.online``).
3. Verification: cycle reprojection on that batch, each direction split into overlap and consistency (``verify_pair``).
4. Correction: a Sim(3) pose graph over all keyframes, sequential edges from the map, loop edges with a Cauchy weight, solved by
   Levenberg-Marquardt with the exact sparse Jacobian (``optimize_sim3``).
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
from torch.func import jacrev, vmap


# ----------------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------------
class CLSHook:
    """Keep the DINO CLS token of every image VGGT-Omega embeds.

    ``aggregator.patch_embed`` returns a dict with ``x_norm_clstoken`` that ``vggt_omega/models/aggregator.py`` discards (it
    keeps the patch tokens).
    """

    def __init__(self, model):
        self.last = None
        model.aggregator.patch_embed.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        if isinstance(output, dict) and "x_norm_clstoken" in output:
            cls = output["x_norm_clstoken"].detach().float()
            self.last = torch.nn.functional.normalize(cls, dim=-1).cpu()


@dataclass
class LoopDetector:
    """The keyframes' CLS tokens in map order, and the retrieval test.

    A candidate must be at least ``min_gap`` keyframes older than the query, at least ``min_sim`` similar, and at least as
    similar as the query's covisibility reference: the LOWEST similarity between the query and the keyframes reconstructed in
    its own window, which are known to overlap it.

    # Reference score from the query's covisible keyframes: ORB-SLAM2's ``DetectLoopCandidates`` minScore (Mur-Artal & Tardos, T-RO 2017)
    # Temporal exclusion and the dead time after a loop as in DPV-SLAM (Lipson et al., ECCV 2024).
    """

    min_gap: int = 30
    min_sim: float = 0.5
    dead_time: int = 10
    cls: dict = field(default_factory=dict)
    order: list = field(default_factory=list)
    index: dict = field(default_factory=dict)  # key -> position in ``order``
    _matrix: torch.Tensor | None = None

    def add(self, keys, cls_tokens) -> None:
        """Store the CLS tokens of new keyframes (in insertion order)."""
        for k, c in zip(keys, cls_tokens, strict=True):
            if k not in self.cls:
                self.cls[k] = c
                self.index[k] = len(self.order)
                self.order.append(k)
        self._matrix = None

    def similarities(self, query: str, n: int) -> torch.Tensor:
        """CLS similarity of ``query`` to the first ``n`` keyframes."""
        if self._matrix is None:
            self._matrix = torch.stack([self.cls[k] for k in self.order])
        return self._matrix[:n] @ self.cls[query]

    def candidate(self, query: str, covisible: list, last_loop: int):
        """``(old_key, similarity, reference)`` for ``query``, or ``None``. ``last_loop``: position of the last query whose
        loop from this test was accepted (dead time).
        """
        qi = self.index[query]
        n_old = qi - self.min_gap
        if qi - last_loop < self.dead_time or n_old <= 0 or not covisible:
            return None
        sims = self.similarities(query, n_old)
        j = int(sims.argmax())
        ref = float(
            (torch.stack([self.cls[k] for k in covisible]) @ self.cls[query]).min()
        )
        best = float(sims[j])
        if best < self.min_sim or best < ref:
            return None
        return self.order[j], best, ref


# ----------------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------------
def _unproject(depth, K, uv):
    """Camera-frame points of pixels ``uv`` (N, 2) with depths sampled there."""
    z = depth[uv[:, 1].astype(int), uv[:, 0].astype(int)]
    x = (uv[:, 0] - K[0, 2]) / K[0, 0] * z
    y = (uv[:, 1] - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], 1)


def _project(X, K):
    """Pixels and depth of camera-frame points ``X`` (N, 3)."""
    z = X[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack(
            [K[0, 0] * X[:, 0] / z + K[0, 2], K[1, 1] * X[:, 1] / z + K[1, 2]], 1
        )
    return uv, z


def cycle_stats(
    a: dict, b: dict, tau: float = 3.0, step: int = 4, depth_tol: float = 0.05
) -> dict:
    """Cycle reprojection of view A through view B on a pixel grid.

    A pixel goes to B with A's depth and comes back with B's depth; it is consistent when it returns within ``tau`` px and its
    depth seen from B agrees with B's own depth there within ``depth_tol`` (relative: on short baselines the pixel cycle alone
    hardly depends on depth). Returns ``frac`` = consistent / valid pixels of A, split into ``o`` = pixels landing inside B /
    valid (overlap) and ``c`` = consistent / inside (consistency), and ``n`` = the consistent count.

    ``a`` / ``b`` hold ``depth`` (H, W), ``K`` (3, 3) and ``T`` (4, 4, world-to-camera) in one consistent frame.

    # Forward-backward reprojection consistency with each view's own depth, the test EPO's viewgraph filter applies; for loop
    # verification cf. the reciprocal check of LoopSplat (Zhu et al., 3DV 2025) and MASt3R-SLAM's match-fraction gate (Murai et
    # al., CVPR 2025).
    """
    H, W = a["depth"].shape
    vv, uu = np.mgrid[step // 2 : H : step, step // 2 : W : step]
    uv = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64) + 0.5
    X = _unproject(a["depth"], a["K"], uv - 0.5)
    ok = np.isfinite(X).all(1) & (X[:, 2] > 0)
    zero = dict(frac=0.0, o=0.0, c=0.0, n=0)
    if ok.sum() < 50:
        return zero
    T_ba = b["T"] @ np.linalg.inv(a["T"])
    Xb = X @ T_ba[:3, :3].T + T_ba[:3, 3]
    uvb, zb = _project(Xb, b["K"])
    Hb, Wb = b["depth"].shape
    inside = ok & (zb > 0) & (uvb[:, 0] >= 0) & (uvb[:, 0] < Wb) & (uvb[:, 1] >= 0)
    inside &= uvb[:, 1] < Hb
    n_in = int(inside.sum())
    if n_in < 50:
        return dict(zero, o=n_in / float(ok.sum()))
    Xb2 = _unproject(b["depth"], b["K"], uvb[inside])
    Xa2 = (Xb2 - T_ba[:3, 3]) @ T_ba[:3, :3]
    uva, _ = _project(Xa2, a["K"])
    err = np.nan_to_num(np.linalg.norm(uva - (uv[inside] - 0.5), axis=1), nan=1e9)
    agree = np.abs(Xb2[:, 2] - zb[inside]) <= depth_tol * zb[inside]
    n = int(np.sum((err < tau) & agree))
    return dict(
        frac=float(n / ok.sum()), o=n_in / float(ok.sum()), c=n / float(n_in), n=n
    )


def verify_pair(ff: dict, ka: str, kb: str) -> tuple[dict, dict]:
    """``cycle_stats`` of A through B and of B through A on one VGGT-Omega batch."""

    def view(k):
        return dict(
            depth=ff[k]["depth"].numpy().astype(np.float64),
            K=ff[k]["intrinsic"].numpy().astype(np.float64),
            T=np.vstack([ff[k]["pose"].numpy().astype(np.float64)[:3], [0, 0, 0, 1]]),
        )

    a, b = view(ka), view(kb)
    return cycle_stats(a, b), cycle_stats(b, a)


# ----------------------------------------------------------------------------
# Sim(3) pose graph
# ----------------------------------------------------------------------------
def c2w(T_cw):
    """``(R_wc, centre)`` of a world-to-camera 4x4."""
    R = T_cw[:3, :3].T
    return R, -R @ T_cw[:3, 3]


@dataclass
class Edge:
    """Relative Sim(3) from node i to node j in i's units: ``G_i^-1 G_j``. ``mult`` multiplies the edge's noise sigmas."""

    i: int
    j: int
    R: np.ndarray
    t: np.ndarray
    log_s: float
    loop: bool = False
    mult: float = 1.0


def relative(Ri, ci, Rj, cj):
    """Rotation and translation of ``G_i^-1 G_j`` for camera-to-world nodes ``(R, centre)`` in the same units."""
    return Ri.T @ Rj, Ri.T @ (cj - ci)


def _skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack(
        [z, -v[..., 2], v[..., 1], v[..., 2], z, -v[..., 0], -v[..., 1], v[..., 0], z],
        -1,
    ).reshape(*v.shape[:-1], 3, 3)


def _exp(rv):
    th2 = (rv * rv).sum(-1, keepdim=True)
    small = th2 < 1e-12
    th = torch.sqrt(torch.where(small, torch.ones_like(th2), th2))
    a = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    b = torch.where(
        small,
        0.5 - th2 / 24,
        (1 - torch.cos(th)) / torch.where(small, torch.ones_like(th2), th2),
    )
    K = _skew(rv)
    eye = torch.eye(3, dtype=rv.dtype, device=rv.device).expand_as(K)
    return eye + a[..., None] * K + b[..., None] * (K @ K)


def _log(R):
    """Rotation vector of R via the quaternion (Shepperd's largest-component choice), stable for every angle."""
    eps = 1e-8
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    tr = m00 + m11 + m22
    k = torch.stack([tr, m00, m11, m22], -1).argmax(-1)
    q = torch.stack([
        torch.stack([1 + tr, R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1),
        torch.stack([R[..., 2, 1] - R[..., 1, 2], 1 + m00 - m11 - m22, R[..., 0, 1] + R[..., 1, 0], R[..., 0, 2] + R[..., 2, 0]], -1),
        torch.stack([R[..., 0, 2] - R[..., 2, 0], R[..., 0, 1] + R[..., 1, 0], 1 - m00 + m11 - m22, R[..., 1, 2] + R[..., 2, 1]], -1),
        torch.stack([R[..., 1, 0] - R[..., 0, 1], R[..., 0, 2] + R[..., 2, 0], R[..., 1, 2] + R[..., 2, 1], 1 - m00 - m11 + m22], -1),
    ], -2)  # fmt: skip
    q = torch.gather(q, -2, k[..., None, None].expand(*k.shape, 1, 4)).squeeze(-2)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)  # w >= 0: angle in [0, pi]
    w, v = q[..., 0], q[..., 1:]
    s2 = (v * v).sum(-1)
    small = s2 < 1e-16
    s = torch.sqrt(torch.where(small, torch.ones_like(s2), s2))
    f = torch.where(
        small,
        2 / w.clamp(min=eps) * (1 - s2 / (3 * w.clamp(min=eps) ** 2)),
        2 * torch.atan2(s, w) / s,
    )
    return f[..., None] * v


def _edge_res(pi, pj, Rm, tm, lm, sw, sig):
    """The 7 whitened residuals of one edge from its end parameters (rotation vector 3, centre 3, log-scale 1)."""
    Ri, Rj = _exp(pi[:3]), _exp(pj[:3])
    Rr = Ri.T @ Rj
    tr = Ri.T @ (pj[3:6] - pi[3:6]) / torch.exp(pi[6])
    lr = pj[6] - pi[6]
    r_rot = _log(Rm.T @ Rr)
    return (
        torch.cat([r_rot / sig[0], (tr - tm) / sig[1], (lr - lm)[None] / sig[2]]) * sw
    )


_RES = vmap(_edge_res, in_dims=(0, 0, 0, 0, 0, 0, None))
_JAC = vmap(jacrev(_edge_res, argnums=(0, 1)), in_dims=(0, 0, 0, 0, 0, 0, None))


def _node_params(x, n, fixed):
    """(n, 7) node parameters from the free vector ``x`` (node 0 held at ``fixed``, log-scale 0)."""
    rv = np.vstack([fixed[0], x[: 3 * (n - 1)].reshape(-1, 3)])
    c = np.vstack([fixed[1], x[3 * (n - 1) : 6 * (n - 1)].reshape(-1, 3)])
    ls = np.concatenate([[0.0], x[6 * (n - 1) :]])
    return np.concatenate([rv, c, ls[:, None]], 1)


def _node_columns(n):
    """Column of each node's 7 parameters in x (-1 for the fixed node 0)."""
    idx = np.full((n, 7), -1)
    k = np.arange(1, n)
    idx[k, 0:3] = (3 * (k - 1))[:, None] + np.arange(3)
    idx[k, 3:6] = (3 * (n - 1) + 3 * (k - 1))[:, None] + np.arange(3)
    idx[k, 6] = 6 * (n - 1) + (k - 1)
    return idx


def optimize_sim3(poses: list, edges: list, sig, iters=4, c=3.0, max_it=50, tol=1e-10):
    """Sim(3) pose graph; returns per-node ``(T_cw corrected, scale)`` and the edges' robust weights.

    ``sig = (rot [rad], trans [map units], log-scale)`` whitens every edge, times the edge's own ``mult``. Loop edges get
    IRLS Cauchy weights ``1 / (1 + (|r| / c)^2)`` on the residual norm in units of the BASE sigmas (so ``mult`` changes how
    hard a loop pulls, not whether it is accepted); ``iters`` IRLS rounds. Each round is Levenberg-Marquardt to convergence:
    exact sparse Jacobian (per edge a 7 x 14 block from autodiff of ``_edge_res``, float64 on the CPU), normal equations
    ``(J^T J + lam diag(J^T J)) dx = -J^T r`` solved directly, lam x0.1 / x10 on accepted / rejected steps, stop when the
    relative cost decrease falls below ``tol`` (or after ``max_it`` steps). Node 0 is fixed.

    # Sim(3) pose graph for monocular scale drift (Strasdat et al., RSS 2010); robust loop edges vs trusted sequential edges
    # as VidMap's provenance losses (Pataki et al., arXiv:2607.27194).
    """
    n, m = len(poses), len(edges)
    Rc = [c2w(T) for T in poses]
    rv0 = Rotation.from_matrix(np.stack([r for r, _ in Rc])).as_rotvec()
    c0 = np.stack([cc for _, cc in Rc])
    x = np.concatenate([rv0[1:].ravel(), c0[1:].ravel(), np.zeros(n - 1)])
    fixed = (rv0[0], c0[0])
    ei, ej = np.array([e.i for e in edges]), np.array([e.j for e in edges])
    loop = np.array([e.loop for e in edges])
    base = 1.0 / (
        np.ones((m, 7)) * np.array([e.mult for e in edges], dtype=float)[:, None]
    )
    Rm = torch.as_tensor(np.stack([e.R for e in edges]), dtype=torch.float64)
    tm = torch.as_tensor(np.stack([e.t for e in edges]), dtype=torch.float64)
    lm = torch.as_tensor(np.array([e.log_s for e in edges]), dtype=torch.float64)
    sig_t = torch.as_tensor(np.asarray(sig, float), dtype=torch.float64)
    cols = _node_columns(n)
    rows = np.repeat(
        np.arange(7 * m).reshape(m, 7), 7, axis=1
    )  # (m, 49): row of each (residual, parameter) entry
    cols_i, cols_j = np.tile(cols[ei], (1, 7)), np.tile(cols[ej], (1, 7))
    keep_i, keep_j = cols_i >= 0, cols_j >= 0
    r_idx = np.concatenate([rows[keep_i], rows[keep_j]])
    c_idx = np.concatenate([cols_i[keep_i], cols_j[keep_j]])
    ii, jj = torch.as_tensor(ei), torch.as_tensor(ej)

    def residuals(x, sw, with_jac=True):
        P = torch.as_tensor(_node_params(x, n, fixed), dtype=torch.float64)
        swt = torch.as_tensor(sw, dtype=torch.float64)
        r = _RES(P[ii], P[jj], Rm, tm, lm, swt, sig_t).numpy().ravel()
        if not with_jac:
            return r, None
        Ji, Jj = _JAC(P[ii], P[jj], Rm, tm, lm, swt, sig_t)
        Ji, Jj = Ji.numpy().reshape(m, 49), Jj.numpy().reshape(m, 49)
        data = np.concatenate([Ji[keep_i], Jj[keep_j]])
        return r, csr_matrix((data, (r_idx, c_idx)), shape=(7 * m, 7 * (n - 1)))

    w = np.ones(m)
    for _ in range(iters):
        sw = np.sqrt(w)[:, None] * base
        lam = 1e-4
        r, J = residuals(x, sw)
        cost = 0.5 * r @ r
        for _ in range(max_it):
            H = (J.T @ J).tocsc()
            g = J.T @ r
            try:
                dx = -splu(
                    (H + diags(lam * np.maximum(H.diagonal(), 1e-12))).tocsc()
                ).solve(g)
            except RuntimeError:  # singular: more damping
                lam *= 10
                continue
            r_new, _ = residuals(x + dx, sw, with_jac=False)
            cost_new = 0.5 * r_new @ r_new
            if cost_new < cost:
                x = x + dx
                done = (cost - cost_new) < tol * max(cost, 1e-30)
                cost, lam = cost_new, max(lam * 0.1, 1e-12)
                if done:
                    break
                r, J = residuals(x, sw)
            else:
                lam *= 10
                if lam > 1e10:
                    break
        r, _ = residuals(x, sw, with_jac=False)
        w = np.where(
            loop, 1 / (1 + (np.linalg.norm(r.reshape(m, 7) / sw, axis=1) / c) ** 2), 1.0
        )
    P = _node_params(x, n, fixed)
    R = Rotation.from_rotvec(P[:, :3]).as_matrix()
    out = []
    for i in range(n):
        T = np.eye(4)
        T[:3, :3] = R[i].T
        T[:3, 3] = -R[i].T @ P[i, 3:6]
        out.append((T, float(np.exp(P[i, 6]))))
    return out, w
