"""Star-graph motion averaging, GlueMap's, ported to PyTorch (float64, CPU).

Used by :mod:`epo.chunks` for large-scene motion averaging.

GlueMap (``gluemap/estimators/rotation_averaging.py``,
``similarity_averaging.py``; residuals in ``gluemap/pybind/cost_functions.h``)
glues "stars" -- one feed-forward run each, a centre image and its neighbours,
poses relative to the centre -- with two Ceres problems, every edge under
``ScaledLoss(HuberLoss(0.01), score)``:

* rotation averaging (``RotationGeodesicError``):
  ``r = AngleAxis(q_obs * q_i * conj(q_j))``, quaternions on Ceres'
  ``QuaternionManifold``, no gauge;
* similarity averaging (``PairwiseDirectionError``):
  ``r = -R_j^T t_ij - s_star (c_j - c_i)``, one scale per star bounded to
  ``[1e-5, 1e5]``, the first centre and its star's scale fixed for the gauge.

The solver is Ceres 2.2.0's trust-region Levenberg-Marquardt reproduced step
for step (``trust_region_minimizer.cc``, ``levenberg_marquardt_strategy.cc``,
``trust_region_step_evaluator.cc``, ``corrector.cc``, ``manifold.cc``,
``parameter_block.h``, ``line_search.cc``, ``polynomial.cc``): Jacobi scaling,
LM diagonal, radius updates, the projected Armijo search of a bounded problem
and the termination tests, so the result follows GlueMap's iterates, not only
its optimum. EPO's addition: ``fixed`` images (and ``fixed_stars`` scales) held
constant, to place some cameras against others; without them the problems are
GlueMap's.
"""

import math

import networkx as nx
import numpy as np
import torch
from scipy.spatial.transform import Rotation

DT = torch.float64
HUBER = 1e-2  # GlueMap: ScaledLoss(HuberLoss(1e-2), score)
MIN_TRI_ANGLE = 1  # deg, GlueMap's similarity_averaging
# Ceres 2.2.0 Solver::Options defaults that GlueMap leaves as they are.
CERES = {
    "function_tolerance": 1e-6,
    "gradient_tolerance": 1e-10,
    "parameter_tolerance": 1e-8,
    "initial_trust_region_radius": 1e4,
    "max_trust_region_radius": 1e16,
    "min_trust_region_radius": 1e-32,
    "min_relative_decrease": 1e-3,
    "min_lm_diagonal": 1e-6,
    "max_lm_diagonal": 1e32,
    "max_num_consecutive_invalid_steps": 5,
    "min_line_search_step_size": 1e-9,
    "line_search_sufficient_function_decrease": 1e-4,
    "max_line_search_step_contraction": 1e-3,
    "min_line_search_step_contraction": 0.6,
    "max_num_line_search_step_size_iterations": 20,
}
DBL_MAX = float(np.finfo(np.float64).max)
DBL_MIN = float(np.finfo(np.float64).tiny)


# ----------------------------------------------------------------------------
# Rotations, in GlueMap's and Ceres' conventions (quaternion w first)
# ----------------------------------------------------------------------------
def rotation_matrix_to_quaternion(R):
    """GlueMap's ``gluemap.math.geometry.rotation_matrix_to_quaternion``."""
    if isinstance(R, torch.Tensor):
        R = R.cpu().numpy()
    return Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]


def quaternion_to_rotation_matrix(q):
    """GlueMap's ``gluemap.math.geometry.quaternion_to_rotation_matrix``."""
    if isinstance(q, torch.Tensor):
        q = q.cpu().numpy()
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def quat_product(z, w):
    """``ceres::QuaternionProduct`` (Hamilton) on ``(..., 4)`` tensors."""
    z0, z1, z2, z3 = z.unbind(-1)
    w0, w1, w2, w3 = w.unbind(-1)
    return torch.stack(
        [
            z0 * w0 - z1 * w1 - z2 * w2 - z3 * w3,
            z0 * w1 + z1 * w0 + z2 * w3 - z3 * w2,
            z0 * w2 - z1 * w3 + z2 * w0 + z3 * w1,
            z0 * w3 + z1 * w2 - z2 * w1 + z3 * w0,
        ],
        -1,
    )


def quat_to_angle_axis(q):
    """``ceres::QuaternionToAngleAxis`` on ``(..., 4)`` tensors."""
    q1, q2, q3 = q[..., 1], q[..., 2], q[..., 3]
    sin_sq = q1 * q1 + q2 * q2 + q3 * q3
    zero = sin_sq == 0
    sin_t = torch.sqrt(torch.where(zero, torch.ones_like(sin_sq), sin_sq))
    cos_t = q[..., 0]
    two_t = 2.0 * torch.where(
        cos_t < 0, torch.atan2(-sin_t, -cos_t), torch.atan2(sin_t, cos_t)
    )
    k = torch.where(zero, torch.full_like(sin_sq, 2.0), two_t / sin_t)
    return q[..., 1:] * k[..., None]


def geodesic_residual(qi, qj, q_obs):
    """GlueMap's ``RotationGeodesicError``: ``AngleAxis(q_obs q_i conj(q_j))``."""
    w_q_j = qj * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=qj.dtype)
    return quat_to_angle_axis(quat_product(q_obs, quat_product(qi, w_q_j)))


def _quat_plus(x, delta):
    """Ceres' ``QuaternionManifold::Plus``, ``exp(delta) * x``, batched."""
    n = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    zero = n == 0
    safe = torch.where(zero, torch.ones_like(n), n)
    q_delta = torch.cat([torch.cos(n), torch.sin(safe) / safe * delta], -1)
    return torch.where(zero, x, quat_product(q_delta, x))


def _quat_plus_jacobian(x):
    """Ceres' ``QuaternionManifold::PlusJacobian``, ``(..., 4, 3)``."""
    w, a, b, c = x.unbind(-1)
    rows = [[-a, -b, -c], [w, c, -b], [-c, w, a], [b, -a, w]]
    return torch.stack([torch.stack(r, -1) for r in rows], -2)


def _scaled_huber(sq_norm, scale):
    """``ScaledLoss(HuberLoss(HUBER), scale)``: ``rho`` and ``rho'``.

    ``rho'' <= 0`` everywhere, so Ceres' corrector only scales the residual and
    the Jacobian by ``sqrt(rho')``.
    """
    b = HUBER * HUBER
    out = sq_norm > b
    r = torch.sqrt(torch.where(out, sq_norm, torch.ones_like(sq_norm)))
    rho0 = torch.where(out, 2.0 * HUBER * r - b, sq_norm)
    rho1 = torch.where(out, torch.clamp(HUBER / r, min=DBL_MIN), 1.0)
    return rho0 * scale, rho1 * scale


# ----------------------------------------------------------------------------
# Ceres' trust-region Levenberg-Marquardt, dense
# ----------------------------------------------------------------------------
class Problem:
    """A Ceres problem reduced to its free parameter blocks.

    ``evaluate(x)`` returns ``(cost, residuals, gradient, jacobian)`` with the
    robust corrector applied (``cost = inf`` when not finite); ``jacobian`` is
    a dense ``(m, tangent_size)`` tensor or a block-sparse Jacobian providing
    ``col_sq``, ``scale``, ``normal_matrix`` and ``matvec``. ``plus(x, d)`` is
    the manifold plus followed by the bounds projection; ``x`` is the ambient
    vector, ``d`` a tangent one of ``tangent_size``.
    """

    def __init__(self, evaluate, plus, x0, tangent_size, constrained, solver):
        self.evaluate, self.plus, self.x0 = evaluate, plus, x0
        self.tangent_size, self.constrained = tangent_size, constrained
        self.solver = solver  # "dense_qr" | "normal_cholesky"


def _solve_cholesky(H, rhs, D):
    """``argmin y^T H y - 2 rhs^T y + ||D y||^2`` via Cholesky."""
    diag = H.diagonal().clone()
    H.diagonal().add_(D * D)
    try:
        L, info = torch.linalg.cholesky_ex(H)
    finally:
        H.diagonal().copy_(diag)
    if int(info) != 0:
        return torch.full_like(D, math.nan)
    return torch.cholesky_solve(rhs[:, None], L)[:, 0]


def _solve_lm_system(J, r, D, solver):
    """``argmin ||J y - r||^2 + ||D y||^2`` (Ceres solves for ``-step``)."""
    if solver == "dense_qr":
        Q, R = torch.linalg.qr(torch.cat([J, torch.diag(D)], 0))
        rhs = Q.T @ torch.cat([r, torch.zeros_like(D)])
        return torch.linalg.solve_triangular(R, rhs[:, None], upper=True)[:, 0]
    return _solve_cholesky(J.T @ J, J.T @ r, D)


def _lm_step(st, o, solver):
    """``LevenbergMarquardtStrategy::ComputeStep`` + the model cost change;
    ``(step, model_cost_change)``, the change ``-1`` for a failed solve.
    """
    Js = st["Js"]
    dense = isinstance(Js, torch.Tensor)
    if not st["reuse_diag"]:
        sq = (Js * Js).sum(0) if dense else st["H"].diagonal()
        st["diag"] = sq.clamp(o["min_lm_diagonal"], o["max_lm_diagonal"])
    D = torch.sqrt(st["diag"] / st["radius"])
    if solver == "normal_cholesky":
        step = -_solve_cholesky(st["H"], st["gs"], D)
    else:
        step = -_solve_lm_system(Js, st["r"], D, solver)
    st["reuse_diag"] = True
    if not bool(torch.isfinite(step).all()):
        return step, -1.0
    mr = Js @ step if dense else Js.matvec(step)
    return step, float(-(mr @ (st["r"] + mr / 2.0)))


def _step_rejected(st):
    """``LevenbergMarquardtStrategy::StepRejected`` (also ``StepIsInvalid``)."""
    st["radius"] /= st["decrease"]
    st["decrease"] *= 2.0
    st["reuse_diag"] = True


def _step_accepted(st, o, quality, cand_cost, model_change):
    """The strategy's and the (monotonic) step evaluator's ``StepAccepted``."""
    st["radius"] /= max(1.0 / 3.0, 1.0 - (2.0 * quality - 1.0) ** 3)
    st["radius"] = min(o["max_trust_region_radius"], st["radius"])
    st["decrease"], st["reuse_diag"] = 2.0, False
    ev = st["eval"]
    ev["current"] = cand_cost
    ev["acc_cand"] += model_change
    ev["acc_ref"] += model_change
    if ev["current"] < ev["minimum"]:
        ev["minimum"], ev["nonmono"] = ev["current"], 0
        ev["candidate"], ev["acc_cand"] = ev["current"], 0.0
    else:
        ev["nonmono"] += 1
        if ev["current"] > ev["candidate"]:
            ev["candidate"], ev["acc_cand"] = ev["current"], 0.0
    if ev["nonmono"] == 0:  # max_consecutive_nonmonotonic_steps = 0
        ev["reference"], ev["acc_ref"] = ev["candidate"], ev["acc_cand"]


def _step_quality(ev, cand_cost, model_change):
    """``TrustRegionStepEvaluator::StepQuality``."""
    if cand_cost >= DBL_MAX:
        return -DBL_MAX
    rel = (ev["current"] - cand_cost) / model_change
    hist = (ev["reference"] - cand_cost) / (ev["acc_ref"] + model_change)
    return max(rel, hist)


def _set_point(st, prob, x):
    """``EvaluateGradientAndJacobian`` at ``x`` (Jacobi scaling from iteration
    0) with the projected gradient max norm.
    """
    st["x"] = x
    st["cost"], st["r"], st["g"], J = prob.evaluate(x)
    dense = isinstance(J, torch.Tensor)
    if "scale" not in st:
        sq = (J * J).sum(0) if dense else J.col_sq()
        st["scale"] = 1.0 / (1.0 + torch.sqrt(sq))
    st["Js"] = J * st["scale"] if dense else J.scale(st["scale"])
    if prob.solver == "normal_cholesky":
        st.pop("H", None)
        st["H"] = st["Js"].T @ st["Js"] if dense else st["Js"].normal_matrix()
        st["gs"] = st["Js"].T @ st["r"] if dense else st["g"] * st["scale"]
    st["gmax"] = float((x - prob.plus(x, -st["g"])).abs().max())


def _finalize(st, o, success, max_num_iterations):
    """``FinalizeIterationAndCheckIfMinimizerCanContinue``: a termination
    message or ``None``.
    """
    if success and st["cost"] < st["min_cost"]:
        st["min_cost"], st["best_x"] = st["cost"], st["x"].clone()
    st["trace"].append((st["trace_cost"], success, st["radius"]))
    if st["it"] >= max_num_iterations:
        return "NO_CONVERGENCE: maximum number of iterations"
    if success and st["gmax"] <= o["gradient_tolerance"]:
        return "CONVERGENCE: gradient tolerance"
    if st["radius"] <= o["min_trust_region_radius"]:
        return "CONVERGENCE: minimum trust region radius"
    return None


def _try_step(st, prob, o):
    """A valid step: line search (bounded problems), candidate, tolerances,
    accept / reject. ``(termination message or None, step successful)``.
    """
    delta = st["step"] * st["scale"]
    if prob.constrained and o["max_num_line_search_step_size_iterations"] > 0:
        a, n_it = _armijo(prob, st["x"], delta, st["cost"], float(st["g"] @ delta), o)
        st["line_search_steps"] += n_it
        delta = delta if a is None else delta * a
    cand = prob.plus(st["x"], delta)
    c_cost = prob.evaluate(cand)[0]
    c_cost = c_cost if math.isfinite(c_cost) else DBL_MAX
    x_norm = float(torch.linalg.vector_norm(st["x"]))
    tol = o["parameter_tolerance"] * (x_norm + o["parameter_tolerance"])
    step_norm = float(torch.linalg.vector_norm(st["x"] - cand))
    if st["any_success"] and step_norm <= tol:
        return "CONVERGENCE: parameter tolerance", False
    if abs(st["cost"] - c_cost) <= o["function_tolerance"] * st["cost"]:
        return "CONVERGENCE: function tolerance", False
    quality = _step_quality(st["eval"], c_cost, st["model_change"])
    if quality > o["min_relative_decrease"]:
        st["any_success"] = True
        _set_point(st, prob, cand)
        _step_accepted(st, o, quality, c_cost, st["model_change"])
        st["trace_cost"] = st["cost"]
        return None, True
    _step_rejected(st)
    st["trace_cost"] = c_cost
    return None, False


def ceres_lm(prob, max_num_iterations, options=None):
    """Ceres' ``TrustRegionMinimizer``, ``LEVENBERG_MARQUARDT``, Jacobi scaling,
    monotonic steps, no inner iterations. Returns the minimum-cost ``x`` and a
    summary: initial / final cost, iterations, the termination message and a
    per-iteration ``(cost, successful, radius)`` trace like Ceres'.
    """
    o = dict(CERES, **(options or {}))
    st = {"it": 0, "invalid": 0, "any_success": False, "reuse_diag": False}
    st["line_search_steps"] = 0
    st.update(radius=o["initial_trust_region_radius"], decrease=2.0, trace=[])
    x0 = prob.x0.clone()
    if prob.constrained:  # IterationZero projects the start onto the bounds
        x0 = prob.plus(x0, torch.zeros(prob.tangent_size, dtype=DT))
    _set_point(st, prob, x0)
    st.update(min_cost=DBL_MAX, trace_cost=st["cost"], initial_cost=st["cost"])
    c = st["cost"]
    st["eval"] = dict(current=c, reference=c, minimum=c, candidate=c)
    st["eval"].update(acc_ref=0.0, acc_cand=0.0, nonmono=0)
    term = _finalize(st, o, True, max_num_iterations)
    while term is None:
        st["it"] += 1
        st["step"], st["model_change"] = _lm_step(st, o, prob.solver)
        if not st["model_change"] > 0.0:  # HandleInvalidStep
            st["invalid"] += 1
            if st["invalid"] >= o["max_num_consecutive_invalid_steps"]:
                term = "FAILURE: consecutive invalid steps"
                break
            _step_rejected(st)
            st["trace_cost"] = st["cost"]
            term = _finalize(st, o, False, max_num_iterations)
            continue
        st["invalid"] = 0
        term, success = _try_step(st, prob, o)
        if term is None:
            term = _finalize(st, o, success, max_num_iterations)
    keys = ("initial_cost", "min_cost", "it", "trace", "line_search_steps")
    summary = {k: st[k] for k in keys}
    summary["termination"] = term
    return st["best_x"], summary


# ----------------------------------------------------------------------------
# Ceres' projected Armijo line search (bounded problems)
# ----------------------------------------------------------------------------
def _eval_poly(p, x):
    v = 0.0
    for c in p:
        v = v * x + c
    return v


def _balanced_companion(p):
    """Ceres' ``BuildCompanionMatrix`` + ``BalanceCompanionMatrix`` (power-of-2
    row / column scaling, gamma 0.9) of a monic polynomial.
    """
    n = len(p) - 1
    M = np.zeros((n, n))
    M[np.arange(1, n), np.arange(n - 1)] = 1.0
    M[:, n - 1] = -p[::-1][:n]
    off = M.copy()
    np.fill_diagonal(off, 0.0)
    changed = True
    while changed:
        changed = False
        for i in range(n):
            row, col = np.abs(off[i]).sum(), np.abs(off[:, i]).sum()
            e = int(math.frexp(row / col)[1] / 2)  # C++ int division truncates
            if e != 0 and math.ldexp(col, e) + math.ldexp(row, -e) < 0.9 * (col + row):
                changed = True
                off[i] *= math.ldexp(1.0, -e)
                off[:, i] *= math.ldexp(1.0, e)
    np.fill_diagonal(off, np.diag(M))
    return off


def _poly_real_roots(p):
    """``FindPolynomialRoots`` (real parts): closed form up to degree 2, else
    the eigenvalues of the balanced companion matrix.
    """
    p = np.asarray(p, dtype=np.float64)
    i = 0
    while i < len(p) - 1 and p[i] == 0.0:
        i += 1
    p = p[i:]
    if len(p) <= 1:
        return np.zeros(0)
    if len(p) == 2:
        return np.array([-p[1] / p[0]])
    if len(p) == 3:
        a, b, c = p
        D = b * b - 4 * a * c
        sd = math.sqrt(abs(D))
        if D < 0:
            return np.array([-b / (2.0 * a)] * 2)
        if b >= 0:
            return np.array([(-b - sd) / (2.0 * a), (2.0 * c) / (-b - sd)])
        return np.array([(2.0 * c) / (-b + sd), (-b + sd) / (2.0 * a)])
    return np.linalg.eigvals(_balanced_companion(p / p[0])).real


def _full_piv_lu_solve(A, b):
    """Eigen's ``FullPivLU`` with threshold 0, ``solve``: what Ceres'
    ``FindInterpolatingPolynomial`` uses (the system is ill-conditioned, so
    another solver rounds differently).
    """
    lu, n = A.copy(), len(b)
    pr, pc = np.arange(n), np.arange(n)
    rank = n
    for k in range(n):
        corner = np.abs(lu[k:, k:])
        if corner.max() == 0.0:
            rank = k
            break
        flat = int(np.argmax(corner.T))  # column-major, first maximum
        c, r = divmod(flat, n - k)
        r, c = r + k, c + k
        lu[[k, r]], pr[[k, r]] = lu[[r, k]], pr[[r, k]]
        lu[:, [k, c]], pc[[k, c]] = lu[:, [c, k]], pc[[c, k]]
        lu[k + 1 :, k] /= lu[k, k]
        lu[k + 1 :, k + 1 :] -= np.outer(lu[k + 1 :, k], lu[k, k + 1 :])
    x = b[pr].astype(np.float64)
    for k in range(n):  # unit lower, column oriented
        x[k + 1 :] -= x[k] * lu[k + 1 :, k]
    x[rank:] = 0.0
    for k in range(rank - 1, -1, -1):  # upper, column oriented
        x[k] /= lu[k, k]
        x[:k] -= x[k] * lu[:k, k]
    out = np.zeros(n)
    out[pc] = x
    return out


def _minimize_interpolating_polynomial(samples, x_min, x_max):
    """``MinimizeInterpolatingPolynomial``; ``samples``: ``(x, value or None,
    gradient or None)``, the ``None`` ones not used as constraints.
    """
    n = sum((v is not None) + (g is not None) for _, v, g in samples)
    deg = n - 1
    lhs, rhs, row = np.zeros((n, n)), np.zeros(n), 0
    for x, v, g in samples:
        if v is not None:
            lhs[row] = [x ** (deg - j) for j in range(deg + 1)]
            rhs[row], row = v, row + 1
        if g is not None:
            lhs[row, :deg] = [(deg - j) * x ** (deg - j - 1) for j in range(deg)]
            rhs[row], row = g, row + 1
    poly = _full_piv_lu_solve(lhs, rhs)
    cands = [(x_min + x_max) / 2.0, x_min, x_max]
    if len(poly) > 2:
        deriv = [(deg - i) * poly[i] for i in range(deg)]
        cands += [x for x in _poly_real_roots(deriv) if x_min <= x <= x_max]
    cands += [x for x, _, _ in samples if x_min <= x <= x_max]
    best_x, best_v = cands[0], _eval_poly(poly, cands[0])
    for x in cands[1:]:
        v = _eval_poly(poly, x)
        if v < best_v:
            best_x, best_v = x, v
    return best_x


def _armijo(prob, x, direction, cost0, grad0, o):
    """``ArmijoLineSearch`` with cubic interpolation: the accepted step size,
    ``None`` when the search fails (the step is then used as is), and the
    number of backtracks (Ceres' ``num_line_search_steps``).
    """
    dmax = float(direction.abs().max())

    def sample(a):
        c, _, g, _ = prob.evaluate(prob.plus(x, a * direction))
        if not math.isfinite(c):
            return (a, None, None)
        dg = float(direction @ g)
        return (a, c, dg if math.isfinite(dg) else None)

    previous, current, n_it = None, sample(1.0), 0
    suff = o["line_search_sufficient_function_decrease"]
    while current[1] is None or current[1] > cost0 + suff * grad0 * current[0]:
        n_it += 1
        if n_it >= o["max_num_line_search_step_size_iterations"]:
            return None, n_it
        lo = o["max_line_search_step_contraction"] * current[0]
        hi = o["min_line_search_step_contraction"] * current[0]
        if current[1] is None:
            step = min(max(current[0] * 0.5, lo), hi)
        else:
            samples = [(0.0, cost0, grad0), current]
            if previous is not None and previous[1] is not None:
                samples.append(previous)
            step = _minimize_interpolating_polynomial(samples, lo, hi)
        if step * dmax < o["min_line_search_step_size"]:
            return None, n_it
        previous, current = current, sample(step)
    return current[0], n_it


# ----------------------------------------------------------------------------
# GlueMap's rotation averaging
# ----------------------------------------------------------------------------
def _star_edges(pd):
    """``(star, column, idx1, idx2, score)`` of every star edge with a
    positive score, in GlueMap's loop order.
    """
    out = []
    for s in range(len(pd["indexes"])):
        scores = pd["pose_scores"][s][0]
        idx1 = pd["indexes"][s][0]
        for k in torch.where(scores > 0.0)[0].tolist():
            idx2 = pd["indexes"][s][k]
            if idx1 != idx2:
                out.append((s, k, idx1, idx2, scores[k]))
    return out


def collect_relative_rotations_ministar(pd):
    """GlueMap's ``collect_relative_rotations_ministar``."""
    poses_rel, poses_rel_scores = {}, {}
    for s, k, idx1, idx2, score in _star_edges(pd):
        score = score.item()
        existing = poses_rel_scores.get((idx1, idx2))
        if existing is not None and existing > score:
            continue
        poses_rel[(idx1, idx2)] = pd["extrinsics"][s][0, k, :3].cpu().to(DT)
        poses_rel_scores[(idx1, idx2)] = score
    return poses_rel, poses_rel_scores


def mst_init_rotations(pd, indexes):
    """GlueMap's ``_mst_init_rotations``: chain relative rotations along a
    maximum spanning tree (depth first from the highest-degree node).
    """
    poses_rel, poses_rel_scores = collect_relative_rotations_ministar(pd)
    G = nx.Graph()
    G.add_nodes_from(indexes)
    for (i, j), score in poses_rel_scores.items():
        G.add_edge(i, j, weight=score)
    mst = nx.maximum_spanning_tree(G)
    rot = {i: np.array([1.0, 0, 0, 0], dtype=np.float64) for i in indexes}
    if len(mst.nodes) == 0:
        return rot
    root = max(mst.nodes, key=lambda n: mst.degree(n))
    visited, stack = {root}, [(root, iter(mst.neighbors(root)))]
    while stack:
        node, it = stack[-1]
        nb = next(it, None)
        if nb is None:
            stack.pop()
            continue
        if nb in visited:
            continue
        visited.add(nb)
        R_node = quaternion_to_rotation_matrix(rot[node])
        if (node, nb) in poses_rel:
            R_nb = poses_rel[(node, nb)][:3, :3].numpy() @ R_node
        elif (nb, node) in poses_rel:
            R_nb = poses_rel[(nb, node)][:3, :3].numpy().T @ R_node
        else:
            R_nb = R_node
        q = rotation_matrix_to_quaternion(torch.from_numpy(R_nb))
        rot[nb] = q.astype(np.float64)
        stack.append((nb, iter(mst.neighbors(nb))))
    return rot


def _gather(X, slots, ids, const):
    """Rows of the free blocks ``X`` or the constant values ``const[id]``."""
    return torch.stack([X[slots[i]] if i in slots else const[i] for i in ids])


def _scatter_add_cpu(size, pairs, tail=(), device="cpu"):
    """Deterministic sum of ``(idx_np, vals)`` into a ``(size, *tail)`` tensor."""
    out = np.zeros((size, *tail), dtype=np.float64)
    for idx, vals in pairs:
        if len(idx):
            np.add.at(out, idx, vals.detach().cpu().numpy())
    return torch.from_numpy(out).to(device)


class _BlockPlan:
    """Fixed unique-``(row, col)`` scatter-sum plan (CPU reduce, device write)."""

    def __init__(self, rows, cols, n_cols, device):
        n_c = max(int(n_cols), 1)
        keys = np.asarray(rows, dtype=np.int64) * n_c + np.asarray(cols, dtype=np.int64)
        uniq, self.inv = np.unique(keys, return_inverse=True)
        ur, uc = uniq // n_c, uniq % n_c
        self.ur = torch.from_numpy(ur).to(device)
        self.uc = torch.from_numpy(uc).to(device)
        self.off_idx = torch.from_numpy(np.flatnonzero(ur != uc)).to(device)
        self.ur_off = self.ur[self.off_idx]
        self.uc_off = self.uc[self.off_idx]

    def reduce(self, vals, device):
        """Deterministically sum ``vals`` per unique ``(row, col)`` on CPU."""
        buf = np.zeros((len(self.ur), *vals.shape[1:]), dtype=np.float64)
        if len(self.inv):
            np.add.at(buf, self.inv, vals.detach().cpu().numpy())
        return torch.from_numpy(buf).to(device)


class _RotationLayout:
    """Fixed sparsity layout for block-sparse rotation averaging."""

    def __init__(self, si_np, sj_np, n, device):
        self.n, self.E = n, len(si_np)
        mi, mj = si_np >= 0, sj_np >= 0
        mij = mi & mj
        self.ei = torch.from_numpy(np.flatnonzero(mi)).to(device)
        self.ej = torch.from_numpy(np.flatnonzero(mj)).to(device)
        self.eij = torch.from_numpy(np.flatnonzero(mij)).to(device)
        self.si_mi_np, self.sj_mj_np = si_np[mi], sj_np[mj]
        self.si_mi = torch.from_numpy(self.si_mi_np).to(device)
        self.sj_mj = torch.from_numpy(self.sj_mj_np).to(device)
        self.si_safe = torch.from_numpy(np.maximum(si_np, 0)).to(device)
        self.sj_safe = torch.from_numpy(np.maximum(sj_np, 0)).to(device)
        si_mij, sj_mij = si_np[mij], sj_np[mij]
        self.swap = torch.from_numpy(si_mij > sj_mij).to(device)
        same_mij = si_mij == sj_mij
        self.e_same_mij = torch.from_numpy(np.flatnonzero(same_mij)).to(device)
        self.e_same = torch.from_numpy(np.flatnonzero(mij & (si_np == sj_np))).to(
            device
        )
        self.si_same_np = si_mij[same_mij]
        u, v = np.minimum(si_mij, sj_mij), np.maximum(si_mij, sj_mij)
        rows = np.concatenate([self.si_mi_np, self.sj_mj_np, u, self.si_same_np])
        cols = np.concatenate([self.si_mi_np, self.sj_mj_np, v, self.si_same_np])
        self.plan = _BlockPlan(rows, cols, n, device)


class _RotationJacobian:
    """Block-sparse ``(3E, 3n)`` rotation Jacobian stored as per-edge 3x3 blocks."""

    def __init__(self, layout, Bi, Bj):
        self.L, self.Bi, self.Bj = layout, Bi, Bj

    def rmatvec(self, rc_e):
        """``J^T r`` for per-edge corrected residuals ``rc_e`` of shape ``(E, 3)``."""
        L = self.L
        gi = (self.Bi[L.ei].transpose(-1, -2) @ rc_e[L.ei, :, None])[..., 0]
        gj = (self.Bj[L.ej].transpose(-1, -2) @ rc_e[L.ej, :, None])[..., 0]
        pairs = [(L.si_mi_np, gi), (L.sj_mj_np, gj)]
        return _scatter_add_cpu(L.n, pairs, (3,), rc_e.device).reshape(-1)

    def col_sq(self):
        """Column squared norms ``diag(J^T J)``."""
        L = self.L
        Bi_i, Bj_j = self.Bi[L.ei], self.Bj[L.ej]
        pairs = [(L.si_mi_np, (Bi_i * Bi_i).sum(1)), (L.sj_mj_np, (Bj_j * Bj_j).sum(1))]
        if len(L.si_same_np):
            cross = 2.0 * (self.Bi[L.e_same] * self.Bj[L.e_same]).sum(1)
            pairs.append((L.si_same_np, cross))
        sq = _scatter_add_cpu(L.n, pairs, (3,), self.Bi.device).reshape(-1)
        return sq.clamp(min=0.0)

    def scale(self, sc):
        """Column-scaled Jacobian ``J * diag(sc)``."""
        L = self.L
        if not L.n:
            return self
        s3 = sc.view(L.n, 3)
        Bi_s = self.Bi * s3[L.si_safe][:, None, :]
        Bj_s = self.Bj * s3[L.sj_safe][:, None, :]
        return _RotationJacobian(L, Bi_s, Bj_s)

    def normal_matrix(self):
        """Dense ``(3n, 3n)`` normal matrix ``J^T J`` assembled block-sparsely."""
        L, dev = self.L, self.Bi.device
        Bi_i, Bj_j = self.Bi[L.ei], self.Bj[L.ej]
        Bii = Bi_i.transpose(-1, -2) @ Bi_i
        Bjj = Bj_j.transpose(-1, -2) @ Bj_j
        Bij = self.Bi[L.eij].transpose(-1, -2) @ self.Bj[L.eij]
        Boff = torch.where(L.swap[:, None, None], Bij.transpose(-1, -2), Bij)
        parts = [Bii, Bjj, Boff]
        if len(L.e_same_mij):
            parts.append(Bij[L.e_same_mij].transpose(-1, -2))
        buf = L.plan.reduce(torch.cat(parts, 0), dev)
        H = torch.zeros((L.n, 3, L.n, 3), dtype=DT, device=dev)
        if len(L.plan.ur):
            H[L.plan.ur, :, L.plan.uc, :] = buf
            if len(L.plan.off_idx):
                H[L.plan.uc_off, :, L.plan.ur_off, :] = buf[L.plan.off_idx].transpose(
                    -1, -2
                )
        return H.reshape(3 * L.n, 3 * L.n)

    def matvec(self, step):
        """Per-edge product ``J @ step`` of shape ``(3E,)``."""
        L = self.L
        s3 = step.view(L.n, 3)
        mr = torch.zeros((L.E, 3), dtype=DT, device=step.device)
        if len(L.ei):
            mr[L.ei] += (self.Bi[L.ei] @ s3[L.si_mi, :, None])[..., 0]
        if len(L.ej):
            mr[L.ej] += (self.Bj[L.ej] @ s3[L.sj_mj, :, None])[..., 0]
        return mr.reshape(-1)


def _dense_rotation_j(Bi, Bj, k, si, sj, n):
    """Dense ``(3E, 3n)`` rotation Jacobian for the ``dense_qr`` path."""
    mi, mj, rows = si >= 0, sj >= 0, torch.arange(len(si), device=Bi.device)
    J = torch.zeros(len(si), 3, n, 3, dtype=DT, device=Bi.device)
    J[rows[mi], :, si[mi]] += Bi[mi]
    J[rows[mj], :, sj[mj]] += Bj[mj]
    return (J * k[:, :, None, None]).reshape(3 * len(si), 3 * n)


def _rotation_problem(edges, rot, fixed, n_images):
    """GlueMap's rotation-averaging Ceres problem as a ``Problem``. Residual
    blocks whose parameters are all constant go to Ceres' fixed cost, so they
    are dropped.
    """
    keep = [e for e in edges if not (e[0] in fixed and e[1] in fixed)]
    slot = {
        i: k for k, i in enumerate(sorted({i for e in keep for i in e[:2]} - fixed))
    }
    n = len(slot)
    const = {i: torch.tensor(rot[i], dtype=DT) for e in keep for i in e[:2]}
    EI, EJ = [e[0] for e in keep], [e[1] for e in keep]
    q_obs = torch.tensor(np.array([e[2] for e in keep]), dtype=DT).view(-1, 4)
    w = torch.tensor([e[3] for e in keep], dtype=DT)
    jac = torch.func.vmap(torch.func.jacrev(geodesic_residual, argnums=(0, 1)))
    si_np = np.array([slot.get(i, -1) for i in EI], dtype=np.int64)
    sj_np = np.array([slot.get(j, -1) for j in EJ], dtype=np.int64)
    x0 = torch.tensor(np.array([rot[i] for i in slot]), dtype=DT).reshape(-1)
    solver = "dense_qr" if n_images < 200 else "normal_cholesky"
    if solver == "dense_qr":
        dense_idx = (
            torch.from_numpy(si_np).to(x0.device),
            torch.from_numpy(sj_np).to(x0.device),
        )
        layout = None
    else:
        dense_idx, layout = None, _RotationLayout(si_np, sj_np, n, x0.device)

    def evaluate(x):
        Q = x.view(n, 4)
        qi, qj = _gather(Q, slot, EI, const), _gather(Q, slot, EJ, const)
        res = geodesic_residual(qi, qj, q_obs)
        rho0, rho1 = _scaled_huber((res * res).sum(-1), w)
        k = torch.sqrt(rho1)[:, None]
        Ji, Jj = jac(qi, qj, q_obs)
        Bi, Bj = Ji @ _quat_plus_jacobian(qi), Jj @ _quat_plus_jacobian(qj)
        rc_e = res * k
        rc = rc_e.reshape(-1)
        c = 0.5 * float(rho0.sum())
        cost = c if math.isfinite(c) else math.inf
        if layout is None:
            J = _dense_rotation_j(Bi, Bj, k, dense_idx[0], dense_idx[1], n)
            return cost, rc, J.T @ rc, J
        J = _RotationJacobian(layout, Bi * k[:, :, None], Bj * k[:, :, None])
        return cost, rc, J.rmatvec(rc_e), J

    def plus(x, d):
        return _quat_plus(x.view(n, 4), d.view(n, 3)).reshape(-1)

    return Problem(evaluate, plus, x0, 3 * n, False, solver), slot


def rotation_averaging(
    pd, init_rotations=None, fixed=(), max_num_iterations=200, options=None
):
    """GlueMap's ``rotation_averaging``: ``({image_id: R}, summary)``.

    ``fixed``: image ids whose (initial) rotation is held constant.
    """
    indexes = {i for star in pd["indexes"] for i in star}
    if init_rotations is not None:
        rot = {
            i: (
                rotation_matrix_to_quaternion(init_rotations[i]).astype(np.float64)
                if i in init_rotations
                else np.array([1.0, 0, 0, 0], dtype=np.float64)
            )
            for i in indexes
        }
    else:
        rot = mst_init_rotations(pd, indexes)
    edges = []
    for s, k, i, j, score in _star_edges(pd):
        q = rotation_matrix_to_quaternion(pd["extrinsics"][s][0, k, :3, :3])
        edges.append((i, j, q, float(score)))
    prob, slot = _rotation_problem(edges, rot, set(fixed), len(rot))
    summary = {"termination": "no free parameters"}
    if slot:
        x, summary = ceres_lm(prob, max_num_iterations, options)
        for i, k in slot.items():
            rot[i] = x.view(-1, 4)[k].cpu().numpy()
    return {i: quaternion_to_rotation_matrix(q) for i, q in rot.items()}, summary


# ----------------------------------------------------------------------------
# GlueMap's similarity averaging
# ----------------------------------------------------------------------------
def _direction_edges(pd, global_rotations):
    """GlueMap's ``_add_star_edge_error`` edges ``(idx1, idx2, star, t_obs,
    score)``, ``t_obs = -R_j^T t_ij``, edges under ``MIN_TRI_ANGLE`` skipped.
    """
    out = []
    for s, k, i, j, score in _star_edges(pd):
        if pd["median_tri_angle"][s][k - 1].item() < MIN_TRI_ANGLE:
            continue
        t = pd["extrinsics"][s][0, k, :3, 3:].cpu().numpy()
        t_obs = (-global_rotations[j].T @ t).reshape(3)
        out.append((i, j, s, t_obs, float(score)))
    return out


class _SimilarityLayout:
    """Fixed sparsity layout for block-sparse similarity averaging."""

    def __init__(self, si_np, sj_np, sk_np, nc, ns, device):
        self.nc, self.ns, self.E = nc, ns, len(si_np)
        diff = si_np != sj_np
        mi, mj, mk = (si_np >= 0) & diff, (sj_np >= 0) & diff, sk_np >= 0
        mij, mik, mjk = mi & mj, mi & mk, mj & mk
        self.ei = torch.from_numpy(np.flatnonzero(mi)).to(device)
        self.ej = torch.from_numpy(np.flatnonzero(mj)).to(device)
        self.ek = torch.from_numpy(np.flatnonzero(mk)).to(device)
        self.eij = torch.from_numpy(np.flatnonzero(mij)).to(device)
        self.eik = torch.from_numpy(np.flatnonzero(mik)).to(device)
        self.ejk = torch.from_numpy(np.flatnonzero(mjk)).to(device)
        self.si_mi_np, self.sj_mj_np, self.sk_mk_np = si_np[mi], sj_np[mj], sk_np[mk]
        self.si_mi = torch.from_numpy(self.si_mi_np).to(device)
        self.sj_mj = torch.from_numpy(self.sj_mj_np).to(device)
        self.sk_mk = torch.from_numpy(self.sk_mk_np).to(device)
        self.si_safe = torch.from_numpy(np.maximum(si_np, 0)).to(device)
        self.sj_safe = torch.from_numpy(np.maximum(sj_np, 0)).to(device)
        self.sk_safe = torch.from_numpy(np.maximum(sk_np, 0)).to(device)
        self.ax = torch.arange(3, device=device)
        u, v = np.minimum(si_np[mij], sj_np[mij]), np.maximum(si_np[mij], sj_np[mij])
        cc_r = np.concatenate([self.si_mi_np, self.sj_mj_np, u])
        cc_c = np.concatenate([self.si_mi_np, self.sj_mj_np, v])
        self.plan_cc = _BlockPlan(cc_r, cc_c, nc, device)
        cs_r = np.concatenate([si_np[mik], sj_np[mjk]])
        cs_c = np.concatenate([sk_np[mik], sk_np[mjk]])
        self.plan_cs = _BlockPlan(cs_r, cs_c, ns, device)


class _SimilarityJacobian:
    """Block-sparse ``(3E, 3nc + ns)`` similarity Jacobian per edge."""

    def __init__(self, layout, vi, vj, vs):
        self.L, self.vi, self.vj, self.vs = layout, vi, vj, vs

    def rmatvec(self, rc_e):
        """``J^T r`` for per-edge corrected residuals ``rc_e`` of shape ``(E, 3)``."""
        L, dev = self.L, rc_e.device
        c_pairs = [
            (L.si_mi_np, self.vi[L.ei] * rc_e[L.ei]),
            (L.sj_mj_np, self.vj[L.ej] * rc_e[L.ej]),
        ]
        gc = _scatter_add_cpu(L.nc, c_pairs, (3,), dev).reshape(-1)
        gs = _scatter_add_cpu(
            L.ns, [(L.sk_mk_np, (self.vs[L.ek] * rc_e[L.ek]).sum(-1))], (), dev
        )
        return torch.cat([gc, gs])

    def col_sq(self):
        """Column squared norms ``diag(J^T J)``."""
        L, dev = self.L, self.vs.device
        c_pairs = [
            (L.si_mi_np, self.vi[L.ei] * self.vi[L.ei]),
            (L.sj_mj_np, self.vj[L.ej] * self.vj[L.ej]),
        ]
        sq_c = _scatter_add_cpu(L.nc, c_pairs, (3,), dev).reshape(-1)
        sq_s = _scatter_add_cpu(
            L.ns, [(L.sk_mk_np, (self.vs[L.ek] * self.vs[L.ek]).sum(-1))], (), dev
        )
        return torch.cat([sq_c, sq_s])

    def scale(self, sc):
        """Column-scaled Jacobian ``J * diag(sc)``."""
        L = self.L
        sc_c = sc[: 3 * L.nc].view(L.nc, 3)
        sc_s = sc[3 * L.nc :]
        vi = self.vi * sc_c[L.si_safe] if L.nc else self.vi
        vj = self.vj * sc_c[L.sj_safe] if L.nc else self.vj
        vs = self.vs * sc_s[L.sk_safe, None] if L.ns else self.vs
        return _SimilarityJacobian(L, vi, vj, vs)

    def normal_matrix(self):
        """Dense ``(3nc + ns, 3nc + ns)`` normal matrix ``J^T J``."""
        L, dev = self.L, self.vs.device
        H = torch.zeros((3 * L.nc + L.ns, 3 * L.nc + L.ns), dtype=DT, device=dev)
        if len(L.plan_cc.ur):
            cc = torch.cat(
                [
                    self.vi[L.ei] * self.vi[L.ei],
                    self.vj[L.ej] * self.vj[L.ej],
                    self.vi[L.eij] * self.vj[L.eij],
                ],
                0,
            )
            buf_cc = L.plan_cc.reduce(cc, dev)
            r_cc = L.plan_cc.ur[:, None] * 3 + L.ax
            c_cc = L.plan_cc.uc[:, None] * 3 + L.ax
            H[r_cc, c_cc] = buf_cc
            if len(L.plan_cc.off_idx):
                off = L.plan_cc.off_idx
                H[c_cc[off], r_cc[off]] = buf_cc[off]
        if len(L.plan_cs.ur):
            cs = torch.cat(
                [
                    self.vi[L.eik] * self.vs[L.eik],
                    self.vj[L.ejk] * self.vs[L.ejk],
                ],
                0,
            )
            buf_cs = L.plan_cs.reduce(cs, dev)
            r_cs = L.plan_cs.ur[:, None] * 3 + L.ax
            c_cs = (3 * L.nc + L.plan_cs.uc)[:, None]
            H[r_cs, c_cs] = buf_cs
            H[c_cs, r_cs] = buf_cs
        if L.ns:
            h_ss = _scatter_add_cpu(
                L.ns, [(L.sk_mk_np, (self.vs[L.ek] * self.vs[L.ek]).sum(-1))], (), dev
            )
            H.diagonal()[3 * L.nc :] = h_ss
        return H

    def matvec(self, step):
        """Per-edge product ``J @ step`` of shape ``(3E,)``."""
        L = self.L
        mr = torch.zeros((L.E, 3), dtype=DT, device=step.device)
        if L.nc:
            sc = step[: 3 * L.nc].view(L.nc, 3)
            if len(L.ei):
                mr[L.ei] += self.vi[L.ei] * sc[L.si_mi]
            if len(L.ej):
                mr[L.ej] += self.vj[L.ej] * sc[L.sj_mj]
        if L.ns and len(L.ek):
            mr[L.ek] += self.vs[L.ek] * step[3 * L.nc :][L.sk_mk, None]
        return mr.reshape(-1)


def _similarity_problem(edges, C0, S0, const_c, const_s, bounded):
    """GlueMap's similarity-averaging Ceres problem as a ``Problem`` (all-
    constant residual blocks dropped, as Ceres moves them to the fixed cost).
    """
    keep = [
        e for e in edges
        if not (e[0] in const_c and e[1] in const_c and e[2] in const_s)
    ]  # fmt: skip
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
    x0 = [Cc[i] for i in cs] + [Sc[s] for s in ss]
    x0 = torch.cat(x0) if x0 else torch.zeros(0, dtype=DT)
    si_np = np.array([cs.get(i, -1) for i in EI], dtype=np.int64)
    sj_np = np.array([cs.get(j, -1) for j in EJ], dtype=np.int64)
    sk_np = np.array([ss.get(s, -1) for s in ES], dtype=np.int64)
    layout = _SimilarityLayout(si_np, sj_np, sk_np, nc, ns, x0.device)

    def evaluate(x):
        C, S = x[: 3 * nc].view(nc, 3), x[3 * nc :].view(ns, 1)
        ci, cj = _gather(C, cs, EI, Cc), _gather(C, cs, EJ, Cc)
        s = _gather(S, ss, ES, Sc)
        d = cj - ci
        res = T - s * d
        rho0, rho1 = _scaled_huber((res * res).sum(-1), w)
        k = torch.sqrt(rho1)[:, None]
        a = s * k
        J = _SimilarityJacobian(layout, a.expand(E, 3), (-a).expand(E, 3), -d * k)
        rc_e = res * k
        cost = 0.5 * float(rho0.sum())
        cost = cost if math.isfinite(cost) else math.inf
        return cost, rc_e.reshape(-1), J.rmatvec(rc_e), J

    def plus(x, d):
        y = x + d
        y[3 * nc :] = torch.minimum(torch.maximum(y[3 * nc :], lo), hi)
        return y

    constrained = any(s in bounded for s in ss)
    prob = Problem(evaluate, plus, x0, 3 * nc + ns, constrained, "normal_cholesky")
    return prob, cs, ss


def similarity_averaging(
    pd,
    global_rotations,
    global_centers,
    global_scales=None,
    max_num_iterations=50,
    fix_scales=False,
    fixed=(),
    fixed_stars=(),
    options=None,
):
    """GlueMap's ``similarity_averaging``: ``(centers, scales, summary)``.

    ``global_centers`` must hold every image (GlueMap draws missing ones with
    ``np.random.rand``); ``global_scales`` one scale per star, or ``None``
    (ones). Needs ``pd["median_tri_angle"]`` (GlueMap's
    ``initialize_mst_structures``). ``fixed`` / ``fixed_stars``: image centres
    / star scales held constant; with ``fixed`` empty the gauge is GlueMap's
    (the first edge's centre and its star's scale), otherwise the fixed
    cameras set it. ``pd`` is not modified (GlueMap's ``_update_points3d`` is
    left out).
    """
    n_star = len(pd["indexes"])
    if global_scales is None:
        global_scales = [np.ones(1) for _ in range(n_star)]
    C0 = {i: np.asarray(c, np.float64).reshape(3) for i, c in global_centers.items()}
    S0 = [np.asarray(s, np.float64).reshape(1) for s in global_scales]
    edges = _direction_edges(pd, global_rotations)
    const_c, const_s = set(fixed), set(fixed_stars)
    if not const_c and edges:  # GlueMap's gauge
        const_c.add(edges[0][0])
        const_s.add(edges[0][2])
    bounded = set()
    for s in sorted({e[2] for e in edges}):
        if fix_scales or pd["median_tri_angle"][s].max().item() < MIN_TRI_ANGLE:
            const_s.add(s)
        elif s not in const_s:
            bounded.add(s)
    prob, cs, ss = _similarity_problem(edges, C0, S0, const_c, const_s, bounded)
    centers = {i: c.copy() for i, c in C0.items()}
    scales = [s.copy() for s in S0]
    summary = {"termination": "no free parameters"}
    if cs or ss:
        x, summary = ceres_lm(prob, max_num_iterations, options)
        for i, k in cs.items():
            centers[i] = x[3 * k : 3 * k + 3].cpu().numpy().copy()
        for s, k in ss.items():
            scales[s] = x[3 * len(cs) + k].view(1).cpu().numpy().copy()
    return centers, scales, summary
