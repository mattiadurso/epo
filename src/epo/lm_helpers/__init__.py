"""The Levenberg-Marquardt solver of :class:`epo.EPOLM`, piece by piece.

:mod:`~lm_helpers.layout`     the 16 parameters one row touches
:mod:`~lm_helpers.rotations`  quaternion conversions and relative pose
:mod:`~lm_helpers.residuals`  residual, cost, IRLS weights, analytic Jacobian
:mod:`~lm_helpers.rows`       which rows exist and which parameters they touch
:mod:`~lm_helpers.system`     assembly of the normal equations
:mod:`~lm_helpers.solve`      damped solve and Schur complement
:mod:`~lm_helpers.depth`      per-image / per-pixel depth correction module
:mod:`~lm_helpers.mutual`     mutual nearest-edge check (``mutual_check``)
:mod:`~lm_helpers.edges`      fine-edge re-extraction (``fine_edges``)

Only :class:`epo.EPOLM` is expected to use all of them; the names below
are the public surface.
"""

from epo.lm_helpers.config import SolverConfig
from epo.lm_helpers.depth import make_depth_module
from epo.lm_helpers.layout import A_COL, N_CAM_LOCAL, N_IMG_LOCAL, N_LOCAL
from epo.lm_helpers.residuals import lm_row_blocks, lm_row_terms, sample_dt_with_grad
from epo.lm_helpers.rotations import (
    quat_mul,
    quat_to_rotmat,
    relative_pose,
    rotmat_to_quat,
    rotvec_to_quat,
)
from epo.lm_helpers.rows import build_rows
from epo.lm_helpers.solve import solve_damped, solve_schur
from epo.lm_helpers.system import lm_system

__all__ = [
    "A_COL",
    "N_CAM_LOCAL",
    "N_IMG_LOCAL",
    "N_LOCAL",
    "SolverConfig",
    "build_rows",
    "lm_row_blocks",
    "lm_row_terms",
    "lm_system",
    "make_depth_module",
    "quat_mul",
    "quat_to_rotmat",
    "relative_pose",
    "rotmat_to_quat",
    "rotvec_to_quat",
    "sample_dt_with_grad",
    "solve_damped",
    "solve_schur",
]
