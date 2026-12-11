"""Smooth pose-correction subspace (``lm_helpers.smooth``): basis and reduced step.

Pure linear algebra on random systems; no scene, no GPU.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from epo.lm_helpers import quat_to_rotmat
from epo.lm_helpers.smooth import smooth_basis, subspace_map
from epo.lm_helpers.solve import solve_damped

N, C = 9, 2


def _poses(seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(N, 4, generator=g, dtype=torch.float64)
    q = q / q.norm(dim=1, keepdim=True)
    return quat_to_rotmat(q), torch.randn(N, 3, generator=g, dtype=torch.float64)


def test_basis_is_orthonormal_and_spans_constant_and_centres():
    R, t = _poses()
    Q = smooth_basis(R, t)
    assert Q.shape == (N, 4)
    assert torch.allclose(Q.T @ Q, torch.eye(4, dtype=Q.dtype), atol=1e-12)
    centres = -(R.transpose(1, 2) @ t[..., None])[..., 0]
    psi = torch.cat([torch.ones(N, 1, dtype=Q.dtype), centres], 1)
    assert torch.allclose(Q @ (Q.T @ psi), psi, atol=1e-10)


def test_collinear_centres_drop_a_column():
    R, _ = _poses()
    centres = torch.linspace(-1, 1, N, dtype=torch.float64)[:, None] * torch.tensor(
        [[1.0, 2.0, 0.5]], dtype=torch.float64
    )
    t = -(R @ centres[..., None])[..., 0]
    assert smooth_basis(R, t).shape[1] == 2


def test_reduced_step_minimises_the_model_over_the_subspace():
    """``M^T (H delta + g) = 0`` at vanishing damping, frozen rows stay zero."""
    R, t = _poses(1)
    Q = smooth_basis(R, t)
    n = 6 * N + 2 * C
    g_ = torch.Generator().manual_seed(2)
    A = torch.randn(3 * n, n, generator=g_, dtype=torch.float64)
    H, g = A.T @ A, torch.randn(n, generator=g_, dtype=torch.float64)
    active = torch.ones(n, dtype=torch.bool)
    active[:6] = False  # gauge pin on the first image
    active[6 * N + C :] = False  # distortion frozen
    M = subspace_map(Q, active, N)
    ones = torch.ones(M.shape[1], dtype=torch.bool)
    dr = solve_damped(M.T @ H @ M, M.T @ g, 1e-12, ones, floor_rel=0.0)
    delta = M @ dr
    model_grad = M.T @ (H @ delta + g)
    assert torch.allclose(model_grad, torch.zeros_like(model_grad), atol=1e-6)
    assert bool((delta[~active] == 0).all())
    K = Q.shape[1]
    field = delta[: 6 * N].view(N, 6)  # free images move as Q @ B
    assert torch.allclose(field[1:], (Q @ dr[: 6 * K].view(K, 6))[1:], atol=1e-12)
