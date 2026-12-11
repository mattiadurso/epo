"""Smooth subspace of pose corrections for the first coarse stage.

Why: the feed-forward poses' errors are mostly smooth over the trajectory --
an affine function of the camera centre explains most of the rotation error
on ETH3D for VGGT, VGGT-Omega and Pi3X -- and a per-camera solve started at
the feed-forward poses can settle in a local minimum that leaves that smooth
error in place (ETH3D relief_2: EPO's Adam run ends at a lower LM cost than
LM itself). Restricting the pose step to fields ``delta_i = B psi_i`` with
``psi_i = [1, C_i]`` (``C_i`` the camera centre) first moves the trajectory
as a whole; the later stages free each camera.
"""

import torch


def smooth_basis(R, t):
    """``(N, K)`` orthonormal basis of the per-image fields ``[1, C_i]``.

    Args:
        R: ``(N, 3, 3)`` world-to-camera rotations.
        t: ``(N, 3)`` world-to-camera translations.

    Returns:
        Float64 basis; columns of a rank-deficient field (e.g. collinear
        centres) are dropped.
    """
    R, t = R.double(), t.double()
    C = -(R.transpose(1, 2) @ t[..., None])[..., 0]
    C = C - C.mean(0)
    C = C / C.norm(dim=1).mean().clamp(min=1e-12)
    psi = torch.cat([torch.ones_like(C[:, :1]), C], 1)
    U, S, _ = torch.linalg.svd(psi, full_matrices=False)
    return U[:, S > 1e-3 * S[0]]


def subspace_map(Q, active, n_images):
    """``(n, m)`` map from the reduced unknowns to the full step.

    The pose rows are ``Q kron I_6`` (column ``(k, c)`` moves component
    ``c`` of every image by ``Q[i, k]``), zeroed where that pose parameter
    is frozen; every other active parameter (focal scale, distortion) keeps
    a column of its own.

    Args:
        Q: ``(N, K)`` basis of :func:`smooth_basis`.
        active: ``(n,)`` bool mask of the parameters that may move.
        n_images: ``N``; the pose block is ``active[: 6 N]``.
    """
    n6 = 6 * n_images
    K = Q.shape[1]
    eye = torch.eye(6, dtype=Q.dtype, device=Q.device)
    Mp = (Q[:, None, :, None] * eye[None, :, None, :]).reshape(n6, 6 * K)
    Mp = Mp * active[:n6, None].to(Q.dtype)
    rest = active.clone()
    rest[:n6] = False
    ridx = rest.nonzero().squeeze(1)
    M = torch.zeros(
        active.numel(), 6 * K + ridx.numel(), dtype=Q.dtype, device=Q.device
    )
    M[:n6, : 6 * K] = Mp
    M[ridx, 6 * K + torch.arange(ridx.numel(), device=Q.device)] = 1.0
    return M
