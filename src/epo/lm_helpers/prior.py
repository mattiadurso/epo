"""Camera prior that keeps the coarse clamp stages near the initialisation.

With the feed-forward depth frozen, the pose-only objective is biased: its
minimum can sit far from the true poses (ETH3D meadow drifts 8 degrees from
an init that is already 88 AUC@5). The prior adds, per image ``i``,

    0.5 * (f_i / sigma)^2 / N * (|theta_i|^2 + |R_i (C_i - C0_i)|^2 / z_i^2)

with ``theta_i = log(R_i R0_i^T)``, ``C`` the camera centre, ``f_i`` its focal
in px and ``z_i`` its median edge depth: ``f * angle`` is the image motion in
px, so ``sigma`` reads as "px of image motion that cost one unit of
residual" (the same units as EPO's loss, a mean over pairs of px^2).
Gauss-Newton with the left-perturbation Jacobian taken as the identity
(``d theta / d w = I``, ``d (dC / z) / d dt = -I / z``): a diagonal term.
"""

import torch

from epo.lm_helpers.rotations import quat_mul, quat_to_rotmat


def _quat_log(q):
    """Unit quaternion ``(w, x, y, z)`` -> rotation vector."""
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    n = v.norm(dim=-1, keepdim=True)
    ang = 2 * torch.atan2(n, q[..., :1])
    return torch.where(n > 1e-12, ang * v / n.clamp(min=1e-30), 2 * v)


def _centre(q, t):
    """Camera centres ``-R^T t`` and rotations of world-to-camera poses."""
    R = quat_to_rotmat(q)
    return -(R.transpose(1, 2) @ t[..., None])[..., 0], R


def camera_reference(params, f_img, zbar):
    """Snapshot of the state the prior pulls toward.

    Args:
        params: LM parameters (``q``, ``t``), the initialisation.
        f_img: ``(N,)`` focal of each image's camera in px.
        zbar: ``(N,)`` median valid edge depth of each image.
    """
    q0 = params["q"].double()
    C0, _ = _centre(q0, params["t"].double())
    conj = torch.cat([q0[:, :1], -q0[:, 1:]], -1)
    return {"q0_conj": conj, "C0": C0, "f": f_img.double(), "z": zbar.double()}


def camera_prior(params, ref, sigma_px, n_params, need_jac=True):
    """``(cost, H_diag, g)`` of the prior, ``H_diag``/``g`` sized ``n_params``.

    The pose block comes first in the LM layout, so only ``[: 6N]`` is set.
    """
    n = params["q"].shape[0]
    q = params["q"].double()
    theta = _quat_log(quat_mul(q, ref["q0_conj"]))
    C, R = _centre(q, params["t"].double())
    r_c = (R @ (C - ref["C0"])[..., None])[..., 0] / ref["z"][:, None]
    lam = (ref["f"] / sigma_px) ** 2 / n  # (N,)
    cost = 0.5 * (lam * ((theta**2).sum(-1) + (r_c**2).sum(-1))).sum()
    if not need_jac:
        return cost, None, None
    H = torch.zeros(n_params, dtype=torch.float64, device=q.device)
    g = torch.zeros(n_params, dtype=torch.float64, device=q.device)
    Hp, gp = H[: 6 * n].view(n, 6), g[: 6 * n].view(n, 6)
    Hp[:, :3] = lam[:, None]
    gp[:, :3] = lam[:, None] * theta
    Hp[:, 3:] = (lam / ref["z"] ** 2)[:, None]
    gp[:, 3:] = -(lam / ref["z"])[:, None] * r_c
    return cost, H, g


def principal_point_prior(params, ref, weight, axes, n_params, offset, need_jac=True):
    """``(cost, H_diag, g)`` of a quadratic prior on the principal point.

    ``0.5 * sum_c weight_c * |c_c - ref_c|^2`` over the moving ``axes`` (0 for
    ``cx``, 1 for ``cy``), with ``weight_c = (N_c / N) / sigma^2`` for a camera
    seen by ``N_c`` of the ``N`` images: a camera of every image shifted by
    ``sigma`` px adds 0.5 to the cost (EPO's loss, a mean over pairs), as in
    the camera prior. ``cx`` sits at ``offset`` in the LM layout and ``cy``
    one block of ``C`` cameras after it.
    """
    d = params["c"].double() - ref  # (C, 2)
    # A slice, not d[:, axes]: indexing with a list copies it to the device,
    # which waits for the GPU. Same values, same reduction.
    sel = d if len(axes) == 2 else d[:, axes[0] : axes[0] + 1]
    cost = 0.5 * (weight[:, None] * sel**2).sum()
    if not need_jac:
        return cost, None, None
    C = d.shape[0]
    H = torch.zeros(n_params, dtype=torch.float64, device=d.device)
    g = torch.zeros(n_params, dtype=torch.float64, device=d.device)
    for a in axes:
        H[offset + a * C : offset + (a + 1) * C] = weight
        g[offset + a * C : offset + (a + 1) * C] = weight * d[:, a]
    return cost, H, g
