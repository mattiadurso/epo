"""EPO-LM's canonical frame and the pose module's translation normalisation.

``EPOLM`` moves its input rigidly so that the anchor image is at ``[I|0]``. The pose module keeps its translations
normalised (``t_mean``, ``t_scale``: zero mean, unit mean distance), and its MLP reads and writes them so. The
normalisation is taken at construction, in the input's frame: after the move it must be the canonical frame's, or the
same start given in another world frame is another problem for the warm start. No scene, no GPU: a bare ``EPOLM``
carrying a pose module.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from epo.epolm import EPOLM
from epo.modules import PoseModule

N = 8


def start(move=None):
    """``N`` cameras about one unit apart, the first at ``[I|0]``; ``move`` = (R, T) gives them another world frame."""
    rng = np.random.default_rng(0)
    R = Rotation.from_rotvec(0.2 * rng.normal(size=(N, 3))).as_matrix()
    t = rng.normal(size=(N, 3))
    R[0], t[0] = np.eye(3), 0.0
    if move is not None:  # T_cw' = T_cw G^-1 with G = [R | T]
        t = t - R @ move[0].T @ move[1]
        R = R @ move[0].T
    return torch.from_numpy(R).float(), torch.from_numpy(t).float()


def shell(R, t):
    """An ``EPOLM`` with just what ``_canonical_frame`` reads."""
    lm = object.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    names = [f"{i}.jpg" for i in range(N)]
    lm.poses = PoseModule(
        dict(zip(names, range(N), strict=True)), (80, 100), R, t, device="cpu"
    )
    lm.anchor_image = names[0]
    return lm


def test_a_moved_start_is_normalised_in_the_canonical_frame():
    """The same cameras 50 units from the origin: after the move back, the same normalised translations."""
    here = shell(*start())
    here._canonical_frame()
    move = (Rotation.random(random_state=3).as_matrix(), np.array([30.0, -40.0, 0.0]))
    there = shell(*start(move))
    assert (
        float(there.poses.t_scale) > 0
    )  # taken 50 units away: a mean far from the cameras' own
    there._canonical_frame()
    t = there.poses.t_param.detach()
    assert t.mean(0).abs().max() < 1e-4
    assert abs(float(t.norm(dim=1).mean()) - 1.0) < 1e-4
    assert (t - here.poses.t_param.detach()).abs().max() < 1e-3
    assert (
        there.poses.get_all_matrices() - here.poses.get_all_matrices()
    ).abs().max() < 1e-4


def test_a_start_with_its_anchor_at_the_origin_keeps_its_normalisation():
    """The usual start, the network's first camera as the world frame, to its rounding (3e-4 for VGGT-Omega): the
    normalisation is the one of before, bit for bit."""
    nudge = (
        Rotation.from_rotvec([2e-4, -1e-4, 3e-4]).as_matrix(),
        np.array([3e-4, 0.0, -2e-4]),
    )
    for move in (None, nudge):
        lm = shell(*start(move))
        mean, scale = lm.poses.t_mean.clone(), lm.poses.t_scale.clone()
        P = lm.poses.get_all_matrices().detach().clone()
        lm._canonical_frame()
        assert torch.equal(lm.poses.t_mean, mean) and torch.equal(
            lm.poses.t_scale, scale
        )
        assert (lm.poses.get_all_matrices() - P).abs().max() < 2e-3
