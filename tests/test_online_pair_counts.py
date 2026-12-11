"""EPO online's pair test between keyframes of the map (``pair_counts``) reads the camera in the depth maps' pixels.

The map's camera is kept at the resolution of the image files; the depth maps are VGGT-Omega's, smaller. Used as it
was, the camera put a keyframe's grid points anywhere but where its neighbour sees them, and the loop solves chose
their partners by counts that meant nothing. Two keyframes 0.1 apart in front of a wall: nearly every grid point of
one is seen by the other.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epo.online import pair_counts  # noqa: E402

H, W, SCALE = 96, 128, 0.5  # the depth maps; the files are 192 x 256
F, C = (
    100.0,
    (63.5, 47.5),
)  # the camera in the depth maps' pixels (pixel centres at whole numbers)


def wall(centre_x: float, slope: float = 1.0) -> torch.Tensor:
    """Depth map of the plane ``z = 2 + slope * x`` from a camera at ``(centre_x, 0, 0)`` looking along z."""
    u = torch.arange(W).float()[None].expand(H, W)
    return (2 + slope * centre_x) / (1 - slope * (u - C[0]) / F)


def test_the_camera_of_the_files_is_scaled_to_the_depth_maps():
    side = np.eye(4)
    side[0, 3] = -0.3  # a keyframe 0.3 to the side of the first
    poses = {"a": np.eye(4), "b": side}
    entries = {
        "a": dict(depth=wall(0.0), scale=SCALE),
        "b": dict(depth=wall(0.3), scale=SCALE),
    }
    camera = np.array(
        [200.0, 128.0, 96.0, 0.0, 0.0]
    )  # f, cx, cy as exported, at the files' size
    count = pair_counts(poses, entries, camera, "a", ["b"], "cpu")
    assert (
        count[0] > 250
    )  # of 352 grid points; 91 with the files' camera on the depth maps
