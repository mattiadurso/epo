"""EPO online's hand-off: each window is placed in the map by its shared keyframes.

No model and no GPU: the chunker is replaced by one that returns a known trajectory in each window's own frame and
units.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epo.online import EPOOnline, camera_center  # noqa: E402

SIZE = (24, 32)  # depth map: more than the 100 confident pixels the scale needs


def world_to_camera(R_wc: np.ndarray, centre: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R_wc.T
    T[:3, 3] = -R_wc.T @ centre
    return T


def trajectory(n: int, origin=(0.0, 0.0, 0.0)) -> list:
    """``n`` cameras 0.1 apart on a gentle arc, the first at ``origin``."""
    return [
        world_to_camera(
            Rotation.from_rotvec([0.0, 0.03 * i, 0.01 * i]).as_matrix(),
            np.array(origin) + [0.1 * i, 0.02 * i, 0.0],
        )
        for i in range(n)
    ]


class Chunker:
    """Stands for VGGT-Omega: each batch in its own frame (its first image at identity) and units (``units`` per batch),
    depth 2 map units everywhere and confidence 5.
    """

    def __init__(self, truth: dict, units=(1.0, 0.5, 2.0, 0.8)):
        self.truth, self.units = truth, units
        self.last_cls, self.calls = {}, 0

    def __call__(self, paths, keys):
        unit = self.units[self.calls % len(self.units)]
        self.calls += 1
        first = np.linalg.inv(self.truth[keys[0]])
        out = {}
        for k in keys:
            T = self.truth[k] @ first
            T[:3, 3] /= unit
            out[k] = dict(
                pose=torch.from_numpy(T[:3, :4]).float(),
                depth=torch.full(SIZE, 2.0 / unit),
                confidence=torch.full(SIZE, 5.0),
            )
        return out


def centre_errors(online, truth) -> np.ndarray:
    """Distance of every placed camera from its true place, the map moved onto the truth by its first camera."""
    keys = list(truth)
    to_truth = np.linalg.inv(truth[keys[0]]) @ online.poses[keys[0]]
    return np.array(
        [
            np.linalg.norm(
                camera_center(online.poses[k] @ np.linalg.inv(to_truth))
                - camera_center(truth[k])
            )
            for k in keys
        ]
    )


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)


def test_a_clean_run_is_chained_exactly():
    keys = [f"0/{i:03d}.png" for i in range(40)]
    truth = dict(zip(keys, trajectory(40), strict=True))
    online = EPOOnline(Chunker(truth), "cpu", refine=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        online.run(keys, keys)
    assert centre_errors(online, truth).max() < 1e-5
    assert len(online.windows) == 3


def test_a_depth_map_with_an_invalid_pixel_does_not_end_the_run():
    """One NaN pixel in a window's depth does not break the depth-ratio scale hand-off."""

    class Holes(Chunker):
        def __call__(self, paths, keys):
            out = super().__call__(paths, keys)
            for entry in out.values():
                entry["depth"][0, 0] = float("nan")
            return out

    keys = [f"0/{i:03d}.png" for i in range(40)]
    truth = dict(zip(keys, trajectory(40), strict=True))
    online = EPOOnline(Holes(truth), "cpu", refine=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        online.run(keys, keys)
    assert centre_errors(online, truth).max() < 1e-5
