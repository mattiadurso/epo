"""``umeyama``: the similarity between two matched point sets.

CPU-only. Run with ``python -m pytest tests/test_similarity.py`` or directly.
"""

import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.helpers.similarity import umeyama  # noqa: E402


def test_recovers_a_known_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    R0 = Rotation.random(random_state=1).as_matrix()
    t0 = np.array([1.0, -2.0, 3.0])
    s, R, t = umeyama(src, 2.5 * src @ R0.T + t0)
    assert abs(s - 2.5) < 1e-12
    assert np.abs(R - R0).max() < 1e-12
    assert np.abs(t - t0).max() < 1e-12


def test_returns_a_rotation_for_mirrored_points():
    """A reflection is not allowed: the fit stays a proper rotation."""
    rng = np.random.default_rng(1)
    src = rng.normal(size=(50, 3))
    _, R, _ = umeyama(src, src * np.array([1.0, 1.0, -1.0]))
    assert abs(np.linalg.det(R) - 1.0) < 1e-12


if __name__ == "__main__":
    test_recovers_a_known_similarity()
    test_returns_a_rotation_for_mirrored_points()
    print("ok")
