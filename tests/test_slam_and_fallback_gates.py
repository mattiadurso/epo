"""SLAM and offline-fallback safety gates (``epo.slam`` and ``lm_helpers.fallback``).

Verifies that:
1. ``solve_deviation`` enforces non-negative similarity scale (reversed
   trajectories do not score 0 deviation).
2. ``EPOSLAM._gates`` rejects ``NaN`` deviations and non-positive per-camera
   depth factors even when the median scale sits inside ``scale_gate``.
3. ``EPOSLAM._sliding_step`` evaluates ``dev_block`` across the full window
   including the fixed boundary cameras so a common free-camera jump is caught.
4. ``EPOSLAM._pose_graph`` stays finite on stationary cameras and never commits
   a non-finite or rejected loop edge.
5. ``fallback.splice`` rejects negative-scale similarity fits instead of
   scaling depths negative.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epo.lm_helpers.fallback import splice  # noqa: E402
from epo.slam import EPOSLAM, solve_deviation  # noqa: E402
from epo.slam_loop import Edge  # noqa: E402


def _line_poses(scale: float, n: int = 3) -> dict:
    poses = {}
    for i in range(n):
        T = np.eye(4)
        T[0, 3] = scale * i
        poses[i] = T
    return poses


def test_solve_deviation_and_gates_reject_reversed_nan_and_negative_depth():
    """Reversed trajectories, NaN deviations, and negative factors must fail."""
    dev_rev = solve_deviation(_line_poses(1.0), _line_poses(-1.0))
    assert dev_rev[1] > 0.5

    slam = SimpleNamespace(scale_gate=(0.7, 1.4))
    limits = {"map": ("dev", (15.0, 0.3))}

    rec_rev = {"dev": dev_rev, "depth": [1.0, 1.0, 1.0]}
    assert not EPOSLAM._gates(slam, rec_rev, limits) and rec_rev["rejected"]

    rec_nan = {"dev": (0.0, float("nan")), "depth": [1.0, 1.0, 1.0]}
    assert not EPOSLAM._gates(slam, rec_nan, limits) and rec_nan["rejected"]

    # One negative depth factor alongside two 1.0 factors still has median 1.0.
    rec_neg_d = {"dev": (0.0, 0.0), "depth": [-21.95, 1.0, 1.0]}
    assert not EPOSLAM._gates(slam, rec_neg_d, limits) and rec_neg_d["rejected"]


def test_sliding_step_catches_jump_across_fixed_free_boundary():
    """A common shift of all free cameras away from fixed cameras is rejected."""
    before = _line_poses(1.0, n=5)
    after = {i: T.copy() for i, T in before.items()}
    for i in (2, 3, 4):
        after[i][0, 3] += 100.0

    slam = object.__new__(EPOSLAM)
    slam.poses = {i: T.copy() for i, T in before.items()}
    slam.chunk_of = {i: i for i in before}
    slam.entries = {i: {"depth": torch.ones(1)} for i in before}
    slam.n_chunks = 5
    slam.sw_windows = 4
    slam.solves = []
    slam.camera = np.array([500.0, 320.0, 240.0, 0.0, 0.0])
    slam._map_solved = True
    slam.scale_gate = (0.7, 1.4)
    slam.block_gate = (10.0, 0.3)
    slam.window_gate = (3.0, 0.2)
    slam._solve_logged = lambda *a, **k: (after, None, dict.fromkeys(before, 1.0))

    win = {}
    slam._sliding_step([4], win)
    assert not win.get("refined")
    assert slam.solves[0]["rejected"]
    assert abs(float(slam.poses[2][0, 3] - slam.poses[1][0, 3]) - 1.0) < 1e-9


def test_pose_graph_handles_zero_baseline_without_nan_commit():
    """Coincident cameras must not produce NaN weights or corrupt map state."""
    writes = []
    slam = object.__new__(EPOSLAM)
    slam.detector = SimpleNamespace(order=[0, 1, 2])
    slam.poses = _line_poses(0.0, n=3)
    slam.loop_edges = []
    slam._write = lambda *a: writes.append(a)

    edge = Edge(0, 2, np.eye(3), np.zeros(3), 0.0, True)
    w = slam._pose_graph(edge)
    assert np.isfinite(w)
    for _, T, s in writes:
        assert np.isfinite(T).all() and np.isfinite(s) and s > 0


def test_fallback_splice_rejects_negative_similarity_scale():
    """Reversed anchor centres must be rejected instead of yielding scale -1."""
    pm = {i: (np.eye(3), np.array([float(i), 0.0, 0.0])) for i in range(3)}
    pp = {i: (np.eye(3), np.array([-float(i), 0.0, 0.0])) for i in range(3)}
    sim, inliers = splice(pm, pp, [0, 1, 2], spacing=1.0)
    assert sim is None and inliers == []
