"""The pose AUC at thresholds above 10 degrees.

A pair's error of 10 degrees or more was set to inf before the AUC was taken, whatever the thresholds asked for: the
script's own defaults include 15 and 30, where every pair between 10 and the threshold then counted as failed.
Up to 10 nothing changes.
"""

import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from benchmark.benchmark_pose import _eval_from_pose_dicts, evaluate_scene  # noqa: E402


def models(error_deg):
    """Two cameras with the same centres in both models, the second one turned by ``error_deg`` in the estimate."""
    truth = {
        "a.jpg": (np.eye(3), np.zeros(3)),
        "b.jpg": (np.eye(3), np.array([-1.0, 0.0, 0.0])),
    }
    turn = Rotation.from_euler(
        "z", error_deg, degrees=True
    ).as_matrix()  # about the optical axis
    return {"a.jpg": truth["a.jpg"], "b.jpg": (turn, turn @ truth["b.jpg"][1])}, truth


def test_a_pair_twelve_degrees_off_counts_at_15_and_30():
    estimate, truth = models(12.0)
    auc, _, _ = _eval_from_pose_dicts(
        estimate, truth, [5, 10, 15, 30], False, "max_error", False
    )
    assert auc[0] == 0 and auc[1] == 0
    # the recall rises linearly from 0 to its value at the first error (compute_AUC): 12 / 2 + (threshold - 12)
    assert np.isclose(auc[2], 100 * (6 + 3) / 15, atol=0.1)
    assert np.isclose(auc[3], 100 * (6 + 18) / 30, atol=0.1)


def test_up_to_ten_degrees_the_errors_are_cut_as_before():
    estimate, truth = models(12.0)
    assert np.isinf(evaluate_scene(truth, estimate)[0]["max_error"]).all()
    _, _, df = _eval_from_pose_dicts(
        estimate, truth, [1, 3, 5], True, "max_error", False
    )
    assert np.isinf(df["max_error"]).all()
