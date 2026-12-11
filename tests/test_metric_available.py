"""The pose metric (``--gt_path``) and the packages it needs.

Its packages (pandas, joblib) are the ``[benchmark]`` extra, not part of the plain install: a run with ``--gt_path``
found that out after VGGT-Omega and EPO-LM had finished, and the stages after it never ran. And NumPy 2.4 has no
``np.trapz``, which the AUC integral called.
"""

import importlib
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import epo_offline  # noqa: E402
from benchmark import utils_benchmark_pose  # noqa: E402


def test_gt_path_without_the_metrics_packages_stops_before_the_run(
    monkeypatch, tmp_path
):
    script = epo_offline
    monkeypatch.setitem(
        sys.modules, "benchmark.benchmark_pose", None
    )  # as a failed import
    monkeypatch.setattr(sys, "argv", ["x.py", "--images_path", str(tmp_path), "--output_path", str(tmp_path / "out"),
                                      "--gt_path", str(tmp_path)])  # fmt: skip
    started = []
    for name in ("run_model", "refine", "refine_epo", "run_large"):
        if hasattr(script, name):
            monkeypatch.setattr(script, name, lambda *a, **k: started.append(1))
    with pytest.raises(SystemExit, match=r"\[benchmark\]"):
        script.main()
    assert not started


def test_the_auc_integral_runs_on_a_numpy_without_trapz(monkeypatch):
    integral = getattr(np, "trapezoid", None) or np.trapz
    monkeypatch.delattr(np, "trapz", raising=False)
    monkeypatch.setattr(np, "trapezoid", integral, raising=False)
    utils = importlib.reload(utils_benchmark_pose)
    try:
        assert np.isclose(
            utils.compute_AUC(np.array([12.0]), [15, 30]), [60.0, 80.0]
        ).all()
    finally:
        monkeypatch.undo()
        importlib.reload(utils_benchmark_pose)
