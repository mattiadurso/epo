"""CPU coverage of offline pose AUC on sampled COLMAP models."""

import numpy as np
import pycolmap
import pytest

from benchmark.benchmark_pose import eval_colmap_model
from epo_offline import print_auc


def _write_model(path, groups):
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(
        pycolmap.Camera(
            model="SIMPLE_PINHOLE",
            width=64,
            height=48,
            params=[50, 32, 24],
            camera_id=1,
        )
    )
    for image_id, group in enumerate(groups, 1):
        image = pycolmap.Image(
            name=f"{group}/frame.jpg", camera_id=1, image_id=image_id
        )
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(), [float(group), 0.0, 0.0])
        rec.add_image_with_trivial_frame(image, pose)
    path.mkdir()
    rec.write(str(path))
    return path


def test_offline_auc_uses_the_same_sample_for_both_rows(tmp_path, capsys):
    gt = _write_model(tmp_path / "gt", [1, 2, 3, 4])
    start = _write_model(tmp_path / "start", [5, 3, 2, 1])
    refined = _write_model(tmp_path / "refined", [2, 1])

    rows = [("VGGT-Omega", start), ("+ EPO-LM", refined)]
    with pytest.warns(UserWarning) as caught:
        print_auc(rows, gt, start)
    messages = [str(warning.message) for warning in caught]
    assert any("3 of 4 GT images in the starting model" in m for m in messages)
    assert any(
        "only 2/3 GT image names" in m and "missing GT image '3/frame.jpg'" in m
        for m in messages
    )

    assert capsys.readouterr().out.splitlines() == [
        "             AUC@1  AUC@3  AUC@5",
        "VGGT-Omega  100.00 100.00 100.00",
        "+ EPO-LM     33.33  33.33  33.33",
    ]


def test_offline_auc_keeps_full_coverage_scores_identical(tmp_path):
    gt = _write_model(tmp_path / "gt", [1, 2, 3])
    start = _write_model(tmp_path / "start", [3, 2, 1])
    refined = _write_model(tmp_path / "refined", [1, 2])
    with pytest.warns(
        UserWarning, match="only 2/3 GT image names"
    ) as coverage_warnings:
        expected, _, _ = eval_colmap_model(refined, gt)
        actual, _, _ = eval_colmap_model(refined, gt, target_subset_path=start)

    assert len(coverage_warnings) == 2
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("groups, matched", [([3, 4], 0), ([2, 3], 1)])
def test_offline_auc_handles_samples_without_gt_pairs(
    tmp_path, capsys, groups, matched
):
    gt = _write_model(tmp_path / "gt", [1, 2])
    start = _write_model(tmp_path / "start", groups)

    with pytest.warns(UserWarning, match=f"{matched} of 2 GT images"):
        print_auc([("VGGT-Omega", start)], gt, start)

    assert capsys.readouterr().out.splitlines()[1] == "VGGT-Omega    0.00   0.00   0.00"


@pytest.mark.parametrize("role", ["input", "target", "subset"])
def test_unreadable_model_returns_nan_auc(tmp_path, caplog, role):
    model = _write_model(tmp_path / "model", [1, 2])
    paths = dict.fromkeys(("input", "target", "subset"), model)
    paths[role] = tmp_path / "missing"

    auc, counts, df = eval_colmap_model(
        paths["input"], paths["target"], target_subset_path=paths["subset"]
    )

    assert np.isnan(auc).all() and np.isnan(counts).all() and df is None
    assert f"Failed to read {role} model from {paths[role]}" in caplog.text
