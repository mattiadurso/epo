"""``to_colmap`` clears its output folder first, and must never clear a folder it reads from.

The inputs were guarded (the start model, the images, the depths), the ground-truth model given for the alignment
was not: ``to_colmap("ev", gt_path="ev/gt")`` deleted ``ev/gt`` and then failed to align to it. No scene: the guard
runs before anything of the instance is read.
"""

import os
import sys
from types import SimpleNamespace

import pycolmap
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epo_modules import ReconstructModule  # noqa: E402


@pytest.mark.parametrize("inside", ["gt", os.path.join("models", "gt")])
def test_an_output_folder_that_holds_the_ground_truth_is_refused(tmp_path, inside):
    out, gt = str(tmp_path / "ev"), str(tmp_path / "ev" / inside)
    os.makedirs(gt)
    open(os.path.join(gt, "images.bin"), "wb").close()
    epo = SimpleNamespace(reconstruction_path=None, images_path=None, depths_path=None)
    with pytest.raises(ValueError, match="would delete"):
        ReconstructModule.to_colmap(epo, out, gt_path=gt)
    assert os.path.exists(os.path.join(gt, "images.bin"))
    with pytest.raises(ValueError, match="would delete"):
        ReconstructModule.to_colmap(epo, gt, gt_path=gt)


class _Export(ReconstructModule):
    """An EPO object as far as ``to_colmap`` without points or depths reads it."""

    reconstruction_path = images_path = depths_path = None
    verbose = False

    def __init__(self):
        self.timings, self.viewgraph = {}, []

    def __getattr__(self, name):  # the scalars of training_logs.json
        if name == "mre":
            raise AttributeError(name)
        return 0


def _model(centre):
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
    rigid = pycolmap.Rigid3d(pycolmap.Rotation3d(), centre)
    rec.add_image_with_trivial_frame(
        pycolmap.Image(name="a.png", camera_id=1, image_id=1), rigid
    )
    return rec


def test_the_model_returned_is_the_one_aligned_to_the_ground_truth(
    tmp_path, monkeypatch
):
    """With ``gt_path`` the folder holds the aligned model; the one handed back was the one before the alignment."""
    from epo.epo_modules import reconstruct

    def build(epo, output_path, **kwargs):
        _model([0.0, 0.0, 1.0]).write(output_path)
        return _model([0.0, 0.0, 1.0])

    def aligner(command, **kwargs):
        _model([0.0, 0.0, 5.0]).write(command[command.index("--output_path") + 1])
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(reconstruct, "build_reconstruction", build)
    monkeypatch.setattr(reconstruct.subprocess, "run", aligner)
    gt = str(tmp_path / "gt")
    os.makedirs(gt)
    rec = _Export().to_colmap(str(tmp_path / "out"), save_points=False, gt_path=gt)
    assert rec.images[1].cam_from_world().translation[2] == 5.0


def test_depths_are_not_written_beside_a_model_aligned_to_the_ground_truth(tmp_path):
    """The aligner rescales the model; the depth maps would stay in the units of before."""
    gt = str(tmp_path / "gt")
    os.makedirs(gt)
    with pytest.raises(ValueError, match="gt_path.*save_depth"):
        _Export().to_colmap(str(tmp_path / "out"), gt_path=gt, save_depth=True)
    assert not os.path.exists(str(tmp_path / "out"))
