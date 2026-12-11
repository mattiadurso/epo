"""Only the images the reconstruction registers are kept as the scene's files.

Files under the images folder that the start model does not register are ignored, with a notice. They stayed in
``image_path_list`` all the same, which the fine-edge reload and the feature stage read again: a folder of 23 files
for a model of 3 had all 23 decoded there. No scene: a bare ``EPO`` with what ``_image_geometry`` reads.
"""

import os
import sys
import warnings
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epo import EPO  # noqa: E402
from epo.helpers.load import relative_image_name  # noqa: E402


def test_unregistered_files_leave_the_list_of_images(tmp_path):
    os.makedirs(tmp_path / "0")
    for i in range(5):
        Image.new("RGB", (64, 48)).save(str(tmp_path / "0" / f"{i}.png"))
    epo = object.__new__(EPO)
    epo.images_path, epo.verbose, epo.max_workers = str(tmp_path), False, 2
    epo.images_size, epo.load_with_pad = 32, False
    epo.recon = SimpleNamespace(
        images={i: SimpleNamespace(name=f"0/{i}.png") for i in (1, 3)}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the notice of the 3 ignored files
        to_decode = epo._image_geometry()
    names = [relative_image_name(p, epo.images_path) for p in epo.image_path_list]
    assert names == ["0/1.png", "0/3.png"] == sorted(epo.images)
    assert to_decode == epo.image_path_list


def test_a_folder_with_brackets_in_its_name_is_read(tmp_path):
    """``scene [1]`` is a glob pattern: "No images found" for a folder full of them."""
    from epo.helpers.load import find_images

    root = tmp_path / "scene [1]"
    os.makedirs(root / "0")
    Image.new("RGB", (8, 8)).save(str(root / "0" / "a.png"))
    Image.new("RGB", (8, 8)).save(str(root / "b.jpg"))
    assert [os.path.relpath(p, root) for p in find_images(str(root))] == [
        "0/a.png",
        "b.jpg",
    ]


def test_the_wrappers_read_such_a_folder_too_and_take_all_images_for_none(tmp_path):
    """The network's side of the same folder, and ``max_images=None``, documented as "all": a TypeError."""
    from epo.wrapper.base_wrapper import BaseWrapper

    root = tmp_path / "scene [1]"
    os.makedirs(root / "0")
    for name in ("a.png", "b.png", "c.png"):
        Image.new("RGB", (8, 8)).save(str(root / "0" / name))
    paths = BaseWrapper._find_images(None, str(root))
    assert [os.path.basename(p) for p in paths] == ["a.png", "b.png", "c.png"]
    assert BaseWrapper._sample_images(None, paths, None) == paths
    assert BaseWrapper._sample_images(None, paths, -1) == paths
    assert len(BaseWrapper._sample_images(None, paths, 2)) == 2


def test_a_camera_folder_of_two_shapes_is_said(recwarn):
    """One camera per folder: landscape and portrait files in one folder were given the average of their two
    cameras (640 x 480 with 480 x 640: the principal point (280, 280) for both), in silence.
    """
    epo = object.__new__(EPO)
    epo.images = {
        "0/a.png": {"hw": (384, 512)},
        "0/b.png": {"hw": (384, 512)},
        "1/c.png": {"hw": (512, 384)},
    }
    epo._warn_folders_of_several_shapes()
    assert not recwarn.list
    epo.images["1/d.png"] = {"hw": (384, 512)}
    with pytest.warns(
        UserWarning, match="folder '1' holds images of 2 shapes.*a folder of its own"
    ):
        epo._warn_folders_of_several_shapes()
