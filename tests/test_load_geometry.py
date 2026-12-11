"""The image loader's resize geometry from the file headers
(``helpers.load.image_sizes`` + ``resize_geometry``) is the decoded path's
(``load_and_preprocess_images``): EPO's constructor loads the depth maps,
cameras and viewgraph on it while the pixels decode.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
import torch
from PIL import Image

from epo.helpers.load import (
    find_images,
    image_sizes,
    load_and_preprocess_images,
    resize_geometry,
)

SIZES = {
    "a/img_01.jpg": (640, 480),
    "a/img_02.png": (300, 500),
    "b/wide.JPG": (1024, 384),
}


@pytest.mark.parametrize("load_with_pad", [False, True])
def test_header_geometry_is_the_decoded_images_geometry(tmp_path, load_with_pad):
    rng = np.random.default_rng(0)
    for name, (w, h) in SIZES.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(path)
    paths = find_images(str(tmp_path))
    assert image_sizes(paths, str(tmp_path)) == SIZES
    loaded = load_and_preprocess_images(
        paths, str(tmp_path), target_size=256, load_with_pad=load_with_pad, device="cpu"
    )
    assert list(loaded) == sorted(SIZES)
    for name, (w, h) in SIZES.items():
        coords, scale, hw = resize_geometry(w, h, 256, load_with_pad)
        entry = loaded[name]
        assert torch.equal(coords, entry["coords"]) and coords.dtype == torch.float64
        assert scale == entry["scale"] and hw == entry["hw"]
        assert tuple(entry["image"].shape[-2:]) == hw
