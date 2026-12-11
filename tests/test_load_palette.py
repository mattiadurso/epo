"""A palette PNG is read as the picture it shows, by the decoder and by the wrappers' feed-forward loader.

torchvision's unchanged decode returns one channel for a palette file, which both loaders took for a grey image:
the scene went on with a wrong grey picture, and nothing said so.
"""

import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.helpers.load import decode_rgb  # noqa: E402
from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402

H, W = 12, 16


@pytest.fixture
def network_decoder():
    """The decoder of every model's input (one decoder since the loaders merged)."""
    return decode_rgb


@pytest.fixture(params=["palette", "palette with a transparent colour"])
def png(request, tmp_path):
    """A palette PNG of 16 colours and the RGB picture it shows."""
    rgb = np.random.default_rng(0).integers(0, 256, (H, W, 3), dtype=np.uint8)
    image = Image.fromarray(rgb).quantize(16)
    path = str(tmp_path / "p.png")
    if request.param == "palette":
        image.save(path)
        return path, np.asarray(image.convert("RGB"))
    image.save(path, transparency=0)
    # The transparent colour shows the white background, as any alpha does.
    shown = np.asarray(image.convert("RGB")).copy()
    shown[np.asarray(image) == 0] = 255
    return path, shown


def test_the_disk_loader_reads_the_colours(png):
    path, shown = png
    assert np.array_equal(decode_rgb(path).permute(1, 2, 0).numpy(), shown)


def test_the_wrappers_loader_reads_the_colours(png):
    path, shown = png
    image = BaseWrapper._load_ff_image(path, (H, W), None)
    assert np.array_equal(
        (image * 255).round().permute(1, 2, 0).numpy().astype(np.uint8), shown
    )


def test_the_network_loader_reads_the_colours(png, network_decoder):
    path, shown = png
    image = network_decoder(path)
    assert image.numpy().dtype == np.uint8
    assert np.array_equal(image.permute(1, 2, 0).numpy(), shown)


def test_the_network_loader_blends_grey_with_alpha_onto_white(
    tmp_path, network_decoder
):
    pixels = np.random.default_rng(2).integers(0, 256, (H, W, 2), dtype=np.uint8)
    pixels[0, :3] = [[10, 255], [10, 0], [200, 128]]
    path = str(tmp_path / "la.png")
    Image.fromarray(pixels).save(path)

    image = network_decoder(path)
    assert image.numpy().dtype == np.uint8
    grey, alpha = pixels[..., 0] / 255.0, pixels[..., 1] / 255.0
    expected = np.round(255 * (grey * alpha + 1 - alpha))
    assert np.abs(image.numpy().astype(int) - np.stack([expected] * 3)).max() <= 1
    assert image[:, 0, :2].tolist() == [[10, 255]] * 3


def test_a_grey_png_is_still_read_as_grey(tmp_path):
    grey = np.random.default_rng(1).integers(0, 256, (H, W), dtype=np.uint8)
    path = str(tmp_path / "g.png")
    Image.fromarray(grey).save(path)
    assert np.array_equal(decode_rgb(path).numpy(), np.stack([grey] * 3))
