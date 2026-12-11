"""A 16-bit PNG is read by its high byte, by the decoder and by the wrappers' feed-forward loader.

Both shifted the decoded uint16 tensor right by 8, which PyTorch does not implement for uint16 on the CPU: a single
16-bit PNG among the images ended the run with NotImplementedError, after the model had loaded.
"""

import os
import struct
import sys
import weakref
import zlib
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import torchvision.io
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.helpers.load import decode_rgb  # noqa: E402
from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402

H, W = 12, 16


@pytest.fixture
def network_decoder():
    """The decoder of every model's input (one decoder since the loaders merged)."""
    return decode_rgb


def _write_16bit_la_png(path: str, pixels: np.ndarray) -> None:
    """Write a ``(H, W, 2)`` ``uint16`` array as a 16-bit grayscale+alpha PNG."""
    height, width, _ = pixels.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 16, 4, 0, 0, 0)
    raw = b"".join(b"\x00" + row.astype(">u2").tobytes() for row in pixels)
    with open(path, "wb") as f:
        f.write(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b"")
        )


@pytest.fixture(params=["rgb", "grey", "rgba"])
def png(request, tmp_path):
    """A 16-bit PNG and the 8-bit RGB picture it holds (an opaque alpha for ``rgba``)."""
    rng = np.random.default_rng(0)
    high = rng.integers(0, 256, (H, W, 3), dtype=np.uint16)
    if request.param == "grey":
        high[..., 1:] = high[..., :1]
    wide = high * 256 + rng.integers(
        0, 256, (H, W, 3), dtype=np.uint16
    )  # the low byte is dropped
    path = str(tmp_path / f"{request.param}.png")
    if request.param == "grey":
        wide[0, :3] = [[256], [32768], [65535]]
        cv2.imwrite(path, wide[..., 0])
    elif request.param == "rgba":
        cv2.imwrite(
            path, np.dstack([wide[..., ::-1], np.full((H, W), 65535, np.uint16)])
        )
    else:
        cv2.imwrite(path, wide[..., ::-1])
    return path, (wide >> 8).astype(np.uint8)


def test_the_disk_loader_keeps_the_high_byte(png):
    path, high = png
    assert np.array_equal(decode_rgb(path).permute(1, 2, 0).numpy(), high)


def test_the_wrappers_loader_keeps_the_high_byte(png):
    path, high = png
    image = BaseWrapper._load_ff_image(path, (H, W), None)
    assert np.array_equal(
        (image * 255).round().permute(1, 2, 0).numpy().astype(np.uint8), high
    )


@pytest.mark.parametrize("torchvision_rejects_png", [False, True])
def test_the_network_loader_keeps_the_high_byte(
    png, monkeypatch, network_decoder, torchvision_rejects_png
):
    if torchvision_rejects_png:
        monkeypatch.setattr(
            "torchvision.io.decode_image", Mock(side_effect=RuntimeError("16-bit PNG"))
        )
    path, high = png
    image = network_decoder(path)
    assert image.numpy().dtype == np.uint8
    assert np.array_equal(image.permute(1, 2, 0).numpy(), high)


@pytest.mark.parametrize("torchvision_rejects_png", [False, True])
def test_the_network_loader_reads_16bit_grey_with_alpha(
    tmp_path, monkeypatch, network_decoder, torchvision_rejects_png
):
    wide = np.random.default_rng(3).integers(0, 65536, (H, W, 2), dtype=np.uint16)
    wide[0, :4, 0] = [256, 256, 32768, 65535]
    wide[0, :4, 1] = [65535, 0, 32768, 65535]
    path = str(tmp_path / "la16.png")
    _write_16bit_la_png(path, wide)

    expected = decode_rgb(path).numpy()
    if torchvision_rejects_png:
        monkeypatch.setattr(
            "torchvision.io.decode_image", Mock(side_effect=RuntimeError("16-bit PNG"))
        )
    image = network_decoder(path)
    assert image.numpy().dtype == np.uint8
    assert image[:, 0, 0].tolist() == [1, 1, 1]
    assert np.array_equal(image.numpy(), expected)


@pytest.mark.parametrize("kind", ["8bit_png", "jpeg"])
def test_a_file_torchvision_refuses_falls_back_to_pil(
    tmp_path, monkeypatch, network_decoder, kind
):
    pixels = np.random.default_rng(4).integers(0, 256, (H, W, 3), dtype=np.uint8)
    path = str(tmp_path / ("rgb8.png" if kind == "8bit_png" else "rgb8.jpg"))
    cv2.imwrite(path, pixels[..., ::-1])
    expected = np.asarray(Image.open(path).convert("RGB")).transpose(2, 0, 1)

    monkeypatch.setattr(
        "torchvision.io.decode_image",
        Mock(side_effect=RuntimeError("forced decode failure")),
    )
    assert np.array_equal(network_decoder(path).numpy(), expected)


@pytest.mark.parametrize("torchvision_fails", [False, True])
def test_an_undecodable_file_is_named_in_the_error(
    tmp_path, monkeypatch, network_decoder, torchvision_fails
):
    path = str(tmp_path / "bad.png")
    with open(path, "wb") as f:
        f.write(b"not a png")
    if torchvision_fails:
        monkeypatch.setattr(
            "torchvision.io.decode_image",
            Mock(side_effect=RuntimeError("forced decode failure")),
        )
    with pytest.raises(ValueError, match="Cannot decode image .*bad.png"):
        network_decoder(path)


def test_the_network_loader_releases_encoded_bytes_before_pil_fallback(
    tmp_path, monkeypatch, network_decoder
):
    path = str(tmp_path / "grey16.png")
    cv2.imwrite(path, np.full((H, W), 32768, dtype=np.uint16))

    real_read_file = torchvision.io.read_file
    encoded_ref = None

    def tracking_read_file(image_path):
        nonlocal encoded_ref
        buf = real_read_file(image_path)
        encoded_ref = weakref.ref(buf)
        return buf

    def reject_png(_encoded, **_kwargs):
        raise RuntimeError("16-bit PNG")

    real_open = Image.open
    freed_before_open = []

    def checking_open(*args, **kwargs):
        freed_before_open.append(encoded_ref() is None)
        return real_open(*args, **kwargs)

    monkeypatch.setattr("torchvision.io.read_file", tracking_read_file)
    monkeypatch.setattr("torchvision.io.decode_image", reject_png)
    monkeypatch.setattr("PIL.Image.open", checking_open)

    image = network_decoder(path)
    assert freed_before_open == [True]
    assert np.array_equal(image.numpy(), np.full((3, H, W), 128, dtype=np.uint8))
