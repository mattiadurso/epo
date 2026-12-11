"""Robustness tests for the unified image decoder and framing loader (``epo.helpers.load`` & ``BaseWrapper``)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epo.helpers.load import (  # noqa: E402
    crop_letterbox_map,
    decode_rgb,
    frame_image,
    image_file_sizes,
    is_mixed_aspect,
    load_frames,
    resize_geometry,
)
from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402

# ---------------------------------------------------------------------------
# Decoding robustness across image formats, modes, and corrupt files
# ---------------------------------------------------------------------------


def test_decode_rgb_handles_cmyk_grey_progressive_jpeg(tmp_path):
    # CMYK JPEG: torchvision RGB mode converts cleanly to 3 channels (no 4-channel RGBA bug).
    cmyk_path = tmp_path / "cmyk.jpg"
    Image.new("CMYK", (16, 12), color=(0, 255, 255, 0)).save(cmyk_path)
    out_cmyk = decode_rgb(str(cmyk_path))
    assert out_cmyk.shape == (3, 12, 16)
    assert out_cmyk.dtype == torch.uint8
    # Pure C=0, M=255, Y=255, K=0 -> red-ish (R >> B).
    assert int(out_cmyk[0].float().mean()) > 180
    assert int(out_cmyk[2].float().mean()) < 80

    # Greyscale JPEG ("L") -> 3 channels.
    grey_path = tmp_path / "grey.jpg"
    Image.new("L", (14, 10), color=128).save(grey_path)
    out_grey = decode_rgb(str(grey_path))
    assert out_grey.shape == (3, 10, 14)
    assert out_grey.dtype == torch.uint8
    assert torch.equal(out_grey[0], out_grey[1]) and torch.equal(
        out_grey[1], out_grey[2]
    )

    # Progressive JPEG -> 3 channels.
    prog_path = tmp_path / "prog.jpg"
    Image.new("RGB", (18, 12), color=(10, 200, 30)).save(prog_path, progressive=True)
    out_prog = decode_rgb(str(prog_path))
    assert out_prog.shape == (3, 12, 18)
    assert out_prog.dtype == torch.uint8


def test_decode_rgb_handles_rgba_la_palette_transparency_and_16bit_png(tmp_path):
    # RGBA PNG: alpha-blended onto white.
    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    rgba[:, :4] = [0, 0, 0, 255]  # opaque black
    rgba[:, 4:] = [0, 0, 0, 0]  # fully transparent -> white (255)
    rgba_path = tmp_path / "rgba.png"
    Image.fromarray(rgba, mode="RGBA").save(rgba_path)
    out_rgba = decode_rgb(str(rgba_path))
    assert out_rgba.shape == (3, 8, 8)
    assert (out_rgba[:, :, :4] == 0).all()
    assert (out_rgba[:, :, 4:] == 255).all()

    # LA PNG (grey + alpha): alpha-blended onto white, 3 channels.
    la = np.zeros((8, 8, 2), dtype=np.uint8)
    la[:, :4] = [0, 255]
    la[:, 4:] = [0, 0]
    la_path = tmp_path / "la.png"
    Image.fromarray(la, mode="LA").save(la_path)
    out_la = decode_rgb(str(la_path))
    assert out_la.shape == (3, 8, 8)
    assert (out_la[:, :, :4] == 0).all()
    assert (out_la[:, :, 4:] == 255).all()

    # Palette PNG with transparency index -> blended onto white.
    pal = Image.new("P", (8, 8), color=0)
    pal.putpalette([0, 0, 255, 255, 0, 0] + [0] * (254 * 3))
    arr = np.zeros((8, 8), dtype=np.uint8)
    arr[:, 4:] = 1
    pal = Image.fromarray(arr, mode="P")
    pal.putpalette([0, 0, 255, 255, 0, 0] + [0] * (254 * 3))
    pal.info["transparency"] = 1
    pal_path = tmp_path / "pal.png"
    pal.save(pal_path, transparency=1)
    out_pal = decode_rgb(str(pal_path))
    assert out_pal.shape == (3, 8, 8)
    assert (out_pal[2, :, :4] == 255).all() and (out_pal[0, :, :4] == 0).all()
    assert (out_pal[:, :, 4:] == 255).all()

    # 16-bit greyscale PNG -> high byte, expanded to 3 channels.
    png16_path = tmp_path / "u16.png"
    arr16 = np.full((6, 10), 0xAB00, dtype=np.uint16)
    Image.fromarray(arr16, mode="I;16").save(png16_path)
    out_16 = decode_rgb(str(png16_path))
    assert out_16.shape == (3, 6, 10)
    assert out_16.dtype == torch.uint8
    assert (out_16 == 0xAB).all()


def test_decode_rgb_corrupt_file_error_names_path(tmp_path):
    bad = tmp_path / "corrupt_image.jpg"
    bad.write_bytes(b"not-a-valid-image-at-all")
    with pytest.raises(ValueError, match=r"Cannot decode image .*corrupt_image\.jpg"):
        decode_rgb(str(bad))


# ---------------------------------------------------------------------------
# Framing geometry, tiny/extreme aspect images, and round-trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "orig_wh,canvas_hw",
    [
        ((1, 1), (28, 28)),
        ((3, 2), (56, 56)),
        ((200, 10), (56, 112)),  # 20:1 extreme landscape
        ((10, 200), (112, 56)),  # 1:20 extreme portrait
    ],
)
@pytest.mark.parametrize("fit", ["pad", "stretch", "crop"])
def test_frame_image_tiny_and_extreme_aspects_and_coords_round_trip(
    orig_wh, canvas_hw, fit
):
    w, h = orig_wh
    H, W = canvas_hw
    rgb = torch.randint(0, 256, (3, h, w), dtype=torch.uint8)
    out, coords = frame_image(rgb, canvas_hw, fit)
    assert out.shape == (3, H, W)
    assert out.dtype == torch.uint8
    assert coords.shape == (6,) and coords.dtype == np.float64

    x1, y1, x2, y2, cw, ch = coords
    assert (cw, ch) == (float(w), float(h))
    assert x2 > x1 and y2 > y1

    if fit == "pad":
        # Entire original image lies inside the canvas, centred up to 1 source px (//2).
        sx, sy = (x2 - x1) / w, (y2 - y1) / h
        assert x1 >= -1e-6 and y1 >= -1e-6
        assert x2 <= W + 1e-6 and y2 <= H + 1e-6
        assert abs((x1 + x2) - W) <= sx + 1e-6
        assert abs((y1 + y2) - H) <= sy + 1e-6
    elif fit == "stretch":
        assert np.allclose(coords[:4], [0.0, 0.0, float(W), float(H)])
    elif fit == "crop":
        # Covers the entire canvas (at least one axis matches, the other >= canvas).
        assert x1 <= 1e-6 and y1 <= 1e-6
        assert x2 >= W - 1e-6 and y2 >= H - 1e-6


def test_square_pad_geometry_matches_vggt(tmp_path):
    """``frame_image(..., (S, S), 'pad')`` matches ``resize_geometry(..., S, True)``."""
    for w, h in [(640, 480), (480, 640), (1200, 680), (518, 518), (6048, 4032)]:
        side = 518
        rgb = torch.zeros((3, h, w), dtype=torch.uint8)
        _, coords = frame_image(rgb, (side, side), "pad")
        ref_coords, _, _ = resize_geometry(w, h, side, True)
        assert np.allclose(coords, ref_coords.numpy(), atol=1e-9)


def test_load_frames_empty_raises_and_chunks_match_single_batch(tmp_path):
    with pytest.raises(ValueError, match="At least 1 image"):
        load_frames([], (28, 28), "pad")

    paths = []
    for i, (w, h) in enumerate([(32, 24), (24, 32), (40, 20)]):
        p = tmp_path / f"img_{i}.png"
        Image.new("RGB", (w, h), color=(10 * i + 20, 80, 140)).save(p)
        paths.append(str(p))

    imgs_1, coords_1 = load_frames(paths, (28, 28), "pad", chunk=1)
    imgs_all, coords_all = load_frames(paths, (28, 28), ["pad", "pad", "pad"], chunk=32)
    assert imgs_1.shape == (3, 3, 28, 28) and imgs_1.dtype == torch.float32
    assert 0.0 <= imgs_1.min() and imgs_1.max() <= 1.0
    assert torch.equal(imgs_1, imgs_all)
    assert np.array_equal(coords_1, coords_all)
    assert image_file_sizes(paths) == [(32, 24), (24, 32), (40, 20)]


# ---------------------------------------------------------------------------
# Mixed aspect detection, BaseWrapper._input_geometry, _camera_to_original, NaN fill
# ---------------------------------------------------------------------------


def test_is_mixed_aspect_and_input_geometry():
    uniform = [(1920, 1080), (1280, 720), (3840, 2160)]
    assert not is_mixed_aspect(uniform)
    mixed = [(1920, 1080), (1920, 1080), (1080, 1920)]
    assert is_mixed_aspect(mixed)

    w = object.__new__(BaseWrapper)
    w.framing = "aspect"
    # Dominant aspect is 16:9 landscape; the 9:16 portrait outlier is padded, not stretched.
    framing, canvas, fits = w._input_geometry(mixed)
    assert framing == "aspect"
    assert canvas[1] > canvas[0]
    assert fits == ["stretch", "stretch", "pad"]

    w.framing = "auto"
    framing_auto, canvas_auto, fits_auto = w._input_geometry(mixed)
    assert framing_auto == "square"
    assert canvas_auto == (w.SQUARE_SIDE, w.SQUARE_SIDE)
    assert fits_auto == ["pad", "pad", "pad"]


def test_camera_to_original_round_trips_pad_stretch_and_crop():
    w = object.__new__(BaseWrapper)
    w.CENTRED_PRINCIPAL_POINT = False

    orig_w, orig_h = 1600, 1200
    f_true, cx_true, cy_true = 1100.0, 812.0, 590.0
    rgb = torch.zeros((3, orig_h, orig_w), dtype=torch.uint8)

    for canvas_hw, fit in [
        ((518, 518), "pad"),
        ((378, 504), "stretch"),
        ((336, 504), "crop"),
    ]:
        _, coords = frame_image(rgb, canvas_hw, fit)
        x1, y1, x2, y2, _, _ = coords
        sx, sy = (x2 - x1) / orig_w, (y2 - y1) / orig_h
        params_canvas = np.array(
            [f_true * sx, f_true * sy, cx_true * sx + x1, cy_true * sy + y1]
        )
        got = w._camera_to_original(params_canvas, coords)
        assert got.tolist() == pytest.approx(
            [f_true, f_true, cx_true, cy_true], rel=1e-6
        )

    # CENTRED_PRINCIPAL_POINT overrides cx/cy to orig_wh / 2.
    w.CENTRED_PRINCIPAL_POINT = True
    _, coords = frame_image(rgb, (518, 518), "pad")
    got_c = w._camera_to_original(np.array([400.0, 400.0, 123.0, 456.0]), coords)
    assert got_c[2:].tolist() == [orig_w / 2.0, orig_h / 2.0]


def test_crop_letterbox_map_fills_nan_and_custom_fill_outside_map():
    t = torch.ones((1, 1, 10, 10), dtype=torch.float32) * 5.0
    # Box extends 2 px past left and bottom edges.
    cropped_nan = crop_letterbox_map(t, (-2.0, 0.0, 8.0, 12.0), (12, 10))
    assert cropped_nan.shape == (1, 1, 12, 10)
    assert torch.isnan(cropped_nan[:, :, :, :2]).all()
    assert torch.isnan(cropped_nan[:, :, 10:, :]).all()
    assert (cropped_nan[:, :, :10, 2:] == 5.0).all()

    cropped_zero = crop_letterbox_map(t, (-2.0, 0.0, 8.0, 12.0), (12, 10), fill=0.0)
    assert (cropped_zero[:, :, :, :2] == 0.0).all()
    assert (cropped_zero[:, :, 10:, :] == 0.0).all()
    assert (cropped_zero[:, :, :10, 2:] == 5.0).all()
