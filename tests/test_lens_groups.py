"""CPU tests for flat-folder camera grouping (EXIF lenses and 3DFM focal clusters).

Flat folders (no camera subfolders) group images by size + EXIF focal / digital
zoom, else by 3DFM focal length at log gap 0.25. Subfolder layouts stay
bit-identical to ``name.split("/")[0]`` and never inspect EXIF.
"""

import os
import sys

import pycolmap
import pytest
import torch
from PIL import Image, PngImagePlugin, TiffImagePlugin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epo import EPO  # noqa: E402
from epo.helpers import lens_groups  # noqa: E402
from epo.helpers.lens_groups import (  # noqa: E402
    EXIF_IFD,
    FOCAL_35MM,
    FOCAL_MM,
    ZOOM,
    focal_groups,
    folder_name,
    gaps,
    lens_of,
)
from epo.helpers.reconstruction import build_reconstruction  # noqa: E402


def _save_image(path, size=(64, 48), exif_tags=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im = Image.new("RGB", size, (40, 80, 120))
    if exif_tags is not None:
        exif = Image.Exif()
        exif[EXIF_IFD] = exif_tags
        im.save(path, exif=exif)
    else:
        im.save(path)


def _make_recon(specs):
    """Build a COLMAP reconstruction from ``[(name, w, h, f), ...]``."""
    rec = pycolmap.Reconstruction()
    for idx, (name, w, h, f) in enumerate(specs, start=1):
        cam = pycolmap.Camera(
            model="SIMPLE_PINHOLE",
            width=w,
            height=h,
            params=[float(f), w / 2.0, h / 2.0],
            camera_id=idx,
        )
        rec.add_camera(cam)
        rig = pycolmap.Rig()
        rig.rig_id = idx
        rig.add_ref_sensor(cam.sensor_id)
        rec.add_rig(rig)
        frame = pycolmap.Frame()
        frame.frame_id = idx
        frame.rig_id = idx
        frame.rig = rec.rigs[idx]
        frame.set_cam_from_world(idx, pycolmap.Rigid3d())
        frame.add_data_id(pycolmap.data_t(cam.sensor_id, idx))
        rec.add_frame(frame)
        rec.add_image(
            pycolmap.Image(image_id=idx, name=name, camera_id=idx, frame_id=idx)
        )
    return rec


def _bare_epo(
    images_path=None,
    images_size=64,
    load_with_pad=False,
    single_camera_per_folder=True,
):
    epo = object.__new__(EPO)
    torch.nn.Module.__init__(epo)
    epo.images_path = None if images_path is None else str(images_path)
    epo.verbose = False
    epo.max_workers = 2
    epo.images_size = images_size
    epo.load_with_pad = load_with_pad
    epo.single_camera_per_folder = single_camera_per_folder
    epo.device = "cpu"
    epo.dtype = torch.float32
    epo.k_lr = epo.R_lr = epo.t_lr = epo.mlp_pose_lr = 1e-3
    epo.grad_k = epo.grad_R = epo.grad_t = epo.grad_t_offset = False
    epo.use_mlp_pose_refinement = False
    epo.use_amp = False
    epo.mlp_hidden_dim = 16
    epo.max_num_iterations = 10
    epo.warmup_steps = 1
    epo.camera_model = "SIMPLE_PINHOLE"
    epo.use_depth_confidence = False
    return epo


def _ff_entry(w, h, f, orig_wh=None):
    K = torch.tensor(
        [[float(f), 0.0, w / 2.0], [0.0, float(f), h / 2.0], [0.0, 0.0, 1.0]]
    )
    entry = {
        "image": torch.zeros(3, h, w),
        "depth": torch.ones(h, w),
        "pose": torch.eye(4)[:3],
        "intrinsic": K,
    }
    if orig_wh is not None:
        ow, oh = orig_wh
        scale = max(w, h) / max(ow, oh)
        entry["scale"] = scale
        entry["coords"] = torch.tensor(
            [0.0, 0.0, ow * scale, oh * scale, float(ow), float(oh)],
            dtype=torch.float64,
        )
    return entry


def test_lens_of_exif_focal_zoom_and_fallbacks(tmp_path):
    cases = [
        ("plain.jpg", (64, 48), None, (64, 48, None)),
        ("plain.png", (64, 48), None, (64, 48, None)),
        ("exif.png", (64, 48), {FOCAL_MM: 9.0}, (64, 48, "9mm")),
        ("main.jpg", (64, 48), {FOCAL_MM: 5.7}, (64, 48, "5.7mm")),
        ("zoom2.jpg", (64, 48), {FOCAL_MM: 5.7, ZOOM: 2.0}, (64, 48, "5.7mm_x2")),
        ("zoom1.jpg", (64, 48), {FOCAL_MM: 5.7, ZOOM: 1.0}, (64, 48, "5.7mm")),
        ("zoom0.jpg", (64, 48), {FOCAL_MM: 5.7, ZOOM: 0.0}, (64, 48, "5.7mm")),
        ("eq.jpg", (64, 48), {FOCAL_35MM: 26}, (64, 48, "eq26mm")),
        ("eq_z.jpg", (64, 48), {FOCAL_35MM: 26, ZOOM: 2.54}, (64, 48, "eq26mm_x2.5")),
        ("both.jpg", (64, 48), {FOCAL_MM: 1.57, FOCAL_35MM: 13}, (64, 48, "1.57mm")),
        ("portrait.jpg", (48, 64), {FOCAL_MM: 5.7}, (48, 64, "5.7mm")),
        (
            "bad_rat.jpg",
            (64, 48),
            {FOCAL_MM: TiffImagePlugin.IFDRational(1, 0)},
            (64, 48, None),
        ),
        (
            "bad_zoom.jpg",
            (64, 48),
            {FOCAL_MM: 5.7, ZOOM: TiffImagePlugin.IFDRational(0, 0)},
            (64, 48, "5.7mm"),
        ),
    ]
    for name, size, tags, expected in cases:
        p = tmp_path / name
        _save_image(str(p), size=size, exif_tags=tags)
        assert lens_of(str(p)) == expected
    assert folder_name((3024, 4032, "5.7mm")) == "3024x4032_5.7mm"
    assert folder_name((720, 1280, None)) == "720x1280"


def test_lens_of_corrupt_exif_and_png_no_pixel_decode(tmp_path, monkeypatch):
    # EXIF sub-IFD tag 0x8769 with SLONG offset -1 triggers ValueError in get_ifd().
    bad_exif = (
        b"Exif\x00\x00II\x2a\x00\x08\x00\x00\x00\x01\x00"
        b"\x69\x87\x09\x00\x01\x00\x00\x00\xff\xff\xff\xff\x00\x00\x00\x00"
    )
    corrupt = tmp_path / "corrupt.jpg"
    Image.new("RGB", (64, 48)).save(corrupt, exif=bad_exif)
    assert lens_of(str(corrupt)) == (64, 48, None)

    plain_png = tmp_path / "plain.png"
    exif_png = tmp_path / "exif.png"
    _save_image(str(plain_png), size=(64, 48))
    _save_image(str(exif_png), size=(64, 48), exif_tags={FOCAL_MM: 9.0})

    def _forbid_decode(self):
        raise AssertionError("lens_of must not decode PNG pixels")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", _forbid_decode)
    assert lens_of(str(plain_png)) == (64, 48, None)
    assert lens_of(str(exif_png)) == (64, 48, "9mm")


def test_gaps_and_focal_groups_clustering():
    assert gaps([]) == []
    assert gaps([0.5]) == [0]
    assert gaps([0.0, 0.1, 0.2, 0.6, 0.65]) == [0, 0, 0, 1, 1]
    assert gaps([0.6, 0.0, 0.65, 0.1]) == [1, 0, 1, 0]

    lenses = {
        "a.jpg": (400, 300, "5.7mm"),
        "b.jpg": (400, 300, "5.7mm"),
        "c.jpg": (400, 300, None),
        "d.jpg": (400, 300, None),
        "e.jpg": (400, 300, None),
        "inf.jpg": (400, 300, None),
        "nan.jpg": (100, 100, None),
        "p.jpg": (300, 400, None),
        "long1.jpg": (200, 100, None),
        "long2.jpg": (200, 100, None),
    }
    focal = {
        "a.jpg": 0.78,
        "b.jpg": 0.79,
        "c.jpg": 0.785,
        "d.jpg": 1.60,
        "inf.jpg": float("inf"),
        "nan.jpg": float("nan"),
        "p.jpg": 0.785,
        # Both round to fov 1 deg, but are > 0.25 log-units apart.
        "long1.jpg": 50.0,
        "long2.jpg": 70.0,
    }
    groups = focal_groups(lenses, focal)
    assert groups["a.jpg"] == groups["b.jpg"] == groups["c.jpg"] == "400x300_5.7mm"
    assert groups["d.jpg"] == "400x300_fov35"
    # Missing or non-finite focals join the largest group of their size, else WxH.
    assert groups["e.jpg"] == groups["inf.jpg"] == "400x300_5.7mm"
    assert groups["nan.jpg"] == "100x100"
    assert groups["p.jpg"] == "300x400_fov65"
    assert groups["long1.jpg"] != groups["long2.jpg"]


def test_disk_flat_folder_exif_groups_and_unchanged_export(tmp_path):
    specs = [
        ("w1.jpg", 80, 60, 40.0, {FOCAL_MM: 1.57}),
        ("w2.jpg", 80, 60, 42.0, {FOCAL_MM: 1.57}),
        ("m1.jpg", 80, 60, 70.0, {FOCAL_MM: 5.7}),
        ("m2.jpg", 80, 60, 72.0, {FOCAL_MM: 5.7}),
        ("z1.jpg", 80, 60, 71.0, {FOCAL_MM: 5.7, ZOOM: 2.0}),
    ]
    for name, w, h, _, tags in specs:
        _save_image(str(tmp_path / name), size=(w, h), exif_tags=tags)

    epo = _bare_epo(images_path=tmp_path, images_size=64)
    epo.recon = _make_recon([(n, w, h, f) for n, w, h, f, _ in specs])
    epo._image_geometry()
    epo._read_cameras_from_reconstruction()

    assert set(epo.images) == {n for n, *_ in specs}
    assert epo.images["w1.jpg"]["cam_id"] == epo.images["w2.jpg"]["cam_id"]
    assert epo.images["m1.jpg"]["cam_id"] == epo.images["m2.jpg"]["cam_id"]
    assert epo.images["w1.jpg"]["cam_id"] == "80x60_1.57mm"
    assert epo.images["m1.jpg"]["cam_id"] == "80x60_5.7mm"
    assert epo.images["z1.jpg"]["cam_id"] == "80x60_5.7mm_x2"
    assert len(epo.intrinsics.image_to_tensor_idx) == 3

    epo.anchor_image = "w1.jpg"
    epo.images_not_in_viewgraph = set()
    exported = build_reconstruction(epo, str(tmp_path / "out"), save_points=False)
    assert len(exported.cameras) == 3
    assert {img.name for img in exported.images.values()} == {n for n, *_ in specs}
    cam_by_name = {img.name: img.camera_id for img in exported.images.values()}
    assert cam_by_name["w1.jpg"] == cam_by_name["w2.jpg"]
    assert cam_by_name["m1.jpg"] == cam_by_name["m2.jpg"]
    assert (
        len({cam_by_name["w1.jpg"], cam_by_name["m1.jpg"], cam_by_name["z1.jpg"]}) == 3
    )


@pytest.mark.parametrize("pad", [False, True])
def test_disk_flat_folder_focal_clustering_without_exif(tmp_path, pad):
    specs = [
        ("a.png", 80, 60, 40.0),
        ("b.png", 80, 60, 41.0),
        ("c.png", 80, 60, 90.0),
        ("d.png", 80, 60, 92.0),
        ("p.png", 60, 80, 40.0),
    ]
    for name, w, h, _ in specs:
        _save_image(str(tmp_path / name), size=(w, h))

    epo = _bare_epo(images_path=tmp_path, images_size=64, load_with_pad=pad)
    epo.recon = _make_recon(specs)
    epo._image_geometry()
    epo._read_cameras_from_reconstruction()

    assert epo.images["a.png"]["cam_id"] == "80x60_fov89"
    assert epo.images["b.png"]["cam_id"] == "80x60_fov89"
    assert epo.images["c.png"]["cam_id"] == "80x60_fov47"
    assert epo.images["d.png"]["cam_id"] == "80x60_fov47"
    assert epo.images["p.png"]["cam_id"] == "60x80_fov90"
    assert len(epo.intrinsics.image_to_tensor_idx) == 3
    # Averaged focal of the wide pair: (40 + 41) / 2 = 40.5 in file pixels.
    wide_idx = epo.intrinsics.image_to_tensor_idx[epo.images["a.png"]["cam_id"]]
    assert epo.intrinsics.k_params[wide_idx, 0].item() == pytest.approx(
        40.5 * (64 / 80), rel=1e-5
    )


def test_disk_subfolder_layout_bit_identical_and_skips_exif(tmp_path, monkeypatch):
    # Differing EXIF focals AND >0.25 log focal gap inside folder "0/" must NOT split it.
    specs = [
        ("0/a.jpg", 80, 60, 40.0, {FOCAL_MM: 1.57}),
        ("0/b.jpg", 80, 60, 95.0, {FOCAL_MM: 9.0}),
        ("1/c.jpg", 80, 60, 60.0, {FOCAL_MM: 5.7}),
    ]
    for name, w, h, _, tags in specs:
        _save_image(str(tmp_path / name), size=(w, h), exif_tags=tags)

    def _forbid(*args, **kwargs):
        raise AssertionError("lens_of must not be called for subfolder layouts")

    monkeypatch.setattr(lens_groups, "lens_of", _forbid)

    epo = _bare_epo(images_path=tmp_path, images_size=64)
    epo.recon = _make_recon([(n, w, h, f) for n, w, h, f, _ in specs])
    epo._image_geometry()
    epo._read_cameras_from_reconstruction()

    assert epo.images["0/a.jpg"]["cam_id"] == "0"
    assert epo.images["0/b.jpg"]["cam_id"] == "0"
    assert epo.images["1/c.jpg"]["cam_id"] == "1"
    assert epo.intrinsics.image_to_tensor_idx == {"0": 0, "1": 1}
    assert epo.intrinsics.k_params[0, 0].item() == pytest.approx(
        0.5 * (40.0 + 95.0) * (64 / 80), rel=1e-6
    )


def test_disk_mixed_and_opt_out_keep_existing_rules(tmp_path, monkeypatch):
    specs = [("0/a.jpg", 80, 60, 40.0), ("b.jpg", 80, 60, 40.0)]
    for name, w, h, _ in specs:
        _save_image(str(tmp_path / name), size=(w, h))

    def _forbid(*args, **kwargs):
        raise AssertionError("lens_of must not run when subfolders exist")

    monkeypatch.setattr(lens_groups, "lens_of", _forbid)

    mixed = _bare_epo(images_path=tmp_path, images_size=64)
    mixed.recon = _make_recon(specs)
    mixed._image_geometry()
    mixed._read_cameras_from_reconstruction()
    assert mixed.images["0/a.jpg"]["cam_id"] == "0"
    assert mixed.images["b.jpg"]["cam_id"] == "b.jpg"

    flat_specs = [("a.jpg", 80, 60, 40.0), ("b.jpg", 80, 60, 40.0)]
    flat_dir = tmp_path / "flat"
    for name, w, h, _ in flat_specs:
        _save_image(str(flat_dir / name), size=(w, h))
    opt_out = _bare_epo(
        images_path=flat_dir, images_size=64, single_camera_per_folder=False
    )
    opt_out.recon = _make_recon(flat_specs)
    opt_out._image_geometry()
    opt_out._read_cameras_from_reconstruction()
    assert opt_out.images["a.jpg"]["cam_id"] == "1"
    assert opt_out.images["b.jpg"]["cam_id"] == "2"


@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize("with_coords", [False, True])
def test_from_ff_flat_focal_clustering(with_coords, pad):
    orig = (400, 300) if with_coords else None
    ff_flat = {
        "a.jpg": _ff_entry(64, 48, 32.0, orig_wh=orig),
        "b.jpg": _ff_entry(64, 48, 33.0, orig_wh=orig),
        "c.jpg": _ff_entry(64, 48, 72.0, orig_wh=orig),
        "p.jpg": _ff_entry(48, 64, 32.0, orig_wh=(300, 400) if with_coords else None),
    }
    epo = _bare_epo(images_path=None, images_size=64, load_with_pad=pad)
    epo._populate_from_ff(ff_flat)
    land = "400x300" if with_coords else "64x48"
    port = "300x400" if with_coords else "48x64"
    assert epo.images["a.jpg"]["cam_id"] == f"{land}_fov89"
    assert epo.images["b.jpg"]["cam_id"] == f"{land}_fov89"
    assert epo.images["c.jpg"]["cam_id"] == f"{land}_fov48"
    assert epo.images["p.jpg"]["cam_id"] == f"{port}_fov90"
    assert len(epo.intrinsics.image_to_tensor_idx) == 3


def test_from_ff_keeps_tensor_size_when_disk_size_differs(tmp_path):
    """EXIF-transposed ff_data (e.g. MapAnything) must not merge by raw disk size."""
    _save_image(str(tmp_path / "a.jpg"), size=(80, 60), exif_tags={FOCAL_MM: 5.7})
    _save_image(str(tmp_path / "b.jpg"), size=(80, 60), exif_tags={FOCAL_MM: 5.7})
    epo = _bare_epo(images_path=tmp_path, images_size=64)
    epo._populate_from_ff(
        {"a.jpg": _ff_entry(64, 48, 40.0), "b.jpg": _ff_entry(48, 64, 40.0)}
    )
    assert epo.images["a.jpg"]["cam_id"] == "64x48_5.7mm"
    assert epo.images["b.jpg"]["cam_id"] == "48x64_5.7mm"
    assert len(epo.intrinsics.image_to_tensor_idx) == 2


@pytest.mark.parametrize("pad", [False, True])
def test_from_ff_exif_opt_out_and_subfolders(tmp_path, monkeypatch, pad):
    # With images_path present, EXIF splits two lenses even at identical 3DFM focal.
    _save_image(str(tmp_path / "a.jpg"), size=(64, 48), exif_tags={FOCAL_MM: 5.7})
    _save_image(
        str(tmp_path / "b.jpg"), size=(64, 48), exif_tags={FOCAL_MM: 5.7, ZOOM: 2.0}
    )
    epo_exif = _bare_epo(images_path=tmp_path, images_size=64, load_with_pad=pad)
    epo_exif._populate_from_ff(
        {"a.jpg": _ff_entry(64, 48, 40.0), "b.jpg": _ff_entry(64, 48, 40.0)}
    )
    assert epo_exif.images["a.jpg"]["cam_id"] == "64x48_5.7mm"
    assert epo_exif.images["b.jpg"]["cam_id"] == "64x48_5.7mm_x2"

    epo_off = _bare_epo(
        images_size=64, load_with_pad=pad, single_camera_per_folder=False
    )
    epo_off._populate_from_ff(
        {"a.jpg": _ff_entry(64, 48, 40.0), "b.jpg": _ff_entry(64, 48, 40.0)}
    )
    assert epo_off.images["a.jpg"]["cam_id"] == "a.jpg"
    assert epo_off.images["b.jpg"]["cam_id"] == "b.jpg"

    def _forbid(*args, **kwargs):
        raise AssertionError("lens_of must not run on subfolder ff_data")

    monkeypatch.setattr(lens_groups, "lens_of", _forbid)
    epo_sub = _bare_epo(images_path=tmp_path, images_size=64, load_with_pad=pad)
    epo_sub._populate_from_ff(
        {
            "0/a.jpg": _ff_entry(64, 48, 32.0),
            "0/b.jpg": _ff_entry(64, 48, 75.0),
            "1/c.jpg": _ff_entry(64, 48, 50.0),
        }
    )
    assert epo_sub.images["0/a.jpg"]["cam_id"] == "0"
    assert epo_sub.images["0/b.jpg"]["cam_id"] == "0"
    assert epo_sub.images["1/c.jpg"]["cam_id"] == "1"


def _ff_file_wh_entry(w, h, file_wh, f_file, resize_hw=None, crop_offset=None):
    """Feed-forward entry with ``file_wh`` (optional ``resize_hw`` / ``crop_offset``)."""
    ow, oh = file_wh
    new_h, new_w = resize_hw if resize_hw is not None else (h, w)
    left, top = crop_offset if crop_offset is not None else (0, 0)
    sx, sy = new_w / ow, new_h / oh
    K = torch.tensor(
        [
            [f_file * sx, 0.0, (ow / 2.0) * sx - left],
            [0.0, f_file * sy, (oh / 2.0) * sy - top],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    entry = {
        "image": torch.zeros(3, h, w),
        "depth": torch.ones(h, w),
        "pose": torch.eye(4)[:3],
        "intrinsic": K,
        "file_wh": file_wh,
    }
    if resize_hw is not None:
        entry["resize_hw"] = resize_hw
    if crop_offset is not None:
        entry["crop_offset"] = crop_offset
    return entry


@pytest.mark.parametrize("pad", [False, True])
def test_from_ff_file_wh_matches_disk_flat_mixed_original_sizes(tmp_path, pad):
    """Mixed original sizes in a flat folder give equal disk and ``from_ff`` groups."""
    # (400, 300) and (200, 150) both resize to the same processed (48, 64) tensor;
    # a2 also carries resize_hw + crop_offset to test per-axis focal normalisation.
    specs = [
        ("a1.png", 400, 300, 200.0, (64, 48), (48, 64), None),
        ("a2.png", 400, 300, 205.0, (64, 48), (50, 68), (2, 1)),
        ("a3.png", 400, 300, 450.0, (64, 48), (48, 64), None),
        ("b1.png", 200, 150, 100.0, (64, 48), (48, 64), None),
        ("b2.png", 200, 150, 102.0, (64, 48), (48, 64), None),
        ("p1.png", 300, 400, 200.0, (48, 64), (64, 48), None),
    ]
    for name, ow, oh, *_ in specs:
        _save_image(str(tmp_path / name), size=(ow, oh))

    disk = _bare_epo(images_path=tmp_path, images_size=64, load_with_pad=pad)
    disk.recon = _make_recon([(n, ow, oh, f) for n, ow, oh, f, *_ in specs])
    disk._image_geometry()
    disk._read_cameras_from_reconstruction()
    disk_groups = {n: disk.images[n]["cam_id"] for n, *_ in specs}

    ff_data = {
        n: _ff_file_wh_entry(w, h, (ow, oh), f, resize_hw=rhw, crop_offset=crop)
        for n, ow, oh, f, (w, h), rhw, crop in specs
    }
    ff = _bare_epo(images_path=None, images_size=64, load_with_pad=pad)
    ff._populate_from_ff(ff_data)
    ff_groups = {n: ff.images[n]["cam_id"] for n, *_ in specs}

    assert ff_groups == disk_groups
    assert ff_groups["a1.png"] == ff_groups["a2.png"] == "400x300_fov89"
    assert ff_groups["a3.png"] == "400x300_fov48"
    assert ff_groups["b1.png"] == ff_groups["b2.png"] == "200x150_fov89"
    assert ff_groups["p1.png"] == "300x400_fov90"
    assert len(ff.intrinsics.image_to_tensor_idx) == 4


def test_from_ff_file_wh_matches_disk_exif(tmp_path):
    """``file_wh`` matches the disk path on mixed-size EXIF flat folders."""
    specs = [
        ("big.jpg", 400, 300, 200.0, {FOCAL_MM: 5.7}),
        ("small.jpg", 200, 150, 100.0, {FOCAL_MM: 5.7}),
    ]
    for name, ow, oh, _, tags in specs:
        _save_image(str(tmp_path / name), size=(ow, oh), exif_tags=tags)

    disk = _bare_epo(images_path=tmp_path, images_size=64)
    disk.recon = _make_recon([(n, ow, oh, f) for n, ow, oh, f, _ in specs])
    disk._image_geometry()
    disk._read_cameras_from_reconstruction()
    disk_groups = {n: disk.images[n]["cam_id"] for n, *_ in specs}

    ff = _bare_epo(images_path=tmp_path, images_size=64)
    ff._populate_from_ff(
        {
            n: _ff_file_wh_entry(64, 48, (ow, oh), f, resize_hw=(48, 64))
            for n, ow, oh, f, _ in specs
        }
    )
    ff_groups = {n: ff.images[n]["cam_id"] for n, *_ in specs}
    assert (
        ff_groups
        == disk_groups
        == {"big.jpg": "400x300_5.7mm", "small.jpg": "200x150_5.7mm"}
    )


def test_from_ff_file_wh_subfolders_unchanged(tmp_path, monkeypatch):
    """Subfolder layouts with ``file_wh`` keep verbatim folder names without EXIF."""
    specs = [
        ("0/a.jpg", 400, 300, 200.0),
        ("0/b.jpg", 200, 150, 450.0),
        ("1/c.jpg", 400, 300, 200.0),
    ]
    for name, ow, oh, _ in specs:
        _save_image(str(tmp_path / name), size=(ow, oh))

    def _forbid(*args, **kwargs):
        raise AssertionError("lens_of must not run on subfolder layouts")

    monkeypatch.setattr(lens_groups, "lens_of", _forbid)

    disk = _bare_epo(images_path=tmp_path, images_size=64)
    disk.recon = _make_recon(specs)
    disk._image_geometry()
    disk._read_cameras_from_reconstruction()
    ff = _bare_epo(images_path=tmp_path, images_size=64)
    ff._populate_from_ff(
        {
            n: _ff_file_wh_entry(64, 48, (ow, oh), f, resize_hw=(48, 64))
            for n, ow, oh, f in specs
        }
    )
    expected = {"0/a.jpg": "0", "0/b.jpg": "0", "1/c.jpg": "1"}
    assert {n: disk.images[n]["cam_id"] for n, *_ in specs} == expected
    assert {n: ff.images[n]["cam_id"] for n, *_ in specs} == expected


def test_full_epo_flat_single_lens_is_not_cross_camera_on_cpu():
    """End-to-end CPU EPO.from_ff: flat one-lens images share one camera in viewgraph."""
    img = torch.zeros(3, 48, 64)
    img[:, 12:36, 16:48] = 1.0
    ff = {}
    for name, f, tx in (
        ("a.jpg", 50.0, 0.0),
        ("b.jpg", 51.0, 0.05),
        ("c.jpg", 49.5, -0.05),
    ):
        pose = torch.eye(4)[:3]
        pose[0, 3] = tx
        K = torch.tensor([[f, 0.0, 32.0], [0.0, f, 24.0], [0.0, 0.0, 1.0]])
        ff[name] = {
            "image": img.clone(),
            "depth": torch.full((48, 64), 2.0),
            "pose": pose,
            "intrinsic": K,
        }
    epo = EPO.from_ff(
        ff,
        images_size=64,
        device="cpu",
        min_points=10,
        sampling_factor=2,
        viewgraph_two_way="cross",
        viewgraph_max_magnification=2.0,
    )
    assert len(epo.intrinsics.image_to_tensor_idx) == 1
    assert len(epo.viewgraph) == 3
    assert torch.equal(epo.viewgraph_ids[:, 2], epo.viewgraph_ids[:, 3])
    assert set(epo.images) == {"a.jpg", "b.jpg", "c.jpg"}
