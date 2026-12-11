"""CPU unit tests for 3DFM wrapper frame bookkeeping.

Proves each fix on synthetic tensors without loading model weights or touching
the GPU, and verifies that the default VGGT-Omega paths and legacy saved starts
loaded from disk stay bit-identical.
"""

import importlib
import os
import sys
import types

import numpy as np
import pycolmap
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epo import EPO  # noqa: E402
from epo.epo_modules.reconstruct import ReconstructModule  # noqa: E402
from epo.epolm import EPOLM, _camera_model_specs  # noqa: E402
from epo.helpers.load import (  # noqa: E402
    _process_single_depth,
    crop_letterbox_map,
    frame_image,
    process_camera,
    resize_geometry,
)
from epo.helpers.reconstruction import build_reconstruction  # noqa: E402
from epo.modules import BaseModule  # noqa: E402
from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402


def _import_with_stubs(monkeypatch, module_name: str, attr_stubs: dict[str, list[str]]):
    """Import a wrapper module, stubbing missing upstream submodules only."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        pass
    for mod_name, attrs in attr_stubs.items():
        if mod_name in sys.modules:
            continue
        parts = mod_name.split(".")
        for depth in range(1, len(parts) + 1):
            pkg = ".".join(parts[:depth])
            if pkg not in sys.modules:
                monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
        mod = sys.modules[mod_name]
        for attr in attrs:
            setattr(mod, attr, type(attr, (), {}))
    parent_name, _, child_name = module_name.rpartition(".")
    parent = sys.modules.get(parent_name)
    had_attr = parent is not None and hasattr(parent, child_name)
    module = importlib.import_module(module_name)
    # Remove the stub-bound wrapper directly (not via monkeypatch.delitem,
    # whose teardown would re-insert it into sys.modules).
    sys.modules.pop(module_name, None)
    if parent is not None and not had_attr and hasattr(parent, child_name):
        delattr(parent, child_name)
    return module


def _da3_wrapper(monkeypatch):
    mod = _import_with_stubs(
        monkeypatch,
        "epo.wrapper.da3_wrapper",
        {"depth_anything_3.api": ["DepthAnything3"]},
    )
    w = object.__new__(mod.DA3Wrapper)
    w.framing = "auto"
    return w


def _pi3x_wrapper(monkeypatch):
    mod = _import_with_stubs(
        monkeypatch,
        "epo.wrapper.pi3x_wrapper",
        {
            "pi3.models.pi3x": ["Pi3X"],
            "pi3.utils.geometry": [
                "depth_normal_edge",
                "recover_intrinsic_from_rays_d",
                "se3_inverse",
            ],
        },
    )
    w = object.__new__(mod.Pi3XWrapper)
    w.framing = "auto"
    return w


def _dvlt_wrapper(monkeypatch):
    mod = _import_with_stubs(
        monkeypatch,
        "epo.wrapper.dvlt_wrapper",
        {
            "dvlt.common.constants": ["DataField", "PredictionField"],
            "dvlt.model.dvlt.model": ["DVLT"],
        },
    )
    w = object.__new__(mod.DVLTWrapper)
    w.framing = "auto"
    return w


def _mapanything_wrapper(monkeypatch):
    mod = _import_with_stubs(
        monkeypatch,
        "epo.wrapper.mapanything_wrapper",
        {
            "mapanything.models": ["MapAnything"],
        },
    )
    w = object.__new__(mod.MapAnythingWrapper)
    w.framing = "auto"
    return w


def _vggt_wrapper(monkeypatch):
    mod = _import_with_stubs(
        monkeypatch,
        "epo.wrapper.vggt_wrapper",
        {
            "vggt.models.vggt": ["VGGT"],
            "vggt.utils.geometry": ["unproject_depth_map_to_point_map"],
            "vggt.utils.pose_enc": ["pose_encoding_to_extri_intri"],
        },
    )
    w = object.__new__(mod.VGGTWrapper)
    w.framing = "auto"
    return w


def _vggt_omega_wrapper(monkeypatch):
    mod = _import_with_stubs(
        monkeypatch,
        "epo.wrapper.vggt_omega_wrapper",
        {
            "vggt_omega.models": ["VGGTOmega"],
            "vggt_omega.utils.pose_enc": ["encoding_to_camera"],
        },
    )
    w = object.__new__(mod.VGGTOmega416Wrapper)
    w.vggt_fixed_resolution = 416
    w.framing = "auto"
    return w


def _make_epo_from_ff(ff_data, single_camera_per_folder=False, cls=EPO):
    """Run ``EPO._populate_from_ff`` on CPU without edges or viewgraph."""
    epo = object.__new__(cls)
    torch.nn.Module.__init__(epo)
    epo.device = torch.device("cpu")
    epo.dtype = torch.float32
    epo.load_with_pad = False
    epo.images_size = 512
    epo.single_camera_per_folder = single_camera_per_folder
    epo.use_depth_confidence = True
    epo.k_lr = 1e-3
    epo.grad_k = False
    epo.R_lr = 1e-3
    epo.t_lr = 1e-3
    epo.grad_R = False
    epo.grad_t = False
    epo.grad_t_offset = False
    epo.mlp_pose_lr = 1e-3
    epo.mlp_hidden_dim = 64
    epo.use_mlp_pose_refinement = False
    epo.use_amp = False
    epo.max_num_iterations = 10
    epo.warmup_steps = 0
    epo.camera_model = "SIMPLE_PINHOLE"
    epo.images_not_in_viewgraph = set()
    epo._populate_from_ff(ff_data)
    epo.anchor_image = next(iter(epo.images))
    epo.image_id_map = {n: i for i, n in enumerate(sorted(epo.images.keys()))}
    shapes = torch.tensor(
        [epo.images[n]["hw"] for n in sorted(epo.images.keys())], dtype=torch.float32
    )
    epo.images_hw = BaseModule(epo.image_id_map, shapes, epo.device)
    epo.images_cams_ids = torch.tensor(
        [
            [
                epo.image_id_map[n],
                epo.intrinsics.image_to_tensor_idx[epo.images[n]["cam_id"]],
            ]
            for n in sorted(epo.images.keys())
        ],
        dtype=torch.long,
    )
    return epo


def _write_dummy_images(tmp_path, names_sizes):
    paths = []
    for rel, (w, h) in names_sizes:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        # Small image header/pixels matching the requested size.
        Image.new("RGB", (w, h), color=(120, 80, 40)).save(p)
        paths.append(str(p))
    return paths


# ---------------------------------------------------------------------------
# Per-axis resize scale and crop offset in from_ff
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,orig_wh,proc_hw",
    [
        ("da3", (1920, 1080), (280, 504)),
        ("pi3x", (6048, 4032), (406, 616)),
        ("pi3x", (4032, 3024), (434, 574)),
        ("omega_balanced", (6048, 4032), (336, 512)),
        ("omega_balanced", (4032, 3024), (368, 480)),
    ],
)
def test_from_ff_preserves_per_axis_aspect_and_matches_disk(
    monkeypatch, tmp_path, kind, orig_wh, proc_hw
):
    orig_w, orig_h = orig_wh
    proc_h, proc_w = proc_hw
    sx, sy = proc_w / orig_w, proc_h / orig_h
    assert abs(sy / sx - 1.0) > 5e-3  # truly anisotropic resize

    # Distinct fx_file != fy_file so per-axis file-frame averaging is checked
    # against the disk rescale path (averaging in processed space disagrees).
    fx_true = 0.80 * max(orig_w, orig_h)
    fy_true = 0.86 * max(orig_w, orig_h)
    f_expected = 0.5 * (fx_true + fy_true)
    cx_file, cy_file = orig_w / 2.0, orig_h / 2.0
    K_proc = np.array(
        [
            [fx_true * sx, 0.0, cx_file * sx],
            [0.0, fy_true * sy, cy_file * sy],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    pose = np.eye(3, 4, dtype=np.float32)
    depth = np.full((1, proc_h, proc_w), 2.0, dtype=np.float32)
    conf = np.ones((1, proc_h, proc_w), dtype=np.float32)
    img_paths = _write_dummy_images(tmp_path, [("1/a.png", orig_wh)])
    keys = ["1/a.png"]

    if kind == "da3":
        w = _da3_wrapper(monkeypatch)
    elif kind == "pi3x":
        w = _pi3x_wrapper(monkeypatch)
    else:
        w = _vggt_omega_wrapper(monkeypatch)
        assert w._aspect_canvas(orig_w, orig_h) == (proc_h, proc_w)

    coords = np.array(
        [[0.0, 0.0, float(proc_w), float(proc_h), float(orig_w), float(orig_h)]]
    )
    disk_params = w._camera_to_original(
        np.array([K_proc[0, 0], K_proc[1, 1], K_proc[0, 2], K_proc[1, 2]]),
        coords[0],
    )
    preds = {
        "extrinsic": pose[None],
        "intrinsic": K_proc[None],
        "depth_map": depth,
        "depth_conf": conf,
        "coords": coords,
        "canvas_hw": (proc_h, proc_w),
    }

    # Disk path reference: rescale to file frame, then process_camera at proc_hw.
    disk_cam = pycolmap.Camera(
        model="PINHOLE", width=orig_w, height=orig_h, params=disk_params.tolist()
    )
    _, disk_p, disk_aspect = process_camera(
        disk_cam, load_with_pad=False, image_wh=orig_wh, resized_wh=(proc_w, proc_h)
    )
    f_disk = float(disk_p[0]) / sx
    assert f_disk == pytest.approx(f_expected, rel=1e-5)

    ff_data = w._build_ff_data(preds, keys, img_paths)
    assert ff_data["1/a.png"]["file_wh"] == orig_wh

    epo = _make_epo_from_ff(ff_data)
    K_epo = epo.intrinsics.get_intrinsic_matrix(["1/a.png"])[0]
    aspect = float(epo.intrinsics.aspect[0])
    assert aspect == pytest.approx(disk_aspect, rel=1e-6)
    # Effective fy / fx in the file frame is 1.0 and matches the disk path's f_file.
    fx_file = float(K_epo[0, 0]) / sx
    fy_file = float(K_epo[1, 1]) / sy
    assert fx_file == pytest.approx(f_disk, rel=1e-5)
    assert fy_file == pytest.approx(f_disk, rel=1e-5)
    assert float(K_epo[0, 2]) == pytest.approx(float(disk_p[1]), abs=1e-4)
    assert float(K_epo[1, 2]) == pytest.approx(float(disk_p[2]), abs=1e-4)

    # Export to COLMAP returns exact original resolution and file-frame camera.
    rec = build_reconstruction(epo, str(tmp_path / "out"), save_points=False)
    cam = next(iter(rec.cameras.values()))
    assert (cam.width, cam.height) == orig_wh
    assert cam.params.tolist() == pytest.approx([f_disk, cx_file, cy_file], rel=1e-4)


def test_mapanything_and_cropped_da3_from_ff_round_trip(monkeypatch, tmp_path):
    # 1) Framed crop (e.g. DVLT / MapAnything crop): coords extend beyond canvas.
    ma = _mapanything_wrapper(monkeypatch)
    orig_wh = (1280, 960)
    canvas_hw = (378, 518)
    _, coords_c = frame_image(
        torch.zeros(3, orig_wh[1], orig_wh[0], dtype=torch.uint8), canvas_hw, "crop"
    )
    x1, y1, x2, y2, _, _ = coords_c
    sx, sy = (x2 - x1) / orig_wh[0], (y2 - y1) / orig_wh[1]
    f_true, cx_file, cy_file = 900.0, 645.0, 470.0
    K_crop = np.array(
        [
            [f_true * sx, 0.0, cx_file * sx + x1],
            [0.0, f_true * sy, cy_file * sy + y1],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )
    img_paths = _write_dummy_images(tmp_path / "ma", [("1/a.png", orig_wh)])
    ff_ma = ma._build_ff_data(
        {
            "extrinsic": np.eye(3, 4, dtype=np.float32)[None],
            "intrinsic": K_crop[None],
            "depth_map": np.ones((1, *canvas_hw), dtype=np.float32),
            "depth_conf": np.ones((1, *canvas_hw), dtype=np.float32),
            "coords": coords_c[None],
            "canvas_hw": canvas_hw,
        },
        ["1/a.png"],
        img_paths,
    )
    epo_ma = _make_epo_from_ff(ff_ma)
    assert float(epo_ma.intrinsics.aspect[0]) == pytest.approx(sy / sx, rel=1e-6)
    rec_ma = build_reconstruction(epo_ma, str(tmp_path / "out_ma"), save_points=False)
    cam_ma = next(iter(rec_ma.cameras.values()))
    assert (cam_ma.width, cam_ma.height) == orig_wh
    assert cam_ma.params.tolist() == pytest.approx([f_true, cx_file, cy_file], rel=1e-4)

    # 2) Mixed-size square pad with CENTRED_PRINCIPAL_POINT=True (DA3): 1600x1200 + 1200x1600 -> 280x280.
    da3 = _da3_wrapper(monkeypatch)
    sizes = [(1600, 1200), (1200, 1600)]
    paths = _write_dummy_images(
        tmp_path / "da3", [("1/land.png", sizes[0]), ("2/port.png", sizes[1])]
    )
    out_h = out_w = 280
    _, c_l = frame_image(
        torch.zeros(3, sizes[0][1], sizes[0][0], dtype=torch.uint8),
        (out_h, out_w),
        "pad",
    )
    _, c_p = frame_image(
        torch.zeros(3, sizes[1][1], sizes[1][0], dtype=torch.uint8),
        (out_h, out_w),
        "pad",
    )
    sx_l, sy_l = (c_l[2] - c_l[0]) / sizes[0][0], (c_l[3] - c_l[1]) / sizes[0][1]
    sx_p, sy_p = (c_p[2] - c_p[0]) / sizes[1][0], (c_p[3] - c_p[1]) / sizes[1][1]
    f_l, cx_l, cy_l = 1400.0, sizes[0][0] / 2.0, sizes[0][1] / 2.0
    K_l = np.array(
        [[f_l * sx_l, 0.0, 999.0], [0.0, f_l * sy_l, 999.0], [0, 0, 1]],
        dtype=np.float32,
    )
    f_p, cx_p, cy_p = 1400.0, sizes[1][0] / 2.0, sizes[1][1] / 2.0
    K_p = np.array(
        [[f_p * sx_p, 0.0, 999.0], [0.0, f_p * sy_p, 999.0], [0, 0, 1]],
        dtype=np.float32,
    )
    ff_da3 = da3._build_ff_data(
        {
            "extrinsic": np.stack([np.eye(3, 4), np.eye(3, 4)]).astype(np.float32),
            "intrinsic": np.stack([K_l, K_p]),
            "depth_map": np.full((2, out_h, out_w), 3.0, dtype=np.float32),
            "depth_conf": np.ones((2, out_h, out_w), dtype=np.float32),
            "coords": np.stack([c_l, c_p]),
            "canvas_hw": (out_h, out_w),
        },
        ["1/land.png", "2/port.png"],
        paths,
    )
    epo_da3 = _make_epo_from_ff(ff_da3, single_camera_per_folder=False)
    rec = build_reconstruction(epo_da3, str(tmp_path / "out_da3"), save_points=False)
    by_name = {im.name: rec.cameras[im.camera_id] for im in rec.images.values()}
    assert (by_name["1/land.png"].width, by_name["1/land.png"].height) == sizes[0]
    assert by_name["1/land.png"].params.tolist() == pytest.approx(
        [f_l, cx_l, cy_l], rel=1e-4
    )
    assert (by_name["2/port.png"].width, by_name["2/port.png"].height) == sizes[1]
    assert by_name["2/port.png"].params.tolist() == pytest.approx(
        [f_p, cx_p, cy_p], rel=1e-4
    )


def test_bare_and_coords_from_ff_stay_bit_identical():
    # Bare entry (reloc / user dict without coords or file_wh): aspect == 1.0.
    h, w = 240, 320
    K = torch.tensor([[300.0, 0.0, 160.0], [0.0, 310.0, 120.0], [0.0, 0.0, 1.0]])
    bare = {
        "1/a.png": {
            "image": torch.zeros(3, h, w),
            "depth": torch.ones(h, w),
            "pose": torch.eye(3, 4),
            "intrinsic": K,
        }
    }
    epo_bare = _make_epo_from_ff(bare)
    assert float(epo_bare.intrinsics.aspect[0]) == 1.0
    assert epo_bare.images["1/a.png"]["axis_scale"] == (1.0, 1.0)
    K_bare = epo_bare.intrinsics.get_intrinsic_matrix(["1/a.png"])[0]
    assert float(K_bare[0, 0]) == 305.0
    assert float(K_bare[1, 1]) == 305.0
    assert float(K_bare[0, 2]) == 159.5
    assert float(K_bare[1, 2]) == 119.5

    # Letterbox entry with coords (online reconstruction / chunks): unchanged.
    W, H, res = 1200, 680, 416
    scale = res / max(W, H)
    nh, nw = int(H * scale), int(W * scale)
    coords = torch.tensor([0.0, 0.0, W * scale, H * scale, W, H], dtype=torch.float64)
    K_lb = torch.tensor(
        [[350.0, 0.0, W * scale / 2], [0.0, 350.0, H * scale / 2], [0.0, 0.0, 1.0]]
    )
    lb = {
        "1/b.png": {
            "image": torch.zeros(3, nh, nw),
            "depth": torch.ones(nh, nw),
            "pose": torch.eye(3, 4),
            "intrinsic": K_lb,
            "scale": scale,
            "coords": coords,
        }
    }
    epo_lb = _make_epo_from_ff(lb)
    ref_cam = pycolmap.Camera(
        model="PINHOLE",
        width=W,
        height=H,
        params=[float(v) / scale for v in (350.0, 350.0, W * scale / 2, H * scale / 2)],
    )
    _, ref_p, ref_aspect = process_camera(
        ref_cam, load_with_pad=False, image_wh=(W, H), resized_wh=(nw, nh)
    )
    assert float(epo_lb.intrinsics.aspect[0]) == float(
        torch.tensor(ref_aspect, dtype=torch.float32)
    )
    assert torch.equal(epo_lb.intrinsics.k_params[0], ref_p.to(torch.float32))


# ---------------------------------------------------------------------------
# DVLT disk path uncropped NaN-padding & portrait mirrored offset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "orig_wh,expected_crop_hw",
    [
        ((4946, 3286), (322, 504)),  # mipnerf360 bicycle
        ((1920, 1080), (280, 504)),  # 16:9 T&T
    ],
)
def test_dvlt_disk_depth_pads_landscape_and_prevents_stretch(
    monkeypatch, orig_wh, expected_crop_hw
):
    dvlt = _dvlt_wrapper(monkeypatch)
    canvas_hw = dvlt._aspect_canvas(*orig_wh)
    assert canvas_hw == expected_crop_hw
    crop_h, crop_w = canvas_hw
    _, coords = frame_image(
        torch.zeros(3, orig_wh[1], orig_wh[0], dtype=torch.uint8), canvas_hw, "crop"
    )
    x1, y1, x2, y2, _, _ = coords
    rh, rw = round(y2 - y1), round(x2 - x1)
    top = int(round(-y1))

    # Ground-truth depth in the uncropped (rh, rw) frame encodes row_center.
    row_ramp = np.arange(rh, dtype=np.float32)[:, None] + 0.5
    full_gt = np.broadcast_to(row_ramp, (rh, rw)).copy()
    cropped_depth = full_gt[top : top + crop_h, :crop_w]
    cropped_conf = np.full((crop_h, crop_w), 5.0, dtype=np.float32)

    depths = dvlt._framed_depths(
        cropped_depth[None], cropped_conf[None], coords[None], canvas_hw, ["1/img.jpg"]
    )
    # Load through helpers/load._process_single_depth at 512 and 1024:
    # cropped edges are NaN-padded (conf 0), interior rows have zero stretch.
    for target in (512, 1024):
        d_coords, _, (load_h, load_w) = resize_geometry(*orig_wh, target, False)
        _, loaded_d, loaded_c = _process_single_depth(
            depths, "1/img.jpg", {"coords": d_coords}, target, False, True
        )
        assert tuple(loaded_d.shape) == (load_h, load_w)
        if top > 0:
            assert torch.isnan(loaded_d[0]).all()
            assert (loaded_c[0] == 0.0).all()
        valid_r0 = int(np.ceil((top + 2) * load_h / rh))
        valid_r1 = int(np.floor((top + crop_h - 2) * load_h / rh))
        expected_at_load = (
            torch.arange(valid_r0, valid_r1, dtype=torch.float32) + 0.5
        ) * (rh / load_h)
        got = loaded_d[valid_r0:valid_r1, load_w // 2]
        assert not torch.isnan(got).any()
        assert (got - expected_at_load).abs().max().item() < 1e-3


def test_dvlt_portrait_crop_round_trips_disk_and_ff(monkeypatch, tmp_path):
    dvlt = _dvlt_wrapper(monkeypatch)
    orig_w, orig_h = 3286, 4946
    canvas_hw = dvlt._aspect_canvas(orig_w, orig_h)
    assert canvas_hw == (504, 322)
    _, coords = frame_image(
        torch.zeros(3, orig_h, orig_w, dtype=torch.uint8), canvas_hw, "crop"
    )
    x1, y1, x2, y2, _, _ = coords
    rh, rw = round(y2 - y1), round(x2 - x1)
    left = int(round(-x1))

    gt_portrait = (
        np.arange(rh, dtype=np.float32)[:, None] * 1000.0
        + np.arange(rw, dtype=np.float32)[None, :]
    )
    model_depth = gt_portrait[:, left : left + canvas_hw[1]].copy()
    model_conf = np.ones_like(model_depth)

    img_paths = _write_dummy_images(tmp_path, [("1/p.jpg", (orig_w, orig_h))])
    sx_p, sy_p = (x2 - x1) / orig_w, (y2 - y1) / orig_h
    f_true = 3500.0
    ff_preds = {
        "depth_map": model_depth[None],
        "depth_conf": model_conf[None],
        "coords": coords[None],
        "canvas_hw": canvas_hw,
        "extrinsic": np.eye(3, 4, dtype=np.float32)[None],
        "intrinsic": np.array(
            [
                [f_true * sx_p, 0.0, rw / 2.0 + x1],
                [0.0, f_true * sy_p, rh / 2.0 + y1],
                [0, 0, 1],
            ],
            dtype=np.float32,
        )[None],
    }
    ff_data = dvlt._build_ff_data(ff_preds, ["1/p.jpg"], img_paths)
    assert ff_data["1/p.jpg"]["file_wh"] == (orig_w, orig_h)
    epo_dvlt = _make_epo_from_ff(ff_data)
    assert float(epo_dvlt.intrinsics.aspect[0]) == pytest.approx(sy_p / sx_p, rel=1e-6)
    rec = build_reconstruction(epo_dvlt, str(tmp_path / "out_dvlt"), save_points=False)
    cam = next(iter(rec.cameras.values()))
    assert (cam.width, cam.height) == (orig_w, orig_h)
    assert cam.params[0] == pytest.approx(f_true, rel=1e-4)
    assert cam.params[1] == pytest.approx(orig_w / 2.0, rel=1e-3)
    assert cam.params[2] == pytest.approx(orig_h / 2.0, rel=1e-3)


@pytest.mark.parametrize("orig_wh", [(4032, 3024), (6048, 4032), (1008, 504)])
def test_dvlt_exact_multiple_aspects_are_byte_identical(monkeypatch, orig_wh):
    dvlt = _dvlt_wrapper(monkeypatch)
    canvas_hw = dvlt._aspect_canvas(*orig_wh)
    _, coords = frame_image(
        torch.zeros(3, orig_wh[1], orig_wh[0], dtype=torch.uint8), canvas_hw, "crop"
    )
    rng = np.random.default_rng(7)
    d = rng.uniform(0.5, 10.0, (1, *canvas_hw)).astype(np.float32)
    c = rng.uniform(1.0, 5.0, (1, *canvas_hw)).astype(np.float32)
    depths = dvlt._framed_depths(d, c, coords[None], canvas_hw, ["1/exact.png"])
    assert torch.equal(depths["1/exact"]["depth"], torch.from_numpy(d[0]).float())
    assert torch.equal(depths["1/exact"]["confidence"], torch.from_numpy(c[0]).float())


# ---------------------------------------------------------------------------
# DA3 mixed-size batches on disk (camera rescale + uncropped depth pad)
# ---------------------------------------------------------------------------


def test_da3_mixed_orientation_rescales_cameras_and_pads_depths(monkeypatch):
    da3 = _da3_wrapper(monkeypatch)
    sizes = [(4032, 3024), (3024, 4032)]  # 4:3 landscape + portrait
    framing, proc_hw, fits = da3._input_geometry(sizes)
    assert framing == "square"
    assert fits == ["pad", "pad"]
    _, c_l = frame_image(
        torch.zeros(3, sizes[0][1], sizes[0][0], dtype=torch.uint8), proc_hw, "pad"
    )
    _, c_p = frame_image(
        torch.zeros(3, sizes[1][1], sizes[1][0], dtype=torch.uint8), proc_hw, "pad"
    )
    coords = np.stack([c_l, c_p])

    # 1) Camera rescaling via BaseWrapper._framed_reconstruction.
    rec = pycolmap.Reconstruction()
    for idx, c in enumerate(coords, start=1):
        sx = (c[2] - c[0]) / sizes[idx - 1][0]
        sy = (c[3] - c[1]) / sizes[idx - 1][1]
        cam = pycolmap.Camera(
            model="PINHOLE",
            width=proc_hw[1],
            height=proc_hw[0],
            params=[3200.0 * sx, 3200.0 * sy, proc_hw[1] / 2.0, proc_hw[0] / 2.0],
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
            pycolmap.Image(image_id=idx, name=f"tmp_{idx}", camera_id=idx, frame_id=idx)
        )
    da3._framed_reconstruction(rec, ["1/land.jpg", "2/port.jpg"], coords)

    cam_l, cam_p = rec.cameras[1], rec.cameras[2]
    assert (cam_l.width, cam_l.height) == (4032, 3024)
    assert cam_l.params.tolist() == pytest.approx([3200.0, 3200.0, 2016.0, 1512.0])
    assert (cam_p.width, cam_p.height) == (3024, 4032)
    assert cam_p.params.tolist() == pytest.approx([3200.0, 3200.0, 1512.0, 2016.0])


def test_da3_same_orientation_mix_and_uniform_bit_identical(monkeypatch):
    da3 = _da3_wrapper(monkeypatch)
    # Uniform batch: 1920x1080 -> aspect canvas, zero crop, bit-identical to raw.
    framing, canvas_hw, fits = da3._input_geometry([(1920, 1080)])
    assert framing == "aspect" and fits == ["stretch"]
    rng = np.random.default_rng(11)
    d = rng.uniform(1.0, 5.0, (1, *canvas_hw)).astype(np.float32)
    c = rng.uniform(0.1, 1.0, (1, *canvas_hw)).astype(np.float32)
    coords = np.array(
        [[0.0, 0.0, float(canvas_hw[1]), float(canvas_hw[0]), 1920.0, 1080.0]]
    )
    depths = da3._framed_depths(d, c, coords, canvas_hw, ["1/u.jpg"])
    assert torch.equal(depths["1/u"]["depth"], torch.from_numpy(d[0]).float())
    assert torch.equal(depths["1/u"]["confidence"], torch.from_numpy(c[0]).float())


# ---------------------------------------------------------------------------
# Letterbox fractional depth crop + VGGT-Omega / legacy bit-identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "orig_wh,res",
    [
        ((1200, 680), 416),  # Replica
        ((752, 480), 416),  # EuRoC
        ((6048, 4032), 518),  # 3:2 VGGT 518
        ((4032, 6048), 518),  # portrait 2:3 VGGT 518
    ],
)
def test_letterbox_exact_crop_removes_bias_and_matches_disk(monkeypatch, orig_wh, res):
    w, h = orig_wh
    vggt = _vggt_wrapper(monkeypatch)
    _, coords_row = frame_image(
        torch.zeros(3, h, w, dtype=torch.uint8), (res, res), "pad"
    )
    x1, y1, x2, y2 = (float(v) for v in coords_row[:4])
    out_h, out_w = vggt._framed_hw(coords_row)

    # Encode exact pixel centers along the padded axis + a sharp step edge.
    padded_y = w >= h
    if padded_y:
        ramp = np.broadcast_to(
            (np.arange(res, dtype=np.float32) + 0.5)[:, None], (res, res)
        ).copy()
        step = np.where(np.arange(res)[:, None] < res // 2, 1.0, 10.0).astype(
            np.float32
        )
        step = np.broadcast_to(step, (res, res)).copy()
    else:
        ramp = np.broadcast_to(
            (np.arange(res, dtype=np.float32) + 0.5)[None, :], (res, res)
        ).copy()
        step = np.where(np.arange(res)[None, :] < res // 2, 1.0, 10.0).astype(
            np.float32
        )
        step = np.broadcast_to(step, (res, res)).copy()

    preds = {
        "coords": coords_row[None],
        "canvas_hw": (res, res),
        "depth_map": ramp[None],
        "depth_conf": step[None],
        "extrinsic": np.eye(3, 4, dtype=np.float32)[None],
        "intrinsic": np.eye(3, dtype=np.float32)[None],
    }
    entry = vggt._ff_entries(preds, ["1/a.png"], ["dummy.png"])[0]
    got_d = entry["depth"]
    got_c = entry["confidence"]
    assert got_d.shape == (out_h, out_w)

    # Nearest sampling: max error <= 0.5 px, mean bias near 0, no step blending.
    if padded_y:
        expected = y1 + (np.arange(out_h, dtype=np.float64) + 0.5) * ((y2 - y1) / out_h)
        err = got_d[:, 0].astype(np.float64) - expected
    else:
        expected = x1 + (np.arange(out_w, dtype=np.float64) + 0.5) * ((x2 - x1) / out_w)
        err = got_d[0, :].astype(np.float64) - expected
    assert np.abs(err).max() <= 0.5 + 1e-5
    assert abs(err.mean()) < 0.05
    assert set(np.unique(got_c).tolist()) <= {1.0, 10.0}

    # Disk parity: _framed_depths + _process_single_depth at target=res is bit-identical.
    depths = vggt._framed_depths(
        ramp[None], step[None], coords_row[None], (res, res), ["1/a.png"]
    )
    assert depths["1/a"]["letterbox_box"] == (x1, y1, x2, y2)
    coords, _, _ = resize_geometry(w, h, res, False)
    _, disk_d, disk_c = _process_single_depth(
        depths, "1/a.png", {"coords": coords}, res, False, True
    )
    assert torch.equal(disk_d, torch.from_numpy(got_d))
    assert torch.equal(disk_c, torch.from_numpy(got_c))

    # Disk reload at fine-edge 1024 px also stays unbiased along the padded axis.
    coords_1024, _, (h1024, w1024) = resize_geometry(w, h, 1024, False)
    _, disk_1024, _ = _process_single_depth(
        depths, "1/a.png", {"coords": coords_1024}, 1024, False, True
    )
    if padded_y:
        exp_1024 = y1 + (np.arange(h1024, dtype=np.float64) + 0.5) * ((y2 - y1) / h1024)
        err_1024 = disk_1024[:, 0].double().numpy() - exp_1024
    else:
        exp_1024 = x1 + (np.arange(w1024, dtype=np.float64) + 0.5) * ((x2 - x1) / w1024)
        err_1024 = disk_1024[0, :].double().numpy() - exp_1024
    assert np.abs(err_1024).max() <= 0.5 + 1e-5
    assert abs(err_1024.mean()) < 0.05


def test_exact_integer_cases_and_vggt_omega_and_legacy_disk_bit_identical(
    monkeypatch,
):
    rng = np.random.default_rng(123)

    # 1) Exact integer windows (TUM 640x480@416 and square 512x512@518):
    # _ff_entries_framed slices the exact integer window.
    base = object.__new__(BaseWrapper)
    for (w, h), res in [((640, 480), 416), ((512, 512), 518)]:
        d = rng.uniform(0.5, 8.0, (1, res, res)).astype(np.float32)
        c = rng.uniform(1.0, 5.0, (1, res, res)).astype(np.float32)
        _, coords_row = frame_image(
            torch.zeros(3, h, w, dtype=torch.uint8), (res, res), "pad"
        )
        preds = {
            "coords": coords_row[None],
            "canvas_hw": (res, res),
            "depth_map": d,
            "depth_conf": c,
            "extrinsic": np.eye(3, 4, dtype=np.float32)[None],
            "intrinsic": np.eye(3, dtype=np.float32)[None],
        }
        e_new = base._ff_entries(preds, ["1/a.png"], ["x.png"])[0]
        x1, y1, x2, y2 = (int(round(v)) for v in coords_row[:4])
        assert np.array_equal(e_new["depth"], d[0, y1:y2, x1:x2])
        assert np.array_equal(e_new["confidence"], c[0, y1:y2, x1:x2])

    # 2) VGGT-Omega 416 aspect canvas matches _balanced_target_shape.
    omega = _vggt_omega_wrapper(monkeypatch)
    assert omega._aspect_canvas(1200, 680) == (320, 560)

    # 3) Legacy saved depths.pth on disk (no letterbox_box): bit-identical!
    # 3a) VGGT-Omega 416 balanced non-square saved depth (336x512 for 6048x4032).
    bal_d = torch.from_numpy(rng.uniform(0.5, 8.0, (336, 512)).astype(np.float32))
    coords_bal, _, (bh, bw) = resize_geometry(6048, 4032, 512, False)
    _, loaded_bal, _ = _process_single_depth(
        {"1/a": {"depth": bal_d}},
        "1/a.jpg",
        {"coords": coords_bal},
        512,
        False,
        False,
    )
    ref_bal = F.interpolate(
        bal_d[None, None], size=(bh, bw), mode="bilinear", align_corners=False
    ).squeeze()
    assert torch.equal(loaded_bal, ref_bal)

    # 3b) Legacy square 518x518 saved depth (no letterbox_box) keeps legacy crop.
    sq_d = torch.from_numpy(rng.uniform(0.5, 8.0, (518, 518)).astype(np.float32))
    _, loaded_sq, _ = _process_single_depth(
        {"1/a": {"depth": sq_d}},
        "1/a.jpg",
        {"coords": coords_bal},
        512,
        False,
        False,
    )
    crop_h = round(518 * bh / bw)
    crop_top = (518 - crop_h) // 2
    ref_sq = F.interpolate(
        sq_d[None, None, crop_top : crop_top + crop_h, :],
        size=(bh, bw),
        mode="bilinear",
        align_corners=False,
    ).squeeze()
    assert torch.equal(loaded_sq, ref_sq)

    # 4) crop_letterbox_map preserves NaNs without bleeding them to neighbours.
    nan_map = torch.ones((1, 1, 10, 10), dtype=torch.float32)
    nan_map[0, 0, 4, 4] = float("nan")
    cropped = crop_letterbox_map(nan_map, (0.3, 0.3, 9.7, 9.7), (9, 9))
    assert torch.isnan(cropped).sum().item() == 1
    assert torch.isnan(cropped[0, 0, 4, 4])


def _init_epolm_intrinsics(ff_data, specs, single_camera_per_folder=False):
    """Build a minimal EPOLM from ``ff_data`` and run ``_set_intrinsics``."""
    epo = _make_epo_from_ff(
        ff_data, single_camera_per_folder=single_camera_per_folder, cls=EPOLM
    )
    epo._n_cam = epo.intrinsics.k_params.shape[0]
    epo.intr_optim = {}
    epo.lm_params = {}
    epo.lm_camera_model = "SIMPLE_PINHOLE"
    epo._set_intrinsics(_camera_model_specs("SIMPLE_PINHOLE", specs))
    return epo


def test_epolm_set_intrinsics_handles_cropped_da3_dvlt_and_uncropped(tmp_path):
    # 1) Cropped portrait DVLT (3286x4946 -> 504x335 -> 504x322, crop_offset=(7, 0)):
    # default cx/cy must place principal point at orig_wh/2 (160.0, not 160.5),
    # and calibrated file-space cx/cy must subtract crop_offset.
    orig_w, orig_h = 3286, 4946
    new_h, new_w, crop_h, crop_w, ox, oy = 504, 335, 504, 322, 7, 0
    sx, sy = new_w / orig_w, new_h / orig_h
    ff_dvlt = {
        "1/p.jpg": {
            "image": torch.zeros(3, crop_h, crop_w),
            "depth": torch.ones(crop_h, crop_w),
            "pose": torch.eye(3, 4),
            "intrinsic": torch.tensor(
                [[3500.0 * sx, 0.0, 161.0], [0.0, 3500.0 * sy, 252.0], [0, 0, 1]],
                dtype=torch.float32,
            ),
            "file_wh": (orig_w, orig_h),
            "resize_hw": (new_h, new_w),
            "crop_offset": (ox, oy),
        }
    }
    empty_specs = {"f": None, "cx": None, "cy": None, "k1": None, "k2": None}
    epo_def = _init_epolm_intrinsics(ff_dvlt, empty_specs)
    assert float(epo_def.intrinsics.k_params[0, 1]) == pytest.approx(
        (new_w - 1) / 2.0 - ox
    )
    assert float(epo_def.intrinsics.k_params[0, 2]) == pytest.approx(
        (new_h - 1) / 2.0 - oy
    )
    rec_def = build_reconstruction(
        epo_def, str(tmp_path / "dvlt_def"), save_points=False
    )
    cam_def = next(iter(rec_def.cameras.values()))
    assert cam_def.params[1] == pytest.approx(orig_w / 2.0, abs=1e-3)
    assert cam_def.params[2] == pytest.approx(orig_h / 2.0, abs=1e-3)

    cx_cal, cy_cal = 1660.0, 2450.0
    cal_specs = {
        "f": {"value": 3600.0, "optim": False},
        "cx": {"value": {"1/p.jpg": cx_cal}, "optim": False},
        "cy": {"value": {"1/p.jpg": cy_cal}, "optim": False},
        "k1": None,
        "k2": None,
    }
    epo_cal = _init_epolm_intrinsics(ff_dvlt, cal_specs)
    assert float(epo_cal.intrinsics.k_params[0, 1]) == pytest.approx(
        cx_cal * sx - ox - 0.5, abs=1e-4
    )
    assert float(epo_cal.intrinsics.k_params[0, 2]) == pytest.approx(
        cy_cal * sy - oy - 0.5, abs=1e-4
    )
    rec_cal = build_reconstruction(
        epo_cal, str(tmp_path / "dvlt_cal"), save_points=False
    )
    cam_cal = next(iter(rec_cal.cameras.values()))
    assert cam_cal.params.tolist() == pytest.approx([3600.0, cx_cal, cy_cal], rel=1e-4)

    # 2) Cropped DA3 mixed-size (1920x1080 + 1080x1920 -> 280x280, offset 112):
    sx_l, sy_l = 504 / 1920, 280 / 1080
    sx_p, sy_p = 280 / 1080, 504 / 1920
    ff_da3 = {
        "1/land.png": {
            "image": torch.zeros(3, 280, 280),
            "depth": torch.ones(280, 280),
            "pose": torch.eye(3, 4),
            "intrinsic": torch.tensor(
                [[1400.0 * sx_l, 0.0, 140.0], [0.0, 1400.0 * sy_l, 140.0], [0, 0, 1]],
                dtype=torch.float32,
            ),
            "file_wh": (1920, 1080),
            "resize_hw": (280, 504),
            "crop_offset": (112, 0),
        },
        "2/port.png": {
            "image": torch.zeros(3, 280, 280),
            "depth": torch.ones(280, 280),
            "pose": torch.eye(3, 4),
            "intrinsic": torch.tensor(
                [[1400.0 * sx_p, 0.0, 140.0], [0.0, 1400.0 * sy_p, 140.0], [0, 0, 1]],
                dtype=torch.float32,
            ),
            "file_wh": (1080, 1920),
            "resize_hw": (504, 280),
            "crop_offset": (0, 112),
        },
    }
    da3_specs = {
        "f": None,
        "cx": {"value": {"1/land.png": 980.0, "2/port.png": 530.0}, "optim": False},
        "cy": {"value": {"1/land.png": 525.0, "2/port.png": 975.0}, "optim": False},
        "k1": None,
        "k2": None,
    }
    epo_da3 = _init_epolm_intrinsics(ff_da3, da3_specs)
    rec_da3 = build_reconstruction(
        epo_da3, str(tmp_path / "da3_cal"), save_points=False
    )
    by_name = {im.name: rec_da3.cameras[im.camera_id] for im in rec_da3.images.values()}
    assert by_name["1/land.png"].params[1:].tolist() == pytest.approx(
        [980.0, 525.0], abs=1e-2
    )
    assert by_name["2/port.png"].params[1:].tolist() == pytest.approx(
        [530.0, 975.0], abs=1e-2
    )

    # 3) Uncropped input: _camera_crop_geometry returns None (bit-identical path).
    ff_unc = {
        "1/a.png": {
            "image": torch.zeros(3, 280, 504),
            "depth": torch.ones(280, 504),
            "pose": torch.eye(3, 4),
            "intrinsic": torch.tensor(
                [[400.0, 0.0, 252.0], [0.0, 400.0, 140.0], [0, 0, 1]],
                dtype=torch.float32,
            ),
            "file_wh": (1920, 1080),
            "resize_hw": (280, 504),
        }
    }
    epo_unc = _init_epolm_intrinsics(ff_unc, empty_specs)
    assert epo_unc._camera_crop_geometry() is None
    assert epo_unc.intrinsics.k_params[0, 1:].tolist() == [251.5, 139.5]


def test_exported_depths_pad_cropped_from_ff_and_keep_uncropped_identical():
    # Cropped DA3 (378x378 inside 378x504, left=63) and DVLT portrait (504x322 inside 504x335, left=7).
    epo = object.__new__(EPO)
    torch.nn.Module.__init__(epo)
    epo.image_id_map = {"1/da3.jpg": 0, "2/dvlt.jpg": 1, "3/unc.jpg": 2}
    epo.images = {
        "1/da3.jpg": {
            "hw": (378, 378),
            "resize_hw": (378, 504),
            "crop_offset": (63, 0),
        },
        "2/dvlt.jpg": {
            "hw": (504, 322),
            "resize_hw": (504, 335),
            "crop_offset": (7, 0),
        },
        "3/unc.jpg": {"hw": (280, 504)},
    }
    edges = torch.tensor([[[10.0, 20.0]], [[5.0, 15.0]], [[30.0, 40.0]]])
    keep = torch.ones((3, 1), dtype=torch.bool)
    refined = torch.tensor([[4.5], [6.25], [8.0]])
    epo.edges_padded = BaseModule(epo.image_id_map, edges, "cpu")
    epo.pad_masks = BaseModule(epo.image_id_map, keep, "cpu")
    epo.sampled_depth = BaseModule(epo.image_id_map, refined, "cpu")

    edge_depths = epo._edge_depths()
    d_da3 = edge_depths["1/da3"]["depth"]
    d_dvlt = edge_depths["2/dvlt"]["depth"]
    d_unc = edge_depths["3/unc"]["depth"]
    assert tuple(d_da3.shape) == (378, 504)
    assert d_da3[20, 10 + 63].item() == 4.5
    assert (d_da3[:, :63] == 0.0).all() and (d_da3[:, 63 + 378 :] == 0.0).all()
    assert tuple(d_dvlt.shape) == (504, 335)
    assert d_dvlt[15, 5 + 7].item() == 6.25
    assert (d_dvlt[:, :7] == 0.0).all() and (d_dvlt[:, 7 + 322 :] == 0.0).all()
    assert tuple(d_unc.shape) == (280, 504)
    assert d_unc[40, 30].item() == 8.0

    # Reloading exported DA3 depth avoids the square letterbox branch (shape is 378x504).
    coords, _, (lh, lw) = resize_geometry(4032, 3024, 512, False)
    _, reloaded, _ = _process_single_depth(
        edge_depths, "1/da3.jpg", {"coords": coords}, 512, False, False
    )
    assert tuple(reloaded.shape) == (lh, lw)

    # _uncrop_exported_depth returns the exact same tensor object when uncropped.
    raw = torch.ones((280, 504))
    assert ReconstructModule._uncrop_exported_depth(raw, epo.images["3/unc.jpg"]) is raw


def test_import_with_stubs_does_not_poison_sys_modules(monkeypatch):
    import epo.wrapper as wrapper_pkg

    had_da3 = "epo.wrapper.da3_wrapper" in sys.modules
    _da3_wrapper(monkeypatch)
    if not had_da3:
        assert "epo.wrapper.da3_wrapper" not in sys.modules
        assert not hasattr(wrapper_pkg, "da3_wrapper")
