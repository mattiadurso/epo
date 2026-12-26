"""The start of photos with a known calibration (``epo.helpers.calibration``)."""

import importlib
import json
import sys
import types

import numpy as np
import pycolmap
import pytest
import torch
from PIL import Image

from epo.helpers.calibration import fit_to_calibration, load_calibration
from epo.wrapper.base_wrapper import BaseWrapper

H, W, Z = 48, 64, 4.0


def _K(f, cx, cy):
    return torch.tensor([[f, 0, cx], [0, f, cy], [0, 0, 1.0]], dtype=torch.float64)


def _poses(n):
    """``n`` cameras, each turned and moved a little."""
    v = torch.linspace(-0.2, 0.3, 3 * n, dtype=torch.float64).reshape(n, 3)
    skew = torch.zeros(n, 3, 3, dtype=torch.float64)
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    R = torch.linalg.matrix_exp(skew - skew.mT)
    return torch.cat([R, v[..., None]], -1)


def test_own_calibration_changes_nothing():
    """The model's own camera is already the best one for its points."""
    generator = torch.Generator().manual_seed(0)
    depth = Z + torch.rand(2, H, W, generator=generator)
    K = _K(120, 32, 24).repeat(2, 1, 1)
    poses = _poses(2)
    new_depth, new_poses = fit_to_calibration(depth, K, poses, K)
    assert new_depth.dtype == depth.dtype
    torch.testing.assert_close(new_depth, depth)
    torch.testing.assert_close(new_poses, poses)


@pytest.mark.parametrize("spoiled, atol", [(False, 1e-6), (True, 1e-2)])
def test_plane_has_an_exact_answer(spoiled, atol):
    """Another focal moves the camera along the axis, another centre sideways.

    A tenth of the depths wrong or missing hardly changes that.
    """
    depth = torch.full((2, H, W), Z)
    if spoiled:
        bad = torch.rand(H, W, generator=torch.Generator().manual_seed(1)) < 0.1
        depth[0, bad], depth[1, bad] = 1.3 * Z, torch.nan
        depth[1, 8, 8] = -1.0
    model, known = _K(120, 32, 24).repeat(2, 1, 1), _K(100, 36, 21).repeat(2, 1, 1)
    poses = _poses(2)
    new_depth, new_poses = fit_to_calibration(depth, model, poses, known, stride=4)
    z = Z * 100 / 120
    move = torch.tensor([-4 * z / 100, 3 * z / 100, z - Z], dtype=torch.float64)
    expected = torch.cat([poses[..., :3], (poses[..., 3] + move)[..., None]], -1)
    torch.testing.assert_close(new_poses, expected, atol=atol, rtol=0)
    good = depth == Z
    assert (new_depth[good] - z).abs().max() < atol
    assert torch.isnan(new_depth[~(depth > 0)]).all()


def test_points_keep_their_place():
    """The new depth is the model's own points seen from the new cameras."""
    v, u = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
    depth = (Z + 0.5 * torch.sin(u / 9) * torch.cos(v / 7))[None].double()
    model, known, poses = _K(120, 32, 24), _K(100, 36, 21), _poses(1)
    new_depth, new_poses = fit_to_calibration(
        depth, model[None], poses, known[None], stride=4
    )
    ray = torch.stack([(u - 32) / 120, (v - 24) / 120, torch.ones_like(u)], -1)
    R, t = poses[0, :, :3], poses[0, :, 3]
    world = (ray * depth[0, ..., None] - t) @ R
    seen = world @ new_poses[0, :, :3].mT + new_poses[0, :, 3]
    torch.testing.assert_close(new_depth[0], seen[..., 2])

    def distance(camera, points):
        uvw = points @ camera.mT
        return (uvw[..., :2] / uvw[..., 2:] - torch.stack([u, v], -1)).norm(dim=-1)

    before = distance(known, world @ R.mT + t).mean()
    assert distance(known, seen).mean() < 0.2 * before


class _Plane(BaseWrapper):
    """A network that sees a wall in front of every camera."""

    CENTRED_PRINCIPAL_POINT = True

    def __init__(self, framing="aspect", bars=None, near=False):
        self.device, self.framing, self.bars, self.near = "cpu", framing, bars, near

    def _run_model(self, images):
        n, _, h, w = images.shape
        f = (w, w) if self.bars is not None else (1.5 * w, 2.0 * h)
        K = np.array([[f[0], 0, w / 2], [0, f[1], h / 2], [0, 0, 1]])
        d = np.full((n, h, w), Z if self.bars is None else self.bars, dtype=np.float32)
        if self.bars is not None:
            pad_y = (h - int(round(h * 48 / 64))) // 2
            d[:, pad_y : h - pad_y, :] = Z
            if self.near:
                d[0, pad_y, 0] = 0.05
        return {
            "extrinsic": _poses(n).numpy().astype(np.float32),
            "intrinsic": np.tile(K, (n, 1, 1)).astype(np.float32),
            "depth_map": d,
            "depth_conf": np.full((n, h, w), 9.0, dtype=np.float32),
        }


def test_wrapper_returns_the_known_cameras(tmp_path):
    """Cameras, poses and depth of every output are those of the calibration."""
    names = ["1/a.png", "1/b.png"]
    (tmp_path / "images/1").mkdir(parents=True)
    for name in names:
        Image.new("RGB", (640, 480), (90, 120, 60)).save(tmp_path / "images" / name)
    known = {n: _K(800 + 40 * i, 350, 215).numpy() for i, n in enumerate(names)}

    def run(**kw):
        out = tmp_path / ("known" if kw else "own")
        return _Plane().forward(str(tmp_path / "images"), str(out), **kw)

    (own, *_), (ff, rec, depths) = run(), run(intrinsics=known)
    images = {im.name: im for im in rec.images.values()}
    for i, name in enumerate(names):
        K, entry = known[name], ff[name]
        camera = rec.cameras[images[name].camera_id]
        np.testing.assert_allclose(camera.params, K[[0, 1, 0, 1], [0, 1, 2, 2]])
        h, w = entry["image"].shape[-2:]
        to_original = np.diag([640 / w, 480 / h, 1])
        np.testing.assert_allclose(
            to_original @ entry["intrinsic"].numpy(), K, rtol=1e-5
        )
        z = Z * K[0, 0] / 960
        shift = [(320 - 350) / K[0, 0] * z, (240 - 215) / K[0, 0] * z, z - Z]
        pose = _poses(2)[i].numpy() + np.c_[np.zeros((3, 3)), shift]
        for got in (entry["pose"].numpy(), images[name].cam_from_world().matrix()):
            np.testing.assert_allclose(got, pose, atol=1e-4)
        for depth in (entry["depth"], depths[name[:-4]]["depth"]):
            np.testing.assert_allclose(depth.numpy(), z, rtol=1e-4)
        np.testing.assert_allclose(own[name]["pose"].numpy(), _poses(2)[i], atol=1e-6)


def test_single_image_and_underdetermined_depths(tmp_path):
    """Single-image wrapper and 0, 1, or 2 front points keep poses unchanged."""
    (tmp_path / "one/1").mkdir(parents=True)
    Image.new("RGB", (64, 48), (90, 120, 60)).save(tmp_path / "one/1/a.png")
    known = {"1/a.png": _K(80, 32, 24).numpy()}
    ff, _, _ = _Plane().forward(
        str(tmp_path / "one"), str(tmp_path / "out"), save=False, intrinsics=known
    )
    assert "1/a.png" in ff and torch.isfinite(ff["1/a.png"]["pose"]).all()

    depth = torch.full((4, H, W), torch.nan)
    depth[0] = Z
    # Images 2 and 3 have 1 and 2 front points plus two <=1e-6 points (>=3 valid).
    depth[2, 2, 2], depth[2, 2, 6], depth[2, 2, 10] = Z, 1e-7, 1e-7
    depth[3, 2, 2], depth[3, 2, 6], depth[3, 2, 10], depth[3, 2, 14] = (
        Z,
        Z,
        1e-7,
        1e-7,
    )
    K_m = _K(120, 32, 24).repeat(4, 1, 1)
    K_k = _K(100, 36, 21).repeat(4, 1, 1)
    poses = _poses(4)
    z_out, p_out = fit_to_calibration(depth, K_m, poses, K_k, stride=4)
    assert torch.isfinite(p_out).all()
    torch.testing.assert_close(p_out[1:], poses[1:])
    assert torch.isnan(z_out[1]).all()


@pytest.mark.parametrize(
    "f_known, near_frac", [(60, 0.0), (59, 0.0), (48, 0.0), (60, 0.01)]
)
def test_wide_focal_drop_lands_at_right_pose(f_known, near_frac):
    """Median step halving keeps poses right at ``f_known <= f_model / 2`` and with near outliers."""
    depth, poses, z = torch.full((1, H, W), Z), _poses(1), Z * f_known / 120
    near = (
        torch.rand(1, H, W, generator=torch.Generator().manual_seed(0)) < near_frac
        if near_frac
        else torch.zeros(1, H, W, dtype=torch.bool)
    )
    assert not near_frac or near[:, 2::4, 2::4].any()
    depth[near] = 0.01 * Z
    new_depth, new_poses = fit_to_calibration(
        depth, _K(120, 32, 24)[None], poses, _K(f_known, 32, 24)[None], stride=4
    )
    expected = poses.clone()
    expected[0, 2, 3] += z - Z
    torch.testing.assert_close(new_poses, expected, atol=1e-4, rtol=0)
    assert torch.isfinite(new_depth[~near]).all() and torch.isnan(new_depth[near]).all()
    torch.testing.assert_close(
        new_depth[~near], torch.full_like(new_depth[~near], z), atol=1e-4, rtol=0
    )


def test_letterbox_bars_and_nan_depths_excluded_in_fit_calibration(tmp_path):
    """Black bars do not bias the fit and NaN depths emit no COLMAP points."""
    (tmp_path / "img/1").mkdir(parents=True)
    Image.new("RGB", (64, 48), (90, 120, 60)).save(tmp_path / "img/1/a.png")
    known, z = {"1/a.png": _K(48, 36, 24).numpy()}, Z * 48 / 64
    ff, rec, _ = _Plane(framing="square", bars=30.0, near=True).forward(
        str(tmp_path / "img"), str(tmp_path / "out"), save=False, intrinsics=known
    )
    shift = np.array([(32 - 36) / 48 * z, 0.0, z - Z])
    want = _poses(1)[0].numpy() + np.c_[np.zeros((3, 3)), shift]
    np.testing.assert_allclose(ff["1/a.png"]["pose"].numpy(), want, atol=1e-4)
    pts = np.array([p.xyz for p in rec.points3D.values()])
    assert len(pts) > 0 and np.isfinite(pts).all()


def _load_vggt_wrapper(monkeypatch):
    """Import ``VGGTWrapper``, stubbing missing ``vggt.*`` packages if absent."""
    try:
        return importlib.import_module("epo.wrapper.vggt_wrapper").VGGTWrapper
    except ImportError:
        pass
    stubs = {
        "vggt.models.vggt": ["VGGT"],
        "vggt.utils.geometry": ["unproject_depth_map_to_point_map"],
        "vggt.utils.pose_enc": ["pose_encoding_to_extri_intri"],
    }
    for name, attrs in stubs.items():
        parts = name.split(".")
        for depth in range(1, len(parts) + 1):
            pkg = ".".join(parts[:depth])
            if pkg not in sys.modules:
                monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
        for attr in attrs:
            setattr(sys.modules[name], attr, type(attr, (), {}))
    mod = importlib.import_module("epo.wrapper.vggt_wrapper")
    sys.modules.pop("epo.wrapper.vggt_wrapper", None)
    return mod.VGGTWrapper


def test_vggt_wrapper_intrinsics_and_use_ba(tmp_path, monkeypatch):
    """``VGGTWrapper.forward`` forwards ``intrinsics`` without BA and rejects BA."""
    VGGTWrapper = _load_vggt_wrapper(monkeypatch)
    seen = {}

    def fake_forward(self, *args, **kwargs):
        seen.update(kwargs)
        return "ok"

    monkeypatch.setattr(BaseWrapper, "forward", fake_forward)
    wrapper = object.__new__(VGGTWrapper)
    known = {"1/a.png": _K(800, 320, 240).numpy()}
    assert wrapper.forward("in", "out", save=False, intrinsics=known) == "ok"
    assert seen["intrinsics"] is known
    with pytest.raises(NotImplementedError, match="use_ba=True"):
        wrapper.forward("in", "out", use_ba=True, save=False, intrinsics=known)


def _write_colmap_model(out_dir, entries):
    """Write a COLMAP model from ``[(name, model, width, height, params), ...]``."""
    rec = pycolmap.Reconstruction()
    for i, (name, model, width, height, params) in enumerate(entries, start=1):
        cam = pycolmap.Camera(
            camera_id=i, model=model, width=width, height=height, params=params
        )
        rec.add_camera_with_trivial_rig(cam)
        pose = pycolmap.Rigid3d(
            pycolmap.Rotation3d(np.eye(3)), np.array([0.1 * i, 0.0, 0.0])
        )
        rec.add_image_with_trivial_frame(
            pycolmap.Image(image_id=i, name=name, camera_id=i), pose
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    rec.write(str(out_dir))
    return str(out_dir)


def test_load_calibration_json_shared_per_image_basename_and_errors(tmp_path):
    """JSON calibration handles shared 3x3, per-image dict, basename fallback, and errors."""
    names = ["1/a.png", "1/b.png"]
    shared_K = [[500.0, 0.0, 310.0], [0.0, 505.0, 230.0], [0.0, 0.0, 1.0]]
    shared_path = tmp_path / "shared.json"
    shared_path.write_text(json.dumps(shared_K))
    cal = load_calibration(str(shared_path), names)
    assert cal["camera_model"] == "SIMPLE_PINHOLE"
    assert cal["k1"] == {} and cal["k2"] == {}
    for n in names:
        np.testing.assert_array_equal(cal["intrinsics"][n], np.array(shared_K))

    K_a = [[510.0, 0.0, 305.0], [0.0, 510.0, 225.0], [0.0, 0.0, 1.0]]
    K_b = [[520.0, 0.0, 330.0], [0.0, 520.0, 245.0], [0.0, 0.0, 1.0]]
    per_img_path = tmp_path / "per_img.json"
    per_img_path.write_text(json.dumps({"1/a.png": K_a, "1/b.png": K_b}))
    cal_p = load_calibration(str(per_img_path), names)
    np.testing.assert_array_equal(cal_p["intrinsics"]["1/a.png"], np.array(K_a))
    np.testing.assert_array_equal(cal_p["intrinsics"]["1/b.png"], np.array(K_b))

    # Basename fallback when basenames are unique on both sides.
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps({"a.png": K_a, "other/b.png": K_b}))
    cal_b = load_calibration(str(base_path), names)
    np.testing.assert_array_equal(cal_b["intrinsics"]["1/a.png"], np.array(K_a))
    np.testing.assert_array_equal(cal_b["intrinsics"]["1/b.png"], np.array(K_b))

    # Ambiguous basenames in image_names disable basename fallback.
    with pytest.raises(ValueError, match="missing"):
        load_calibration(str(base_path), ["1/a.png", "2/a.png"])

    # Missing image raises ValueError naming it.
    missing_path = tmp_path / "missing.json"
    missing_path.write_text(json.dumps({"1/a.png": K_a}))
    with pytest.raises(ValueError, match="1/b.png"):
        load_calibration(str(missing_path), names)

    # Invalid matrices raise ValueError.
    for bad in ([[1, 2], [3, 4]], {"1/a.png": [[1, 0, 0], [0, "x", 0], [0, 0, 1]]}):
        bad_path = tmp_path / "bad.json"
        bad_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="Invalid calibration matrix"):
            load_calibration(str(bad_path), ["1/a.png"])

    with pytest.raises(FileNotFoundError):
        load_calibration(str(tmp_path / "does_not_exist.json"), names)


@pytest.mark.parametrize(
    ("model", "params", "want_model", "want_k1", "want_k2"),
    [
        ("SIMPLE_PINHOLE", [500.0, 330.0, 220.0], "SIMPLE_PINHOLE", {}, {}),
        ("PINHOLE", [500.0, 520.0, 330.0, 220.0], "SIMPLE_PINHOLE", {}, {}),
        (
            "SIMPLE_RADIAL",
            [500.0, 330.0, 220.0, -0.07],
            "SIMPLE_RADIAL",
            {"1/a.png": -0.07},
            {},
        ),
        (
            "RADIAL",
            [500.0, 330.0, 220.0, -0.07, 0.02],
            "RADIAL",
            {"1/a.png": -0.07},
            {"1/a.png": 0.02},
        ),
    ],
)
def test_load_calibration_colmap_models(
    tmp_path, model, params, want_model, want_k1, want_k2
):
    """COLMAP models map cleanly to EPO's camera model and exact 3x3 K."""
    colmap_dir = _write_colmap_model(
        tmp_path / model, [("1/a.png", model, 640, 480, params)]
    )
    cal = load_calibration(colmap_dir, ["1/a.png"])
    # Calibration-only COLMAP folders often omit points3D.txt.
    (tmp_path / model / "points3D.txt").unlink(missing_ok=True)
    cal_no_pts = load_calibration(colmap_dir, ["1/a.png"])
    assert np.array_equal(
        cal_no_pts["intrinsics"]["1/a.png"], cal["intrinsics"]["1/a.png"]
    )
    assert cal["camera_model"] == want_model
    assert cal["k1"] == want_k1 and cal["k2"] == want_k2
    K = cal["intrinsics"]["1/a.png"]
    assert K.shape == (3, 3) and K.dtype == np.float64
    if model == "PINHOLE":
        assert (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) == tuple(params)
    else:
        assert (K[0, 0], K[1, 1], K[0, 2], K[1, 2]) == (
            params[0],
            params[0],
            params[1],
            params[2],
        )


def test_load_calibration_colmap_mixed_promotion_basename_and_unsupported(tmp_path):
    """Mixed COLMAP models promote within the family; unsupported models raise."""
    # Mixed PINHOLE + SIMPLE_RADIAL -> SIMPLE_RADIAL with missing k1 padded to 0.0.
    mix1 = _write_colmap_model(
        tmp_path / "mix1",
        [
            ("other/a.png", "PINHOLE", 640, 480, [500.0, 510.0, 320.0, 240.0]),
            ("other/b.png", "SIMPLE_RADIAL", 640, 480, [520.0, 310.0, 235.0, -0.05]),
        ],
    )
    cal1 = load_calibration(mix1, ["1/a.png", "1/b.png"])
    assert cal1["camera_model"] == "SIMPLE_RADIAL"
    assert cal1["k1"] == {"1/a.png": 0.0, "1/b.png": -0.05}
    assert cal1["k2"] == {}

    # Mixed SIMPLE_PINHOLE + RADIAL -> RADIAL with missing k1/k2 padded to 0.0.
    mix2 = _write_colmap_model(
        tmp_path / "mix2",
        [
            ("1/a.png", "SIMPLE_PINHOLE", 640, 480, [500.0, 320.0, 240.0]),
            ("1/b.png", "RADIAL", 640, 480, [520.0, 310.0, 235.0, -0.05, 0.01]),
        ],
    )
    cal2 = load_calibration(mix2, ["1/a.png", "1/b.png"])
    assert cal2["camera_model"] == "RADIAL"
    assert cal2["k1"] == {"1/a.png": 0.0, "1/b.png": -0.05}
    assert cal2["k2"] == {"1/a.png": 0.0, "1/b.png": 0.01}

    # Unsupported COLMAP model raises ValueError naming supported models.
    bad_dir = _write_colmap_model(
        tmp_path / "opencv",
        [("1/a.png", "OPENCV", 640, 480, [500, 500, 320, 240, 0.0, 0.0, 0.0, 0.0])],
    )
    with pytest.raises(
        ValueError, match="SIMPLE_PINHOLE.*PINHOLE.*SIMPLE_RADIAL.*RADIAL"
    ):
        load_calibration(bad_dir, ["1/a.png"])


def test_fixed_off_center_calibration_survives_epolm_and_to_colmap(tmp_path):
    """Fixed ``f`` and off-center ``(cx, cy)`` survive warm start, LM, fine stage, and ``to_colmap``."""
    from epo import EPOLM, SolverConfig

    img_dir = tmp_path / "images" / "1"
    img_dir.mkdir(parents=True)
    w, h = 450, 300
    names = ["1/im0.png", "1/im1.png", "1/im2.png"]
    for i, name in enumerate(names):
        arr = np.full((h, w, 3), 40, np.uint8)
        arr[50:250, 70 + 16 * i : 220 + 16 * i] = 215
        arr[100:200, 120 + 16 * i : 260 + 16 * i] = 115
        Image.fromarray(arr).save(tmp_path / "images" / name)

    # Known fixed off-center principal point and focal length.
    f_fixed, cx_fixed, cy_fixed = 465.0, 263.0, 127.0
    entries = []
    depths = {}
    for name in names:
        entries.append((name, "PINHOLE", w, h, [420.0, 420.0, w / 2, h / 2]))
        depths[name[:-4]] = {
            "depth": torch.full((h, w), 5.0, dtype=torch.float32),
            "confidence": torch.full((h, w), 5.0, dtype=torch.float32),
        }
    start_dir = _write_colmap_model(tmp_path / "start", entries)
    torch.save(depths, tmp_path / "start" / "depths.pth")

    cam_ids = {str(i): val for i, val in enumerate([f_fixed] * 3, start=1)}
    cx_map = {str(i): cx_fixed for i in range(1, 4)}
    cy_map = {str(i): cy_fixed for i in range(1, 4)}
    epo = EPOLM(
        reconstruction_path=start_dir,
        images_path=str(tmp_path / "images"),
        depths_path=str(tmp_path / "start" / "depths.pth"),
        single_camera_per_folder=False,
        camera_model="SIMPLE_PINHOLE",
        f={"value": cam_ids, "optim": False},
        cx={"value": cx_map, "optim": False},
        cy={"value": cy_map, "optim": False},
        device="cpu",
        backend="torch",
        fuse_reduction=False,
        use_amp=False,
        warm_start_steps=2,
        min_points=1,
        max_edges_points=256,
        edge_gate=None,
        edge_boost=None,
    )
    epo(
        SolverConfig(
            clamp_max=(10.0, 3.0),
            fine_edges={"sigma": 1.33, "kernel_size": 7},
            fine_size=640,
            anneal=1,
            restart_last=0,
            oriented=None,
            tangent=None,
            photometric=False,
            visible_only=True,
            carry_depth=True,
            max_num_iterations=2,
            max_coarse_iterations=2,
            max_total_iterations=6,
        )
    )
    out_dir = str(tmp_path / "sparse_epo")
    epo.to_colmap(out_dir, save_points=False)
    rec = pycolmap.Reconstruction(out_dir)
    assert len(rec.cameras) == 3
    for cam in rec.cameras.values():
        assert cam.model.name == "SIMPLE_PINHOLE"
        np.testing.assert_allclose(
            cam.params, [f_fixed, cx_fixed, cy_fixed], rtol=1e-4, atol=1e-3
        )
