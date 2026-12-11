"""Build ``pycolmap.Reconstruction`` objects from a 3D foundation model's arrays.

Two builders, both with 1-based ids (image ``i`` of the batch is image ``i + 1``,
and so is its camera unless cameras are shared):

- :func:`build_without_tracks`: posed images and a point cloud whose points are
  each seen by one image (``points_xyf``). This is what every wrapper exports;
  the points go in through COLMAP's binary format, written with numpy, since one
  pycolmap call per point takes minutes at tens of millions of points.
- :func:`build_with_tracks`: posed images and points observed along 2D tracks,
  for bundle adjustment.
"""

import os
import tempfile

import numpy as np
import pycolmap


def camera_params(K: np.ndarray, model: str) -> np.ndarray:
    """COLMAP's parameter vector of the 3x3 intrinsic matrix ``K`` for ``model``.

    ``SIMPLE_PINHOLE`` takes the mean of the two focal lengths.
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if model == "PINHOLE":
        return np.array([fx, fy, cx, cy])
    if model == "SIMPLE_PINHOLE":
        return np.array([(fx + fy) / 2, cx, cy])
    raise ValueError(
        f"camera model {model!r} is not supported (PINHOLE, SIMPLE_PINHOLE)"
    )


def _camera(camera_id: int, model: str, image_size, params) -> pycolmap.Camera:
    """A camera of size ``image_size`` (width, height)."""
    width, height = int(image_size[0]), int(image_size[1])
    return pycolmap.Camera(
        camera_id=camera_id, model=model, width=width, height=height, params=params
    )


def _add_image(rec, image_id: int, name: str, camera_id: int, extrinsic, points2D=None):
    """Register image ``image_id`` at the world-to-camera pose ``extrinsic`` (3x4)."""
    pose = pycolmap.Rigid3d(pycolmap.Rotation3d(extrinsic[:3, :3]), extrinsic[:3, 3])
    image = pycolmap.Image(image_id=image_id, name=name, camera_id=camera_id)
    if points2D is not None:
        image.points2D = points2D
    rec.add_image_with_trivial_frame(image, pose)


def _posed_images(extrinsics, intrinsics, image_size, shared_camera, model):
    """A reconstruction with every image posed and no points.

    One camera per image, or with ``shared_camera`` the first image's camera for all.
    """
    rec = pycolmap.Reconstruction()
    for i, extrinsic in enumerate(extrinsics):
        if i == 0 or not shared_camera:
            params = camera_params(intrinsics[i], model)
            rec.add_camera_with_trivial_rig(_camera(i + 1, model, image_size, params))
        camera_id = 1 if shared_camera else i + 1
        _add_image(rec, i + 1, f"image_{i + 1}", camera_id, extrinsic)
    return rec


def build_without_tracks(
    points3d: np.ndarray,
    points_xyf: np.ndarray,
    points_rgb: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    image_size: np.ndarray,
    shared_camera: bool = False,
    camera_type: str = "SIMPLE_PINHOLE",
) -> pycolmap.Reconstruction:
    """Posed images ``image_1``, ... and a point cloud without tracks.

    Args:
        points3d: ``(P, 3)`` world points; point ``p`` gets id ``p + 1``.
        points_xyf: ``(P, 3)`` the pixel ``(x, y)`` of each point and the index
            of the image it comes from; a point whose index is not an image's
            has no 2D point.
        points_rgb: ``(P, 3)`` uint8 colours.
        extrinsics: ``(N, 3, 4)`` world-to-camera poses.
        intrinsics: ``(N, 3, 3)`` intrinsic matrices.
        image_size: ``(width, height)`` shared by all images.
        shared_camera: One camera (the first image's) for all images.
        camera_type: ``"PINHOLE"`` or ``"SIMPLE_PINHOLE"``.

    Returns:
        The reconstruction. Its 3D points have empty tracks and error -1; an
        image's 2D points are its points in point order.
    """
    rec = _posed_images(extrinsics, intrinsics, image_size, shared_camera, camera_type)
    if len(points3d) == 0:
        return rec
    with_points = _write_points(rec, points3d, points_xyf, points_rgb)
    if with_points is not None:
        return with_points
    cameras = (extrinsics, intrinsics, image_size, shared_camera, camera_type)
    return _points_one_by_one(points3d, points_xyf, points_rgb, *cameras)


# COLMAP's binary layouts. An images.bin record starts with image_id (uint32),
# qvec (4 x f8), tvec (3 x f8) and camera_id (uint32), then the zero-terminated
# name and the number of 2D points (uint64).
_RECORD_HEAD = 4 + 4 * 8 + 3 * 8 + 4
_POINT2D = np.dtype([("x", "<f8"), ("y", "<f8"), ("point3D_id", "<u8")])
_POINT3D = np.dtype(
    [
        ("point3D_id", "<u8"),
        ("xyz", "<f8", (3,)),
        ("rgb", "u1", (3,)),
        ("error", "<f8"),
        ("track_length", "<u8"),
    ]
)


def _observations(points_xyf, n_images):
    """The 2D points grouped by image: ``(records, start of each image's slice)``."""
    image_of = points_xyf[:, 2].astype(np.int64)
    seen = np.flatnonzero((image_of >= 0) & (image_of < n_images))
    # a stable sort keeps point order inside an image; int16 keys sort by radix
    keys = image_of[seen].astype(np.int16 if n_images < 2**15 else np.int64)
    order = seen[np.argsort(keys, kind="stable")]
    records = np.empty(len(order), dtype=_POINT2D)
    records["x"], records["y"] = points_xyf[order, 0], points_xyf[order, 1]
    records["point3D_id"] = order + 1
    bounds = np.concatenate(
        [[0], np.cumsum(np.bincount(image_of[seen], minlength=n_images))]
    )
    return records, bounds


def _write_points(rec, points3d, points_xyf, points_rgb):
    """``rec`` with the points, written as COLMAP binary files and read back.

    ``None`` if ``rec``'s images.bin is not laid out as expected.
    """
    records, bounds = _observations(points_xyf, rec.num_images())
    points = np.empty(len(points3d), dtype=_POINT3D)
    points["point3D_id"] = np.arange(1, len(points3d) + 1)
    points["xyz"], points["rgb"] = points3d, points_rgb
    points["error"], points["track_length"] = -1.0, 0
    size = records.nbytes + points.nbytes + (1 << 26)
    with tempfile.TemporaryDirectory(dir=_scratch_dir(size)) as folder:
        rec.write(folder)
        images_bin = os.path.join(folder, "images.bin")
        with open(images_bin, "rb") as f:
            raw = f.read()
        chunks, at = [raw[:8]], 8
        for _ in range(int(np.frombuffer(raw, "<u8", 1, 0)[0])):
            image_id = int(np.frombuffer(raw, "<u4", 1, at)[0])
            name = rec.image(image_id).name.encode() + b"\0"
            end = at + _RECORD_HEAD + len(name)
            if raw[at + _RECORD_HEAD : end] != name or raw[end : end + 8] != bytes(8):
                return None
            lo, hi = bounds[image_id - 1], bounds[image_id]
            chunks += [
                raw[at:end],
                np.uint64(hi - lo).tobytes(),
                memoryview(records[lo:hi]),
            ]
            at = end + 8
        with open(images_bin, "wb") as f:
            f.writelines(chunks)
        with open(os.path.join(folder, "points3D.bin"), "wb") as f:
            f.write(np.uint64(len(points)).tobytes())
            f.write(memoryview(points))
        return pycolmap.Reconstruction(folder)


def _scratch_dir(size: int):
    """``/dev/shm`` when it has room for twice ``size`` bytes, else the default."""
    shm = "/dev/shm"
    if not os.path.isdir(shm):
        return None
    stat = os.statvfs(shm)
    return shm if stat.f_bavail * stat.f_frsize > 2 * size else None


def _points_one_by_one(points3d, points_xyf, points_rgb, extrinsics, intrinsics,
                       image_size, shared_camera, model):  # fmt: skip
    """:func:`build_without_tracks` through pycolmap, one point at a time."""
    rec = pycolmap.Reconstruction()
    for xyz, rgb in zip(points3d, points_rgb, strict=True):
        rec.add_point3D(xyz, pycolmap.Track(), rgb)
    records, bounds = _observations(points_xyf, len(extrinsics))
    for i, extrinsic in enumerate(extrinsics):
        if i == 0 or not shared_camera:
            params = camera_params(intrinsics[i], model)
            rec.add_camera_with_trivial_rig(_camera(i + 1, model, image_size, params))
        points2D = [
            pycolmap.Point2D(np.array([r["x"], r["y"]]), int(r["point3D_id"]))
            for r in records[bounds[i] : bounds[i + 1]]
        ]
        camera_id = 1 if shared_camera else i + 1
        _add_image(rec, i + 1, f"image_{i + 1}", camera_id, extrinsic, points2D)
    return rec


def build_with_tracks(
    points3d: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    tracks: np.ndarray,
    image_size: np.ndarray,
    masks: np.ndarray | None = None,
    max_reproj_error: float | None = None,
    shared_camera: bool = False,
    camera_type: str = "SIMPLE_PINHOLE",
    points_rgb: np.ndarray | None = None,
    image_names: list | None = None,
):
    """Posed images and the points of the tracks two or more images keep.

    Args:
        points3d: ``(P, 3)`` the world point of each track.
        extrinsics: ``(N, 3, 4)`` world-to-camera poses.
        intrinsics: ``(N, 3, 3)`` intrinsic matrices.
        tracks: ``(N, P, 2)`` each track's pixel in each image.
        image_size: ``(width, height)`` shared by all images.
        masks: ``(N, P)`` which observations to keep.
        max_reproj_error: Keep only observations whose point projects within
            this many pixels of the track, in front of the camera.
        shared_camera: One camera per image folder (the first component of
            ``image_names``; all images without names), with the mean of its
            images' parameters.
        camera_type: ``"PINHOLE"`` or ``"SIMPLE_PINHOLE"``.
        points_rgb: ``(P, 3)`` colours (black if ``None``).
        image_names: The images' names (``image_1``, ... if ``None``).

    Returns:
        ``(reconstruction, kept)``: ``kept`` (``(P,)`` bool) marks the tracks
        that became 3D points, ids ``1..`` in track order.
    """
    n_images, n_tracks = tracks.shape[:2]
    if len(extrinsics) != n_images or len(intrinsics) != n_images:
        raise ValueError("one pose and one intrinsic matrix per image")
    if len(points3d) != n_tracks:
        raise ValueError("one 3D point per track")
    keep = masks
    if max_reproj_error is not None:
        close = _reprojection_inliers(
            points3d, extrinsics, intrinsics, tracks, max_reproj_error
        )
        keep = close if keep is None else keep & close
    if keep is None:
        raise ValueError("give masks, max_reproj_error or both")
    kept = keep.sum(0) >= 2
    tracks_kept = np.flatnonzero(kept)

    rec = pycolmap.Reconstruction()
    point_id = {}
    for t in tracks_kept:
        rgb = points_rgb[t] if points_rgb is not None else np.zeros(3)
        point_id[t] = rec.add_point3D(points3d[t], pycolmap.Track(), rgb)

    camera_of = _add_cameras(
        rec, intrinsics, image_size, shared_camera, camera_type, image_names
    )
    for i in range(n_images):
        seen = tracks_kept[keep[i, tracks_kept]]
        for k, t in enumerate(seen):
            rec.points3D[point_id[t]].track.add_element(i + 1, k)
        points2D = [pycolmap.Point2D(tracks[i, t], point_id[t]) for t in seen]
        name = image_names[i] if image_names is not None else f"image_{i + 1}"
        _add_image(rec, i + 1, name, camera_of[i], extrinsics[i], points2D)
    return rec, kept


def _reprojection_inliers(points3d, extrinsics, intrinsics, tracks, max_error):
    """``(N, P)`` mask: the point is in front of the camera and within ``max_error``.

    ``max_error`` is in pixels, between the projected point and its track.
    """
    cam = (
        points3d @ extrinsics[:, :3, :3].transpose(0, 2, 1) + extrinsics[:, None, :3, 3]
    )
    depth = cam[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        pixel = (cam / depth[..., None]) @ intrinsics.transpose(0, 2, 1)
    error = np.linalg.norm(pixel[..., :2] - tracks, axis=-1)
    return (depth > 0) & (error < max_error)


def _add_cameras(rec, intrinsics, image_size, shared, model, image_names):
    """Register the cameras; returns each image's camera id."""
    n = len(intrinsics)
    if not shared:
        for i in range(n):
            params = camera_params(intrinsics[i], model)
            rec.add_camera_with_trivial_rig(_camera(i + 1, model, image_size, params))
        return [i + 1 for i in range(n)]
    groups = {}
    for i in range(n):
        name = image_names[i] if image_names is not None else ""
        groups.setdefault(name.split("/")[0] if "/" in name else "", []).append(i)
    camera_of = [0] * n
    for camera_id, members in enumerate(groups.values(), start=1):
        params = np.mean([camera_params(intrinsics[i], model) for i in members], axis=0)
        rec.add_camera_with_trivial_rig(_camera(camera_id, model, image_size, params))
        for i in members:
            camera_of[i] = camera_id
    return camera_of
