"""``epo.wrapper.to_colmap``: reconstructions built from a model's arrays."""

import numpy as np
import pytest

from epo.wrapper import to_colmap

SIZE = np.array([64, 48])


def _cameras(n):
    """``n`` cameras looking down +z from slightly different places."""
    ext = np.stack(
        [np.hstack([np.eye(3), [[0.1 * i], [0.0], [0.0]]]) for i in range(n)]
    )
    K = np.stack(
        [np.array([[50.0 + i, 0, 32], [0, 52.0 + i, 24], [0, 0, 1]]) for i in range(n)]
    )
    return ext, K


def test_camera_params():
    K = np.array([[50.0, 0, 30], [0, 54.0, 20], [0, 0, 1]])
    assert to_colmap.camera_params(K, "PINHOLE").tolist() == [50, 54, 30, 20]
    assert to_colmap.camera_params(K, "SIMPLE_PINHOLE").tolist() == [52, 30, 20]
    with pytest.raises(ValueError):
        to_colmap.camera_params(K, "OPENCV")


def test_without_tracks_assigns_each_point_to_its_image():
    ext, K = _cameras(3)
    xyz = np.array([[0, 0, 2.0], [1, 0, 3.0], [0, 1, 4.0], [1, 1, 5.0]])
    # x, y, image index; the last point's index is not an image's
    xyf = np.array([[1, 2, 2], [3, 4, 0], [5, 6, 2], [7, 8, 9]], dtype=float)
    rgb = np.arange(12, dtype=np.uint8).reshape(4, 3)
    rec = to_colmap.build_without_tracks(
        xyz, xyf, rgb, ext, K, SIZE, camera_type="PINHOLE"
    )
    assert sorted(rec.images) == [1, 2, 3] and rec.image(1).name == "image_1"
    assert sorted(rec.points3D) == [1, 2, 3, 4]
    assert rec.points3D[2].color.tolist() == [3, 4, 5]
    assert [p.point3D_id for p in rec.image(3).points2D] == [1, 3]  # point order
    assert rec.image(2).num_points2D() == 0
    assert np.allclose(rec.image(1).points2D[0].xy, [3, 4])


def test_shared_camera_is_the_first_images():
    ext, K = _cameras(3)
    empty = np.zeros((0, 3))
    rec = to_colmap.build_without_tracks(
        empty, empty, empty, ext, K, SIZE, shared_camera=True
    )
    assert list(rec.cameras) == [1]
    assert {rec.image(i).camera_id for i in rec.images} == {1}
    assert rec.cameras[1].params.tolist() == [51.0, 32.0, 24.0]


def test_with_tracks_keeps_tracks_seen_twice_and_links_observations():
    ext, K = _cameras(3)
    xyz = np.array([[0, 0, 2.0], [0.2, 0, 3.0], [0, 0.2, 4.0]])
    tracks = np.zeros((3, 3, 2))
    masks = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 1]], dtype=bool)  # track 2 seen once
    names = ["a/0.jpg", "b/1.jpg", "a/2.jpg"]
    rec, kept = to_colmap.build_with_tracks(
        xyz, ext, K, tracks, SIZE, masks=masks, shared_camera=True, image_names=names
    )
    assert kept.tolist() == [True, True, False]
    assert sorted(rec.points3D) == [1, 2]
    assert rec.image(3).name == "a/2.jpg"
    assert [rec.image(i).camera_id for i in (1, 2, 3)] == [1, 2, 1]  # one per folder
    track = sorted((e.image_id, e.point2D_idx) for e in rec.points3D[2].track.elements)
    assert track == [(1, 1), (3, 0)]


def test_reprojection_filter_drops_points_behind_the_camera():
    ext, K = _cameras(2)
    xyz = np.array([[0, 0, 2.0], [0, 0, -2.0]])
    cam = xyz @ ext[:, :3, :3].transpose(0, 2, 1) + ext[:, None, :3, 3]
    tracks = (cam / cam[..., 2:]) @ K.transpose(0, 2, 1)
    _, kept = to_colmap.build_with_tracks(
        xyz, ext, K, tracks[..., :2], SIZE, max_reproj_error=1.0
    )
    assert kept.tolist() == [True, False]
