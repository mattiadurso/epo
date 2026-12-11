"""Relocalization: the gauge, the retrieval walk and the frame loader.

CPU-only. Run with ``python -m pytest tests/test_reloc.py`` or directly.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pycolmap
import pytest
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from epo.reloc.gauge import (  # noqa: E402
    DegenerateGauge,
    from_world,
    ransac_gauge,
    to_world,
)
from epo.reloc.retrieval import Retrieval  # noqa: E402
from epo.reloc.scene import (  # noqa: E402
    frame_focal,
    frame_principal,
    frame_size,
    load_frame,
    read_colmap,
)
from epo_vreloc import export  # noqa: E402


def cameras(n, seed=0):
    """``n`` random world-to-camera matrices ``(n, 4, 4)``."""
    rng = np.random.default_rng(seed)
    w2c = np.tile(np.eye(4), (n, 1, 1))
    w2c[:, :3, :3] = Rotation.random(n, random_state=seed).as_matrix()
    w2c[:, :3, 3] = rng.normal(size=(n, 3))
    return w2c


def moved(w2c, s, R, t):
    """The cameras ``w2c`` seen from a frame with ``X_old = s R X_new + t``."""
    return from_world(w2c, (s, R, t))


def test_gauge_recovers_a_known_similarity():
    known = cameras(8)
    R0, t0 = Rotation.random(random_state=5).as_matrix(), np.array([1.0, -2.0, 0.5])
    (s, R, t), inliers = ransac_gauge(moved(known, 2.0, R0, t0), known)
    assert inliers.all()
    assert abs(s - 2.0) < 1e-9
    assert np.abs(R - R0).max() < 1e-9
    assert np.abs(t - t0).max() < 1e-9


def test_gauge_rejects_a_misplaced_camera():
    """One camera placed elsewhere by the network is not an inlier, and the
    fit on the others is the true similarity."""
    known = cameras(10, seed=1)
    R0, t0 = Rotation.random(random_state=6).as_matrix(), np.array([0.3, 0.1, -1.0])
    predicted = moved(known, 0.5, R0, t0)
    predicted[4, :3, 3] += 5.0
    (s, R, _), inliers = ransac_gauge(predicted, known)
    assert inliers.tolist() == [i != 4 for i in range(10)]
    assert abs(s - 0.5) < 1e-9
    assert np.abs(R - R0).max() < 1e-9


def test_gauge_refuses_a_negative_scale():
    """Centres mirrored through the origin fit only with a negative scale."""
    known = cameras(5, seed=2)
    predicted = known[:, :3].copy()
    predicted[:, :, 3] *= -1.0
    try:
        ransac_gauge(predicted, known)
    except DegenerateGauge:
        return
    raise AssertionError("a mirrored map was accepted")


def test_world_round_trip():
    w2c = cameras(6, seed=3)[:, :3]
    sim = (1.7, Rotation.random(random_state=7).as_matrix(), np.array([2.0, 0.0, 1.0]))
    assert np.abs(from_world(to_world(w2c, sim), sim) - w2c).max() < 1e-12


def turned(degrees):
    """World-to-camera matrices turned about one axis by ``degrees``."""
    w2c = np.tile(np.eye(4), (len(degrees), 1, 1))
    w2c[:, :3, :3] = Rotation.from_euler("y", degrees, degrees=True).as_matrix()
    return w2c


def test_walk_skips_images_that_look_the_same_way():
    """Images 0, 1, 2 are within 3 degrees of each other: only the most
    similar of them enters the local map."""
    retrieval = Retrieval(torch.eye(5), turned([0.0, 1.0, 2.0, 10.0, 20.0]))
    query = torch.tensor([0.9, 1.0, 0.8, 0.5, 0.1])
    assert retrieval.top(query, 3).tolist() == [1, 3, 4]


def test_walk_fills_with_the_best_skipped_images():
    retrieval = Retrieval(torch.eye(4), turned([0.0, 1.0, 2.0, 10.0]))
    query = torch.tensor([0.9, 1.0, 0.8, 0.5])
    assert retrieval.top(query, 3).tolist() == [1, 3, 0]


def test_refill_keeps_the_inliers_and_never_takes_a_dropped_image():
    retrieval = Retrieval(torch.eye(6), turned([0.0, 10.0, 20.0, 30.0, 40.0, 50.0]))
    query = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])
    assert retrieval.top(query, 3).tolist() == [0, 1, 2]
    again = retrieval.refill(query, torch.tensor([0, 2]), torch.tensor([1]), 3)
    assert again.tolist() == [0, 2, 3]


def posed(degrees, centres):
    """World-to-camera matrices turned by ``degrees`` about one axis, standing
    at ``centres`` on another."""
    w2c = turned(degrees)
    c = np.zeros((len(centres), 3))
    c[:, 0] = centres
    w2c[:, :3, 3] = -np.einsum("nij,nj->ni", w2c[:, :3, :3], c)
    return w2c


def test_compact_map_keeps_the_images_near_the_best_one():
    """The map's step is 1 m. Image 2 stands within two steps of image 0 and
    is skipped; of 0, 1 and 3, the two nearest to image 0 are kept."""
    retrieval = Retrieval(torch.eye(4), posed([0, 10, 20, 30], [0, 10, 1, 2]))
    assert abs(retrieval.step - 1.0) < 1e-12
    query = torch.tensor([1.0, 0.9, 0.8, 0.7])
    assert retrieval.compact(query, 2).tolist() == [0, 3]
    # Too few images stand apart: the most similar one left tops the map up.
    assert retrieval.compact(query, 4).tolist() == [0, 1, 2, 3]


def test_frames_share_one_size_and_keep_their_orientation(tmp_path):
    """A 4:3 and a 16:9 image: the scene takes the squarer aspect at the 416
    budget, the wide image is cropped on its long side, a portrait one stays
    portrait."""
    sizes = {"a.png": (640, 480), "b.png": (1280, 720), "c.png": (480, 640)}
    paths = []
    for name, size in sizes.items():
        paths.append(str(tmp_path / name))
        Image.new("RGB", size, (200, 200, 200)).save(paths[-1])
    size = frame_size(paths)
    assert size == (480, 368)
    frame, file_size = load_frame(paths[1], size)
    assert tuple(frame.shape) == (3, 368, 480) and file_size == (1280, 720)
    assert tuple(load_frame(paths[2], size)[0].shape) == (3, 480, 368)
    # The short side is not cropped: its scale is the focal's.
    assert abs(frame_focal(1000.0, file_size, size) - 1000.0 * 368 / 720) < 1e-9


def test_principal_point_follows_the_crop():
    """A 640 x 480 image cropped to 626 x 480 and resized to 480 x 368: the
    centre stays the centre, an offset scales with the resize."""
    assert frame_principal((320.0, 240.0), (640, 480), (480, 368)) == (240.0, 184.0)
    cx, cy = frame_principal((330.0, 250.0), (640, 480), (480, 368))
    assert abs(cx - 240.0 - 10.0 * 480 / 626) < 1e-9
    assert abs(cy - 184.0 - 10.0 * 368 / 480) < 1e-9
    # A portrait image: the frame is portrait too.
    assert frame_principal((240.0, 320.0), (480, 640), (480, 368)) == (184.0, 240.0)


def test_a_dark_frame_is_lifted(tmp_path):
    path = str(tmp_path / "dark.png")
    Image.new("RGB", (64, 64), (26, 26, 26)).save(path)
    frame, _ = load_frame(path, (64, 64))
    assert abs(float(frame.mean()) - 0.35) < 1e-3
    bright = str(tmp_path / "bright.png")
    Image.new("RGB", (64, 64), (128, 128, 128)).save(bright)
    assert abs(float(load_frame(bright, (64, 64))[0].mean()) - 128 / 255) < 1e-6


def write_model(path, w2c):
    """A COLMAP model at ``path``: one pinhole camera per pose, images ``a/<i>.png``."""
    rec = pycolmap.Reconstruction()
    for i, pose in enumerate(w2c, start=1):
        camera = pycolmap.Camera(
            model="PINHOLE", width=640, height=480, params=[500, 510, 320, 240],
            camera_id=i,
        )  # fmt: skip
        rec.add_camera_with_trivial_rig(camera)
        image = pycolmap.Image(name=f"a/{i}.png", camera_id=i, image_id=i)
        rigid = pycolmap.Rigid3d(pycolmap.Rotation3d(pose[:3, :3]), pose[:3, 3])
        rec.add_image_with_trivial_frame(image, rigid)
    os.makedirs(path, exist_ok=True)
    rec.write(path)


def test_export_writes_the_solved_poses_and_leaves_out_a_failed_query(tmp_path):
    """The queries' model goes out with the solved poses; a query without a
    pose is not registered. The focal read is the camera's fx."""
    start, solved = cameras(3, seed=4), cameras(3, seed=5)
    write_model(str(tmp_path / "in"), start)
    queries = read_colmap(str(tmp_path / "in"), "images")
    assert queries.names == ["a/1.png", "a/2.png", "a/3.png"]
    assert queries.focal.tolist() == [500.0] * 3
    assert np.abs(queries.w2c - start).max() < 1e-9
    poses = [solved[0, :3], None, solved[2, :3]]
    export(str(tmp_path / "in"), queries, poses, str(tmp_path / "out"))
    out = read_colmap(str(tmp_path / "out"), "images")
    assert out.names == ["a/1.png", "a/3.png"]
    assert np.abs(out.w2c - solved[[0, 2]]).max() < 1e-9


def test_a_lens_the_frames_do_not_carry_is_said(tmp_path):
    """Relocalization reads a pinhole with one focal. A model with lens distortion (EPO-LM's own export is RADIAL)
    or two focals is read all the same, and now says what it leaves out; a pinhole with one focal says nothing.
    """
    import warnings

    def model(name, kind, params):
        rec = pycolmap.Reconstruction()
        camera = pycolmap.Camera(
            model=kind, width=640, height=480, params=params, camera_id=1
        )
        rec.add_camera_with_trivial_rig(camera)
        image = pycolmap.Image(name="a/1.png", camera_id=1, image_id=1)
        rec.add_image_with_trivial_frame(image, pycolmap.Rigid3d())
        os.makedirs(str(tmp_path / name))
        rec.write(str(tmp_path / name))
        return str(tmp_path / name)

    with pytest.warns(UserWarning, match="1 of 1 images.*lens distortion"):
        radial = read_colmap(
            model("radial", "RADIAL", [500, 320, 240, 0.05, -0.02]), "images"
        )
    assert radial.focal.tolist() == [500.0]
    with pytest.warns(UserWarning, match="two focal lengths"):
        read_colmap(model("two", "PINHOLE", [500, 510, 320, 240]), "images")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read_colmap(model("pinhole", "SIMPLE_PINHOLE", [500, 320, 240]), "images")
        read_colmap(model("straight", "RADIAL", [500, 320, 240, 0.0, 0.0]), "images")


def test_export_of_a_rig_of_two_cameras_keeps_each_images_pose(tmp_path):
    """A query model with a multi-camera rig (two images of one frame): each image is solved by itself, and its
    pose is its camera's, not its rig's. Written as the frame's pose, the second image's overwrote the first's and
    both were then moved by their place in the rig."""
    rec = pycolmap.Reconstruction()
    rig = pycolmap.Rig()
    rig.rig_id = 1
    for i in (1, 2):
        params = [500, 500, 320, 240]
        rec.add_camera(
            pycolmap.Camera(
                model="PINHOLE", width=640, height=480, params=params, camera_id=i
            )
        )
    rig.add_ref_sensor(rec.cameras[1].sensor_id)
    side = pycolmap.Rigid3d(
        pycolmap.Rotation3d(Rotation.from_euler("y", 90, degrees=True).as_matrix()),
        [0.2, 0, 0],
    )
    rig.add_sensor(rec.cameras[2].sensor_id, side)
    rec.add_rig(rig)
    frame = pycolmap.Frame()
    frame.frame_id, frame.rig_id = 1, 1
    frame.rig_from_world = pycolmap.Rigid3d()
    for i in (1, 2):
        frame.add_data_id(pycolmap.data_t(rec.cameras[i].sensor_id, i))
    rec.add_frame(frame)
    for i in (1, 2):
        rec.add_image(
            pycolmap.Image(image_id=i, name=f"a/{i}.png", camera_id=i, frame_id=1)
        )
    os.makedirs(str(tmp_path / "in"))
    rec.write(str(tmp_path / "in"))
    queries = read_colmap(str(tmp_path / "in"), "images")
    solved = cameras(2, seed=7)
    export(
        str(tmp_path / "in"),
        queries,
        [solved[0, :3], solved[1, :3]],
        str(tmp_path / "out"),
    )
    out = read_colmap(str(tmp_path / "out"), "images")
    assert out.names == ["a/1.png", "a/2.png"]
    assert np.abs(out.w2c - solved).max() < 1e-9


def test_a_retrieval_file_of_another_descriptor_or_without_an_image_is_refused(
    tmp_path,
):
    """A retrieval file that exists is read whatever ``--descriptor`` says, and an image it does not hold was a
    bare KeyError: both are said, with what to do. A file without the descriptor's name (one made elsewhere) is read.
    """
    from epo.reloc.retrieval import load_descriptors
    from epo.reloc.scene import Images

    none = np.zeros(0)
    maps = Images(["a/1.png", "a/2.png"], "images", none, none, none)
    queries = Images(["q/1.png"], "images", none, none, none)
    path = str(tmp_path / "retrieval.pth")
    data = {"descriptor": "megaloc", "map_names": ["a/2.png", "a/1.png"], "map": torch.eye(2),
            "query_names": ["q/1.png"], "query": torch.ones(1, 2)}  # fmt: skip
    torch.save(data, path)
    rows = load_descriptors(path, "megaloc", None, maps, queries)
    assert rows["map"].tolist() == [[0.0, 1.0], [1.0, 0.0]]  # in the images' order
    with pytest.raises(ValueError, match="holds megaloc descriptors.*dino"):
        load_descriptors(path, "dino", None, maps, queries)
    more = Images(["q/1.png", "q/new.png"], "images", none, none, none)
    with pytest.raises(ValueError, match="1 of the 2 query images.*q/new.png"):
        load_descriptors(path, "megaloc", None, maps, more)
    del data["descriptor"]
    torch.save(data, path)
    assert load_descriptors(path, "dino", None, maps, queries)["query"].tolist() == [
        [1.0, 1.0]
    ]


def scene_with_bad_queries(tmp_path):
    """A landscape map of two images; queries: a good one, a broken file, a portrait one."""
    from epo.reloc.scene import Images

    sizes = {"m1.png": (640, 480), "m2.png": (640, 480), "q1.png": (640, 480), "q3.png": (480, 640)}  # fmt: skip
    for name, size in sizes.items():
        Image.new("RGB", size).save(str(tmp_path / name))
    (tmp_path / "q2.png").write_bytes(b"not an image")
    none = np.zeros(0)
    maps = Images(["m1.png", "m2.png"], str(tmp_path), none, none, none)
    return maps, Images(["q1.png", "q2.png", "q3.png"], str(tmp_path), none, none, none)


def test_a_query_that_cannot_be_read_does_not_stop_the_run_before_it_starts(
    tmp_path, monkeypatch
):
    """The scene's frame size opened every query's file, and the retrieval stacked every query's frame: one broken
    file, or (with DINO descriptors) one portrait query of a landscape map, ended the run before the first solve,
    where the solve itself leaves that query without a pose. Such a query gets a descriptor of zeros.
    """
    import gc

    from epo.reloc import relocalizer, retrieval

    maps, queries = scene_with_bad_queries(tmp_path)
    asked = []

    def descriptors(paths, *args):
        asked.append([os.path.basename(p) for p in paths])
        return torch.ones(len(paths), 4)

    monkeypatch.setattr(retrieval, "megaloc_descriptors", descriptors)
    network = SimpleNamespace(device="cpu", model=SimpleNamespace(aggregator=None))
    rows = retrieval.load_descriptors(
        str(tmp_path / "r.pth"), "megaloc", network, maps, queries
    )
    assert asked == [["m1.png", "m2.png"], ["q1.png"]]
    assert rows["query"].tolist() == [[1.0] * 4, [0.0] * 4, [0.0] * 4]
    monkeypatch.setattr(relocalizer, "encode_map", lambda *args: None)
    monkeypatch.setattr(relocalizer, "Retrieval", lambda *args: None)
    try:
        reloc = relocalizer.Relocalizer(None, maps, queries, rows)
    finally:
        gc.unfreeze()
    assert reloc.size == (480, 368)


def test_a_map_image_that_cannot_be_read_is_an_error(tmp_path, monkeypatch):
    from epo.reloc import retrieval

    maps, queries = scene_with_bad_queries(tmp_path)
    (tmp_path / "m2.png").write_bytes(b"not an image")
    network = SimpleNamespace(device="cpu", model=SimpleNamespace(aggregator=None))
    with pytest.raises(OSError):
        retrieval.load_descriptors(
            str(tmp_path / "r.pth"), "megaloc", network, maps, queries
        )


def test_a_map_of_both_orientations_is_refused_before_it_is_encoded(tmp_path):
    """Landscape and portrait frames do not stack: said at the start, with the counts, not as a stack error."""
    from epo.reloc.relocalizer import Relocalizer
    from epo.reloc.scene import Images

    for name, size in {
        "a.png": (640, 480),
        "b.png": (640, 480),
        "c.png": (480, 640),
    }.items():
        Image.new("RGB", size).save(str(tmp_path / name))
    none = np.zeros(0)
    images = Images(["a.png", "b.png", "c.png"], str(tmp_path), none, none, none)
    queries = Images([], str(tmp_path), none, none, none)
    with pytest.raises(ValueError, match="2 landscape and 1 portrait"):
        Relocalizer(None, images, queries, {})


def test_near_square_images_of_both_orientations_are_one_map(tmp_path, monkeypatch):
    """Images within 3 % of square get square frames (416 x 416), which stack whichever side is the longer."""
    import gc

    from epo.reloc import relocalizer
    from epo.reloc.scene import Images

    for name, size in {"a.png": (640, 630), "b.png": (630, 640)}.items():
        Image.new("RGB", size).save(str(tmp_path / name))
    none = np.zeros(0)
    images = Images(["a.png", "b.png"], str(tmp_path), none, none, none)
    monkeypatch.setattr(relocalizer, "encode_map", lambda *args: None)
    monkeypatch.setattr(relocalizer, "Retrieval", lambda *args: None)
    try:
        reloc = relocalizer.Relocalizer(
            None,
            images,
            Images([], str(tmp_path), none, none, none),
            dict(map=0, query=0),
        )
    finally:
        gc.unfreeze()
    assert reloc.size == (416, 416)


def solver_on_a_landscape_map(tmp_path, query, size):
    """A Relocalizer with a map of four 480 x 368 frames and one query file, without a network."""
    from epo.reloc import relocalizer
    from epo.reloc.scene import Images

    if size is None:
        (tmp_path / query).write_bytes(b"not an image")
    else:
        Image.new("RGB", size).save(str(tmp_path / query))
    reloc = object.__new__(relocalizer.Relocalizer)
    centre = np.array([[320.0, 240.0]])
    reloc.queries = Images(
        [query], str(tmp_path), np.array([500.0]), centre, np.zeros(0)
    )
    reloc.size = (480, 368)
    reloc.encoding = SimpleNamespace(
        frames=torch.zeros(4, 3, 368, 480, dtype=torch.uint8),
        focal=np.full(4, 400.0),
        principal=np.tile([240.0, 184.0], (4, 1)),
    )
    return reloc


@pytest.mark.parametrize("size", [None, (480, 640)])
def test_a_query_that_cannot_be_read_or_stacked_has_no_pose(tmp_path, size):
    """A broken file, or a portrait query of a landscape map (its frame does not stack with the map's), costs that
    query its pose and no other: the network is not run on it."""
    reloc = solver_on_a_landscape_map(tmp_path, "q.png", size)
    reloc._predict = None  # not to be called
    out = reloc._solve(0, [3, 1, 2])
    assert out.pose is None and not out.refined and out.pairs == 0
    assert (
        out.inliers.tolist() == [True] * 3
    )  # nothing for the gauge's refill to replace


def test_a_failure_of_the_forward_is_not_a_query_without_a_pose(tmp_path):
    """Out of memory on a readable query is the run's failure: taken for a query that has no pose, it was saved as
    done, never tried again, and scored as a miss."""
    reloc = solver_on_a_landscape_map(tmp_path, "q.png", (640, 480))

    def predict(frame, top):
        assert frame.shape == (3, 368, 480)
        raise torch.OutOfMemoryError("CUDA out of memory")

    reloc._predict = predict
    with pytest.raises(torch.OutOfMemoryError):
        reloc._solve(0, [3, 1, 2])


def test_the_queries_solved_before_a_failure_are_exported(tmp_path, monkeypatch):
    """Poses are written when the run ends, also when it ends in an error at a later query."""
    import epo_vreloc

    solved = cameras(3, seed=5)
    write_model(str(tmp_path / "in"), cameras(3, seed=4))

    class Stub:
        def __init__(self, *args):
            pass

        def localize(self, query):
            if query == 2:
                raise RuntimeError(
                    "CUDA error: an illegal memory access was encountered"
                )
            return SimpleNamespace(pose=solved[query, :3])

    monkeypatch.setattr(epo_vreloc, "Relocalizer", Stub)
    monkeypatch.setattr(epo_vreloc, "load_network", lambda cuda_id: None)
    monkeypatch.setattr(epo_vreloc, "load_descriptors", lambda *args: None)
    args = ["--map_images", "images", "--map_path", str(tmp_path / "in"), "--query_images", "images",
            "--query_path", str(tmp_path / "in"), "--output_path", str(tmp_path / "out")]  # fmt: skip
    monkeypatch.setattr(sys, "argv", ["epo_vreloc.py", *args])
    with pytest.raises(RuntimeError, match="CUDA error"):
        epo_vreloc.main()
    out = read_colmap(str(tmp_path / "out" / "sparse_epo"), "images")
    assert out.names == ["a/1.png", "a/2.png"]
    assert np.abs(out.w2c - solved[:2]).max() < 1e-9


if __name__ == "__main__":
    import pathlib
    import tempfile

    test_gauge_recovers_a_known_similarity()
    test_gauge_rejects_a_misplaced_camera()
    test_gauge_refuses_a_negative_scale()
    test_world_round_trip()
    test_walk_skips_images_that_look_the_same_way()
    test_walk_fills_with_the_best_skipped_images()
    test_refill_keeps_the_inliers_and_never_takes_a_dropped_image()
    test_compact_map_keeps_the_images_near_the_best_one()
    test_principal_point_follows_the_crop()
    with tempfile.TemporaryDirectory() as folder:
        test_frames_share_one_size_and_keep_their_orientation(pathlib.Path(folder))
        test_a_dark_frame_is_lifted(pathlib.Path(folder))
        test_export_writes_the_solved_poses_and_leaves_out_a_failed_query(
            pathlib.Path(folder)
        )
    print("ok")


def test_the_gauges_centre_floor_is_the_callers_to_give(monkeypatch):
    """The bound on a map camera's centre has a floor of 0.5 map units: half a metre in a metric map, and more than
    the whole local map in one that is not (EPO's own exports), where only the rotation test was left. The floor
    reaches the gauge from ``Relocalizer`` now; 0.5 stays the default."""
    from epo.reloc import relocalizer, solve
    from epo.reloc.gauge import DegenerateGauge, ransac_gauge

    rng = np.random.default_rng(0)
    known = cameras(20, seed=1)
    known[:, :3, 3] *= 0.1  # a map in units of 10 m: its spread is about 0.1
    predicted = known[:, :3].copy()
    predicted[:2, :3, 3] += 0.05 * rng.normal(
        size=(2, 3)
    )  # two cameras half a spread off
    assert ransac_gauge(predicted, known)[1].all()  # the default floor: kept
    assert not ransac_gauge(predicted, known, floor_m=0.0)[1][:2].any()

    seen = {}

    def gauge(predicted, known, floor_m=0.5):
        seen["floor"] = floor_m
        raise DegenerateGauge

    monkeypatch.setattr(solve, "ransac_gauge", gauge)
    rel = object.__new__(relocalizer.Relocalizer)
    rel._frame = lambda query: (None, None)
    rel.map, rel.floor = SimpleNamespace(w2c=known), 0.05
    rel._cameras = lambda query, top, size: (None, None)
    rel._predict = lambda frame, top: (None, np.zeros((3, 3, 4)))
    assert rel._solve(0, [0, 1]).pose is None
    assert seen["floor"] == 0.05
