"""Large scenes (``epo.chunks.ChunkedSfM``): the ends of a run that must not lose it.

After every chunk is solved and merged, two steps used to fail on particular maps: the re-registration of suspect
cameras when no camera is sound, and the leave-out when it would leave nothing to export. No model and no GPU: a bare
``ChunkedSfM`` and stubs.
"""

import os
import sys
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import epo_offline  # noqa: E402
from epo import chunks  # noqa: E402

N = 6


def bare(tied_to_all=False):
    """A ``ChunkedSfM`` of ``N`` images that look alike and that the map's pair test ties to nothing (or to all)."""
    sfm = object.__new__(chunks.ChunkedSfM)
    sfm.keys = [f"0/{i}.jpg" for i in range(N)]
    sfm.index = {k: i for i, k in enumerate(sfm.keys)}
    sfm.desc = np.ones((N, 4)) / 2.0
    sfm.device, sfm.info, sfm.said = "cpu", {"times": {}}, []
    sfm.log = sfm.said.append
    sfm.viewgraph = lambda overlap=False: np.full((N, N), 1.0 if tied_to_all else 0.0)
    moved = []
    sfm.chunker = SimpleNamespace(
        wrapper=SimpleNamespace(model=SimpleNamespace(to=moved.append))
    )
    return sfm, moved


def test_no_sound_camera_ends_the_re_registration_without_a_pass():
    """A walk with little overlap: every camera is a suspect, so none can hold a pass to the map."""
    sfm, moved = bare()
    assert len(sfm.suspects()) == N
    rec = sfm.register()
    assert rec["suspects"] == N and rec["placed"] == 0 and rec["passes"] == 0
    assert moved[-1] == "cpu"
    assert any("sound" in line for line in sfm.said)


def test_the_leave_out_never_leaves_fewer_than_three_cameras():
    """And the cameras it found loose stay on record: with none left out, a caller that refuses a run in which more
    than half could not be placed had nothing to count, and the worst maps passed for the best.
    """
    sfm, _ = bare()
    assert sfm.leave_out() == [] and sfm.info["left_out"] == []
    assert any("left out" in line for line in sfm.said)
    assert sfm.info["not_tied"] == sfm.keys and sfm.summary()["not_tied"] == sfm.keys
    sfm, _ = bare(tied_to_all=True)
    assert sfm.leave_out() == [] and not sfm.said
    assert sfm.info["not_tied"] == [] and sfm.summary()["not_tied"] == []


def test_a_tour_that_averages_nothing_leaves_the_map_and_says_so():
    """Six images, fewer than a window needs: no window is solved, and the tour's record of how far the cameras
    turned had nothing to take a percentile of (IndexError)."""
    sfm, _ = bare(tied_to_all=True)
    sfm.round_capacity = 250
    sfm.poses = {k: np.eye(4) for k in sfm.keys}
    sfm.entries = {k: {"image": np.zeros((3, 240, 416))} for k in sfm.keys}
    before = dict(sfm.poses)
    rec = sfm.tour()
    assert rec["windows"] == 0 and rec["averaged"] == 0 and rec["turned"] == 0
    assert rec["rot_median"] == 0.0 and rec["rot_p95"] == 0.0
    assert sfm.poses == before


def _write_images(root, specs):
    """Write tiny RGB PNGs ``[(rel_key, (w, h)), ...]`` under ``root``."""
    paths, keys = [], []
    for key, size in specs:
        path = os.path.join(root, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.new("RGB", size).save(path)
        paths.append(path)
        keys.append(key)
    return paths, keys


def _ring_poses(n):
    """``n`` well-conditioned world-to-camera poses along a gentle arc."""
    poses = {}
    for i in range(n):
        angle = 0.05 * i
        c, s = np.cos(angle), np.sin(angle)
        T = np.eye(4)
        T[:3, :3] = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        T[:3, 3] = np.array([float(i), 0.2 * np.sin(i), 0.1 * i])
        poses[f"0/{i:02d}.png"] = T
    return poses


def _cluster_desc(n):
    """Unit descriptors splitting ``n`` images cleanly into two halves."""
    desc = np.zeros((n, 4), dtype=np.float32)
    half = n // 2
    for i in range(n):
        base = np.array([1.0, 0.0, 0.0, 0.0] if i < half else [0.0, 1.0, 0.0, 0.0])
        jitter = np.array([0.0, 0.0, 0.05 * (i + 1), 0.02 * (n - i)])
        v = base + jitter
        desc[i] = v / np.linalg.norm(v)
    return desc


def _synthetic_scene(tmp_path, n=8, size=(32, 24), scale_by_call=None):
    """Synthetic scene on disk + stub chunker returning valid ff_data."""
    img_dir = str(tmp_path / "images")
    work_dir = str(tmp_path / "work")
    paths, keys = _write_images(img_dir, [(f"0/{i:02d}.png", size) for i in range(n)])
    gt = _ring_poses(n)
    calls = []

    class Chunker:
        wrapper = SimpleNamespace(
            vggt_fixed_resolution=416,
            model=SimpleNamespace(to=lambda device: None),
        )

        def __call__(self, batch_paths, batch_keys):
            idx = len(calls)
            calls.append(list(batch_keys))
            s = scale_by_call(idx) if scale_by_call else 1.0 + 0.25 * idx
            h, w = size[1], size[0]
            K = torch.tensor(
                [[30.0, 0.0, w / 2.0], [0.0, 30.0, h / 2.0], [0.0, 0.0, 1.0]]
            )
            out = {}
            for k in batch_keys:
                T = gt[k].copy()
                T[:3, 3] *= s
                out[k] = {
                    "image": torch.zeros(3, h, w),
                    "depth": torch.full((h, w), 2.0 * s),
                    "pose": torch.from_numpy(T[:3, :4]).float(),
                    "intrinsic": K.clone(),
                    "scale": 1.0,
                }
            return out

    return img_dir, work_dir, paths, keys, gt, Chunker(), calls


def test_mixed_portrait_and_landscape_refused_before_model_load(tmp_path, monkeypatch):
    img_dir = str(tmp_path / "images")
    out_dir = str(tmp_path / "out")
    _write_images(img_dir, [("0/a.png", (40, 30)), ("0/b.png", (30, 40))])
    monkeypatch.setattr(
        sys, "argv", ["x.py", "--images_path", img_dir, "--output_path", out_dir]
    )
    started = []
    monkeypatch.setattr(epo_offline, "capacity", lambda *a: 1)  # the large path
    monkeypatch.setattr("epo.online.VGGTOmegaChunker", lambda **k: started.append(1))
    with pytest.raises(ValueError, match=r"40x30.*30x40|30x40.*40x30"):
        epo_offline.main()
    assert not started
    assert not os.path.exists(os.path.join(out_dir, "work"))


def test_mixed_aspect_ratios_refused_at_top_of_run_before_retrieval(
    tmp_path, monkeypatch
):
    img_dir = str(tmp_path / "images")
    paths, keys = _write_images(img_dir, [("0/a.png", (40, 30)), ("0/b.png", (64, 36))])
    started = []
    monkeypatch.setattr(
        chunks, "megaloc_descriptors", lambda *a, **k: started.append("megaloc")
    )
    sfm = chunks.ChunkedSfM(
        lambda *a, **k: started.append("chunker"),
        img_dir,
        str(tmp_path / "work"),
        device="cpu",
    )
    with pytest.raises(ValueError, match=r"40x30") as exc:
        sfm.run(paths, keys)
    assert "64x36" in str(exc.value)
    assert not started


def test_same_aspect_different_resolutions_allowed_and_near_aspect_refused(tmp_path):
    same_paths, _ = _write_images(
        str(tmp_path / "same"), [("a.png", (40, 30)), ("b.png", (80, 60))]
    )
    chunks.check_image_shapes(same_paths)
    near_paths, _ = _write_images(
        str(tmp_path / "near"), [("a.png", (1000, 750)), ("b.png", (1000, 748))]
    )
    with pytest.raises(ValueError, match=r"1000x748"):
        chunks.check_image_shapes(near_paths)


class _DummySolver:
    """Cyclic stand-in for EPOLM: freed only when gc.collect() runs outside except."""

    def __init__(self):
        self._cycle = self


class _NoisyChunker:
    """Callable wrapper perturbing every pose so chunks disagree by >1 deg."""

    def __init__(self, base):
        self.base = base
        self.wrapper = base.wrapper
        self.calls = 0

    def __call__(self, batch_paths, batch_keys):
        ff = self.base(batch_paths, batch_keys)
        rng = np.random.default_rng(100 + self.calls)
        self.calls += 1
        for k in batch_keys:
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            ang = np.radians(rng.uniform(3.0, 5.0))
            K = np.array(
                [
                    [0.0, -axis[2], axis[1]],
                    [axis[2], 0.0, -axis[0]],
                    [-axis[1], axis[0], 0.0],
                ]
            )
            R = np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)
            T = chunks.to4(ff[k]["pose"])
            T[:3, :3] = R @ T[:3, :3]
            ff[k]["pose"] = torch.from_numpy(T[:3, :4]).float()
        return ff


def test_failing_chunk_solve_keeps_start_poses_warns_and_saves_map(
    tmp_path, monkeypatch
):
    img_dir, work_dir, paths, keys, gt, chunker, _ = _synthetic_scene(tmp_path, n=8)
    desc = _cluster_desc(8)
    cam = np.array([30.0, 16.0, 12.0, 0.0, 0.0])
    failed_ref, seen_alive, start_chunk0 = [], [], {}

    def fake_refine(entries, images, out, device, **kwargs):
        name = os.path.basename(out)
        if name == "chunk_000":
            for k, e in entries.items():
                start_chunk0[k] = chunks.to4(e["pose"])
            solver = _DummySolver()
            failed_ref.append(weakref.ref(solver))
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        seen_alive.append(failed_ref[0]() is not None)
        assert os.path.isfile(os.path.join(work_dir, "chunks.pt"))
        poses = {k: chunks.to4(e["pose"]) for k, e in entries.items()}
        factor = {k: 1.0 for k in entries}
        return poses, cam, factor, [list(entries)], []

    monkeypatch.setattr(chunks, "refine", fake_refine)
    logs = []
    sfm = chunks.ChunkedSfM(
        chunker,
        img_dir,
        work_dir,
        device="cpu",
        capacity=6,
        shared=0.33,
        log=logs.append,
    )
    sfm.viewgraph = lambda overlap=False: np.ones((8, 8))
    with pytest.warns(UserWarning, match=r"chunk_000.*keeping start poses"):
        sfm.run(paths, keys, desc=desc)

    assert seen_alive == [False], "failed chunk solver must be freed first"
    assert sfm.info["failed_chunks"] == ["chunk_000"]
    assert any("chunk_000" in line and "keeping start poses" in line for line in logs)
    assert set(sfm.poses) == set(keys) and set(sfm.entries) == set(keys)
    assert np.allclose(sfm.camera, cam)

    saved_chunks = torch.load(os.path.join(work_dir, "chunks.pt"), weights_only=False)
    for k, expected in start_chunk0.items():
        assert np.array_equal(saved_chunks["chunk_poses"][0][k], expected)

    merged_path = os.path.join(work_dir, "merged.pt")
    sfm.save(merged_path)
    loaded = chunks.ChunkedSfM(chunker, img_dir, work_dir, device="cpu")
    loaded.load(merged_path)
    assert loaded.keys == keys and np.allclose(loaded.camera, cam)
    assert loaded.info["failed_chunks"] == ["chunk_000"]
    for k in keys:
        assert np.array_equal(loaded.poses[k], sfm.poses[k])
    _, _, rot = chunks.lay(sfm.poses, gt, keys)
    assert float(rot.max()) < 1e-3


def test_all_chunk_solves_failing_with_noisy_starts_still_merges_and_saves(
    tmp_path, monkeypatch
):
    n = 6
    img_dir, work_dir, paths, keys, _, base_chunker, _ = _synthetic_scene(tmp_path, n=n)
    noisy = _NoisyChunker(base_chunker)
    orig_clean = chunks.clean_groups
    seen_again = []

    def spy_clean(*a, **k):
        again, dropped = orig_clean(*a, **k)
        seen_again.append(again)
        return again, dropped

    monkeypatch.setattr(chunks, "clean_groups", spy_clean)
    monkeypatch.setattr(
        chunks, "refine", lambda *a, **k: (_ for _ in ()).throw(ValueError("no pairs"))
    )
    sfm = chunks.ChunkedSfM(
        noisy,
        img_dir,
        work_dir,
        device="cpu",
        capacity=5,
        shared=0.6,
        log=lambda _: None,
    )
    sfm.viewgraph = lambda overlap=False: np.ones((n, n))
    with pytest.warns(UserWarning, match=r"keeping start poses"):
        sfm.run(paths, keys, desc=_cluster_desc(n))
    assert noisy.calls >= 3
    assert seen_again and any(not any(a) for a in seen_again)
    assert sfm.camera is None
    assert set(sfm.poses) == set(keys)
    assert os.path.isfile(os.path.join(work_dir, "chunks.pt"))


def test_failing_tour_window_frees_solver_keeps_merged_poses_and_continues(
    tmp_path, monkeypatch
):
    n = 24
    gt = _ring_poses(n)
    keys = list(gt)
    sfm = chunks.ChunkedSfM(
        None,
        str(tmp_path),
        str(tmp_path / "work"),
        device="cpu",
        round_capacity=16,
        log=lambda _: None,
    )
    sfm.keys = keys
    sfm.index = {k: i for i, k in enumerate(keys)}
    sfm.poses = {k: T.copy() for k, T in gt.items()}
    sfm.entries = {
        k: {"image": torch.zeros(3, 24, 32), "depth": torch.ones(24, 32)} for k in keys
    }
    # Banded chain affinity so plan_windows splits into >= 2 windows of >= 8 images.
    aff = np.zeros((n, n))
    for i in range(n):
        for j in range(max(0, i - 3), min(n, i + 4)):
            if i != j:
                aff[i, j] = 1.0
    sfm.viewgraph = lambda overlap=False: aff

    before = {k: T.copy() for k, T in sfm.poses.items()}
    failed_ref, seen_alive, window_keys = [], [], []

    def fake_refine(entries, images, out, device, **kwargs):
        window_keys.append(list(entries))
        if len(window_keys) == 1:
            solver = _DummySolver()
            failed_ref.append(weakref.ref(solver))
            raise RuntimeError("CUDA out of memory")
        seen_alive.append(failed_ref[0]() is not None)
        poses = {k: before[k].copy() for k in entries}
        for i, k in enumerate(entries):
            poses[k][0, 3] += 0.01 * (i == 0)
        return poses, None, {k: 1.0 for k in entries}, [list(entries)], []

    monkeypatch.setattr(chunks, "refine", fake_refine)
    with pytest.warns(UserWarning, match=r"window 1/.*keeping merged poses"):
        rec = sfm.tour()

    assert len(window_keys) >= 2
    assert seen_alive == [False] * (len(window_keys) - 1)
    assert rec["failed"] == 1 and rec["windows"] == len(window_keys) - 1
    assert rec["averaged"] > 0
    only_failed = set(window_keys[0]) - set().union(*window_keys[1:])
    assert only_failed
    for k in only_failed:
        assert np.array_equal(sfm.poses[k], before[k])


def test_all_tour_windows_failing_keeps_merged_map(tmp_path, monkeypatch):
    n = 10
    gt = _ring_poses(n)
    sfm = chunks.ChunkedSfM(
        None,
        str(tmp_path),
        str(tmp_path / "work"),
        device="cpu",
        round_capacity=20,
        log=lambda _: None,
    )
    sfm.keys = list(gt)
    sfm.index = {k: i for i, k in enumerate(sfm.keys)}
    sfm.poses = {k: T.copy() for k, T in gt.items()}
    sfm.entries = {
        k: {"image": torch.zeros(3, 24, 32), "depth": torch.ones(24, 32)}
        for k in sfm.keys
    }
    sfm.viewgraph = lambda overlap=False: np.ones((n, n))
    before = {k: T.copy() for k, T in sfm.poses.items()}
    monkeypatch.setattr(
        chunks, "refine", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("OOM"))
    )
    with pytest.warns(UserWarning, match=r"keeping merged poses"):
        rec = sfm.tour()
    assert rec["windows"] == 0 and rec["averaged"] == 0 and rec["failed"] == 1
    for k in before:
        assert np.array_equal(sfm.poses[k], before[k])


def test_epo_offline_large_scene_exports_merged_map_when_tour_fails(
    tmp_path, monkeypatch, capsys
):
    img_dir = str(tmp_path / "images")
    out_dir = str(tmp_path / "out")
    _write_images(img_dir, [(f"0/{i}.png", (32, 24)) for i in range(4)])
    monkeypatch.setattr(
        sys, "argv", ["x.py", "--images_path", img_dir, "--output_path", out_dir]
    )
    exported, saved, failed_ref = [], [], []

    class StubSfM:
        def __init__(self, *a, **k):
            self.poses = {"0/0.png": np.eye(4)}
            self.entries = {"0/0.png": {"tag": "merged"}}
            self._graph = "cached"
            self.info = {"not_tied": []}

        def run(self, paths, keys):
            self._merged = (self.poses, self.entries)

        def save(self, path):
            saved.append(path)

        def tour(self):
            assert saved == [os.path.join(out_dir, "work", "merged.pt")]
            solver = _DummySolver()
            failed_ref.append(weakref.ref(solver))
            self.poses = {"corrupted": np.zeros((4, 4))}
            raise RuntimeError("CUDA out of memory")

        def leave_out(self):
            assert self.poses is self._merged[0] and self.entries is self._merged[1]
            assert self._graph is None
            assert failed_ref[0]() is None
            return []

        def export(self, out, **kwargs):
            exported.append((out, self.poses is self._merged[0]))

    monkeypatch.setattr(epo_offline, "capacity", lambda *a: 1)  # the large path
    monkeypatch.setattr("epo.online.VGGTOmegaChunker", lambda **k: None)
    monkeypatch.setattr(epo_offline.chunks, "ChunkedSfM", StubSfM)
    with pytest.warns(UserWarning, match=r"tour failed"):
        epo_offline.main()
    assert saved == [os.path.join(out_dir, "work", "merged.pt")]
    assert exported == [(os.path.join(out_dir, "sparse_epo"), True)]
    assert "exporting the merged map" in capsys.readouterr().out


def test_tour_averaging_failure_leaves_map_unmodified(tmp_path, monkeypatch):
    n = 10
    gt = _ring_poses(n)
    sfm = chunks.ChunkedSfM(
        None,
        str(tmp_path),
        str(tmp_path / "work"),
        device="cpu",
        round_capacity=20,
        log=lambda _: None,
    )
    sfm.keys = list(gt)
    sfm.index = {k: i for i, k in enumerate(sfm.keys)}
    sfm.poses = {k: T.copy() for k, T in gt.items()}
    sfm.entries = {
        k: {"image": torch.zeros(3, 24, 32), "depth": torch.ones(24, 32)}
        for k in sfm.keys
    }
    sfm.viewgraph = lambda overlap=False: np.ones((n, n))
    before_poses, before_entries = sfm.poses, sfm.entries
    monkeypatch.setattr(
        chunks,
        "refine",
        lambda entries, *a, **k: (
            {k: before_poses[k].copy() for k in entries},
            None,
            {k: 1.0 for k in entries},
            [list(entries)],
            [],
        ),
    )
    monkeypatch.setattr(
        chunks, "average", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("OOM"))
    )
    with pytest.raises(RuntimeError, match="OOM"):
        sfm.tour()
    assert sfm.poses is before_poses and sfm.entries is before_entries
    assert "tour" not in sfm.info


def test_healthy_synthetic_run_stays_deterministic_without_failure_keys(
    tmp_path, monkeypatch
):
    img_dir, work_dir, paths, keys, _, chunker, _ = _synthetic_scene(tmp_path, n=8)
    cam = np.array([30.0, 16.0, 12.0, 0.0, 0.0])

    def fake_refine(entries, images, out, device, **kwargs):
        poses = {k: chunks.to4(e["pose"]) for k, e in entries.items()}
        return poses, cam, {k: 1.0 for k in entries}, [list(entries)], []

    monkeypatch.setattr(chunks, "refine", fake_refine)
    sfm = chunks.ChunkedSfM(
        chunker,
        img_dir,
        work_dir,
        device="cpu",
        capacity=6,
        shared=0.33,
        log=lambda _: None,
    )
    sfm.viewgraph = lambda overlap=False: np.ones((8, 8))
    sfm.run(paths, keys, desc=_cluster_desc(8))
    assert "failed_chunks" not in sfm.info
    assert not os.path.exists(os.path.join(work_dir, "merged.pt"))
