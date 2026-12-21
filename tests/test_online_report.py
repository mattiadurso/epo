"""epo_online.py says what became of the EPO-LM solves and of the windows' hand-offs.

A solve that fails or is rejected changes nothing in the map, by design. Said nowhere, a clip whose only solve failed
(one dark or blank keyframe is enough: the solve raises inside EPO-LM) came out as VGGT-Omega's chained windows with
exit 0 and the usual line. No model and no GPU: the records are written by hand, as ``EPOOnline`` writes them.
"""

import bz2
import contextlib
import gzip
import os
import sys
from types import SimpleNamespace

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import pytest  # noqa: E402

import epo_online  # noqa: E402
from epo_online import report  # noqa: E402

DEFERRED = [dict(when=f"w{i}", n=12 * i, deferred=True, t=0.0) for i in (1, 2, 3)]
LOST = dict(
    when="loop0",
    n=41,
    t=0.4,
    error="map solve ValueError: fine_edges re-extracts every image: no fixed images",
)


def test_a_clip_whose_only_solve_failed_says_so():
    lines = report(SimpleNamespace(solves=[*DEFERRED, LOST], windows=[{}, {}, {}]))
    assert (
        lines[0]
        == "no EPO-LM solve was accepted (1 tried): the trajectory is VGGT-Omega's windows as chained"
    )
    assert (
        lines[1]
        == "  solve loop0 failed: map solve ValueError: fine_edges re-extracts every image: no fixed images"
    )


def test_rejected_and_failed_solves_are_listed_among_the_accepted():
    solves = [*DEFERRED, dict(when="loop0", n=64, t=3.0, dev_map=(0.4, 0.01)),
              dict(when="w6", n=76, t=1.0, rejected=True, why="window (4.2, 0.31)"), LOST,
              dict(when="loop1", n=88, skipped="loop_before_camera", t=0.0)]  # fmt: skip
    lines = report(SimpleNamespace(solves=solves, windows=[{}] * 7))
    assert lines == [
        "EPO-LM solves: 1 of 3 accepted",
        "  solve w6 rejected: window (4.2, 0.31)",
        "  solve loop0 failed: map solve ValueError: fine_edges re-extracts every image: no fixed images",
    ]


def test_a_run_without_trouble_has_one_line_and_hand_off_warnings_are_repeated():
    good = dict(when="loop0", n=41, t=3.0)
    assert report(SimpleNamespace(solves=[*DEFERRED, good], windows=[{}, {}])) == [
        "EPO-LM solves: 1 of 1 accepted"
    ]
    windows = [
        {},
        dict(
            warning="window 1 is placed in the map with 2 of 4 shared keyframes left out: ..."
        ),
    ]
    lines = report(SimpleNamespace(solves=[*DEFERRED, good], windows=windows))
    assert (
        lines[1]
        == "  hand-off: window 1 is placed in the map with 2 of 4 shared keyframes left out: ..."
    )
    assert (
        report(SimpleNamespace(solves=DEFERRED, windows=[{}])) == []
    )  # refinement off, or too short to solve


def test_a_folder_of_frames_is_read_in_the_order_of_its_numbers(tmp_path):
    """``frame_10.png`` sorts before ``frame_2.png`` as text: the sequence was run out of order, in silence."""
    for i in (10, 2, 1, 9):
        (tmp_path / f"frame_{i}.png").touch()
    (tmp_path / "notes.txt").touch()
    paths, times = epo_online.read_frames(str(tmp_path))
    assert [os.path.basename(p) for p in paths] == [
        f"frame_{i}.png" for i in (1, 2, 9, 10)
    ]
    assert times == [0, 1, 2, 3]


def test_zero_padded_names_keep_their_order(tmp_path):
    names = ["0001.png", "0002.jpg", "0010.png", "a.png", "b1.png"]
    for name in reversed(names):
        (tmp_path / name).touch()
    assert [
        os.path.basename(p) for p in epo_online.read_frames(str(tmp_path))[0]
    ] == names


def test_names_that_are_numbers_are_ordered_by_their_value(tmp_path, monkeypatch):
    """Times as file names: 0.05 comes before 0.1 (its digits read as integers, 5 after 1, put it behind); and two
    names of one value (01.jpg, 1.jpg) have one order, whatever the folder's listing gives first.
    """
    names = ["0.05.png", "0.1.png", "0.25.png", "01.jpg", "1.jpg", "2.5.png", "10.png"]
    for listing in (names[::-1], names[3:] + names[:3]):
        monkeypatch.setattr(os, "listdir", lambda path, listing=listing: list(listing))
        paths = epo_online.read_frames(str(tmp_path))[0]
        assert [os.path.basename(p) for p in paths] == names


def test_what_cannot_run_is_said_before_the_model_is_loaded(tmp_path):
    """No frames; a ground truth that is not a file, which failed after the whole run."""
    frames = [str(tmp_path / "a" / "0.png"), str(tmp_path / "b" / "1.png")]
    epo_online.check_inputs(frames, None)
    epo_online.check_inputs([frames[0], str(tmp_path / "b" / "0.png")], None)
    with pytest.raises(SystemExit, match="no frames"):
        epo_online.check_inputs([], None)
    with pytest.raises(SystemExit, match="--gt_path.*not a file"):
        epo_online.check_inputs(frames, str(tmp_path))


def test_two_keyframes_of_one_file_name_are_refused(tmp_path):
    """The map keys a keyframe by its file name. Frames that are not keyframes may share theirs."""
    frames = [str(tmp_path / "a" / "0.png"), str(tmp_path / "b" / "1.png")]
    assert epo_online.frame_keys(frames) == ["0/0.png", "0/1.png"]
    with pytest.raises(SystemExit, match="twice.*0.png"):
        epo_online.frame_keys([frames[0], str(tmp_path / "b" / "0.png")])


def test_epo_online_runs_with_the_fix_for_weak_keyframes(monkeypatch, tmp_path):
    """``main()`` enables ``fixes={"weak"}``, ``image_cache=64`` and ``speedups={"prefetch"}``."""
    made, chunker_kwargs = {}, {}

    class Online:
        solves, windows, loops, poses = [], [], [], {}

        def __init__(self, chunker, device, **options):
            made.update(options)

        def run(self, paths, keys):
            raise SystemExit("made")

    monkeypatch.setattr(epo_online, "EPOOnline", Online)
    monkeypatch.setattr(
        epo_online, "VGGTOmegaChunker", lambda **k: chunker_kwargs.update(k)
    )
    monkeypatch.setattr(epo_online, "select_keyframes", lambda paths: [0])
    (tmp_path / "0.png").touch()
    argv = [
        "epo_online.py",
        "--frames_path",
        str(tmp_path),
        "--output_path",
        str(tmp_path / "out"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="made"):
        epo_online.main()
    assert chunker_kwargs == {"cuda_id": 0, "image_cache": 64}
    assert made == {"fixes": frozenset({"weak"}), "speedups": frozenset({"prefetch"})}


def _w2c_from_center(center):
    pose = np.eye(4)
    pose[:3, 3] = -np.asarray(center, dtype=float)
    return pose


def _write_tum_gt(path, stamps, centers):
    lines = ["# ground truth trajectory\n", "# timestamp tx ty tz qx qy qz qw\n"]
    for stamp, (x, y, z) in zip(stamps, centers, strict=True):
        lines.append(f"{stamp:.6f} {x:.6f} {y:.6f} {z:.6f} 0 0 0 1\n")
    path.write_text("".join(lines))


def _make_tum_fixture(tmp_path):
    stamps = [
        "1305031453.359684",
        "1305031453.391690",
        "1305031453.423716",
        "1305031453.455720",
    ]
    centers = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 2.0, 0.0), (0.0, 2.0, 1.0)]
    rgb_dir = tmp_path / "rgb"
    rgb_dir.mkdir()
    for s in reversed(stamps):
        (rgb_dir / f"{s}.png").touch()
    rgb_txt = tmp_path / "rgb.txt"
    rgb_txt.write_text(
        "# color images\n" + "".join(f"{s} rgb/{s}.png\n" for s in stamps)
    )
    gt = tmp_path / "groundtruth.txt"
    _write_tum_gt(gt, [float(s) + 0.005 for s in stamps], centers)
    return stamps, centers, rgb_dir, rgb_txt, gt


def test_folder_of_tum_timestamps_matches_rgb_txt(tmp_path):
    """A TUM ``rgb/`` folder yields the same order and float timestamps as ``rgb.txt``."""
    stamps, _, rgb_dir, rgb_txt, _ = _make_tum_fixture(tmp_path)
    dir_paths, dir_times = epo_online.read_frames(str(rgb_dir))
    txt_paths, txt_times = epo_online.read_frames(str(rgb_txt))

    assert [os.path.basename(p) for p in dir_paths] == [
        os.path.basename(p) for p in txt_paths
    ]
    assert dir_times == txt_times == [float(s) for s in stamps]


def test_decimal_stems_give_times_while_integer_counters_keep_indices(tmp_path):
    """Fractional timestamp folders parse as floats (even when an exact second has no dot);
    pure integer frame counters (``0001.png``) stay 0-based indices so 0-based GTs do not shift.
    """
    dec_dir = tmp_path / "dec"
    dec_dir.mkdir()
    for name in ("10.png", "0.25.png", "0.05.png", "1.jpg", "0.1.png", "2.5.png"):
        (dec_dir / name).touch()
    assert epo_online.read_frames(str(dec_dir))[1] == [0.05, 0.1, 0.25, 1.0, 2.5, 10.0]

    int_dir = tmp_path / "int"
    int_dir.mkdir()
    for i in (1, 2, 3, 10):
        (int_dir / f"{i:04d}.png").touch()
    assert epo_online.read_frames(str(int_dir))[1] == [0, 1, 2, 3]

    odd_dir = tmp_path / "odd"
    odd_dir.mkdir()
    for name in ("1.2.3.png", "1..png", ".5.png"):
        (odd_dir / name).touch()
    assert epo_online.read_frames(str(odd_dir))[1] == [0, 1, 2]


def test_check_inputs_rejects_unmatched_gt_before_model_load(tmp_path):
    """Fewer than 3 distinct matched GT timestamps stops before VGGT loads."""
    stamps_s, centers, _, _, gt = _make_tum_fixture(tmp_path)
    stamps = [float(s) for s in stamps_s]
    frames = [str(tmp_path / f"frame_{i}.png") for i in range(4)]

    with pytest.raises(SystemExit, match="got 0 across 0 frames.*rgb.txt"):
        epo_online.check_inputs(frames, str(gt), [0, 1, 2, 3])
    with pytest.raises(SystemExit, match="got 2 across 2 frames"):
        epo_online.check_inputs(frames, str(gt), [stamps[0], stamps[1], 0.0, 1.0])
    empty_gt = tmp_path / "empty.txt"
    empty_gt.write_text("# header only\n\n")
    with pytest.raises(SystemExit, match="got 0 across 0 frames"):
        epo_online.check_inputs(frames, str(empty_gt), stamps)
    epo_online.check_inputs(frames, str(gt), stamps[:3] + [999.0])

    idx_gt = tmp_path / "idx_gt.txt"
    _write_tum_gt(idx_gt, [0, 1, 2, 3], centers)
    epo_online.check_inputs(frames, str(idx_gt), [0, 1, 2, 3])


def test_single_and_two_gt_timestamps_are_rejected_in_preflight_and_scoring(tmp_path):
    """Three moving keyframes matching one GT row must not yield a fake 0.0 ATE."""
    one_gt = tmp_path / "one_row.txt"
    _write_tum_gt(one_gt, [1.00], [(0.0, 0.0, 0.0)])
    times = [0.99, 1.00, 1.01]
    poses = [_w2c_from_center(c) for c in [(0, 0, 0), (1, 0, 0), (1, 2, 0)]]
    frames = [str(tmp_path / f"{i}.png") for i in range(3)]

    with pytest.raises(SystemExit, match="got 1 across 3 frames"):
        epo_online.check_inputs(frames, str(one_gt), times)
    with pytest.raises(ValueError, match="got 1 across 3 keyframes"):
        epo_online.ate_rmse(poses, times, str(one_gt))

    dup_gt = tmp_path / "two_distinct.txt"
    _write_tum_gt(dup_gt, [1.00, 1.00, 2.00], [(0, 0, 0), (0, 0, 0), (1, 0, 0)])
    times4 = [0.99, 1.01, 1.99, 2.01]
    poses4 = [*poses, _w2c_from_center((0, 2, 1))]
    with pytest.raises(SystemExit, match="got 2 across 4 frames"):
        epo_online.check_inputs([*frames, str(tmp_path / "3.png")], str(dup_gt), times4)
    with pytest.raises(ValueError, match="got 2 across 4 keyframes"):
        epo_online.ate_rmse(poses4, times4, str(dup_gt))


def test_ate_rmse_guards_against_fewer_than_three_matches(tmp_path):
    """``ate_rmse`` raises ``ValueError`` instead of NaN / SVD failure on < 3 matches."""
    stamps_s, centers, _, _, gt = _make_tum_fixture(tmp_path)
    stamps = [float(s) for s in stamps_s]
    poses = [_w2c_from_center(c) for c in centers]

    ate, count = epo_online.ate_rmse(poses, stamps, str(gt))
    assert count == 4 and ate == pytest.approx(0.0, abs=1e-9)

    with pytest.raises(ValueError, match="got 0 across 0 keyframes"):
        epo_online.ate_rmse(poses, [0, 1, 2, 3], str(gt))
    with pytest.raises(ValueError, match="got 2 across 2 keyframes"):
        epo_online.ate_rmse(poses, [stamps[0], stamps[1], 0.0, 1.0], str(gt))
    with pytest.raises(ValueError, match="got 0 across 0 keyframes"):
        epo_online.ate_rmse([], [], str(gt))

    empty_gt = tmp_path / "empty.txt"
    empty_gt.write_text("# no rows\n")
    with pytest.raises(ValueError, match="got 0 across 0 keyframes"):
        epo_online.ate_rmse(poses, stamps, str(empty_gt))


def test_match_gt_preserves_first_file_row_tie_breaking_for_unsorted_gt(tmp_path):
    """Unsorted, duplicate, and equidistant GT timestamps match ``argmin``'s first row."""
    gt_times = np.array([2.00, 1.98, 2.00, 3.00, 4.00, 1.98])
    queries = np.array([1.97, 1.99, 2.00, 2.50, 3.00, 4.00, 5.00])
    nearest, keep = epo_online._match_gt(queries, gt_times, max_dt=0.02)
    ref = np.abs(gt_times[:, None] - queries[None]).argmin(0)
    assert np.array_equal(nearest, ref)
    assert np.array_equal(keep, np.abs(gt_times[ref] - queries) <= 0.02)
    # 1.99 is equidistant from row 0 (2.00) and row 1 (1.98): first file row (0) wins.
    assert nearest[1] == 0

    gt = tmp_path / "unsorted.txt"
    gt_rows = [
        (2.00, (0, 0, 0)),
        (1.98, (99, 99, 99)),
        (3.00, (1, 0, 0)),
        (4.00, (1, 2, 0)),
    ]
    _write_tum_gt(gt, [t for t, _ in gt_rows], [c for _, c in gt_rows])
    poses = [_w2c_from_center(c) for c in [(0, 0, 0), (1, 0, 0), (1, 2, 0)]]
    ate, count = epo_online.ate_rmse(poses, [1.99, 3.00, 4.00], str(gt), max_dt=0.02)
    assert count == 3 and ate == pytest.approx(0.0, abs=1e-9)


def test_main_folder_and_rgb_txt_produce_identical_trajectory_and_ate(
    monkeypatch, tmp_path, capsys
):
    """End-to-end ``main()`` with ``--gt_path``: a TUM ``rgb/`` folder matches ``rgb.txt``."""
    _, centers, rgb_dir, rgb_txt, gt = _make_tum_fixture(tmp_path)
    shifted = [
        (x, y, z + (0.1 if i == 0 else 0.0)) for i, (x, y, z) in enumerate(centers)
    ]

    class FakeOnline:
        solves, windows, loops = [dict(when="loop0", n=4, t=0.1)], [{}], []

        def __init__(self, chunker, device, **options):
            self.poses = {}

        def run(self, paths, keys):
            self.poses = {
                k: _w2c_from_center(c) for k, c in zip(keys, shifted, strict=True)
            }

    monkeypatch.setattr(epo_online, "EPOOnline", FakeOnline)
    monkeypatch.setattr(epo_online, "VGGTOmegaChunker", lambda **k: None)
    monkeypatch.setattr(epo_online, "select_keyframes", lambda p: list(range(len(p))))

    trajs, prints = {}, {}
    for label, arg in (("folder", str(rgb_dir)), ("rgb_txt", str(rgb_txt))):
        out_dir = tmp_path / f"out_{label}"
        argv = ["epo_online.py", "--frames_path", arg, "--output_path", str(out_dir)]
        monkeypatch.setattr(sys, "argv", [*argv, "--gt_path", str(gt)])
        epo_online.main()
        trajs[label] = (out_dir / "trajectory.txt").read_bytes()
        prints[label] = capsys.readouterr().out

    assert trajs["folder"] == trajs["rgb_txt"]
    ate_line = [ln for ln in prints["folder"].splitlines() if ln.startswith("ATE RMSE")]
    assert len(ate_line) == 1 and "over 4 keyframes" in ate_line[0]
    assert ate_line[0] in prints["rgb_txt"]


@pytest.mark.parametrize(("suffix", "opener"), [(".gz", gzip.open), (".bz2", bz2.open)])
def test_main_accepts_compressed_gt_and_matches_uncompressed(
    monkeypatch, tmp_path, capsys, suffix, opener
):
    """Compressed ``--gt_path`` (``.gz`` / ``.bz2``) works in both preflight and scoring."""
    _, centers, rgb_dir, _, gt = _make_tum_fixture(tmp_path)
    compressed = tmp_path / f"groundtruth.txt{suffix}"
    with opener(compressed, "wb") as f:
        f.write(gt.read_bytes())

    class FakeOnline:
        solves, windows, loops = [dict(when="loop0", n=4, t=0.1)], [{}], []

        def __init__(self, chunker, device, **options):
            self.poses = {}

        def run(self, paths, keys):
            self.poses = {
                k: _w2c_from_center(c) for k, c in zip(keys, centers, strict=True)
            }

    monkeypatch.setattr(epo_online, "EPOOnline", FakeOnline)
    monkeypatch.setattr(epo_online, "VGGTOmegaChunker", lambda **k: None)
    monkeypatch.setattr(epo_online, "select_keyframes", lambda p: list(range(len(p))))

    out_dir = tmp_path / "out"
    argv = [
        "epo_online.py",
        "--frames_path",
        str(rgb_dir),
        "--output_path",
        str(out_dir),
        "--gt_path",
        str(compressed),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    epo_online.main()
    out = capsys.readouterr().out
    assert "ATE RMSE 0.0000 (ground-truth units) over 4 keyframes" in out


def test_main_refuses_non_timestamp_folder_with_tum_gt_before_loading_model(
    monkeypatch, tmp_path
):
    """Non-timestamp folder + TUM ``--gt_path`` exits before constructing the chunker."""
    _, _, _, _, gt = _make_tum_fixture(tmp_path)
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for i in range(4):
        (frames_dir / f"frame_{i}.png").touch()

    def should_not_load(**kwargs):
        raise AssertionError("VGGTOmegaChunker should not be loaded")

    monkeypatch.setattr(epo_online, "VGGTOmegaChunker", should_not_load)
    argv = [
        "epo_online.py",
        "--frames_path",
        str(frames_dir),
        "--output_path",
        str(tmp_path / "out"),
        "--gt_path",
        str(gt),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="got 0 across 0 frames"):
        epo_online.main()


def test_vggt_chunker_inference_defaults_and_env_overrides(monkeypatch):
    """Online default is ``triton``; callers may set ``default_inference``; ``VGGT_INFERENCE`` wins."""
    from epo import online

    seen = []

    class FakeWrapper:
        def __init__(self, model_path, cuda_id=0, inference=None):
            seen.append(inference)
            self.model = None
            self.vggt_fixed_resolution = 0

    monkeypatch.setattr(online, "VGGTOmegaWrapper", FakeWrapper)
    monkeypatch.setattr(online, "CLSHook", lambda model: SimpleNamespace(last=None))
    monkeypatch.delenv("VGGT_ATTENTION", raising=False)
    monkeypatch.delenv("VGGT_INFERENCE", raising=False)

    assert (
        online.VGGTOmegaChunker(model_path="dummy.pt", cuda_id=0).inference == "triton"
    )
    assert (
        online.VGGTOmegaChunker(
            model_path="dummy.pt", cuda_id=0, default_inference="triton_fast"
        ).inference
        == "triton_fast"
    )

    monkeypatch.setenv("VGGT_INFERENCE", "triton_fast")
    assert (
        online.VGGTOmegaChunker(model_path="dummy.pt", cuda_id=0).inference
        == "triton_fast"
    )

    monkeypatch.setenv("VGGT_INFERENCE", "torch")
    assert (
        online.VGGTOmegaChunker(
            model_path="dummy.pt", cuda_id=0, default_inference="triton_fast"
        ).inference
        == "torch"
    )
    assert seen == ["triton", "triton_fast", "triton_fast", "torch"]

    monkeypatch.setenv("VGGT_ATTENTION", "triton")
    with pytest.raises(
        ValueError, match="VGGT_ATTENTION was replaced by VGGT_INFERENCE"
    ):
        online.VGGTOmegaChunker(model_path="dummy.pt", cuda_id=0)


def test_offline_run_large_keeps_triton_fast_default(monkeypatch, tmp_path):
    """Offline large-scene chunking keeps ``default_inference='triton_fast'``."""
    import epo_offline

    img_dir = tmp_path / "images"
    img_dir.mkdir()
    (img_dir / "a.png").touch()
    got_kwargs = {}

    class StopEarly(Exception):
        pass

    def fake_chunker(**kwargs):
        got_kwargs.update(kwargs)
        raise StopEarly

    monkeypatch.setattr("epo.online.VGGTOmegaChunker", fake_chunker)
    monkeypatch.setattr(epo_offline.chunks, "check_image_shapes", lambda paths: None)
    args = SimpleNamespace(
        images_path=str(img_dir),
        output_path=str(tmp_path / "out"),
        cuda_id=0,
        chunk=100,
        window=16,
    )
    with pytest.raises(StopEarly):
        epo_offline.run_large(args, cap=100)
    assert got_kwargs == {"cuda_id": 0, "default_inference": "triton_fast"}


def test_vggt_cuda_flags_isolates_cuda_and_preserves_caller_state(monkeypatch):
    """``_vggt_cuda_flags`` enforces IEEE CUDA matmul + ``benchmark=False`` on CUDA only."""
    import torch

    from epo import chunks, online

    prev_bench = torch.backends.cudnn.benchmark
    prev_prec = torch.get_float32_matmul_precision()
    cuda_dev = torch.device("cuda", 0)
    try:
        # 1. Non-CUDA device: complete no-op.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        with online._vggt_cuda_flags(torch.device("cpu")):
            assert torch.backends.cudnn.benchmark is True
            assert torch.backends.cuda.matmul.allow_tf32 is True

        # 2. CUDA device across both benchmark and precision states, including nested chunks.exact.
        for bench_init in (False, True):
            for mode in ("highest", "high", "medium"):
                torch.backends.cudnn.benchmark = bench_init
                torch.set_float32_matmul_precision(mode)
                with online._vggt_cuda_flags(cuda_dev):
                    assert torch.backends.cudnn.benchmark is False
                    assert torch.backends.cuda.matmul.allow_tf32 is False
                    assert (
                        chunks.exact(lambda: torch.backends.cuda.matmul.allow_tf32)()
                        is False
                    )
                assert torch.backends.cudnn.benchmark is bench_init
                assert torch.get_float32_matmul_precision() == mode
                assert torch.backends.cuda.matmul.allow_tf32 is (mode != "highest")

        # 3. Legacy allow_tf32 states also restore cleanly.
        for tf32_init in (False, True):
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = tf32_init
            with online._vggt_cuda_flags(cuda_dev):
                assert torch.backends.cudnn.benchmark is False
                assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cudnn.benchmark is True
            assert torch.backends.cuda.matmul.allow_tf32 is tf32_init

        # 4. Exception inside body restores both flags.
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        with pytest.raises(RuntimeError, match="boom"):
            with online._vggt_cuda_flags(cuda_dev):
                assert torch.backends.cudnn.benchmark is False
                assert torch.backends.cuda.matmul.allow_tf32 is False
                raise RuntimeError("boom")
        assert torch.backends.cudnn.benchmark is True
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"

        # 5. Exception during allow_tf32 setup still restores cudnn.benchmark.
        class FailingMatmul:
            @property
            def allow_tf32(self):
                return True

            @allow_tf32.setter
            def allow_tf32(self, _value):
                raise RuntimeError("setter failed")

        torch.backends.cudnn.benchmark = True
        monkeypatch.setattr(torch.backends.cuda, "matmul", FailingMatmul())
        with pytest.raises(RuntimeError, match="setter failed"):
            with online._vggt_cuda_flags(cuda_dev):
                pass
        assert torch.backends.cudnn.benchmark is True
    finally:
        monkeypatch.undo()
        torch.backends.cudnn.benchmark = prev_bench
        torch.set_float32_matmul_precision(prev_prec)


def test_vggt_chunker_call_uses_cuda_flag_guard(monkeypatch):
    """``VGGTOmegaChunker.__call__`` wraps ``_run_model`` in ``_vggt_cuda_flags(w.device)``."""
    import torch

    from epo import online

    events = []

    @contextlib.contextmanager
    def fake_flags(dev):
        events.append(("enter", dev))
        try:
            yield
        finally:
            events.append(("exit", dev))

    class FakeWrapper:
        device = torch.device("cpu")
        vggt_fixed_resolution = 16

        def _run_model(self, images_resized):
            events.append(("run", images_resized.shape))
            return {"ok": True}

    monkeypatch.setattr(online, "_vggt_cuda_flags", fake_flags)
    chunker = online.VGGTOmegaChunker.__new__(online.VGGTOmegaChunker)
    chunker.wrapper = FakeWrapper()
    chunker.image_cache = 0
    chunker.cls_hook = SimpleNamespace(last=None)
    chunker.last_cls = {}
    chunker._load_square = lambda paths: (
        torch.zeros((1, 3, 16, 16)),
        torch.tensor([[0.0, 0.0, 16.0, 16.0, 16.0, 16.0]]),
    )
    chunker._build_letterbox_ff = lambda preds, coords, keys, paths: {
        "preds": preds,
        "keys": keys,
    }

    out = chunker(["frame0.png"], ["0/frame0.png"])
    assert out == {"preds": {"ok": True}, "keys": ["0/frame0.png"]}
    assert events == [
        ("enter", torch.device("cpu")),
        ("run", torch.Size([1, 3, 16, 16])),
        ("exit", torch.device("cpu")),
    ]
