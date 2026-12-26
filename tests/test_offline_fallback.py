"""epo_offline.py's fallback pass must not cost the run.

The fallback (``lm_helpers/fallback.py``) is one more network pass on a block of cameras, after EPO-LM has finished:
optional work. Its links to the images must hold for a relative ``--images_path`` (the README's form), and whatever
goes wrong in it, the model EPO-LM made must be on disk. No model and no GPU: the pieces around are stubs.
"""

import argparse
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import epo_offline  # noqa: E402
from epo.lm_helpers import fallback  # noqa: E402


class Stop(Exception):
    """Ends the fallback once its links are made."""


def test_the_links_of_the_pass_hold_for_a_relative_images_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("scene/images/0")
    names = ["0/a.jpg", "0/b.jpg"]
    for n in names:
        open(os.path.join("scene/images", n), "wb").close()
    monkeypatch.setattr(fallback, "solution_facts", lambda epo, first: (None, {}))
    monkeypatch.setattr(fallback, "detect_block", lambda *args: (names[:1], {}))
    monkeypatch.setattr(fallback, "choose_anchors", lambda block, counts: names[1:])
    epo = SimpleNamespace(images_path="scene/images", depths_path=None, lm_params=None, min_points=0,
                          images={n: {"cam_id": "0"} for n in names}, to_colmap=lambda *a, **k: None)  # fmt: skip

    def omega(images_dir, out_dir):
        assert sorted(os.listdir(os.path.join(images_dir, "0"))) == ["a.jpg", "b.jpg"]
        there = [os.path.exists(os.path.join(images_dir, n)) for n in names]
        assert all(there), "the links point nowhere"
        raise Stop

    with pytest.raises(Stop):
        fallback.run(epo, "out/fallback", images_path="scene/images", omega=omega)


class Solver:
    """Stands for EPOLM: records its exports and options."""

    exports = []
    calls = []

    def __init__(self, **kwargs):
        self.images = {"0/a.jpg": {}, "0/b.jpg": {}}
        self.ctor = kwargs

    def __call__(self, config=None, **kwargs):
        Solver.calls.append((self.ctor, config, kwargs))

    def to_colmap(self, out, **kwargs):
        Solver.exports.append((self, out))


@pytest.fixture()
def args(tmp_path, monkeypatch):
    Solver.exports = []
    Solver.calls = []
    monkeypatch.setattr(epo_offline, "EPOLM", Solver)
    return argparse.Namespace(
        images_path="images",
        output_path=str(tmp_path),
        cuda_id=0,
        model="vggt_omega_416",
        features=False,
        skip_feature_stage=False,
        calibration=None,
    )


def test_the_model_is_written_before_the_fallback_and_survives_its_failure(
    args, monkeypatch, capsys
):
    def run(epo, **kwargs):
        assert [out for _, out in Solver.exports] == [
            os.path.join(args.output_path, "sparse_epo")
        ]
        epo.images.clear()  # as the fallback's release of the first run does
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    monkeypatch.setattr(epo_offline.fallback, "run", run)
    assert epo_offline.refine(args, "start") == os.path.join(
        args.output_path, "sparse_epo"
    )
    assert len(Solver.exports) == 1
    said = capsys.readouterr().out
    assert "2 images" in said and "fallback: failed" in said and "out of memory" in said


def test_a_second_run_of_the_fallback_is_exported_in_its_place(
    args, monkeypatch, capsys
):
    second = Solver()
    monkeypatch.setattr(
        epo_offline.fallback,
        "run",
        lambda epo, **kwargs: (second, {"outcome": "re-run"}),
    )
    out = epo_offline.refine(args, "start")
    assert [e for e, _ in Solver.exports][-1] is second and [
        o for _, o in Solver.exports
    ] == [out, out]
    assert "fallback: re-run" in capsys.readouterr().out


def test_without_a_block_the_model_is_written_once(args, monkeypatch):
    monkeypatch.setattr(
        epo_offline.fallback,
        "run",
        lambda epo, **kwargs: (epo, {"outcome": "no block"}),
    )
    epo_offline.refine(args, "start")
    assert len(Solver.exports) == 1


def test_the_network_run_builds_no_images_in_memory_nobody_reads(monkeypatch):
    """``run_model`` only writes the cameras and depths (``refine`` reads them back from disk): the wrapper's
    in-memory copy of every image, decoded and resized for a caller that takes the return value, is not asked for.
    """
    asked = {}

    class Network:
        def __init__(self, *args, **kwargs):
            pass

        def forward(self, images_path, out, **kwargs):
            asked.update(kwargs)

    monkeypatch.setattr(epo_offline, "load_wrapper_class", lambda name: Network)
    args = argparse.Namespace(
        images_path="scene/images", model="vggt_omega_416", cuda_id=0
    )
    epo_offline.run_model(args, "out", 150)
    assert asked["build_ff_data"] is False and asked["save_depth"] is True


@pytest.mark.parametrize("skip_feature_stage", [False, True])
def test_refine_options_reach_solver_and_fallback(
    args, monkeypatch, skip_feature_stage
):
    from epo import SolverConfig

    args.skip_feature_stage = skip_feature_stage
    fb = {}
    monkeypatch.setattr(
        epo_offline.fallback,
        "run",
        lambda epo, **kw: (fb.update(kw) or epo, {"outcome": "no block"}),
    )
    epo_offline.refine(args, "start")
    ctor, cfg, fwd = Solver.calls[-1]
    assert ctor["edge_gate"] == {**epo_offline.EDGE_GATE, "fine_step": True}
    assert "edge_gate" not in epo_offline.EPO_KWARGS
    want_cfg = SolverConfig.offline()
    want_fwd = {} if skip_feature_stage else {"feature_stage": {"levels": (0.25, 0.5)}}
    assert cfg == want_cfg and fb["config"] == want_cfg
    assert fwd == want_fwd and fb["forward_kwargs"] == want_fwd


def test_parse_args_feature_stage_flags_and_conflict(monkeypatch, capsys):
    """Default enables features, ``--skip-feature-stage`` disables, hidden ``--features`` aliases."""
    base = ["epo_offline.py", "--images_path", "imgs", "--output_path", "out"]

    monkeypatch.setattr(sys, "argv", ["epo_offline.py", "--help"])
    with pytest.raises(SystemExit):
        epo_offline.parse_args()
    help_text = capsys.readouterr().out
    assert "--skip-feature-stage" in help_text
    assert "--calibration" in help_text
    assert "--features" not in help_text

    monkeypatch.setattr(sys, "argv", base)
    parsed = epo_offline.parse_args()
    assert parsed.skip_feature_stage is False
    assert parsed.features is False
    assert parsed.calibration is None

    monkeypatch.setattr(sys, "argv", [*base, "--skip-feature-stage"])
    assert epo_offline.parse_args().skip_feature_stage is True

    monkeypatch.setattr(sys, "argv", [*base, "--features"])
    parsed_legacy = epo_offline.parse_args()
    assert parsed_legacy.features is True and parsed_legacy.skip_feature_stage is False

    monkeypatch.setattr(sys, "argv", [*base, "--features", "--skip-feature-stage"])
    with pytest.raises(
        SystemExit, match="Cannot pass both --features and --skip-feature-stage"
    ):
        epo_offline.parse_args()

    conflict_args = argparse.Namespace(
        images_path="imgs",
        output_path="out",
        cuda_id=0,
        model="vggt_omega_416",
        features=True,
        skip_feature_stage=True,
    )
    with pytest.raises(
        SystemExit, match="Cannot pass both --features and --skip-feature-stage"
    ):
        epo_offline.refine(conflict_args, "start")


def _make_stub_images(root, names=("im0.png", "im1.png", "im2.png")):
    """Write small textured PNGs under ``root/1/`` and return ``str(root)``."""
    import numpy as np
    from PIL import Image

    imdir = root / "1"
    imdir.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        arr = np.full((300, 450, 3), 40, np.uint8)
        arr[60:240, 80 + 18 * i : 220 + 18 * i] = 210
        arr[110:190, 120 + 18 * i : 260 + 18 * i] = 110
        Image.fromarray(arr).save(imdir / name)
    return str(root)


def _stub_net_class():
    """Minimal CPU :class:`BaseWrapper` subclass for offline handoff tests."""
    import numpy as np

    from epo.wrapper.base_wrapper import BaseWrapper

    class _StubNet(BaseWrapper):
        PATCH = 16
        CENTRED_PRINCIPAL_POINT = True
        FRAMING = {"uniform": "aspect", "mixed": "square"}

        def __init__(self, *_a, **_k):
            self.device, self.framing = "cpu", "auto"

        def _aspect_canvas(self, w, h):
            return (336, 512)

        def _run_model(self, images):
            n, _, h, w = images.shape
            ext, intr = [], []
            for i in range(n):
                ang = 0.06 * (i - 1)
                c, s = np.cos(ang), np.sin(ang)
                R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
                ext.append(np.c_[R, np.array([-0.25 * i, 0.01 * i, 0.0], np.float32)])
                intr.append(
                    np.array(
                        [[480.0, 0, w / 2], [0, 479.0, h / 2], [0, 0, 1]], np.float32
                    )
                )
            yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            d = np.stack([5.0 + 0.002 * xx + 0.001 * yy for _ in range(n)]).astype(
                np.float32
            )
            return {
                "extrinsic": np.stack(ext),
                "intrinsic": np.stack(intr),
                "depth_map": d,
                "depth_conf": np.full((n, h, w), 5.0, np.float32),
            }

    return _StubNet


EXPECTED_WRITER_FILES = [
    "cameras.txt",
    "depths.pth",
    "frames.txt",
    "images.txt",
    "points3D.txt",
    "rigs.txt",
    "timings.txt",
]


def test_in_memory_single_decode_matches_disk_bit_for_bit(tmp_path, monkeypatch):
    """In-memory single-decode path matches the disk path bit for bit on CPU."""
    import numpy as np
    import pycolmap
    import torch

    from epo import EPOLM, SolverConfig
    from epo.helpers import load as load_mod

    img_root = _make_stub_images(tmp_path / "images")
    _StubNet = _stub_net_class()

    ctor_kw = dict(
        device="cpu", backend="torch", fuse_reduction=False, use_amp=False,
        warm_start_steps=0, min_points=1, max_edges_points=256, edge_gate=None,
        edge_boost=None,
    )  # fmt: skip
    cfg = SolverConfig(
        clamp_max=(10.0, 3.0), fine_edges={"sigma": 1.33, "kernel_size": 7},
        fine_size=1024, anneal=1, restart_last=0, oriented=None, tangent=None,
        photometric=False, visible_only=True, carry_depth=True,
        max_num_iterations=3, max_coarse_iterations=2, max_total_iterations=8,
    )  # fmt: skip
    decodes = []
    orig_decode = load_mod.decode_rgb

    def spy_decode(path):
        decodes.append(path)
        return orig_decode(path)

    monkeypatch.setattr(load_mod, "decode_rgb", spy_decode)

    # 1. Disk path
    np.random.seed(7)
    disk_m = str(tmp_path / "disk_model")
    _StubNet().forward(
        img_root, disk_m, max_images=-1, save=True, save_depth=True, build_ff_data=False
    )
    epo_disk = EPOLM(
        reconstruction_path=disk_m,
        images_path=img_root,
        depths_path=os.path.join(disk_m, "depths.pth"),
        **ctor_kw,
    )
    disk_decodes = len(decodes)
    epo_disk(cfg)
    disk_out = str(tmp_path / "disk_epo")
    epo_disk.to_colmap(disk_out, save_depth=True, depth_refit="field")

    # 2. In-memory single-decode path (same RNG seed)
    decodes.clear()
    np.random.seed(7)
    mem_m = str(tmp_path / "mem_model")
    net = _StubNet()
    _, rec, depths = net.forward(
        img_root,
        mem_m,
        max_images=-1,
        save="async",
        save_depth=True,
        build_ff_data=False,
        prefetch_sizes=(512, 1024),
    )
    epo_mem = EPOLM(
        reconstruction_path=rec,
        images_path=img_root,
        depths_path=depths,
        _preloaded=net.last_preloaded,
        **ctor_kw,
    )
    bg = epo_offline._start_writer(net.last_writer)
    epo_mem(cfg)
    mem_out = str(tmp_path / "mem_epo")
    epo_mem.to_colmap(mem_out, save_depth=True, depth_refit="field")
    epo_offline._join_writer(bg)

    assert disk_decodes == 6 and len(decodes) == 3  # 2x -> 1x decode
    assert epo_disk.image_path_list == epo_mem.image_path_list
    for k in epo_disk.lm_params:
        assert torch.equal(epo_disk.lm_params[k], epo_mem.lm_params[k]), k
    d_disk = torch.load(os.path.join(disk_out, "depths.pth"), weights_only=False)
    d_mem = torch.load(os.path.join(mem_out, "depths.pth"), weights_only=False)
    assert sorted(d_disk) == sorted(d_mem)
    for stem in d_disk:
        for field in ("depth", "edges", "confidence"):
            assert torch.equal(d_disk[stem][field], d_mem[stem][field])
    # Background sparse_<model> (COLMAP text) matches disk sparse_<model>.
    assert sorted(os.listdir(mem_m)) == EXPECTED_WRITER_FILES
    r_disk, r_mem = pycolmap.Reconstruction(disk_m), pycolmap.Reconstruction(mem_m)
    assert len(r_disk.points3D) == len(r_mem.points3D) > 0
    for iid in r_disk.images:
        np.testing.assert_array_equal(
            r_disk.images[iid].cam_from_world().matrix(),
            r_mem.images[iid].cam_from_world().matrix(),
        )
    for pid in r_disk.points3D:
        np.testing.assert_allclose(
            r_disk.points3D[pid].xyz, r_mem.points3D[pid].xyz, rtol=1e-6, atol=1e-6
        )


def test_async_point_sampling_and_clipping():
    """Fast-probe sampling and vectorized rig clipping match the reference rules."""
    import numpy as np

    from epo.wrapper.base_wrapper import BaseWrapper

    rng = np.random.default_rng(0)
    # Fast-probe path (n > 8 * cap) with high density and sparse fallback.
    dense = rng.random((4, 50, 100)) > 0.3
    idx = BaseWrapper._sample_flat_indices(dense, 500, seed=1)
    assert idx.size == 500 and np.unique(idx).size == 500 and dense.ravel()[idx].all()
    sparse = rng.random((4, 50, 100)) > 0.96
    idx_s = BaseWrapper._sample_flat_indices(sparse, 500, seed=2)
    assert idx_s.size == 500 and np.unique(idx_s).size == 500
    assert sparse.ravel()[idx_s].all()

    ext = np.stack([np.c_[np.eye(3), [i, 0, 0]] for i in range(3)]).astype(np.float64)
    xyz = np.array([[0.0, 0, 2], [1, 0, 2], [2, 0, 2], [500.0, 0, 0]])
    keep = BaseWrapper._clip_points_mask(xyz, ext)
    assert keep is not None and keep.tolist() == [True, True, True, False]


def test_run_single_wires_in_memory_only_for_v2_without_model_output(
    tmp_path, monkeypatch
):
    """``run_single`` uses the in-memory handoff for v2 only, keeping v1 and ``--model_output`` on disk."""
    seen, wrote = [], []

    class _Net:
        def __init__(self, *_a, **_k):
            self.last_preloaded = "pre"
            self.last_writer = lambda: wrote.append(True)

        def forward(
            self,
            images_path,
            out,
            save=True,
            prefetch_sizes=(),
            build_ff_data=True,
            **kw,
        ):
            seen.append((save, prefetch_sizes, build_ff_data))
            return None, "rec", {"a": {}}

    monkeypatch.setattr(epo_offline, "load_wrapper_class", lambda _n: _Net)
    monkeypatch.setattr(epo_offline, "EPOLM", Solver)
    monkeypatch.setattr(
        epo_offline.fallback, "run", lambda epo, **k: (epo, {"outcome": "no block"})
    )
    monkeypatch.setattr(
        epo_offline, "refine_epo", lambda a, s: seen.append(("v1", s)) or "out_v1"
    )
    base = dict(
        images_path="imgs", output_path=str(tmp_path), model="vggt_omega_416",
        cuda_id=0, features=False, model_output=None, version=2,
    )  # fmt: skip
    Solver.calls = []
    epo_offline.run_single(argparse.Namespace(**base), None)
    assert seen[-1] == ("async", (512, 1024), False) and wrote == [True]
    assert Solver.calls[-1][0]["reconstruction_path"] == "rec"
    assert Solver.calls[-1][0]["_preloaded"] == "pre"

    epo_offline.run_single(
        argparse.Namespace(**{**base, "model_output": "saved"}), None
    )
    assert Solver.calls[-1][0]["reconstruction_path"] == "saved"
    assert "_preloaded" not in Solver.calls[-1][0]

    epo_offline.run_single(argparse.Namespace(**{**base, "version": 1}), None)
    assert seen[-2] == (True, (), False) and seen[-1][0] == "v1"


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("fail_at", ["ctor", "solve"])
def test_handoff_writes_network_folder_when_ctor_or_solve_fails(
    tmp_path, monkeypatch, fail_at, error
):
    """Network folder is written completely even if ``EPOLM`` init or solve stops."""
    import torch

    img_root = _make_stub_images(tmp_path / "images")
    monkeypatch.setattr(epo_offline, "load_wrapper_class", lambda _n: _stub_net_class())
    events = []
    orig_start = epo_offline._start_writer

    def spy_start(fn):
        events.append("writer_start")
        return orig_start(fn)

    class _FailEpo:
        def __init__(self, **_kw):
            events.append("ctor")
            if fail_at == "ctor":
                raise error("ctor boom")
            self.images = {"1/im0.png": {}}

        def __call__(self, *_a, **_kw):
            events.append("solve")
            raise error("solve boom")

    monkeypatch.setattr(epo_offline, "_start_writer", spy_start)
    monkeypatch.setattr(epo_offline, "EPOLM", _FailEpo)
    run_args = argparse.Namespace(
        images_path=img_root, output_path=str(tmp_path / "out"),
        model="vggt_omega_416", version=2, model_output=None,
        features=False, cuda_id=0, framing="auto",
    )  # fmt: skip
    with pytest.raises(error, match=f"{fail_at} boom"):
        epo_offline.run_single(run_args, None)
    assert events[:2] == ["ctor", "writer_start"]
    net_dir = tmp_path / "out" / "sparse_vggt_omega_416"
    assert sorted(os.listdir(net_dir)) == EXPECTED_WRITER_FILES
    depths = torch.load(net_dir / "depths.pth", weights_only=False)
    assert sorted(depths) == ["1/im0", "1/im1", "1/im2"]


def test_handoff_writer_failure_raises_after_export_and_warns_with_solve_error(
    args, monkeypatch
):
    """Writer failure raises after export; paired with a solve/ctor error it warns."""
    monkeypatch.setattr(
        epo_offline.fallback, "run", lambda epo, **k: (epo, {"outcome": "no block"})
    )

    def bad_writer():
        raise OSError("disk full")

    mem = {"recon": "rec", "depths": {}, "preloaded": None, "writer": bad_writer}
    with pytest.raises(OSError, match="disk full"):
        epo_offline.refine(args, "start", mem=mem)
    assert [out for _, out in Solver.exports] == [
        os.path.join(args.output_path, "sparse_epo")
    ]

    class _FailSolve(Solver):
        def __call__(self, *_a, **_kw):
            raise RuntimeError("solve boom")

    monkeypatch.setattr(epo_offline, "EPOLM", _FailSolve)
    with pytest.warns(UserWarning, match="disk full"):
        with pytest.raises(RuntimeError, match="solve boom"):
            epo_offline.refine(args, "start", mem=mem)

    class _FailCtor:
        def __init__(self, **kw):
            raise RuntimeError("ctor boom")

    monkeypatch.setattr(epo_offline, "EPOLM", _FailCtor)
    with pytest.warns(UserWarning, match="disk full"):
        with pytest.raises(RuntimeError, match="ctor boom"):
            epo_offline.refine(args, "start", mem=mem)


def test_handoff_joins_slow_writer_before_fallback_clears_depths(tmp_path, monkeypatch):
    """Slow background writer finishes before fallback releases ``epo.depths_path``."""
    import time

    import torch

    img_root = _make_stub_images(tmp_path / "images")
    net_dir = tmp_path / "out" / "sparse_vggt_omega_416"
    net = _stub_net_class()()
    _, rec, depths = net.forward(
        img_root, str(net_dir), max_images=-1, save="async", save_depth=True,
        build_ff_data=False, prefetch_sizes=(512, 1024),
    )  # fmt: skip
    real_writer = net.last_writer

    def slow_writer():
        time.sleep(0.2)
        real_writer()

    class _HoldDepths(Solver):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.depths_path, self._modules = kw["depths_path"], {}

    def fb_clear(epo, **kw):
        fallback._release_gpu(epo)
        return epo, {"outcome": "re-run"}

    monkeypatch.setattr(epo_offline, "EPOLM", _HoldDepths)
    monkeypatch.setattr(epo_offline.fallback, "run", fb_clear)
    run_args = argparse.Namespace(
        images_path=img_root, output_path=str(tmp_path / "out"),
        model="vggt_omega_416", version=2, features=False, cuda_id=0,
    )  # fmt: skip
    mem = {
        "recon": rec, "depths": depths, "preloaded": net.last_preloaded,
        "writer": slow_writer,
    }  # fmt: skip
    epo_offline.refine(run_args, str(net_dir), mem=mem)
    assert depths == {} and sorted(os.listdir(net_dir)) == EXPECTED_WRITER_FILES
    saved = torch.load(net_dir / "depths.pth", weights_only=False)
    assert sorted(saved) == ["1/im0", "1/im1", "1/im2"]


def test_async_writer_leaves_text_files_timings_and_all_depths(tmp_path):
    """Async writer writes the exact COLMAP text files, ``timings.txt`` and all depths."""
    import torch

    img_root = _make_stub_images(tmp_path / "images")
    out_async = tmp_path / "async_out"
    out_sync = tmp_path / "sync_out"
    net = _stub_net_class()()
    _, _, depths = net.forward(
        img_root, str(out_async), max_images=-1, save="async", save_depth=True,
        build_ff_data=False, prefetch_sizes=(512, 1024),
    )  # fmt: skip
    net.last_writer()
    _stub_net_class()().forward(
        img_root, str(out_sync), max_images=-1, save=True, save_depth=True,
        build_ff_data=False,
    )  # fmt: skip
    assert sorted(os.listdir(out_async)) == EXPECTED_WRITER_FILES
    assert sorted(os.listdir(out_async)) == sorted(os.listdir(out_sync))
    saved = torch.load(out_async / "depths.pth", weights_only=False)
    assert sorted(saved) == ["1/im0", "1/im1", "1/im2"]
    for stem, entry in depths.items():
        for k in ("depth", "confidence"):
            assert torch.equal(saved[stem][k], entry[k])
    timing_keys = {
        line.split(":")[0]
        for line in (out_async / "timings.txt").read_text().splitlines()
    }
    assert {
        "load_and_preprocess",
        "run_model",
        "reconstruction",
        "total",
    } <= timing_keys


def _cpu_epo_class():
    """Fast CPU ``EPOLM`` subclass for offline fallback integration tests."""
    from epo import EPOLM, SolverConfig

    class _CpuEpo(EPOLM):
        def __init__(self, **kw):
            kw.update(
                device="cpu", backend="torch", fuse_reduction=False, use_amp=False,
                warm_start_steps=0, min_points=1, max_edges_points=64,
                edge_gate=None, edge_boost=None,
            )  # fmt: skip
            super().__init__(**kw)

        def __call__(self, *_a, **_kw):
            return super().__call__(
                SolverConfig(
                    clamp_max=(3.0,), fine_edges=None, mutual_check=None,
                    depth_field=None, oriented=None, tangent=None,
                    photometric=False, anneal=0, restart_last=0,
                    max_num_iterations=1, max_coarse_iterations=1,
                    max_total_iterations=2,
                )
            )  # fmt: skip

    return _CpuEpo


def _fake_omega_pass(block_stem, depth_val):
    """Return a stub ``fallback._omega_forward`` setting ``block_stem`` depth."""
    import torch

    def _run(images_dir, pass_dir):
        _stub_net_class()().forward(
            images_dir, pass_dir, max_images=-1, save=True, save_depth=True,
            build_ff_data=False,
        )  # fmt: skip
        dp = torch.load(os.path.join(pass_dir, "depths.pth"), weights_only=False)
        dp[block_stem]["depth"] = torch.full_like(dp[block_stem]["depth"], depth_val)
        torch.save(dp, os.path.join(pass_dir, "depths.pth"))

    return _run


def test_fallback_gets_depths_and_timings_from_in_memory_handoff(tmp_path, monkeypatch):
    """Fallback re-run uses in-memory ``depths`` and ``epo.timings`` without disk depths."""
    import numpy as np
    import torch

    names = ("im0.png", "im1.png", "im2.png", "im3.png")
    anchors = ["1/im0.png", "1/im1.png", "1/im2.png"]
    img_root, out_root = _make_stub_images(tmp_path / "images", names), tmp_path / "out"
    seen, orig_fb = {}, fallback.run

    def spy_fb(epo, **kw):
        seen.update(
            depths=kw["depths"],
            timings=dict(epo.timings),
            im0_depth=kw["depths"]["1/im0"]["depth"].clone(),
        )
        os.remove(out_root / "sparse_vggt_omega_416" / "depths.pth")
        new, seen["info"] = orig_fb(epo, **kw)
        return new, seen["info"]

    monkeypatch.setattr(epo_offline, "load_wrapper_class", lambda _n: _stub_net_class())
    monkeypatch.setattr(epo_offline, "EPOLM", _cpu_epo_class())
    monkeypatch.setattr(fallback, "detect_block", lambda *a: (["1/im3.png"], {}))
    monkeypatch.setattr(fallback, "choose_anchors", lambda *a: anchors)
    monkeypatch.setattr(
        fallback, "splice", lambda *a: ((2.0, np.eye(3), np.zeros(3)), anchors)
    )
    monkeypatch.setattr(fallback, "block_move", lambda *a: (10.0, 5.0))
    monkeypatch.setattr(
        fallback, "_omega_forward", lambda *a: _fake_omega_pass("1/im3", 7.0)
    )
    monkeypatch.setattr(epo_offline.fallback, "run", spy_fb)
    run_args = argparse.Namespace(
        images_path=img_root, output_path=str(out_root), model="vggt_omega_416",
        version=2, model_output=None, features=False, cuda_id=0, framing="auto",
    )  # fmt: skip
    epo_offline.run_single(run_args, None)
    assert isinstance(seen["depths"], dict) and seen["info"]["outcome"] == "re-run"
    assert {"load_images", "total_loading", "total_optimization"} <= set(seen["timings"])  # fmt: skip
    assert seen["info"]["t_pass"] >= 0 and seen["info"]["secs"] > 0
    assert "total:" in (out_root / "fallback" / "first" / "timings.txt").read_text()
    sp = torch.load(out_root / "fallback" / "start" / "depths.pth", weights_only=False)
    d3 = sp["1/im3"]["depth"]
    assert torch.equal(sp["1/im0"]["depth"], seen["im0_depth"])
    assert torch.allclose(d3, torch.full_like(d3, 14.0))


def test_reused_output_folder_reads_new_model(tmp_path):
    """Reusing one output folder with different photos always reads the latest run."""
    from epo.helpers.load import read_reconstruction_without_points

    dir_a = _make_stub_images(tmp_path / "a", ("a0.png", "a1.png", "a2.png"))
    dir_b = _make_stub_images(tmp_path / "b", ("b0.png", "b1.png"))
    out = str(tmp_path / "shared")

    net1 = _stub_net_class()()
    net1.forward(
        dir_a, out, max_images=-1, save="async", save_depth=True,
        build_ff_data=False, prefetch_sizes=(512, 1024),
    )  # fmt: skip
    net1.last_writer()
    _stub_net_class()().forward(
        dir_b, out, max_images=-1, save=True, save_depth=True, build_ff_data=False
    )
    rec = read_reconstruction_without_points(out)
    assert sorted(im.name for im in rec.images.values()) == ["1/b0.png", "1/b1.png"]

    net3 = _stub_net_class()()
    net3.forward(
        dir_a, out, max_images=-1, save="async", save_depth=True,
        build_ff_data=False, prefetch_sizes=(512, 1024),
    )  # fmt: skip
    net3.last_writer()
    rec3 = read_reconstruction_without_points(out)
    assert sorted(im.name for im in rec3.images.values()) == [
        "1/a0.png", "1/a1.png", "1/a2.png",
    ]  # fmt: skip


def test_offline_export_fill_depth_and_v1_features_skip(tmp_path, monkeypatch, capsys):
    """``--version 2`` sets ``fill_depth=True``; ``--version 1`` leaves False and only notes explicit ``--features``."""
    seen_kw = []

    class _RecEpo:
        images = {"1/a.png": {}}

        def __init__(self, **_kw):
            pass

        def __call__(self, **_kw):
            pass

        def to_colmap(self, _out, **kw):
            seen_kw.append(kw)

    base = dict(
        images_path=str(tmp_path), output_path=str(tmp_path / "o"),
        model="vggt_omega_416", cuda_id=0, features=False,
    )  # fmt: skip
    epo_offline.export(_RecEpo(), argparse.Namespace(**{**base, "version": 2}))
    epo_offline.export(_RecEpo(), argparse.Namespace(**{**base, "version": 1}))
    assert [kw["fill_depth"] for kw in seen_kw] == [True, False]

    monkeypatch.setattr(epo_offline, "EPO", _RecEpo)
    epo_offline.refine_epo(argparse.Namespace(**{**base, "version": 1}), "start")
    out_v1_default = capsys.readouterr().out
    assert "--features" not in out_v1_default
    assert seen_kw[-1]["fill_depth"] is False

    epo_offline.refine_epo(
        argparse.Namespace(**{**base, "version": 1, "features": True}), "start"
    )
    out_v1_flag = capsys.readouterr().out
    assert "--features" in out_v1_flag and "skipped" in out_v1_flag


def test_offline_large_fills_depth_and_skips_features(tmp_path, monkeypatch, capsys):
    """Large-scene pipeline sets ``fill_depth=True`` and notes ``--features`` only when passed."""
    import epo.online as online_mod

    large_kw = {}

    class _FakeSfM:
        info = {"not_tied": []}

        def __init__(self, *_a, **_k):
            pass

        def run(self, *_a):
            pass

        def save(self, *_a):
            pass

        def leave_out(self):
            return []

        def export(self, _out, **kw):
            large_kw.update(kw)

    monkeypatch.setattr(epo_offline, "find_images", lambda _p: ["1/a.png"])
    monkeypatch.setattr(epo_offline.chunks, "check_image_shapes", lambda _p: None)
    monkeypatch.setattr(epo_offline.chunks, "ChunkedSfM", _FakeSfM)
    monkeypatch.setattr(epo_offline, "run_tour", lambda *_a: None)
    monkeypatch.setattr(online_mod, "VGGTOmegaChunker", lambda **_k: None)
    base_large = dict(
        images_path=str(tmp_path), output_path=str(tmp_path / "o"),
        model="vggt_omega_416", cuda_id=0, chunk=10, window=20, version=2,
    )  # fmt: skip
    epo_offline.run_large(argparse.Namespace(**{**base_large, "features": False}), 5)
    assert "--features" not in capsys.readouterr().out
    assert large_kw == {"depth_refit": "field", "fill_depth": True}

    epo_offline.run_large(argparse.Namespace(**{**base_large, "features": True}), 5)
    out_large = capsys.readouterr().out
    assert "--features" in out_large and "skipped" in out_large


def test_calibration_cli_rejects_v1_large_and_unsupported_wrapper(
    tmp_path, monkeypatch
):
    """``--calibration`` exits cleanly on ``--version 1``, large mode, or unsupported wrappers."""
    cal_path = tmp_path / "cal.json"
    cal_path.write_text("[[500, 0, 320], [0, 500, 240], [0, 0, 1]]")
    img_root = _make_stub_images(tmp_path / "images")

    # --version 1 rejected in main() before network runs.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "epo_offline.py",
            "--images_path",
            img_root,
            "--output_path",
            str(tmp_path / "o1"),
            "--version",
            "1",
            "--calibration",
            str(cal_path),
        ],
    )
    with pytest.raises(SystemExit, match="--version 2"):
        epo_offline.main()

    # Large mode rejected in main() before network runs.
    monkeypatch.setattr(epo_offline, "plan", lambda _a: ("large", 2))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "epo_offline.py",
            "--images_path",
            img_root,
            "--output_path",
            str(tmp_path / "o2"),
            "--calibration",
            str(cal_path),
        ],
    )
    with pytest.raises(SystemExit, match="single-pass"):
        epo_offline.main()

    # Wrapper without `intrinsics` parameter rejected in run_model.
    class _NoIntrNet:
        def __init__(self, *_a, **_k):
            pass

        def forward(
            self, images_path, out, max_images=None, use_ba=False, save_depth=True
        ):
            return None

    monkeypatch.setattr(epo_offline, "load_wrapper_class", lambda _n: _NoIntrNet)
    cal = epo_offline.load_calibration(str(cal_path), ["1/im0.png"])
    run_args = argparse.Namespace(
        images_path=img_root, model="vggt_omega_416", cuda_id=0
    )
    with pytest.raises(SystemExit, match="intrinsics"):
        epo_offline.run_model(run_args, str(tmp_path / "m"), None, calibration=cal)


def test_calibration_cli_forwards_intrinsics_and_fixed_solver_kwargs(
    tmp_path, monkeypatch
):
    """``--calibration`` forwards ``intrinsics`` to ``run_model`` and fixed dicts to ``EPOLM``."""
    import json

    import numpy as np
    import pycolmap

    img_root = _make_stub_images(tmp_path / "images", ("a.png", "b.png"))
    K_a = [[500.0, 0.0, 240.0], [0.0, 510.0, 140.0], [0.0, 0.0, 1.0]]
    K_b = [[520.0, 0.0, 210.0], [0.0, 520.0, 160.0], [0.0, 0.0, 1.0]]
    cal_path = tmp_path / "cal.json"
    cal_path.write_text(json.dumps({"1/a.png": K_a, "1/b.png": K_b}))

    rec = pycolmap.Reconstruction()
    for cid, name in ((1, "1/a.png"), (2, "1/b.png")):
        rec.add_camera_with_trivial_rig(
            pycolmap.Camera(
                camera_id=cid,
                model="PINHOLE",
                width=450,
                height=300,
                params=[500.0, 500.0, 225.0, 150.0],
            )
        )
        rec.add_image_with_trivial_frame(
            pycolmap.Image(image_id=cid, name=name, camera_id=cid),
            pycolmap.Rigid3d(),
        )

    seen_intr = {}

    class _CapNet:
        def __init__(self, *_a, **_k):
            self.last_preloaded = None
            self.last_writer = None

        def forward(self, images_path, out, intrinsics=None, prefetch_sizes=(), **kw):
            seen_intr.update(intrinsics or {})
            return None, rec, {"1/a": {}, "1/b": {}}

    monkeypatch.setattr(epo_offline, "load_wrapper_class", lambda _n: _CapNet)
    monkeypatch.setattr(epo_offline, "EPOLM", Solver)
    monkeypatch.setattr(
        epo_offline.fallback, "run", lambda epo, **k: (epo, {"outcome": "no block"})
    )
    Solver.calls = []
    run_args = argparse.Namespace(
        images_path=img_root,
        output_path=str(tmp_path / "out"),
        model="vggt_omega_416",
        version=2,
        model_output=None,
        features=False,
        skip_feature_stage=False,
        calibration=str(cal_path),
        cuda_id=0,
        framing="auto",
    )
    epo_offline.run_single(run_args, None)
    assert sorted(seen_intr) == ["1/a.png", "1/b.png"]
    np.testing.assert_array_equal(seen_intr["1/a.png"], np.array(K_a))
    ctor = Solver.calls[-1][0]
    assert ctor["single_camera_per_folder"] is False
    assert ctor["camera_model"] == "SIMPLE_PINHOLE"
    assert ctor["f"] == {"value": {"1": 505.0, "2": 520.0}, "optim": False}
    assert ctor["cx"] == {"value": {"1": 240.0, "2": 210.0}, "optim": False}
    assert ctor["cy"] == {"value": {"1": 140.0, "2": 160.0}, "optim": False}
    assert "k1" not in ctor and "k2" not in ctor

    # Shared camera_id with conflicting calibration raises ValueError.
    shared_rec = pycolmap.Reconstruction()
    shared_rec.add_camera_with_trivial_rig(
        pycolmap.Camera(
            camera_id=1,
            model="PINHOLE",
            width=450,
            height=300,
            params=[500.0, 500.0, 225.0, 150.0],
        )
    )
    for iid, name in ((1, "1/a.png"), (2, "1/b.png")):
        shared_rec.add_image_with_trivial_frame(
            pycolmap.Image(image_id=iid, name=name, camera_id=1), pycolmap.Rigid3d()
        )
    cal = epo_offline.load_calibration(str(cal_path), ["1/a.png", "1/b.png"])
    with pytest.raises(ValueError, match="conflicting calibration"):
        epo_offline._calibration_solver_kwargs(shared_rec, cal)


def test_base_wrapper_reconstruct_returns_none_on_empty_conf_mask():
    """``BaseWrapper._reconstruct`` returns ``None`` cleanly when no pixel passes."""
    import numpy as np

    net = _stub_net_class()()
    preds = {
        "depth_map": np.ones((2, 8, 8), dtype=np.float32),
        "depth_conf": np.zeros((2, 8, 8), dtype=np.float32),
        "intrinsic": np.tile(np.eye(3, dtype=np.float32), (2, 1, 1)),
        "extrinsic": np.tile(np.eye(3, 4, dtype=np.float32), (2, 1, 1)),
        "points_rgb": np.zeros((2, 8, 8, 3), dtype=np.uint8),
    }
    assert net._reconstruct(preds, conf_thres=1.0, max_points_for_colmap=100) is None


def test_make_async_writer_isolates_depths_from_caller_clear(tmp_path):
    """Clearing caller's ``depths`` dict does not affect the async writer snapshot."""
    import torch

    img_root = _make_stub_images(tmp_path / "images")
    out_dir = tmp_path / "async_out"
    net = _stub_net_class()()
    _, _, depths = net.forward(
        img_root, str(out_dir), max_images=-1, save="async", save_depth=True,
        build_ff_data=False, prefetch_sizes=(512, 1024),
    )  # fmt: skip
    expected_keys = sorted(depths)
    depths.clear()
    net.last_writer()
    saved = torch.load(out_dir / "depths.pth", weights_only=False)
    assert sorted(saved) == expected_keys


def test_refine_closes_preloaded_when_build_solver_raises(args, monkeypatch):
    """``mem['preloaded'].close()`` runs in ``finally`` even if ``_build_solver`` fails."""
    closed = []
    preloaded = SimpleNamespace(close=lambda: closed.append(True))

    def boom(*_a, **_k):
        raise RuntimeError("solver init failed")

    monkeypatch.setattr(epo_offline, "_build_solver", boom)
    mem = {"recon": "rec", "depths": {}, "preloaded": preloaded, "writer": None}
    with pytest.raises(RuntimeError, match="solver init failed"):
        epo_offline.refine(args, "start", mem=mem)
    assert closed == [True]


def test_refine_runs_fallback_and_exports_before_reraising_writer_error(
    args, monkeypatch
):
    """A background writer error does not skip fallback or its post-fallback export."""
    second = Solver()
    fb_ran = []

    def run_fb(epo, **_kw):
        fb_ran.append(True)
        return second, {"outcome": "re-run"}

    def bad_writer():
        raise OSError("writer disk full")

    monkeypatch.setattr(epo_offline.fallback, "run", run_fb)
    mem = {"recon": "rec", "depths": {}, "preloaded": None, "writer": bad_writer}
    with pytest.raises(OSError, match="writer disk full"):
        epo_offline.refine(args, "start", mem=mem)
    assert fb_ran == [True]
    assert [e for e, _ in Solver.exports][-1] is second
    assert len(Solver.exports) == 2


def test_fallback_accepts_pathlib_path_for_depths_without_torch_save(
    tmp_path, monkeypatch
):
    """``fallback.run`` passes a ``pathlib.Path`` through without calling ``torch.save``."""
    from pathlib import Path

    import numpy as np
    import torch

    names = ("im0.png", "im1.png", "im2.png", "im3.png")
    anchors = ["1/im0.png", "1/im1.png", "1/im2.png"]
    img_root = _make_stub_images(tmp_path / "images", names)
    start_dir = tmp_path / "start"
    _stub_net_class()().forward(
        img_root, str(start_dir), max_images=-1, save=True, save_depth=True,
        build_ff_data=False,
    )  # fmt: skip
    depths_path = Path(start_dir) / "depths.pth"
    epo = _cpu_epo_class()(
        reconstruction_path=str(start_dir),
        images_path=img_root,
        depths_path=str(depths_path),
    )
    epo()

    saved_paths = []
    orig_save = torch.save

    def spy_save(obj, f, *a, **k):
        saved_paths.append(os.fspath(f))
        return orig_save(obj, f, *a, **k)

    seen_depths_arg = []
    orig_write_start = fallback.write_start

    def spy_write_start(export_dir, pass_dir, d_path, *a, **k):
        seen_depths_arg.append(d_path)
        return orig_write_start(export_dir, pass_dir, d_path, *a, **k)

    monkeypatch.setattr(torch, "save", spy_save)
    monkeypatch.setattr(fallback, "write_start", spy_write_start)
    monkeypatch.setattr(fallback, "detect_block", lambda *a: (["1/im3.png"], {}))
    monkeypatch.setattr(fallback, "choose_anchors", lambda *a: anchors)
    monkeypatch.setattr(
        fallback, "splice", lambda *a: ((1.0, np.eye(3), np.zeros(3)), anchors)
    )
    monkeypatch.setattr(fallback, "block_move", lambda *a: (10.0, 5.0))
    monkeypatch.setattr(
        fallback, "_omega_forward", lambda *a: _fake_omega_pass("1/im3", 6.0)
    )

    new, info = fallback.run(
        epo, work_dir=str(tmp_path / "fb"), images_path=img_root, depths=depths_path
    )
    assert info["outcome"] == "re-run" and new is not epo
    assert seen_depths_arg == [str(depths_path)]
    assert not any(p.endswith("input_depths.pth") for p in saved_paths)


def test_fallback_remaps_per_camera_calibration_dicts_on_rerun(tmp_path, monkeypatch):
    """Fallback preserves fixed per-camera calibration dicts when ``to_colmap`` renumbers cameras."""
    import numpy as np
    import pycolmap

    names = ("im0.png", "im1.png", "im2.png", "im3.png")
    anchors = ["1/im0.png", "1/im1.png", "1/im2.png"]
    img_root = _make_stub_images(tmp_path / "images", names)
    start_dir = tmp_path / "start"
    _stub_net_class()().forward(
        img_root, str(start_dir), max_images=-1, save=True, save_depth=True,
        build_ff_data=False,
    )  # fmt: skip
    f_vals = {"1": 460.0, "2": 465.0, "3": 470.0, "4": 475.0}
    cx_vals = {"1": 255.0, "2": 250.0, "3": 245.0, "4": 240.0}
    cy_vals = {"1": 135.0, "2": 138.0, "3": 141.0, "4": 144.0}
    epo = _cpu_epo_class()(
        reconstruction_path=str(start_dir),
        images_path=img_root,
        depths_path=str(start_dir / "depths.pth"),
        single_camera_per_folder=False,
        camera_model="SIMPLE_PINHOLE",
        f={"value": f_vals, "optim": False},
        cx={"value": cx_vals, "optim": False},
        cy={"value": cy_vals, "optim": False},
    )
    epo()

    monkeypatch.setattr(fallback, "detect_block", lambda *a: (["1/im3.png"], {}))
    monkeypatch.setattr(fallback, "choose_anchors", lambda *a: anchors)
    monkeypatch.setattr(
        fallback, "splice", lambda *a: ((1.0, np.eye(3), np.zeros(3)), anchors)
    )
    monkeypatch.setattr(fallback, "block_move", lambda *a: (10.0, 5.0))
    monkeypatch.setattr(
        fallback, "_omega_forward", lambda *a: _fake_omega_pass("1/im3", 6.0)
    )
    new, info = fallback.run(epo, work_dir=str(tmp_path / "fb"), images_path=img_root)
    assert info["outcome"] == "re-run" and new is not epo
    out_dir = str(tmp_path / "post_fb")
    new.to_colmap(out_dir, save_points=False)
    rec = pycolmap.Reconstruction(out_dir)
    by_name = {im.name: rec.cameras[im.camera_id].params for im in rec.images.values()}
    for i, name in enumerate(names, start=1):
        cid = str(i)
        np.testing.assert_allclose(
            by_name[f"1/{name}"], [f_vals[cid], cx_vals[cid], cy_vals[cid]], atol=1e-3
        )
