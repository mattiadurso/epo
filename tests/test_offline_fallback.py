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
    """Stands for EPOLM: records its exports."""

    exports = []

    def __init__(self, **kwargs):
        self.images = {"0/a.jpg": {}, "0/b.jpg": {}}

    def __call__(self):
        pass

    def to_colmap(self, out, **kwargs):
        Solver.exports.append((self, out))


@pytest.fixture()
def args(tmp_path, monkeypatch):
    Solver.exports = []
    monkeypatch.setattr(epo_offline, "EPOLM", Solver)
    return argparse.Namespace(
        images_path="images",
        output_path=str(tmp_path),
        cuda_id=0,
        model="vggt_omega_416",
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
