"""EPO online's loop solve subset: uniform ``loop_stride`` across the whole map, doubling on OOM retry."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from epo.online import EPOOnline  # noqa: E402

WINDOW = 12  # keyframes a window of the fake map holds


class Stop(Exception):
    """Ends the solve once its keyframes are known."""


def loop_solve(n, monkeypatch, fail_first=False, loop_stride=2):
    """The positions in the map of the keyframes each solve of one loop solve (seeds 10 and ``n - 10``) is given."""
    s = EPOOnline(chunker=None, device="cpu", loop_stride=loop_stride)
    keys = [f"k{i:04d}" for i in range(n)]
    s.poses = {k: np.eye(4) for k in keys}
    s.entries = {k: {} for k in keys}
    s.detector = SimpleNamespace(order=keys, index={k: i for i, k in enumerate(keys)})
    s.chunk_of = {k: i // WINDOW for i, k in enumerate(keys)}
    s.camera = np.array([500.0, 320.0, 240.0, 0.0, 0.0])
    s.fixes = frozenset({"oom"})
    given = []

    def solve_logged(rec, used, **kwargs):
        given.append([s.detector.index[k] for k in used])
        if fail_first and len(given) == 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        raise Stop

    monkeypatch.setattr(s, "_solve_logged", solve_logged)
    monkeypatch.setattr("epo.online.pair_counts", lambda *a: np.zeros(len(a[4])))
    s._loop_solve("loop1", [keys[10], keys[n - 10]])
    return given


def expected(n, stride):
    """Every ``stride``-th keyframe, the last one and the two seeds' windows."""
    windows = {i for i in range(n) if i // WINDOW in (10 // WINDOW, (n - 10) // WINDOW)}
    return sorted(set(range(0, n, stride)) | {n - 1} | windows)


@pytest.mark.parametrize("n", [120, 320, 960, 1500])
def test_loop_solve_uses_uniform_stride_on_maps_of_any_length(monkeypatch, n):
    (given,) = loop_solve(n, monkeypatch)
    assert given == expected(n, 2)


def test_the_out_of_memory_retry_takes_twice_the_stride_in_use(monkeypatch):
    n = 960
    first, again = loop_solve(n, monkeypatch, fail_first=True)
    assert first == expected(n, 2) and again == expected(n, 4)
