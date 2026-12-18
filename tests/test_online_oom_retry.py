"""EPO online's out-of-memory retry: is the failed solve gone when the retry starts?

A solve that runs out of GPU memory is tried once more on fewer keyframes (the whole-map solve on its last
``oom_retry_kf``; a loop solve, with the fix "oom", on a twice coarser subset). The retry must start after the failed
solve's EPOLM and tensors are freed: while its exception is being handled they are alive through the traceback, and
``torch.cuda.empty_cache()`` frees nothing. No model and no GPU: the solve is replaced by one that fails as CUDA does and
holds an object the way ``epo_solve`` holds its ``epo``; the retry looks whether that object is still there.
"""

import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


class Solver:
    """Stands for the failed solve's EPOLM: a local of the frame that raises."""


@pytest.fixture()
def online(monkeypatch):
    """An EPOOnline without its network, 400 keyframes in the map; ``seen`` = was the failed solve alive at the retry."""
    from epo.online import EPOOnline

    s = EPOOnline(chunker=None, device="cpu")
    s.poses = {f"k{i:03d}": np.eye(4) for i in range(400)}
    s.entries = {k: {} for k in s.poses}
    first, seen = [], []

    def solve_logged(rec, keys, **kwargs):
        if not first:
            epo = Solver()
            first.append(weakref.ref(epo))
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        seen.append(first[0]() is not None)
        raise ValueError("the retry started: enough for this test")

    monkeypatch.setattr(s, "_solve_logged", solve_logged)
    return s, seen


def test_the_whole_map_retry_starts_after_the_failed_solve_is_freed(online):
    s, seen = online
    s._map_solve("loop0")
    assert s.solves[-1]["retry"] == "oom"
    msg = "the failed solve's objects are still alive when the retry starts"
    assert seen == [False], msg


def test_the_loop_solve_retry_starts_after_the_failed_solve_is_freed(
    online, monkeypatch
):
    s, seen = online
    keys = list(s.poses)
    s.detector = SimpleNamespace(order=keys, index={k: i for i, k in enumerate(keys)})
    s.chunk_of = {k: i // 12 for i, k in enumerate(keys)}
    s.camera = np.array([500.0, 320.0, 240.0, 0.0, 0.0])
    s.fixes = frozenset({"oom"})
    monkeypatch.setattr(
        "epo.online.pair_counts",
        lambda poses, entries, camera, seed, cand, device: np.zeros(len(cand)),
    )
    s._loop_solve("loop1", [keys[10], keys[390]])
    assert s.solves[-1]["retry"] == "oom"
    msg = "the failed solve's objects are still alive when the retry starts"
    assert seen == [False], msg
