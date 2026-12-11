"""``forward(feature_stage=...)`` on an EPO-LM built in memory (``from_ff``).

The feature stage reads the images from disk again, at its own size. An instance built from a feed-forward dict has
none, and found that out after the whole solve. It is said before the solve now; a subclass that hands the stage its
frames (``reloc.solve._QueryEPOLM``) is not stopped.
"""

import os
import sys
import weakref

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epolm import EPOLM  # noqa: E402
from epo.helpers.cuda_graph_ops import gc_paused
from epo.lm_helpers.edges import InputPrefetch
from epo.reloc.solve import _Frames


class Reached(Exception):
    """The solve was started."""


def bare(cls):
    """An instance built in memory: no image paths; its solve starts with ``set_fixed_images``."""
    lm = object.__new__(cls)
    torch.nn.Module.__init__(lm)
    lm.image_path_list = None
    lm.intr_optim = dict.fromkeys(("f", "k1", "k2", "cx", "cy"), True)
    lm.lm_params = {}

    def started(*args):
        raise Reached

    lm.set_fixed_images = started
    return lm


def test_the_feature_stage_is_refused_before_the_solve():
    with pytest.raises(ValueError, match="feature_stage.*from_ff"):
        bare(EPOLM)(feature_stage=True)


def test_without_the_stage_and_with_frames_of_its_own_the_solve_starts():
    class WithFrames(EPOLM):
        def _feature_stage(self, *args):
            return super()._feature_stage(*args)

    with pytest.raises(Reached):
        bare(EPOLM)()
    with pytest.raises(Reached):
        bare(WithFrames)(feature_stage=True)


@pytest.mark.parametrize("fail", [False, True])
def test_finished_prefetch_releases_owner(fail, caplog):
    def load(_epo):
        if fail:
            raise ValueError("decode failed")
        return {"img.jpg": "pixels"}

    with gc_paused():
        lm = bare(EPOLM)
        ref = weakref.ref(lm)
        worker = lm._prefetch = InputPrefetch(lm, fn=load)
        worker.join()
        del lm
        assert ref() is None
        assert worker.result() == (None if fail else {"img.jpg": "pixels"})
        assert ("decode failed" in caplog.text) == fail


@pytest.mark.parametrize("in_memory", [False, True])
def test_forward_cleans_up_prefetch_and_preserves_solve_error(in_memory):
    lm = bare(EPOLM)
    joined = []

    class Worker(InputPrefetch):
        def join(self):
            super().join()
            joined.append(self)

    fine = lm._prefetch = Worker(fn=dict)
    feature = lm._fprefetch = _Frames({}) if in_memory else Worker(fn=dict)

    with pytest.raises(Reached):
        lm()

    assert joined == ([fine] if in_memory else [fine, feature])
    assert lm._prefetch is lm._fprefetch is None
