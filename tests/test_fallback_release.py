"""The fallback's release of the first EPO-LM run, before the second one is built beside it."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.lm_helpers import fallback  # noqa: E402


def test_the_release_of_the_first_run_leaves_the_callers_options_alone():
    """The first run is emptied for the second one's memory: its tensors and what holds them, not the plain option
    dicts ``forward`` was called with, which the caller passes to the second run too (``oriented`` came back empty:
    KeyError in the second run)."""
    import torch

    options = {"bins": 8, "sigma": 1.0, "levels": (1, 2)}
    epo = torch.nn.Module()
    epo._on_cfg = options
    epo.fields = {"a": {"dt": torch.zeros(4)}, "b": [torch.zeros(2)]}
    held = epo.fields
    epo.edges = torch.zeros(3)
    fallback._release_gpu(epo)
    assert options == {"bins": 8, "sigma": 1.0, "levels": (1, 2)}
    assert held == {} and epo.edges is None
