"""Large scenes (``epo.chunks.ChunkedSfM``): the export writes the lens the map was solved with.

The export's EPO-LM holds the cameras and does not run, so no solve writes the radial terms where the export reads
them: the model went out as ``RADIAL [f cx cy 0 0]`` with its points unprojected as a pinhole sees them. No model
and no GPU: the EPO-LM is a stub that records what its export would read.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo import chunks  # noqa: E402
from epo.epolm import EPOLM  # noqa: E402


def test_the_export_hands_the_held_lens_to_the_model(tmp_path, monkeypatch):
    """No solve runs on the export's EPO-LM, so nothing wrote the distortion where the export reads it."""
    seen = {}

    class Held(EPOLM):
        def to_colmap(self, out, **kwargs):
            seen.update(k1=self.lm_k1.tolist(), k2=self.lm_k2.tolist(), on=self._k1_on)
            os.makedirs(out)

    def from_ff(entries, **kwargs):
        assert kwargs["backend"] == "torch"
        assert kwargs["use_amp"] is False
        held = object.__new__(Held)
        torch.nn.Module.__init__(held)
        held.images = {}
        held.lm_params = {
            "k1": torch.tensor([kwargs["k1"]["value"]]),
            "k2": torch.tensor([kwargs["k2"]["value"]]),
        }
        return held

    monkeypatch.setattr(chunks.EPOLM, "from_ff", staticmethod(from_ff))
    sfm = object.__new__(chunks.ChunkedSfM)
    sfm.keys, sfm.device, sfm.info = ["0/a.jpg", "0/b.jpg", "0/c.jpg"], "cpu", {}
    sfm.entries, sfm.camera = (
        dict.fromkeys(sfm.keys),
        np.array([500.0, 320.0, 240.0, 0.05, -0.02]),
    )
    sfm.export(str(tmp_path / "sparse_epo"))
    assert (
        np.allclose(seen["k1"], [0.05])
        and np.allclose(seen["k2"], [-0.02])
        and seen["on"]
    )
