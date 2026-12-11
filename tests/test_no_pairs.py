"""A scene with no pair to optimise is refused with its reason.

One or two images, or images none of which stands in a connected group of three: the viewgraph is empty. The
constructor warned, and the optimisation then failed on an index into no cameras (IndexError at the first Adam step)
with nothing exported. No scene: the check runs before anything else of the object is read.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epo import EPO  # noqa: E402


@pytest.mark.parametrize("images", [1, 2, 7])
def test_an_empty_viewgraph_is_said_before_the_optimisation(images):
    epo = object.__new__(EPO)
    epo.viewgraph, epo.images = [], {f"0/{i}.png": {} for i in range(images)}
    with pytest.raises(
        ValueError, match=f"no pair of images to optimise: {images} image"
    ):
        EPO.forward(epo)
