"""``to_colmap`` writes ``pairs.json``: the image-name pairs of the last solve."""

from types import SimpleNamespace

import torch

from epo.epo_modules.reconstruct import ReconstructModule


def _model(**kw):
    base = dict(
        completed_iterations=5,
        viewgraph=[("1/a.jpg", "1/b.jpg"), ("1/b.jpg", "2/c.jpg")],
        image_id_map={"1/a.jpg": 0, "1/b.jpg": 1, "2/c.jpg": 2},
    )
    return SimpleNamespace(**{**base, **kw})


def test_epo_lm_exports_the_drawn_pairs_by_name():
    """EPO-LM's last stage solves the drawn subset, not the whole viewgraph."""
    model = _model(_drawn_pairs=torch.tensor([[2, 0]]))
    assert ReconstructModule._solved_pairs(model) == [["2/c.jpg", "1/a.jpg"]]


def test_epo_exports_its_viewgraph():
    """EPO's Adam loop samples from the whole viewgraph."""
    assert ReconstructModule._solved_pairs(_model()) == [
        ["1/a.jpg", "1/b.jpg"],
        ["1/b.jpg", "2/c.jpg"],
    ]


def test_no_solve_no_pairs():
    """A held model (the large-scene export) solved nothing: no pairs.json."""
    model = _model(completed_iterations=0, _drawn_pairs=torch.tensor([[0, 1]]))
    assert ReconstructModule._solved_pairs(model) is None
