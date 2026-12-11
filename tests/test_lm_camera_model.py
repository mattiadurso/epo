"""EPOLM's ``camera_model``: which radial terms each COLMAP model holds at 0."""

import pytest

from epo.epolm import _camera_model_specs

NONE = {"f": None, "cx": None, "cy": None, "k1": None, "k2": None}
OFF = {"value": None, "optim": False}


def test_radial_keeps_every_spec():
    """RADIAL has every term: the specs pass through untouched."""
    specs = dict(NONE, f={"value": 1432.0, "optim": False})
    assert _camera_model_specs("RADIAL", specs) == specs


@pytest.mark.parametrize(
    "model, held", [("SIMPLE_RADIAL", ("k2",)), ("SIMPLE_PINHOLE", ("k1", "k2"))]
)
def test_missing_terms_are_held_at_zero(model, held):
    """The terms a model lacks start at 0 and stay there; the rest keep theirs."""
    out = _camera_model_specs(model, NONE)
    for name in NONE:
        assert out[name] == (OFF if name in held else None)


@pytest.mark.parametrize(
    "model, name", [("SIMPLE_RADIAL", "k2"), ("SIMPLE_PINHOLE", "k1")]
)
def test_giving_a_missing_term_raises(model, name):
    """A term the model lacks cannot be given, not even as fixed."""
    with pytest.raises(ValueError, match=f"{model} has no {name}"):
        _camera_model_specs(model, dict(NONE, **{name: OFF}))


def test_unknown_model_raises():
    """Only COLMAP's SIMPLE_PINHOLE, SIMPLE_RADIAL and RADIAL are accepted."""
    with pytest.raises(ValueError, match="camera_model must be one of"):
        _camera_model_specs("OPENCV", NONE)


def test_every_intrinsic_is_learned_by_default():
    """With no spec, or a value without ``optim``, each intrinsic is refined."""
    from epo.epolm import _parse_intrinsic

    for name in ("f", "cx", "cy", "k1", "k2"):
        assert _parse_intrinsic(name, None) == (None, True)
        assert _parse_intrinsic(name, {"value": 1.0}) == (1.0, True)
        assert _parse_intrinsic(name, {"value": 1.0, "optim": False}) == (1.0, False)


@pytest.mark.parametrize("k2", [None, (-0.06, 0.04)])
def test_export_lift_undistorts_with_each_axis_focal(monkeypatch, k2):
    """``compute_edges_3D`` undistorts the edges with ``f_y = f aspect``, as
    EPO's ``undistort_pixels`` does for the camera module's ``K``, and puts the
    distorted edges back."""
    from types import SimpleNamespace

    import torch

    from epo.epo import EPO
    from epo.epolm import EPOLM
    from epo.helpers.reprojection import undistort_pixels

    dt = torch.float64
    edges = torch.rand(2, 50, 2, generator=torch.Generator().manual_seed(0), dtype=dt)
    edges = edges * 60
    k = torch.tensor([[50.0, 31.5, 29.0], [45.0, 30.0, 31.0]], dtype=dt)
    aspect = torch.tensor([0.95, 1.04], dtype=dt)
    p = {"alpha": torch.tensor([0.02, -0.03], dtype=dt)}
    p["k1"] = torch.tensor([0.08, -0.05], dtype=dt)
    if k2 is not None:
        p["k2"] = torch.tensor(k2, dtype=dt)
    lm = object.__new__(EPOLM)
    lm.edges_padded = SimpleNamespace(params=edges)
    lm.images_cams_ids = torch.tensor([[0, 1], [1, 0]])
    lm.intrinsics = SimpleNamespace(k_params=k, aspect=aspect)
    lm.lm_params, lm._k1_on = p, True
    lifted = []
    monkeypatch.setattr(
        EPO, "compute_edges_3D", lambda s, b=None: lifted.append(s.edges_padded.params)
    )
    lm.compute_edges_3D()
    cams = lm.images_cams_ids[:, 1]
    f = k[cams, 0] * (1 + p["alpha"][cams])
    K = torch.zeros(2, 3, 3, dtype=dt)
    K[:, 0, 0], K[:, 1, 1], K[:, 2, 2] = f, f * aspect[cams], 1.0
    K[:, 0, 2], K[:, 1, 2] = k[cams, 1], k[cams, 2]
    ref = undistort_pixels(
        edges, K, p["k1"][cams], k2=p["k2"][cams] if k2 is not None else None
    )
    assert torch.allclose(lifted[0], ref, rtol=0, atol=1e-9)
    assert lm.edges_padded.params is edges
