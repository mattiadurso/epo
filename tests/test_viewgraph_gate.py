"""Viewgraph round-trip gate: ``cheirality`` and the ``two_way`` rules, on CPU.

Synthetic pinhole scenes with constant-depth planes; the round trip's Triton
kernel is swapped for the torch reference chain (which, like the kernel,
ignores the image bounds: the filter's own masks handle them). A camera
turned 180 degrees about its centre sees every point from behind, mirrored
back into the image: the plain gate admits it, the cheirality gate does
not. A camera moved toward the plane sees a quarter of the other's view, so
the two trips of a pair count differently.
"""

import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

from epo.epolm import _GATE_DEFAULTS
from epo.helpers import reprojection
from epo.helpers.reprojection import (
    _round_trip_inliers,
    _stack_pair_inputs,
    create_grid,
    filter_viewgraph_by_reprojection_batched,
)

H = W = 40
F_PX, Z = 40.0, 5.0
GATE = {"border": 2, "sampling_factor": 2, "reprojection_error": 1.0}
_ORIG_REPROJECT = reprojection.reproject_2D_2D


@pytest.fixture(autouse=True)
def torch_round_trip(monkeypatch):
    """The reference chain in place of the CUDA-only Triton kernel."""
    reference = reprojection.reproject_2D_2D

    def reproject(**kw):
        return reference(**{**kw, "backend": "torch", "img1_shape": None, "border": 0})

    monkeypatch.setattr(reprojection, "reproject_2D_2D", reproject)


class _Poses:
    def __init__(self, P):
        self.P = P

    def get_projection_matrix(self, names):
        return torch.stack([self.P[n] for n in names])


class _Intrinsics:
    def __init__(self, K):
        self.K = K

    def get_intrinsic_matrix(self, cam_ids):
        return torch.stack([self.K[c] for c in cam_ids])


def _pose(R=None, t=(0.0, 0.0, 0.0)):
    P = torch.eye(4)
    if R is not None:
        P[:3, :3] = torch.tensor(R)
    P[:3, 3] = torch.tensor(t)
    return P


def _scene(views):
    """``views``: name -> (world-to-camera pose, plane depth, camera id)."""
    K = torch.tensor([[F_PX, 0, (W - 1) / 2], [0, F_PX, (H - 1) / 2], [0, 0, 1]])
    images, P = {}, {}
    for name, (pose, depth, cam) in views.items():
        images[name] = {
            "depth": torch.full((H, W), depth),
            "hw": (H, W),
            "cam_id": cam,
        }
        P[name] = pose
    cams = {v[2] for v in views.values()}
    return images, _Intrinsics(dict.fromkeys(cams, K)), _Poses(P)


def _gate(scene, pairs, min_points=1, **kw):
    images, intr, poses = scene
    return filter_viewgraph_by_reprojection_batched(
        pairs, images, intr, poses, min_points=min_points, device="cpu", **GATE, **kw
    )


def _trip(scene, i, j, cheirality=False):
    """One-way round-trip count of ``i -> j -> i``."""
    images, intr, poses = scene
    idx, *inputs = _stack_pair_inputs(images, intr, poses, "cpu")
    grid = create_grid(inputs[2], sampling_factor=GATE["sampling_factor"],
                       border=GATE["border"])[None]  # fmt: skip
    src, dst = torch.tensor([idx[i]]), torch.tensor([idx[j]])
    return int(
        _round_trip_inliers(
            grid, src, dst, inputs, GATE["border"], GATE["reprojection_error"],
            cheirality=cheirality,
        )[0]
    )  # fmt: skip


def _behind_scene():
    """``a`` at the origin, ``b`` turned 180 degrees about y, ``c`` shifted."""
    flip = [[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]]
    return _scene(
        {
            "a": (_pose(), Z, 0),
            "b": (_pose(flip), Z, 0),
            "c": (_pose(t=(-0.5, 0.0, 0.0)), Z, 0),
        }
    )


def test_cheirality_rejects_a_pair_seen_from_behind():
    """Every point passes from behind without the cheirality gate; none with it."""
    scene = _behind_scene()
    n = _trip(scene, "a", "b")  # all but the grid column on the border
    assert n > 0.9 * len(create_grid(torch.zeros(1, H, W), sampling_factor=2, border=2))
    assert _trip(scene, "a", "b", cheirality=True) == 0
    assert _trip(scene, "b", "a", cheirality=True) == 0
    kept, counts = _gate(scene, [("a", "b")], min_points=10)
    assert kept == [("a", "b")] and counts[("a", "b")] == n
    kept, counts = _gate(scene, [("a", "b")], min_points=10, cheirality=True)
    assert kept == [] and counts[("a", "b")] == 0


def test_cheirality_keeps_a_pair_in_front():
    """In front of both cameras, the gate changes no count."""
    scene = _behind_scene()
    pairs = [("a", "c")]
    for two_way in (None, "all", "cross", "symmetric"):
        off = _gate(scene, pairs, two_way=two_way)[1]
        on = _gate(scene, pairs, two_way=two_way, cheirality=True)[1]
        assert on == off and off[("a", "c")] > 0


def _zoom_scene(cam_b=0):
    """``b`` halfway to the plane: it sees the centre quarter of ``a``'s view."""
    return _scene({"a": (_pose(), Z, 0), "b": (_pose(t=(0, 0, -Z / 2)), Z / 2, cam_b)})


def test_existing_two_way_rules_unchanged():
    """``None`` one way; ``"all"`` the better way; ``"cross"`` across cameras."""
    for cam_b in (0, 1):
        scene = _zoom_scene(cam_b)
        ab, ba = _trip(scene, "a", "b"), _trip(scene, "b", "a")
        expected = {None: ab, "all": max(ab, ba), "cross": ba if cam_b else ab}
        for two_way, count in expected.items():
            assert _gate(scene, [("a", "b")], two_way=two_way)[1] == {("a", "b"): count}


def test_bad_two_way_fails():
    """An unknown rule is rejected."""
    with pytest.raises(ValueError, match="two_way"):
        _gate(_zoom_scene(), [("a", "b")], two_way="min")


def test_symmetric_is_independent_of_pair_and_name_order():
    """Same-camera zoom pair keeps max(ab, ba) regardless of file-name order."""
    scene = _zoom_scene(cam_b=0)
    ab, ba = _trip(scene, "a", "b"), _trip(scene, "b", "a")
    assert ab < ba
    mid = (ab + ba) // 2
    for scale_tolerant in (False, True):
        for pair in (("a", "b"), ("b", "a")):
            kept, counts = _gate(
                scene,
                [pair],
                min_points=mid,
                two_way="symmetric",
                scale_tolerant=scale_tolerant,
            )
            assert kept == [pair] and counts == {pair: ba}

    # Flip file names so the close-up sorts first; "cross" flips its decision
    # while "symmetric" keeps the exact same pair and count.
    flipped = _scene(
        {
            "a_close": (_pose(t=(0, 0, -Z / 2)), Z / 2, 0),
            "z_wide": (_pose(), Z, 0),
        }
    )
    pair_orig = list(itertools.combinations(sorted(scene[0]), 2))
    pair_flip = list(itertools.combinations(sorted(flipped[0]), 2))
    assert _gate(scene, pair_orig, min_points=mid, two_way="cross")[0] == []
    assert _gate(flipped, pair_flip, min_points=mid, two_way="cross")[0] == pair_flip
    k_orig, c_orig = _gate(
        scene, pair_orig, min_points=mid, two_way="symmetric", scale_tolerant=True
    )
    k_flip, c_flip = _gate(
        flipped, pair_flip, min_points=mid, two_way="symmetric", scale_tolerant=True
    )
    assert len(k_orig) == len(k_flip) == 1
    assert next(iter(c_orig.values())) == next(iter(c_flip.values())) == ba


def _scale_mismatch_scene():
    """Shifted views with a 1.5x depth discrepancy: ``b`` same camera, ``c`` cross."""
    return _scene(
        {
            "a": (_pose(), Z, 0),
            "b": (_pose(t=(-0.5, 0.0, 0.0)), 1.5 * Z, 0),
            "c": (_pose(t=(-0.5, 0.0, 0.0)), 1.5 * Z, 1),
        }
    )


def test_symmetric_rescales_cross_camera_only():
    """With scale_tolerant=True, "symmetric" rescales cross-camera pairs only."""
    scene = _scale_mismatch_scene()
    pairs = [("a", "b"), ("a", "c")]
    all_counts = _gate(scene, pairs, two_way="all", scale_tolerant=True)[1]
    cross_counts = _gate(scene, pairs, two_way="cross", scale_tolerant=True)[1]
    assert all_counts[("a", "b")] > 0 and cross_counts[("a", "c")] > 0

    for batch_size in (1, 10):
        sym_scaled = _gate(
            scene,
            pairs,
            two_way="symmetric",
            scale_tolerant=True,
            batch_size=batch_size,
        )[1]
        assert sym_scaled[("a", "b")] == 0
        assert sym_scaled[("a", "c")] == cross_counts[("a", "c")]

        sym_plain = _gate(
            scene,
            pairs,
            two_way="symmetric",
            scale_tolerant=False,
            batch_size=batch_size,
        )[1]
        assert sym_plain == {("a", "b"): 0, ("a", "c"): 0}


def test_epolm_gate_default_stays_cross():
    """EPOLM keeps "cross" by default; "symmetric" is opt-in."""
    assert _GATE_DEFAULTS["viewgraph_two_way"] == "cross"


def _to_cuda_scene(scene):
    images_cpu, intr_cpu, poses_cpu = scene
    images_gpu = {k: {**v, "depth": v["depth"].cuda()} for k, v in images_cpu.items()}
    intr_gpu = _Intrinsics({k: v.cuda() for k, v in intr_cpu.K.items()})
    poses_gpu = _Poses({k: v.cuda() for k, v in poses_cpu.P.items()})
    return images_gpu, intr_gpu, poses_gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + triton")
def test_symmetric_cuda_matches_cpu_and_is_name_order_invariant(monkeypatch):
    """On CUDA + Triton, "symmetric" matches CPU and ignores pair order."""
    scene = _zoom_scene(cam_b=0)
    expected = max(_trip(scene, "a", "b"), _trip(scene, "b", "a"))
    monkeypatch.setattr(reprojection, "reproject_2D_2D", _ORIG_REPROJECT)
    images_gpu, intr_gpu, poses_gpu = _to_cuda_scene(scene)
    cam_gpu = {
        "k1": torch.zeros(2, device="cuda"),
        "depth_scale": torch.ones(2, device="cuda"),
    }
    for camera in (None, cam_gpu):
        c_ab = filter_viewgraph_by_reprojection_batched(
            [("a", "b")],
            images_gpu,
            intr_gpu,
            poses_gpu,
            min_points=1,
            device="cuda",
            two_way="symmetric",
            scale_tolerant=True,
            camera=camera,
            **GATE,
        )[1][("a", "b")]
        c_ba = filter_viewgraph_by_reprojection_batched(
            [("b", "a")],
            images_gpu,
            intr_gpu,
            poses_gpu,
            min_points=1,
            device="cuda",
            two_way="symmetric",
            scale_tolerant=True,
            camera=camera,
            **GATE,
        )[1][("b", "a")]
        assert c_ab == c_ba and abs(c_ab - expected) <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + triton")
def test_symmetric_cuda_rescales_cross_camera_only(monkeypatch):
    """On CUDA + Triton, pure-same, pure-cross, and mixed batches match CPU."""
    scene = _scale_mismatch_scene()
    pairs = [("a", "b"), ("a", "c")]
    cpu = _gate(scene, pairs, two_way="symmetric", scale_tolerant=True)[1]
    assert cpu[("a", "b")] == 0 and cpu[("a", "c")] > 0
    monkeypatch.setattr(reprojection, "reproject_2D_2D", _ORIG_REPROJECT)
    images_gpu, intr_gpu, poses_gpu = _to_cuda_scene(scene)
    cam_gpu = {
        "k1": torch.zeros(3, device="cuda"),
        "depth_scale": torch.ones(3, device="cuda"),
    }
    for camera in (None, cam_gpu):
        for batch_size in (1, 10):
            gpu = filter_viewgraph_by_reprojection_batched(
                pairs,
                images_gpu,
                intr_gpu,
                poses_gpu,
                min_points=1,
                device="cuda",
                batch_size=batch_size,
                two_way="symmetric",
                scale_tolerant=True,
                camera=camera,
                **GATE,
            )[1]
            assert gpu[("a", "b")] == 0
            assert abs(gpu[("a", "c")] - cpu[("a", "c")]) <= 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))


def _lens_scene(focals, depth=Z):
    """Cameras at one pose looking at a plane; ``focals``: name -> (focal px, camera id)."""
    images, P, K = {}, {}, {}
    for name, (f, cam) in focals.items():
        images[name] = {
            "depth": torch.full((H, W), depth),
            "hw": (H, W),
            "cam_id": cam,
        }
        P[name] = _pose()
        K[cam] = torch.tensor([[f, 0, (W - 1) / 2], [0, f, (H - 1) / 2], [0, 0, 1]])
    return images, _Intrinsics(K), _Poses(P)


def test_pair_magnification_is_the_focal_ratio_at_one_pose():
    images, intr, poses = _lens_scene(
        {"a": (F_PX, 0), "b": (3 * F_PX, 1), "c": (F_PX, 0)}
    )
    pairs = [("a", "b"), ("b", "a"), ("a", "c")]
    m = reprojection.pair_magnification(
        pairs, images, intr, poses, device="cpu", sampling_factor=2, border=2
    )
    assert m.tolist() == pytest.approx([3.0, 3.0, 1.0])


def test_limit_drops_only_cross_camera_pairs_beyond_the_ratio():
    images, intr, poses = _lens_scene(
        {"a": (F_PX, 0), "b": (3 * F_PX, 1), "c": (1.5 * F_PX, 2), "d": (F_PX, 0)}
    )
    vg = [("a", "b"), ("a", "c"), ("a", "d"), ("b", "c")]
    kept = reprojection.limit_cross_camera_magnification(
        vg, images, intr, poses, 2.0, device="cpu", sampling_factor=2, border=2
    )
    # a-b: 3x across cameras -> dropped; a-c 1.5x, b-c 2x -> kept; a-d same camera.
    assert kept == [("a", "c"), ("a", "d"), ("b", "c")]


def test_limit_is_a_no_op_with_one_camera():
    images, intr, poses = _lens_scene({"a": (F_PX, 0), "b": (F_PX, 0)})
    vg = [("a", "b")]
    assert (
        reprojection.limit_cross_camera_magnification(
            vg, images, intr, poses, 2.0, device="cpu"
        )
        is vg
    )


def test_pair_magnification_reads_the_depth_scale_of_the_camera():
    """A lens whose raw depth is 1.3x the other's (as a per-lens depth scale
    would leave it): without ``camera`` no point agrees in depth, so the pair
    is unmeasured (1); with the scale undone it is the focal ratio (3). A
    camera at k1 = k2 = 0 and unit scale reads as ``None``."""
    images, intr, poses = _lens_scene({"a": (F_PX, 0), "b": (3 * F_PX, 1)})
    kw = {"device": "cpu", "sampling_factor": 2, "border": 2}
    pairs = [("a", "b"), ("b", "a")]

    def mag(camera=None):
        return reprojection.pair_magnification(
            pairs, images, intr, poses, camera=camera, **kw
        )

    plain = mag()
    zero = {"k1": torch.zeros(2), "k2": torch.zeros(2), "depth_scale": torch.ones(2)}
    assert torch.allclose(mag(zero), plain)
    assert plain.tolist() == pytest.approx([3.0, 3.0])
    images["b"]["depth"] = images["b"]["depth"] * 1.3
    assert mag().tolist() == [1.0, 1.0]
    cam = {"k1": torch.zeros(2), "depth_scale": torch.tensor([1.0, 1 / 1.3])}
    assert mag(cam).tolist() == pytest.approx([3.0, 3.0])
