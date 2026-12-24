"""Map / query roles of ``epo.epolm``: frozen map, held-out and depth-less images.

The role logic (which pairs survive, which rows exist, which parameters the
solver may move, which poses must not change at all) is pure bookkeeping on
the viewgraph, so it is exercised here on a bare ``EPOLM`` shell carrying
only the attributes those methods read. No scene, no GPU.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

from epo.epolm import EPOLM
from epo.helpers.reprojection import filter_pairs_by_forward_projection
from epo.lm_helpers import build_rows, rotmat_to_quat

N_IMG, N_CAM = 8, 2


def _shell(image_cam=(0, 0, 0, 0, 0, 0, 1, 1)):
    """An ``EPOLM`` with just the attributes the role methods read."""
    lm = object.__new__(EPOLM)
    lm.num_images = N_IMG
    lm.device = torch.device("cpu")
    lm.dtype = torch.float64
    lm.image_id_map = {f"img{i}.jpg": i for i in range(N_IMG)}
    lm.images_cams_ids = torch.tensor([[i, c] for i, c in enumerate(image_cam)])
    pairs = [(i, j) for i in range(N_IMG) for j in range(i + 1, N_IMG)]
    lm.viewgraph_ids = torch.tensor(
        [(i, j, image_cam[i], image_cam[j]) for i, j in pairs], dtype=torch.long
    )
    lm._n_cam = N_CAM
    lm._n_pose = 6 * N_IMG
    lm.n_cam_params = 6 * N_IMG + 5 * N_CAM
    lm.n_params = lm.n_cam_params
    lm.lm_distortion = False
    lm._lm_ext = False
    lm._intr_act = dict.fromkeys(("f", "k1", "k2", "cx", "cy"), False)
    lm._intr_act["f"] = True
    lm.depth_mode = "pixel"
    lm._pair_w = None  # every pair weighs 1
    lm._fixed_poses = False  # forward's fixed_poses
    lm.set_fixed_images(None)
    return lm


def test_all_free_is_the_joint_refinement_rows():
    """With no roles set, the rows are the plain both-directions viewgraph."""
    lm = _shell()
    lm.set_pairs(None)
    ref = build_rows(lm.viewgraph_ids, N_IMG, N_CAM, lm.device)
    assert lm.num_pairs == lm.viewgraph_ids.shape[0]
    assert torch.equal(lm._rows["src"], ref["src"])
    assert torch.equal(lm._rows["tgt"], ref["tgt"])
    assert torch.equal(lm._rows["gidx"], ref["gidx"])
    assert lm._depth_free


def test_dropped_images_leave_the_viewgraph():
    """A held-out image appears in no row and no pair."""
    out = [0, 3]
    lm = _shell()
    lm.set_fixed_images(None, dropped=[f"img{i}.jpg" for i in out])
    lm.set_pairs(None)
    for i in out:
        assert not bool((lm._rows["src"] == i).any())
        assert not bool((lm._rows["tgt"] == i).any())
    kept = N_IMG - len(out)
    assert lm.num_pairs == kept * (kept - 1) // 2


def test_map_to_map_pairs_are_dropped():
    """Only pairs that touch a free image can constrain anything."""
    lm = _shell()
    fixed = list(range(2, N_IMG))
    lm.set_fixed_images(fixed)
    lm.set_pairs(None)
    src, tgt = lm._rows["src"], lm._rows["tgt"]
    free = torch.tensor([True, True] + [False] * (N_IMG - 2))
    assert bool((free[src] | free[tgt]).all())
    assert lm.num_pairs == 2 * (N_IMG - 2) + 1


def test_query_without_depth_is_only_a_target():
    """``query_depth=False``: every row is a map edge, so no depth is free."""
    lm = _shell()
    lm.set_fixed_images(list(range(2, N_IMG)), query_depth=False)
    lm.set_pairs(None)
    assert bool((lm._rows["src"] >= 2).all())
    assert bool((lm._rows["tgt"] < 2).any())
    assert not lm._depth_free
    assert not any(lm._rows["D"])
    lm.set_fixed_images(list(range(2, N_IMG)), query_depth=True)
    lm.set_pairs(None)
    assert bool((lm._rows["src"] < 2).any())
    assert lm._depth_free


def test_every_image_fixed_is_refused():
    lm = _shell()
    with pytest.raises(ValueError):
        lm.set_fixed_images(list(range(N_IMG)))


def test_active_mask_freezes_the_map_and_its_camera():
    """Frozen poses, no gauge pin, and a camera shared with the map stays put."""
    lm = _shell()
    lm.set_fixed_images(list(range(2, N_IMG)))  # images 0, 1 are queries
    lm.set_pairs(None)
    act = lm._active_mask(depth=True, fix_first_pose=True)
    pose = act[: lm._n_pose].view(-1, 6)
    assert bool(pose[:2].all()) and not bool(pose[2:].any())
    # Camera 0 is shared with the map, camera 1 belongs to the map alone.
    assert not bool(act[lm._n_pose : lm.n_cam_params].any())
    lm2 = _shell(image_cam=(1, 1, 0, 0, 0, 0, 0, 0))  # queries own camera 1
    lm2.set_fixed_images(list(range(2, N_IMG)))
    lm2.set_pairs(None)
    cam = lm2._active_mask(depth=True, fix_first_pose=True)[
        lm2._n_pose : lm2.n_cam_params
    ]
    assert not bool(cam[0]) and bool(cam[1])


def test_held_out_images_do_not_fix_the_gauge():
    """Dropping images is not mapping them: the pin goes to a free image."""
    lm = _shell()
    lm.set_fixed_images(None, dropped=[0, 1])
    lm.set_pairs(None)
    pose = lm._active_mask(depth=True, fix_first_pose=True)[: lm._n_pose].view(-1, 6)
    assert not bool(pose[:2].any())  # held out: frozen
    assert not bool(pose[2].any())  # first image in the system: gauge pin
    assert bool(pose[3:].all())


def test_frozen_poses_are_bit_identical_after_a_step():
    """A zero step must not even re-normalise a frozen quaternion."""
    lm = _shell()
    g = torch.Generator().manual_seed(0)
    R = torch.linalg.qr(torch.randn(N_IMG, 3, 3, generator=g, dtype=torch.float64))[0]
    R[torch.det(R) < 0] *= -1
    params = {
        "q": rotmat_to_quat(R),
        "t": torch.randn(N_IMG, 3, generator=g, dtype=torch.float64),
        "alpha": torch.zeros(N_CAM, dtype=torch.float64),
        "a": torch.zeros(N_IMG, 4, dtype=torch.float64),
    }
    delta = torch.zeros(lm.n_params, dtype=torch.float64)
    delta.view(-1)[:6] = 0.01  # image 0 moves, the rest are frozen
    new = lm._retract(params, (delta, torch.zeros_like(params["a"])))
    assert torch.equal(new["q"][1:], params["q"][1:])
    assert torch.equal(new["t"][1:], params["t"][1:])
    assert not torch.equal(new["q"][0], params["q"][0])


# ---------------------------------------------------------------------------
# add_queries: query pairs built from map edges only, no query depth
# ---------------------------------------------------------------------------

HW, FOCAL, DEPTH = (100, 100), 100.0, 5.0
# Camera centres along X. The first three overlap heavily at DEPTH (a 0.2
# baseline shifts a point by FOCAL * 0.2 / DEPTH = 4 px); the fourth sees
# nothing the others do.
SHIFTS = (0.0, 0.2, 0.4, 1000.0, 0.0)
# The fifth camera sits 10 behind the scene, so the others' points land at
# z = DEPTH - 10 < 0 in its frame: behind it, yet still projecting onto
# plausible in-frame pixels (u = -20 * x_cam + 50). Only a cheirality check
# rejects them.
Z_SHIFTS = (0.0, 0.0, 0.0, 0.0, -10.0)


class _Stack:
    """Stands in for ``BaseModule``: only ``.params`` is read."""

    def __init__(self, params):
        self.params = params


class _Poses:
    def __init__(self, P, names):
        self.P, self.idx = P, {n: i for i, n in enumerate(names)}

    def get_projection_matrix(self, names):
        return self.P[[self.idx[n] for n in names]]


class _Intrinsics:
    def __init__(self, K):
        self.K = K
        self.image_to_tensor_idx = {"cam": 0}

    def get_intrinsic_matrix(self, cam_ids):
        return self.K.expand(len(cam_ids), 3, 3)


def _scene(viewgraph=()):
    """An ``EPOLM`` shell carrying a tiny 4-image scene on CPU."""
    lm = object.__new__(EPOLM)
    names = [f"img{i}.jpg" for i in range(len(SHIFTS))]
    lm.num_images = len(names)
    lm.device = torch.device("cpu")
    lm.dtype = torch.float32
    lm.verbose = False
    lm.min_points = 50
    lm._pair_w, lm._pair_counts = None, {}  # every pair weighs 1
    lm.image_id_map = {n: i for i, n in enumerate(names)}

    P = torch.eye(4).repeat(len(names), 1, 1)
    P[:, 0, 3] = torch.tensor(SHIFTS)  # world-to-camera translation
    P[:, 2, 3] = torch.tensor(Z_SHIFTS)
    K = torch.tensor(
        [[FOCAL, 0.0, HW[1] / 2], [0.0, FOCAL, HW[0] / 2], [0.0, 0.0, 1.0]]
    )[None]
    lm.poses, lm.intrinsics = _Poses(P, names), _Intrinsics(K)
    lm.images = {
        n: {
            "depth": torch.full(HW, DEPTH),
            "hw": HW,
            "cam_id": "cam",
        }
        for n in names
    }

    # A 20x20 grid of "edge" pixels, the same in every image.
    g = torch.linspace(10.0, 90.0, 20)
    grid = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    lm.edges_padded = _Stack(grid[None].repeat(len(names), 1, 1))
    lm.pad_masks = _Stack(torch.ones(len(names), grid.shape[0], dtype=torch.bool))

    lm.viewgraph = [tuple(sorted(p)) for p in viewgraph]
    return lm, names


def test_add_queries_pairs_only_with_overlapping_map_images():
    """A query is paired with the map images its edges actually reproject into."""
    lm, names = _scene()
    per_query = lm.add_queries(["img2.jpg"])
    # img0 and img1 are close by; img3 sees nothing, and img4's baseline is
    # 10 = 2 x the median depth, past max_baseline_ratio.
    assert per_query == {"img2.jpg": 2}
    assert lm.viewgraph == [("img0.jpg", "img2.jpg"), ("img1.jpg", "img2.jpg")]
    assert lm.viewgraph_ids.shape == (2, 4)
    assert lm.len_viewgraph == 2
    assert names[3] in lm.images_not_in_viewgraph
    assert names[4] in lm.images_not_in_viewgraph


def test_add_queries_never_pairs_two_queries():
    """Query-to-query pairs carry no trusted depth, so they are not built."""
    lm, _ = _scene()
    per_query = lm.add_queries(["img1.jpg", "img2.jpg"])
    assert not any({"img1.jpg", "img2.jpg"} == set(p) for p in lm.viewgraph)
    assert per_query["img1.jpg"] == 1  # img0 only, never the other query
    assert per_query["img2.jpg"] == 1


def test_add_queries_replaces_existing_query_pairs_and_is_idempotent():
    """Pairs that touch a query are rebuilt, map-to-map pairs are kept."""
    lm, _ = _scene(viewgraph=[("img0.jpg", "img1.jpg"), ("img2.jpg", "img3.jpg")])
    lm.add_queries(["img2.jpg"])
    assert ("img0.jpg", "img1.jpg") in lm.viewgraph  # map pair untouched
    assert ("img2.jpg", "img3.jpg") not in lm.viewgraph  # stale query pair gone
    before = list(lm.viewgraph)
    lm.add_queries(["img2.jpg"])
    assert lm.viewgraph == before


def test_add_queries_honours_min_points():
    """Too few projected edges drops the pair; the query ends up unconnected."""
    lm, _ = _scene()
    assert lm.add_queries(["img2.jpg"], min_points=10_000) == {"img2.jpg": 0}
    assert lm.viewgraph == []


def test_add_queries_needs_a_map_and_a_query():
    lm, _ = _scene()
    with pytest.raises(ValueError, match="at least one query"):
        lm.add_queries([])
    with pytest.raises(ValueError, match="no map"):
        lm.add_queries([f"img{i}.jpg" for i in range(len(SHIFTS))])


def test_add_queries_rejects_points_behind_the_query():
    """Map points behind the query still project in-frame; cheirality rejects them."""
    lm, names = _scene()
    query = names[4]  # sits past the scene, looking away from it
    pair = ("img0.jpg", query)
    _, counts = filter_pairs_by_forward_projection(
        [pair],
        images=lm.images,
        intrinsics=lm.intrinsics,
        poses=lm.poses,
        points_xy=lm.edges_padded.params,
        points_mask=lm.pad_masks.params,
        min_points=1,
        device=lm.device,
    )
    assert counts[pair] == 0
    assert lm.add_queries([query]) == {query: 0}
    assert lm.viewgraph == []


def test_add_queries_geometry_gates_can_be_disabled():
    """Without the baseline gate the far-behind-but-forward view comes back."""
    lm, names = _scene()
    per_query = lm.add_queries(
        ["img2.jpg"], min_frac=0.0, max_view_angle=None, max_baseline_ratio=None
    )
    assert per_query == {"img2.jpg": 3}  # img4 is now admitted


def test_reanchor_follows_a_similarity_move_of_the_map():
    """A map moved by a similarity carries its re-anchored queries exactly."""
    lm = _shell()
    lm._write_back = lambda params: None  # no pose modules on the shell
    g = torch.Generator().manual_seed(0)
    R0 = torch.linalg.matrix_exp(_skew(0.3 * torch.randn(N_IMG, 3, generator=g)))
    C0 = 2.0 * torch.randn(N_IMG, 3, generator=g, dtype=torch.float64)
    Rs = torch.linalg.matrix_exp(_skew(torch.tensor([[0.2, -0.4, 0.1]])))[0]
    s, ts = 1.3, torch.tensor([0.5, -1.0, 2.0], dtype=torch.float64)
    R1, C1 = R0 @ Rs.T, s * C0 @ Rs.T + ts  # the refined map

    def pose(R, C):
        return rotmat_to_quat(R), -(R @ C[..., None])[..., 0]

    raw = dict(zip(("q", "t"), pose(R0, C0), strict=False))
    q1, t1 = pose(R1, C1)
    queries = [1, 6]
    lm.lm_params = {"q": q1.clone(), "t": t1.clone()}
    lm.lm_params["q"][queries] = raw["q"][queries]  # queries still coarse
    lm.lm_params["t"][queries] = raw["t"][queries]
    lm.reanchor_queries(queries, raw, k=3)
    dq = (lm.lm_params["q"][queries].abs() - q1[queries].abs()).abs().max()
    assert dq < 1e-9
    assert (lm.lm_params["t"][queries] - t1[queries]).abs().max() < 1e-9
    assert torch.equal(lm.lm_params["q"][[0, 2]], q1[[0, 2]])  # map untouched


def _skew(v):
    """``(n, 3)`` vectors -> ``(n, 3, 3)`` skew matrices (float64)."""
    v = v.to(torch.float64)
    z = torch.zeros_like(v[:, 0])
    return torch.stack(
        [
            torch.stack([z, -v[:, 2], v[:, 1]], -1),
            torch.stack([v[:, 2], z, -v[:, 0]], -1),
            torch.stack([-v[:, 1], v[:, 0], z], -1),
        ],
        -2,
    )


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")


def test_intrinsics_from_holds_the_camera_in_the_first_coarse_stage():
    """``intrinsics_from=1``: the 25 px stage moves the poses only, the 10 px one the camera too."""
    lm = _shell()
    lm.set_pairs(None)
    lm._smooth_Q = None
    seen = []

    def run_stage(params, clamp, stage, step, iters, auc, **o):
        cam = lm._active_mask(depth=False, fix_first_pose=True)[
            lm._n_pose : lm.n_cam_params
        ]
        seen.append(bool(cam.any()))
        return params, step + 1, 0.0

    lm._run_stage = run_stage
    for start, expect in ((1, [False, True]), (0, [True, True])):
        lm._intr_from, seen[:] = start, []
        lm._coarse_start({}, (25.0, 10.0), False, 0, (10, 10, 10), (None,), {})
        assert seen == expect
        assert not lm._hold_intr  # nothing left held after the stages
