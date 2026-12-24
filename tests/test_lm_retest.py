"""The pair re-test of ``epo.epolm`` (``retest_pairs`` / ``top_up_at``).

What it must do: count the pairs again at the current cameras and give each
its weight by :func:`epo.helpers.reprojection.pair_weights` from the latest
counts; every pair with a weight joins, listed pairs that count fully are not
counted again, a listed pair leaves only at weight 0, and the LM rows, their
weights and the cost normaliser follow. The round-trip test itself is replaced by a table of inlier counts, so these run
on a bare ``EPOLM`` shell: no scene, no GPU. The camera-aware round trip is
tested on its own, on a synthetic plane.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

from epo import epolm as epo_lm
from epo.epolm import EPOLM

N_IMG = 6
NAMES = [f"img{i}.jpg" for i in range(N_IMG)]


def _smooth(n, lo=400, hi=750):
    u = (n - lo) / (hi - lo)
    return u * u * (3 - 2 * u)


def _shell(pairs, pair_w=None):
    """An ``EPOLM`` with the attributes the re-test and the row build read."""
    lm = object.__new__(EPOLM)
    lm.num_images = N_IMG
    lm.device = torch.device("cpu")
    lm.dtype = torch.float64
    lm.seed = 42
    lm.image_id_map = {n: i for i, n in enumerate(NAMES)}
    lm.images = {n: {"cam_id": 1} for n in NAMES}
    lm.images_cams_ids = torch.tensor([[i, 0] for i in range(N_IMG)])
    lm.intrinsics = SimpleNamespace(image_to_tensor_idx={1: 0})
    lm.poses = None
    lm._n_cam = 1
    lm._n_pose = 6 * N_IMG
    lm.n_cam_params = 6 * N_IMG + 5
    lm.n_params = lm.n_cam_params
    lm.lm_distortion = False
    lm._lm_ext = False
    lm._intr_act = dict.fromkeys(("f", "k1", "k2", "cx", "cy"), False)
    lm.depth_mode = "pixel"
    lm.min_points, lm.sampling_factor, lm.reprojection_error = 750, 5, 3.0
    lm.viewgraph_two_way = lm.viewgraph_scale_tolerant = None
    lm.viewgraph_cheirality = False
    lm.viewgraph_max_magnification = None
    lm.images_size = lm._regate_base = 512
    lm._write_back = lambda params: None
    lm._pair_w = pair_w
    # No trees: the weights depend on the inliers alone, a smoothstep from 400
    # to 750.
    lm.viewgraph_trees, lm.bridge_pairs = 0, set()
    lm.set_fixed_images(None)
    lm._set_viewgraph([(NAMES[i], NAMES[j]) for i, j in pairs])
    lm._pair_counts = dict.fromkeys(lm.viewgraph, 2000)
    lm._pair_args = (None, "balanced")
    # The 3DFM's camera (k1 = 0, a = 0): the re-test is the construction's.
    lm.lm_params = {"a": torch.zeros(N_IMG, 4, dtype=torch.float64),
                    "k1": torch.zeros(1, dtype=torch.float64)}  # fmt: skip
    lm.pad_masks = SimpleNamespace(params=torch.ones(N_IMG, 4, dtype=torch.bool))
    return lm


@pytest.fixture
def counts(monkeypatch):
    """Inlier counts the stubbed round-trip test returns, keyed by index pair;
    its calls are recorded in ``counts.calls``."""
    table, calls = {}, []

    def fake_filter(viewgraph, min_points, sampling_factor, reprojection_error,
                    border, **kw):  # fmt: skip
        calls.append({"pairs": list(viewgraph), "min_points": min_points,
                      "sampling_factor": sampling_factor, "border": border,
                      "reprojection_error": reprojection_error,
                      "camera": kw.get("camera")})  # fmt: skip
        idx = {n: i for i, n in enumerate(NAMES)}
        c = {p: table.get(tuple(sorted((idx[p[0]], idx[p[1]]))), 0) for p in viewgraph}
        return [p for p in viewgraph if c[p] >= min_points], c

    monkeypatch.setattr(epo_lm, "filter_viewgraph_by_reprojection_batched", fake_filter)
    return SimpleNamespace(table=table, calls=calls)


def _w(lm, i, j):
    return float(lm._pair_w[i, j])


def _row_pairs(lm):
    r = lm._rows
    return {
        tuple(sorted(p)) for p in zip(r["src"].tolist(), r["tgt"].tolist(), strict=True)
    }


def test_strong_join_at_one_thin_down_weighted_weak_left_out(counts):
    """>= 750 -> weight 1, 400-750 -> smoothstep, < 400 -> not added."""
    lm = _shell([(0, 1), (1, 2), (2, 3)])
    lm.set_pairs(None)
    counts.table.update({(0, 2): 900, (0, 3): 575, (1, 3): 399, (3, 5): 760})
    info = lm.retest_pairs()
    assert (info["added"], info["added_thin"]) == (2, 1)
    vg = set(lm.viewgraph)
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 2), (0, 3), (3, 5)]:
        assert (NAMES[i], NAMES[j]) in vg  # nothing lost, all new ones in
    assert (NAMES[1], NAMES[3]) not in vg
    assert _w(lm, 0, 2) == _w(lm, 2, 0) == 1.0
    assert _w(lm, 3, 5) == 1.0
    assert _w(lm, 0, 3) == pytest.approx(_smooth(575))
    assert _w(lm, 0, 1) == 1.0  # untouched


def test_listed_pairs_that_count_fully_are_not_counted_again(counts):
    """They stay, whatever their count would be now."""
    lm = _shell([(0, 1), (1, 2)])
    lm.set_pairs(None)
    lm.retest_pairs()
    tested = {tuple(sorted(p)) for p in counts.calls[0]["pairs"]}
    assert (NAMES[0], NAMES[1]) not in tested
    assert len(tested) == N_IMG * (N_IMG - 1) // 2 - 2
    assert {(NAMES[0], NAMES[1]), (NAMES[1], NAMES[2])} <= set(lm.viewgraph)


def _weak(lm, i, j, inliers, weight):
    """Make the listed pair a weak one."""
    lm._pair_counts[NAMES[i], NAMES[j]] = inliers
    lm._pair_w[i, j] = lm._pair_w[j, i] = weight


def test_listed_weak_pairs_get_the_weight_of_their_new_count(counts):
    """Counted again: strong now -> 1, still weak -> its smoothstep, none
    left -> out of the list, so that the pair draw cannot take it."""
    W = torch.ones(N_IMG, N_IMG, dtype=torch.float64)
    lm = _shell([(0, 1), (1, 2), (2, 3), (3, 4)], pair_w=W)
    for (i, j), w in {(0, 1): 0.2, (1, 2): 0.3, (3, 4): 0.4}.items():
        _weak(lm, i, j, 500, w)
    lm.set_pairs(None)
    counts.table.update({(0, 1): 800, (1, 2): 600, (3, 4): 0})
    lm.retest_pairs()
    assert _w(lm, 0, 1) == _w(lm, 1, 0) == 1.0
    assert _w(lm, 1, 2) == pytest.approx(_smooth(600))
    assert (NAMES[3], NAMES[4]) not in lm.viewgraph
    assert _row_pairs(lm) == {(0, 1), (1, 2), (2, 3)}


def test_a_pair_that_leaves_ties_no_new_pair_to_the_scene(counts):
    """(2, 3) weighs nothing any more, so (3, 4) would link two images alone."""
    W = torch.ones(N_IMG, N_IMG, dtype=torch.float64)
    lm = _shell([(0, 1), (1, 2), (0, 2), (2, 3)], pair_w=W)
    _weak(lm, 2, 3, 500, 0.2)
    lm.set_pairs(None)
    counts.table.update({(3, 4): 900})
    lm.retest_pairs()
    assert _row_pairs(lm) == {(0, 1), (1, 2), (0, 2)}


def test_a_re_test_that_leaves_no_pair_changes_nothing(counts):
    W = torch.ones(N_IMG, N_IMG, dtype=torch.float64)
    lm = _shell([(0, 1), (1, 2), (0, 2)], pair_w=W)
    for i, j in ((0, 1), (1, 2), (0, 2)):
        _weak(lm, i, j, 500, 0.2)
    lm.set_pairs(None)
    listed = list(lm.viewgraph)
    # Every listed pair counts 0 and (3, 4) would link two images alone.
    counts.table.update({(3, 4): 900})
    lm.retest_pairs()
    assert lm.viewgraph == listed and _w(lm, 0, 1) == 0.2


def test_a_re_test_asks_less_of_a_pair_that_few_others_support(counts):
    """Ten trees: the second link between two triangles counts fully from 150
    inliers on."""
    lm = _shell([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (0, 3)])
    lm.viewgraph_trees = 10
    lm.set_pairs(None)
    counts.table.update({(1, 4): 160, (2, 5): 100})
    info = lm.retest_pairs()
    assert info["added"] == 1 and "added_thin" not in info
    assert _w(lm, 1, 4) == 1.0 and (NAMES[1], NAMES[4]) in lm.viewgraph
    assert lm.bridge_pairs == {(NAMES[1], NAMES[4])}  # kept by the pair draw
    assert (NAMES[2], NAMES[5]) not in lm.viewgraph


def test_a_link_that_turns_strong_is_drawn_like_any_other_pair(counts):
    """The draw keeps the weak links that count fully; one that has
    ``min_points`` inliers now loses that protection, so it draws again."""
    lm = _shell([(0, 1), (1, 2), (0, 2)], torch.ones(6, 6, dtype=torch.float64))
    lm._pair_args = (1, "balanced")
    lm._pair_counts[NAMES[0], NAMES[1]] = 500
    lm.bridge_pairs = {(NAMES[0], NAMES[1])}
    lm.set_pairs(1, "balanced")
    assert _row_pairs(lm) == {(0, 1)}
    lm._pair_w[0, 1] = lm._pair_w[1, 0] = 0.9  # so that it is counted again
    counts.table.update({(0, 1): 800})
    lm.retest_pairs()
    want = _row_pairs(lm)
    lm.set_pairs(1, "balanced")
    assert not lm.bridge_pairs and _row_pairs(lm) == want


def test_rows_weights_and_normaliser_follow_the_re_test(counts):
    """Every listed pair gets rows (both directions) with its weight, and
    num_pairs is the sum of the drawn pairs' weights."""
    lm = _shell([(0, 1), (1, 2), (2, 3)])
    lm.set_pairs(None)
    counts.table.update({(0, 2): 900, (0, 3): 575, (3, 4): 450})
    lm.retest_pairs()
    idx = {n: i for i, n in enumerate(NAMES)}
    listed = {(idx[a], idx[b]) for a, b in lm.viewgraph}
    assert _row_pairs(lm) == listed
    r = lm._rows
    assert torch.equal(r["w"], lm._pair_w[r["src"], r["tgt"]])
    want = sum(_w(lm, i, j) for i, j in listed)
    assert lm.num_pairs == pytest.approx(want)
    assert lm.pairs_drawn == len(listed)


def test_the_cap_draws_at_most_max_pairs(counts):
    """With max_pairs below the list, exactly max_pairs pairs get rows."""
    lm = _shell([(0, 1), (1, 2), (2, 3)])
    lm._pair_args = (4, "balanced")
    lm.set_pairs(4)
    counts.table.update({(0, 2): 900, (0, 3): 900, (1, 4): 900})
    info = lm.retest_pairs()
    assert info["pairs"] == 6 and info["drawn"] == 4
    assert len(_row_pairs(lm)) == 4


def test_the_pair_test_keeps_its_geometry_after_the_fine_reload(counts):
    """At twice the base size the grid step, border and tolerance double."""
    lm = _shell([(0, 1), (1, 2)])
    lm.set_pairs(None)
    lm.images_size = 1024
    lm.retest_pairs()
    c = counts.calls[0]
    assert (c["sampling_factor"], c["border"], c["reprojection_error"]) == (10, 20, 6.0)
    assert c["min_points"] == 750


def test_the_re_test_points_are_warm_and_last_and_others_raise():
    """Both points by default, nothing outside a mapping run; an unknown name
    raises."""
    points = epo_lm._retest_points
    assert epo_lm.TOP_UP_AT == ("warm", "last")
    assert points(epo_lm.TOP_UP_AT, True) == {"warm", "last"}
    assert points(epo_lm.TOP_UP_AT, False) == points((), True) == points(None, True)
    assert points((), True) == set()
    for bad in (("lats",), (4,)):
        with pytest.raises(ValueError):
            points(bad, True)


def test_a_promotion_alone_rebuilds_the_rows(counts):
    """No new pair, one promotion: the rows' weights must still change."""
    W = torch.ones(N_IMG, N_IMG, dtype=torch.float64)
    lm = _shell([(0, 1), (1, 2)], pair_w=W)
    _weak(lm, 0, 1, 500, 0.2)
    lm.set_pairs(None)
    before = lm.num_pairs
    counts.table.update({(0, 1): 800})
    info = lm.retest_pairs()
    assert info["added"] == 0 and info.get("added_thin", 0) == 0
    r = lm._rows
    m = (r["src"] == 0) & (r["tgt"] == 1) | (r["src"] == 1) & (r["tgt"] == 0)
    assert bool(m.any()) and bool((r["w"][m] == 1.0).all())
    assert lm.num_pairs == pytest.approx(before + 0.8)


def test_per_row_oriented_bins_are_rebuilt_after_a_re_test(counts, monkeypatch):
    """With oriented fields on (fine stage onward), a re-test that changes the
    rows must rebuild the per-row bins (stale ones read out of bounds)."""
    lm = _shell([(0, 1), (1, 2)])
    lm.set_pairs(None)
    lm._on = {"bins": None}
    seen = []
    monkeypatch.setattr(
        EPOLM, "_oriented_rebin", lambda self, p: seen.append(len(self._rows["src"]))
    )
    counts.table.update({(0, 2): 900})
    lm.retest_pairs()
    assert seen == [len(lm._rows["src"])]
    lm.retest_pairs()  # nothing new: no rebuild needed
    assert len(seen) == 1


def test_mutual_votes_count_each_row_with_its_pair_weight(monkeypatch):
    """An edge failing only in a down-weighted pair's row is kept: rows vote
    with their pair's weight (unweighted, 1 of 2 rows failing drops it)."""
    from epo.lm_helpers import mutual

    pad = torch.ones(2, 3, dtype=torch.bool)
    bad = torch.tensor([[True, False, False], [False, False, False]])
    ok = torch.ones(2, 3, dtype=torch.bool)
    monkeypatch.setattr(mutual, "with_principal_point", lambda p, g: g)
    monkeypatch.setattr(mutual, "_image_sources", lambda *a: {})
    monkeypatch.setattr(mutual, "_chunk_votes", lambda *a: (bad, ok))
    params = {"q": torch.tensor([[1.0, 0, 0, 0]] * 2), "t": torch.zeros(2, 3),
              "a": torch.zeros(2, 3)}  # fmt: skip
    maps = [torch.ones(4, 4)] * 2
    rows = {"src": torch.tensor([0, 0]), "tgt": torch.tensor([1, 1])}
    plain = mutual.mutual_drop(params, {"pad": pad}, rows, maps, 0.1)
    assert plain[0].tolist() == [True, False, False]
    rows["w"] = torch.tensor([0.2, 1.0])
    weighted = mutual.mutual_drop(params, {"pad": pad}, rows, maps, 0.1)
    assert not bool(weighted.any())
    rows["w"] = torch.ones(2)  # equal weights vote as none
    assert torch.equal(mutual.mutual_drop(params, {"pad": pad}, rows, maps, 0.1), plain)


def test_the_balanced_draw_drops_a_down_weighted_pair_first():
    """Same degrees: the lower-weight pair goes; equal weights = no weights."""
    pairs = torch.tensor([[i, j] for i in range(4) for j in range(i + 1, 4)])
    gen = lambda: torch.Generator().manual_seed(42)  # noqa: E731
    w = torch.ones(len(pairs))
    w[3] = 0.3
    keep = epo_lm._balanced_draw(pairs, 4, len(pairs) - 1, gen(), w)
    assert 3 not in keep.tolist()
    a = epo_lm._balanced_draw(pairs, 4, 3, gen())
    b = epo_lm._balanced_draw(pairs, 4, 3, gen(), torch.ones(len(pairs)))
    assert torch.equal(a, b)


def test_pairs_that_would_form_a_two_image_component_are_not_added(counts):
    """Two images outside the main component joined only to each other stay
    out; joined to the component, they come in."""
    lm = _shell([(0, 1), (1, 2), (0, 2)])
    lm.set_pairs(None)
    counts.table.update({(3, 4): 900})
    info = lm.retest_pairs()
    assert info["added"] == 0 and (NAMES[3], NAMES[4]) not in lm.viewgraph
    counts.table.update({(2, 3): 900})
    info = lm.retest_pairs()
    assert info["added"] == 2
    assert {(NAMES[2], NAMES[3]), (NAMES[3], NAMES[4])} <= set(lm.viewgraph)


def test_a_non_integer_grid_scale_counts_per_base_grid(counts):
    """777 / 518: grid step 8 instead of 7.5, counts scaled by (8 / 7.5)^2."""
    lm = _shell([(0, 1), (1, 2)])
    lm.set_pairs(None)
    lm._regate_base, lm.images_size = 518, 777
    counts.table.update({(0, 3): 700})  # 700 * (8 / 7.5)^2 = 796 >= 750
    info = lm.retest_pairs()
    assert counts.calls[0]["sampling_factor"] == 8
    assert info["added"] == 1 and (NAMES[0], NAMES[3]) in lm.viewgraph


@pytest.fixture
def limit(monkeypatch):
    """The magnification limit, stubbed to keep every pair; its calls (the
    pairs and the ``camera`` it got) are recorded."""
    calls = []

    def fake_limit(viewgraph, images, intrinsics, poses, max_ratio, **kw):
        calls.append({"pairs": list(viewgraph), "camera": kw.get("camera")})
        return viewgraph

    monkeypatch.setattr(epo_lm, "limit_cross_camera_magnification", fake_limit)
    return calls


def test_the_limit_runs_by_default_and_not_with_magnification_false(counts, limit):
    """retest_pairs() sends the new pairs through the limit (at the 3DFM's
    camera: None); magnification=False ("last" on) adds them without it."""
    lm = _shell([(0, 1), (1, 2)])
    lm.viewgraph_max_magnification = 2.0
    lm.set_pairs(None)
    counts.table.update({(0, 3): 900})
    lm.retest_pairs()
    assert len(limit) == 1 and limit[0]["camera"] is None
    assert (NAMES[0], NAMES[3]) in limit[0]["pairs"]
    counts.table.update({(1, 4): 900, (2, 5): 500})
    info = lm.retest_pairs(magnification=False)
    assert len(limit) == 1  # not called again
    assert (info["added"], info["added_thin"]) == (1, 1)
    assert {(NAMES[1], NAMES[4]), (NAMES[2], NAMES[5])} <= set(lm.viewgraph)


def test_the_limit_sees_the_round_trip_camera_once_the_depth_scale_moved(counts, limit):
    """A moved depth scale reaches the limit as it reaches the round trip."""
    lm = _shell([(0, 1), (1, 2)])
    lm.viewgraph_max_magnification = 2.0
    lm.set_pairs(None)
    lm.lm_params["a"][:] = 0.3
    counts.table.update({(0, 3): 900, (0, 4): 500})
    lm.retest_pairs()
    cam = counts.calls[0]["camera"]
    assert cam is not None
    assert cam["depth_scale"].tolist() == pytest.approx([1.3] * N_IMG)
    assert len(limit) == 2  # new and thin
    assert all(c["camera"] is cam for c in limit)


def _plane_scene(f=200.0, H=96, W=128, z=4.0):
    """Two cameras 0.4 apart (x) facing a fronto-parallel plane at ``z``: the
    depth is ``z`` at every pixel, whatever the distortion."""
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]], dtype=torch.float64)
    depth = torch.full((H, W), z, dtype=torch.float64)
    Ps = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    Ps[1, 0, 3] = -0.4
    return (Ps, K.repeat(2, 1, 1), depth.repeat(2, 1, 1),
            torch.tensor([[H, W], [H, W]]))  # fmt: skip


def test_the_camera_aware_round_trip_needs_the_right_distortion():
    """With the cameras' k1 the plane's points come back; the pinhole trip
    (k1 = 0) loses those whose distortion moves them past the tolerance."""
    from epo.helpers.reprojection import _round_trip_inliers

    inputs = _plane_scene()
    H, W = 96, 128
    g = torch.stack(torch.meshgrid(torch.arange(10, W, 4), torch.arange(10, H, 4),
                                   indexing="xy"), -1).reshape(1, -1, 2).double()  # fmt: skip
    src, dst = torch.tensor([0]), torch.tensor([1])
    cam = lambda k: {"k1": torch.full((2,), k, dtype=torch.float64),  # noqa: E731
                     "depth_scale": torch.ones(2, dtype=torch.float64)}  # fmt: skip
    right = int(_round_trip_inliers(g, src, dst, inputs, 10, 1.0, camera=cam(-0.15)))
    wrong = int(_round_trip_inliers(g, src, dst, inputs, 10, 1.0, camera=cam(0.0)))
    assert right > wrong
    # The right camera keeps every point that lands inside the target: on a
    # fronto-parallel plane the pinhole image moves by f b / z = 20 px.
    from epo.helpers.reprojection import undistort_pixels

    K, k1 = inputs[1][:1], torch.tensor([-0.15], dtype=torch.float64)
    uv = undistort_pixels(g, K, k1) - torch.tensor([20.0, 0.0], dtype=torch.float64)
    x, y = (uv[..., 0] - W / 2) / 200, (uv[..., 1] - H / 2) / 200
    s = 1 - 0.15 * (x * x + y * y)
    u1, v1 = W / 2 + 200 * x * s, H / 2 + 200 * y * s
    inside = (u1 > 10) & (u1 < W - 10) & (v1 > 10) & (v1 < H - 10)
    inside &= (g[..., 0] < W - 10) & (g[..., 1] < H - 10)  # the source border
    assert right == int(inside.sum())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA + triton")
def test_the_camera_path_at_zero_distortion_matches_the_triton_test():
    """k1 = k2 = 0, unit scale: the torch trip counts as the Triton one."""
    from epo.helpers.reprojection import _round_trip_inliers

    torch.manual_seed(0)
    Ps, Ks, D, shapes = _plane_scene()
    D = D * (1 + 0.2 * torch.rand_like(D))  # not a plane: depths disagree
    inputs = tuple(x.cuda().float() if x.is_floating_point() else x.cuda()
                   for x in (Ps, Ks, D, shapes))  # fmt: skip
    # Off the 10 px border: a pure x baseline keeps rows on their y.
    g = torch.stack(torch.meshgrid(torch.arange(11, 128, 5), torch.arange(11, 96, 5),
                                   indexing="xy"), -1).reshape(1, -1, 2).float().cuda()  # fmt: skip
    src, dst = torch.tensor([0, 1]).cuda(), torch.tensor([1, 0]).cuda()
    g = g.expand(2, -1, -1)
    cam = {"k1": torch.zeros(2).cuda(), "k2": torch.zeros(2).cuda(),
           "depth_scale": torch.ones(2).cuda()}  # fmt: skip
    for kw in ({}, {"rescale": True}, {"cheirality": True}):
        a = _round_trip_inliers(g, src, dst, inputs, 10, 3.0, **kw)
        b = _round_trip_inliers(g, src, dst, inputs, 10, 3.0, camera=cam, **kw)
        assert (a - b).abs().max() <= 1, (kw, a.tolist(), b.tolist())


def _attach_shell(pairs, mag_pairs, kept, cam_of, id_map=None):
    """Two-camera ``_shell`` wired with ``_mag`` and level-DT metadata."""
    lm = _shell(pairs)
    if id_map is not None:
        lm.image_id_map = dict(id_map)
    lm.images = {n: {"cam_id": cam_of[lm.image_id_map[n]]} for n in NAMES}
    lm.images_cams_ids = torch.tensor([[i, cam_of[i]] for i in range(N_IMG)])
    lm.intrinsics = SimpleNamespace(
        image_to_tensor_idx={0: 0, 1: 1},
        k_params=torch.tensor([[100.0, 32.0, 32.0], [300.0, 32.0, 32.0]]),
    )
    lm._n_cam = 2
    lm.n_cam_params = 6 * N_IMG + 10
    lm.n_params = lm.n_cam_params
    lm.lm_params["k1"] = torch.zeros(2, dtype=torch.float64)
    lm.images_hw = SimpleNamespace(params=torch.full((N_IMG, 2), 64))
    lm._set_viewgraph([(NAMES[i], NAMES[j]) for i, j in pairs])
    tele = torch.tensor([cam_of[i] == 1 for i in range(N_IMG)])
    lm._mag = {
        "tele": tele,
        "pairs": list(mag_pairs),
        "kept": list(kept),
        "lenses": [1],
        "mode": "rows",
    }
    need = sorted({(t, k) for _, t, k in mag_pairs if k > 0})
    lm._lvl_slot = {tk: s for s, tk in enumerate(need)}
    lm._lvl_hw = torch.tensor(
        [[64 >> k, 64 >> k] for _, k in need], dtype=torch.long
    ).reshape(-1, 2)
    lm._keep_rows = False
    return lm


def test_attach_rows_skip_pairs_added_by_last_retest(counts):
    """Pairs added at 'last' (strong or thin) lose their attach row; still-missing
    dropped pairs keep theirs, kept=True pairs absent from the viewgraph never get
    one, and num_pairs counts no pair twice."""
    cam_of = [0, 0, 0, 1, 1, 1]
    base = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 5)]
    # (2, 3, 1) has kept=True yet is absent from base (e.g. < 3 component drop).
    mag_pairs = [(0, 3, 2), (1, 4, 2), (0, 4, 2), (2, 5, 1), (2, 3, 1)]
    lm = _attach_shell(base, mag_pairs, [False, False, False, True, True], cam_of)
    lm._keep_rows = True
    lm.set_pairs(None)
    assert int((lm._rows["row_tag"] >= 0).sum()) == 3
    assert lm.num_pairs == pytest.approx(10.0)

    counts.table.update({(0, 3): 900, (1, 4): 575, (0, 4): 100})
    lm.retest_pairs(magnification=False)
    r = lm._rows
    att = (r["row_tag"] >= 0).nonzero().squeeze(1).tolist()
    assert len(att) == 1
    k = att[0]
    assert (int(r["src"][k]), int(r["tgt"][k]), int(r["row_tag"][k])) == (0, 4, 2)
    assert int(r["lvl"][k]) == 2 and float(r["w"][k]) == 1.0
    assert int(r["dt_idx"][k]) == N_IMG + lm._lvl_slot[(4, 2)]
    assert not bool(((r["src"] == 2) & (r["tgt"] == 3)).any())
    # Re-added (0, 3) and (1, 4) have only their two full-res rows, no attach row.
    for pair, w_want in (((0, 3), 1.0), ((1, 4), _smooth(575))):
        m = ((r["src"] == pair[0]) & (r["tgt"] == pair[1])) | (
            (r["src"] == pair[1]) & (r["tgt"] == pair[0])
        )
        assert int(m.sum()) == 2
        assert bool((r["row_tag"][m] < 0).all()) and bool((r["lvl"][m] == 0).all())
        assert r["w"][m].tolist() == pytest.approx([w_want, w_want])
    assert lm.num_pairs == pytest.approx(7.0 + 1.0 + _smooth(575) + 1.0)


def test_attach_rows_skip_warm_retest_reversed_indices_and_empty_extra(counts, limit):
    """A pair re-added at 'warm' is skipped once attach turns on even when w > t;
    when every dropped pair enters the viewgraph, zero attach rows remain."""
    cam_of = [1, 1, 1, 0, 0, 0]  # tele 0..2, wide 3..5 => w > t in _mag["pairs"]
    base = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
    lm = _attach_shell(base, [(3, 0, 2), (4, 1, 2)], [False, False], cam_of)
    lm.viewgraph_max_magnification = 2.0
    lm.set_pairs(None)

    counts.table.update({(0, 3): 900})
    lm.retest_pairs()  # "warm" re-test (magnification=True)
    lm._keep_rows = True
    lm.set_pairs(None)
    r = lm._rows
    att = (r["row_tag"] >= 0).nonzero().squeeze(1).tolist()
    assert len(att) == 1
    assert (int(r["src"][att[0]]), int(r["tgt"][att[0]])) == (4, 1)
    assert lm.num_pairs == pytest.approx(8.0)

    counts.table.update({(1, 4): 900})
    lm.retest_pairs(magnification=False)  # all dropped pairs now in viewgraph
    r = lm._rows
    assert int((r["row_tag"] >= 0).sum()) == 0
    assert torch.equal(r["dt_idx"], r["tgt"])
    assert lm.num_pairs == pytest.approx(8.0)


def test_attach_rows_skip_readded_pair_when_viewgraph_ids_has_i_gt_j(counts):
    """With a non-name-order image_id_map, _set_viewgraph writes i > j into
    viewgraph_ids[:, :2]; _attach_rows must still recognize and skip the pair."""
    id_map = {NAMES[i]: N_IMG - 1 - i for i in range(N_IMG)}
    cam_of = [0, 0, 0, 1, 1, 1]  # idx 0..2 wide (img5..3), 3..5 tele (img2..0)
    base = [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]
    # ("img0.jpg", "img3.jpg") has (tele=5, wide=2): _mag holds (2, 5, 2) while
    # _set_viewgraph writes (id_map["img0.jpg"], id_map["img3.jpg"]) = (5, 2).
    lm = _attach_shell(base, [(2, 5, 2), (1, 4, 2)], [False, False], cam_of, id_map)
    lm._keep_rows = True
    lm.set_pairs(None)
    assert int((lm._rows["row_tag"] >= 0).sum()) == 2

    counts.table.update({(0, 3): 900})
    lm.retest_pairs(magnification=False)
    vg_pairs = [tuple(p) for p in lm.viewgraph_ids[:, :2].tolist()]
    assert (5, 2) in vg_pairs
    r = lm._rows
    att = (r["row_tag"] >= 0).nonzero().squeeze(1).tolist()
    assert len(att) == 1
    assert (int(r["src"][att[0]]), int(r["tgt"][att[0]])) == (1, 4)
    assert lm.num_pairs == pytest.approx(8.0)


def test_magnified_lenses_returns_none_with_viewgraph_path(monkeypatch):
    """With viewgraph_path the magnification limit never ran, so _magnified_lenses
    must return None instead of flagging pairs that stayed in the viewgraph."""
    cam_of = [0, 0, 0, 1, 1, 1]
    lm = _attach_shell([(0, 1), (0, 3)], [], [], cam_of)
    lm.viewgraph_pre_limit = [(NAMES[0], NAMES[1]), (NAMES[0], NAMES[3])]
    lm.viewgraph_max_magnification = 2.0
    lm.viewgraph_path = "pairs.txt"

    def fail(*args, **kwargs):
        raise AssertionError("pair_magnification must not run with viewgraph_path")

    monkeypatch.setattr(epo_lm, "pair_magnification", fail)
    assert lm._magnified_lenses("rows") is None

    lm.viewgraph_path = None
    monkeypatch.setattr(
        epo_lm, "pair_magnification", lambda *a, **kw: torch.tensor([3.0])
    )
    mag = lm._magnified_lenses("rows")
    assert mag is not None and mag["lenses"] == [1]
    assert mag["kept"] == [False, False]
    assert mag["pairs"] == [(0, 3, 2), (3, 0, 0)]
