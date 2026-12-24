"""Pair-set helpers: the balanced pair draw, the pair weights, lens grouping."""

import itertools
from types import SimpleNamespace

import pytest
import torch

from epo import epo as epo_mod
from epo import epolm as epo_lm_mod
from epo.epo import EPO
from epo.epolm import EPOLM, _balanced_draw
from epo.helpers.reprojection import component_sizes, pair_weights


def test_balanced_draw_evens_out_degrees():
    """Trimming a complete graph leaves every image within one pair of the others."""
    pairs = torch.tensor(list(itertools.combinations(range(40), 2)))
    keep = _balanced_draw(pairs, 40, 300, torch.Generator().manual_seed(0))
    assert len(keep) == 300 and len(set(keep.tolist())) == 300
    deg = torch.bincount(pairs[keep].reshape(-1), minlength=40)
    assert int(deg.max() - deg.min()) <= 1


def test_balanced_draw_keeps_poorly_covered_images():
    """A small group and its links to the big one survive the trim."""
    big = list(itertools.combinations(range(30), 2))
    small = list(itertools.combinations(range(30, 35), 2))
    links = [(i, 30 + i % 5) for i in range(0, 30, 3)]
    pairs = torch.tensor(big + small + links)
    keep = set(
        _balanced_draw(pairs, 35, 200, torch.Generator().manual_seed(0)).tolist()
    )
    n_big = len(big)
    assert all(m in keep for m in range(n_big, len(pairs)))


def _draw_by_definition(pairs, n_images, k, gen):
    """The balanced draw spelled out: drop, one at a time, the pair with the
    smallest ``(-min degree, -max degree, tie)``, no heap."""
    pr = pairs.tolist()
    tie = torch.randperm(len(pr), generator=gen).tolist()
    deg = torch.bincount(pairs.reshape(-1), minlength=n_images).tolist()
    alive = set(range(len(pr)))
    while len(alive) > k:
        d = {m: (deg[pr[m][0]], deg[pr[m][1]]) for m in alive}
        m = min(alive, key=lambda m: (-min(d[m]), -max(d[m]), tie[m]))
        alive.remove(m)
        deg[pr[m][0]] -= 1
        deg[pr[m][1]] -= 1
    return torch.tensor(sorted(alive), dtype=torch.long)


def test_balanced_draw_matches_its_definition():
    """The heap with stale re-queues drops the same pairs as the definition."""
    g = torch.Generator().manual_seed(0)
    for seed in range(12):
        n = int(torch.randint(4, 40, (1,), generator=g))
        allp = torch.tensor(list(itertools.combinations(range(n), 2)))
        pairs = allp[torch.rand(len(allp), generator=g) < 0.2 + 0.7 * seed / 12]
        for k in (1, len(pairs) // 3, 2 * len(pairs) // 3):
            if 0 < k < len(pairs):
                a = _balanced_draw(pairs, n, k, torch.Generator().manual_seed(seed))
                b = _draw_by_definition(
                    pairs, n, k, torch.Generator().manual_seed(seed)
                )
                assert torch.equal(a, b), (seed, k)


def test_balanced_draw_is_seeded():
    """Same seed, same draw."""
    pairs = torch.tensor(list(itertools.combinations(range(25), 2)))
    a = _balanced_draw(pairs, 25, 100, torch.Generator().manual_seed(3))
    b = _balanced_draw(pairs, 25, 100, torch.Generator().manual_seed(3))
    assert torch.equal(a, b)


def _fade(share, low=8 / 15):
    """Weight of a pair with this share of the inliers it needs."""
    u = min(1.0, max(0.0, (share - low) / (1 - low)))
    return u * u * (3 - 2 * u)


def _groups(*groups, inliers=2000):
    """Every pair within each group of images, all strong."""
    return {p: inliers for g in groups for p in itertools.combinations(g, 2)}


def test_pair_weights_in_a_dense_scene_depend_on_the_inliers_alone():
    """No tree needs a weak pair there: 750 inliers for weight 1, 400 for 0."""
    names = [f"{k:02d}" for k in range(60)]
    g = torch.Generator().manual_seed(0)
    counts = {p: 750 + int(torch.randint(5000, (1,), generator=g))
              for p in _groups(names)}  # fmt: skip
    weak = dict(zip(itertools.combinations(names[:4], 2), (749, 700, 575, 450, 400, 90),
                    strict=True))  # fmt: skip
    got = pair_weights({**counts, **weak})
    for p, n in weak.items():
        assert got.get(p, 0) == pytest.approx(_fade(n / 750))
    assert weak.keys() - got.keys() == {p for p, n in weak.items() if n <= 400}
    assert all(got[p] == 1 for p in counts.keys() - weak.keys())


def test_pair_weights_ask_for_more_with_every_link_between_two_groups():
    """The m-th link between two groups needs m tenths of 750."""
    a, b = [f"a{k}" for k in range(12)], [f"b{k}" for k in range(12)]
    links = [(a[k], b[k]) for k in range(6)]
    inliers = (300, 290, 280, 270, 260, 250)
    got = pair_weights({**_groups(a, b), **dict(zip(links, inliers, strict=True))})
    for m, (p, n) in enumerate(zip(links, inliers, strict=True), 1):
        assert got.get(p, 0) == pytest.approx(_fade(n / (75 * m)))
    assert got[links[0]] == got[links[2]] == 1 and 0 < got[links[4]] < 1


def test_pair_weights_hold_every_image_by_its_best_pair():
    """A lone image keeps its best link at weight 1, down to a tenth of 750."""
    counts = {**_groups("abcdefgh"), ("a", "z"): 80, ("b", "z"): 79, ("a", "y"): 40}
    got = pair_weights(counts)
    assert got[("a", "z")] == 1
    assert ("b", "z") not in got and ("a", "y") not in got


def test_pair_weights_ignore_the_order_of_the_pairs():
    """The same weights whatever order the pairs were tested in."""
    g = torch.Generator().manual_seed(0)
    pairs = list(itertools.combinations(range(12), 2))
    counts = dict(zip(pairs, torch.randint(0, 9, (66,), generator=g).tolist(),
                      strict=True))  # fmt: skip
    counts = {p: 100 * n for p, n in counts.items()}  # many ties
    shuffled = [pairs[k] for k in torch.randperm(66, generator=g).tolist()]
    assert pair_weights(counts) == pair_weights({p: counts[p] for p in shuffled})


@pytest.mark.parametrize("tied_by", ["opposite", "both"])
def test_edge_boost_fires_when_only_opposite_pairs_tie_two_groups(tied_by):
    """Two rows of cameras face each other: the boost fires if nothing but
    pairs across the two directions ties them, whatever the share of those."""
    names = [f"{k}.jpg" for k in range(8)]
    vg = [*itertools.combinations(names[:4], 2), *itertools.combinations(names[4:], 2)]
    vg.append((names[0], names[4]))  # they face each other
    R = torch.eye(3).repeat(8, 1, 1)
    R[4:, 0, 0] = R[4:, 2, 2] = -1
    if tied_by == "both":  # an image between the groups looks sideways
        R = torch.cat([R, torch.tensor([[[0.0, 0, -1], [0, 1, 0], [1, 0, 0]]])])
        names.append("8.jpg")
        vg += [(names[1], names[8]), (names[5], names[8])]
    lm = object.__new__(EPOLM)
    lm.viewgraph, lm.image_id_map = vg, {n: i for i, n in enumerate(names)}
    lm.poses = SimpleNamespace(get_rotation_matrix=lambda _: R)
    edges = torch.arange(len(names), 0, -1)[:, None] > torch.arange(len(names))
    lm.pad_masks, lm.edge_boost = SimpleNamespace(params=edges), {"block": True}
    built = []
    lm._reextract_at_construction = lambda: built.append(lm._boost_names)
    lm._block_boost({"block": True})
    info = lm.edge_boost_info
    if tied_by == "both":
        assert info == {"cut_pairs": 0, "boosted": False} and not built
    else:
        assert info["boosted"] and built == [[names[4]]]  # the fewest edges


def test_edge_boost_takes_a_camera_of_a_pair_that_ties_two_groups():
    """An opposite pair within a group (a and c, linked through b as well) does
    not count, however few edges its cameras have."""
    names, yaw = ["a", "b", "c", "d"], torch.tensor([0.0, 60, 120, 300]).deg2rad()
    s, c, o = yaw.sin(), yaw.cos(), torch.zeros(4)
    R = torch.stack([c, o, -s, o, o + 1, o, s, o, c], 1).reshape(4, 3, 3)
    lm = object.__new__(EPOLM)
    lm.viewgraph = [("a", "b"), ("a", "c"), ("b", "c"), ("c", "d")]
    lm.image_id_map = {n: i for i, n in enumerate(names)}
    lm.poses = SimpleNamespace(get_rotation_matrix=lambda _: R)
    edges = torch.tensor([1, 4, 3, 2])[:, None] > torch.arange(4)  # a has fewest
    lm.pad_masks, lm.edge_boost = SimpleNamespace(params=edges), {"block": True}
    lm._reextract_at_construction = lambda: None
    lm._block_boost({"block": True})
    assert (lm.edge_boost_info["cut_pairs"], lm._boost_names) == (1, ["d"])


def test_lens_groups_split_by_focal_only():
    """Calibration splits of one lens share a group; different lenses do not."""

    def groups(f):
        fake = SimpleNamespace(
            intrinsics=SimpleNamespace(k_params=torch.tensor(f)[:, None]), device="cpu"
        )
        return EPOLM._lens_groups(fake).tolist()

    assert groups([295.0, 296.0, 294.0, 300.0]) == [0, 0, 0, 0]
    assert groups([247.0, 450.0, 1377.0]) == [0, 1, 2]
    assert groups([430.0, 245.0]) == [1, 0]


def _draw_protected_by_definition(pairs, n_images, k, gen, weights=None, protect=None):
    """One-at-a-time balanced draw with optional weights and protection mask."""
    pr = pairs.tolist()
    m = len(pr)
    tie = torch.randperm(m, generator=gen).tolist()
    w = [1.0] * m if weights is None else weights.tolist()
    prot = [False] * m if protect is None else protect.bool().tolist()
    deg = torch.bincount(pairs.reshape(-1), minlength=n_images).tolist()
    alive = set(range(m))
    while len(alive) > k:
        unprot = [q for q in alive if not prot[q]]
        pool = unprot if unprot else list(alive)
        q = min(
            pool,
            key=lambda q: (
                -min(deg[pr[q][0]], deg[pr[q][1]]),
                -max(deg[pr[q][0]], deg[pr[q][1]]),
                w[q],
                tie[q],
            ),
        )
        alive.remove(q)
        deg[pr[q][0]] -= 1
        deg[pr[q][1]] -= 1
    return torch.tensor(sorted(alive), dtype=torch.long)


def test_balanced_draw_protect_matches_definition():
    """Epoch draw with protect matches the one-at-a-time definition, even when
    protected pairs outnumber k or carry mixed weights."""
    g = torch.Generator().manual_seed(7)
    for seed in range(12):
        n = int(torch.randint(6, 30, (1,), generator=g))
        allp = torch.tensor(list(itertools.combinations(range(n), 2)))
        pairs = allp[torch.rand(len(allp), generator=g) < 0.35 + 0.5 * seed / 12]
        m = len(pairs)
        w = torch.where(
            torch.rand(m, generator=g) < 0.3,
            torch.full((m,), 0.4),
            torch.ones(m),
        )
        for frac in (0.1, 0.5, 0.85):
            prot = torch.rand(m, generator=g) < frac
            for k in (1, max(1, int(prot.sum())), m // 3, 2 * m // 3):
                if 0 < k < m:
                    a = _balanced_draw(
                        pairs,
                        n,
                        k,
                        torch.Generator().manual_seed(seed),
                        weights=w,
                        protect=prot,
                    )
                    b = _draw_protected_by_definition(
                        pairs,
                        n,
                        k,
                        torch.Generator().manual_seed(seed),
                        weights=w,
                        protect=prot,
                    )
                    assert torch.equal(a, b), (seed, frac, k)


def test_balanced_draw_keeps_bridges_between_dense_groups():
    """Bridge pairs tying two dense cliques survive a capped balanced draw."""
    g1 = list(itertools.combinations(range(20), 2))
    g2 = list(itertools.combinations(range(20, 40), 2))
    bridges = [(i, 20 + i) for i in range(5)]
    pairs = torch.tensor(g1 + g2 + bridges)
    bridge_idx = set(range(len(g1) + len(g2), len(pairs)))
    prot = torch.zeros(len(pairs), dtype=torch.bool)
    prot[list(bridge_idx)] = True

    plain = set(
        _balanced_draw(pairs, 40, 100, torch.Generator().manual_seed(0)).tolist()
    )
    assert not bridge_idx.issubset(plain)

    kept = _balanced_draw(
        pairs, 40, 100, torch.Generator().manual_seed(0), protect=prot
    )
    assert len(kept) == 100
    assert bridge_idx.issubset(set(kept.tolist()))
    sizes = component_sizes([tuple(p) for p in pairs[kept].tolist()])
    assert sizes[0] == 40


def test_balanced_draw_protect_is_bit_identical_when_unneeded():
    """Protecting pairs that would not be dropped leaves the draw bit-identical."""
    big = list(itertools.combinations(range(30), 2))
    small = list(itertools.combinations(range(30, 35), 2))
    links = [(i, 30 + i % 5) for i in range(0, 30, 3)]
    pairs = torch.tensor(big + small + links)
    prot = torch.zeros(len(pairs), dtype=torch.bool)
    prot[len(big) + len(small) :] = True
    a = _balanced_draw(pairs, 35, 200, torch.Generator().manual_seed(0))
    b = _balanced_draw(pairs, 35, 200, torch.Generator().manual_seed(0), protect=prot)
    assert torch.equal(a, b)


def _lm_shell_with_bridges(names, id_map, pairs_names, bridges):
    lm = object.__new__(EPOLM)
    lm.num_images = len(names)
    lm.device = torch.device("cpu")
    lm.dtype = torch.float64
    lm.seed = 0
    lm.image_id_map = dict(id_map)
    lm.images = {n: {"cam_id": 0} for n in names}
    lm.images_cams_ids = torch.tensor([[id_map[n], 0] for n in names])
    lm.intrinsics = SimpleNamespace(image_to_tensor_idx={0: 0})
    lm._n_cam = 1
    lm._lm_ext = False
    lm._pair_w, lm._pair_counts = None, {}
    lm.bridge_pairs = set(bridges)
    lm.set_fixed_images(None)
    lm._set_viewgraph(pairs_names)
    return lm


def _drawn_pairs(lm):
    return {
        tuple(sorted(p))
        for p in zip(lm._rows["src"].tolist(), lm._rows["tgt"].tolist(), strict=True)
    }


def test_set_pairs_protects_bridges_via_image_id_map():
    """set_pairs maps bridge names via image_id_map, not name order, and keeps them."""
    n_side = 12
    names = [f"img_{k:02d}.jpg" for k in range(2 * n_side)]
    # Deliberately reverse image_id_map relative to sorted image names.
    id_map = {n: len(names) - 1 - k for k, n in enumerate(names)}
    g1 = list(itertools.combinations(names[:n_side], 2))
    g2 = list(itertools.combinations(names[n_side:], 2))
    bridges = [(names[i], names[n_side + i]) for i in range(4)]
    bridge_ids = {tuple(sorted((id_map[a], id_map[b]))) for a, b in bridges}

    # Unprotected draw on the same fixture drops at least one bridge.
    lm = _lm_shell_with_bridges(names, id_map, g1 + g2 + bridges, set())
    lm.set_pairs(40, "balanced")
    assert not bridge_ids.issubset(_drawn_pairs(lm))

    # Protected draw keeps all bridges (both unweighted and with down-weighted _pair_w).
    lm.bridge_pairs = set(bridges)
    lm.set_pairs(40, "balanced")
    assert lm.pairs_drawn == 40
    assert bridge_ids.issubset(_drawn_pairs(lm))

    W = torch.ones(len(names), len(names), dtype=torch.float64)
    ia, ib = id_map[bridges[0][0]], id_map[bridges[0][1]]
    W[ia, ib] = W[ib, ia] = 0.2
    for a, b in g1[:10]:
        W[id_map[a], id_map[b]] = W[id_map[b], id_map[a]] = 0.3
    lm._pair_w = W
    lm.set_pairs(40, "balanced")
    assert bridge_ids.issubset(_drawn_pairs(lm))

    # Dropping one bridge endpoint excludes that bridge while protecting the rest.
    lm.set_fixed_images(None, dropped=[names[0]])
    lm.set_pairs(40, "balanced")
    drawn_drop = _drawn_pairs(lm)
    expected_ids = {tuple(sorted((id_map[a], id_map[b]))) for a, b in bridges[1:]}
    dropped_id = tuple(sorted((id_map[bridges[0][0]], id_map[bridges[0][1]])))
    assert dropped_id not in drawn_drop
    assert expected_ids.issubset(drawn_drop)

    # _set_viewgraph prunes bridges removed from the viewgraph.
    lm._set_viewgraph(g1 + g2 + bridges[1:])
    assert lm.bridge_pairs == {tuple(sorted(p)) for p in bridges[1:]}


def test_compute_viewgraph_records_and_prunes_bridge_pairs(monkeypatch):
    """EPO._compute_viewgraph keeps surviving bridges and prunes dropped ones."""
    names = ["a0", "a1", "a2", "b0", "b1", "b2", "c0", "c1"]
    kept = [
        ("a0", "a1"),
        ("a1", "a2"),
        ("a0", "a2"),
        ("b0", "b1"),
        ("b1", "b2"),
        ("b0", "b2"),
    ]
    counts = {p: 1000 for p in kept}
    counts.update(
        {
            ("a0", "b0"): 200,  # the best link of the two groups
            ("a1", "b1"): 160,  # the second, beyond the magnification limit
            ("a2", "b2"): 100,  # less than a second or third needs
            ("c0", "c1"): 300,  # forms a 2-image component -> dropped
        }
    )

    monkeypatch.setattr(
        epo_mod,
        "filter_viewgraph_by_reprojection_batched",
        lambda **kw: (list(kept), dict(counts)),
    )
    monkeypatch.setattr(
        epo_mod,
        "limit_cross_camera_magnification",
        lambda vg, *a, **kw: [p for p in vg if p != ("a1", "b1")],
    )

    epo = object.__new__(EPO)
    epo.viewgraph_path = None
    epo.images = {n: {"cam_id": 0} for n in names}
    epo.intrinsics = epo.poses = None
    epo.viewgraph_two_way = "symmetric"
    epo.viewgraph_scale_tolerant = True
    epo.viewgraph_cheirality = True
    epo.viewgraph_trees = 10
    epo.viewgraph_max_magnification = 2.0
    epo.device = "cpu"
    epo.verbose = False
    epo._compute_viewgraph(type="exhaustive")

    assert epo.bridge_pairs == {("a0", "b0")}
    assert ("a0", "b0") in epo.viewgraph
    assert ("a1", "b1") not in epo.viewgraph
    assert ("a1", "b1") in epo.viewgraph_pre_limit  # attached at matched scale
    assert ("a2", "b2") not in epo.viewgraph
    assert ("c0", "c1") not in epo.viewgraph


def test_add_queries_strips_query_bridges_even_if_readded(monkeypatch):
    """add_queries removes query-touching bridges even when re-paired to the map."""
    names = ["m0", "m1", "m2", "q0"]
    id_map = {n: i for i, n in enumerate(names)}
    bridges = {("m0", "m1"), ("m0", "q0")}
    lm = _lm_shell_with_bridges(
        names, id_map, [("m0", "m1"), ("m1", "m2"), ("m0", "q0")], bridges
    )
    lm.min_points = 100
    lm._pair_counts = {("m0", "q0"): 0, ("m0", "m1"): 60}
    lm._pair_w = torch.full((4, 4), 0.5, dtype=torch.float64)
    lm.poses = None
    lm.verbose = False
    lm.edges_padded = SimpleNamespace(params=None)
    lm.pad_masks = SimpleNamespace(params=None)
    lm.dt_fields = SimpleNamespace(params=None)
    monkeypatch.setattr(
        epo_lm_mod,
        "filter_pairs_by_forward_projection",
        lambda cands, **kw: ([("m0", "q0")], {p: 200 for p in cands}),
    )
    lm.add_queries(["q0"])
    assert ("m0", "q0") in lm.viewgraph
    assert lm.bridge_pairs == {("m0", "m1")}
    # The query's pairs are new: nothing a re-test found for them holds on.
    assert lm._pair_w[0].tolist() == [0.5, 0.5, 0.5, 1] == lm._pair_w[:, 0].tolist()
    assert lm._pair_counts[("m0", "m1")] == 60  # the map's pairs keep theirs
    assert lm._pair_counts[("m0", "q0")] == lm.min_points
