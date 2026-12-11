"""Pair-set helpers: the balanced pair draw, component bridging, lens grouping."""

import itertools
from types import SimpleNamespace

import torch

from epo import epo as epo_mod
from epo import epolm as epo_lm_mod
from epo.epo import EPO
from epo.epolm import EPOLM, _balanced_draw
from epo.helpers.reprojection import bridge_components, component_sizes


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


def test_bridge_components_joins_strongest_links_only():
    """Joins by the best rejected pairs, k per join, and ignores pairs under min_count."""
    names = list("abcdefghij")
    vg = [("a", "b"), ("b", "c"), ("c", "d"), ("e", "f"), ("f", "g"), ("h", "i")]
    counts = {p: 1000 for p in vg}
    counts.update(
        {("a", "e"): 300, ("b", "e"): 200, ("c", "f"): 120, ("d", "g"): 60,
         ("a", "h"): 40, ("g", "h"): 80, ("i", "j"): 10}
    )  # fmt: skip
    out = bridge_components(vg, counts, names, k=2, min_count=50)
    assert out[: len(vg)] == vg
    assert out[len(vg) :] == [("a", "e"), ("b", "e"), ("g", "h")]


def test_bridge_components_leaves_connected_graph_alone():
    """A connected viewgraph gets no pair."""
    names = list("abc")
    vg = [("a", "b"), ("b", "c")]
    counts = {("a", "b"): 900, ("b", "c"): 900, ("a", "c"): 500}
    assert bridge_components(vg, counts, names) == vg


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
    lm._pair_w = None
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
            ("a0", "b0"): 200,  # survives bridging and pruning
            ("a1", "b1"): 150,  # dropped by magnification limit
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
    epo.viewgraph_bridge = 2
    epo.viewgraph_max_magnification = 2.0
    epo.device = "cpu"
    epo.verbose = False
    epo._compute_viewgraph(type="exhaustive")

    assert epo.bridge_pairs == {("a0", "b0")}
    assert ("a0", "b0") in epo.viewgraph
    assert ("a1", "b1") not in epo.viewgraph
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
