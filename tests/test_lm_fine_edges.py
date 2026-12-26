"""``SolverConfig(fine_edges=...)``: edge re-extraction and greyscale storage.

The re-extraction must leave the object as a fresh one built with the finer
detector would be (same edges, padding, distance fields and sampled depth),
whatever the first extraction did to the edge cap and the generator; the
fine stage must restart the per-edge depth on the new edges without touching
the caller's state. The cache's CUDA parity checks use the same synthetic inputs.
"""

import os
import sys
import weakref
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch
import torch.nn.functional as F

import epo.epolm as epo_lm
from epo.epolm import EDGE_GATE, EPOLM, ORIENTED, SolverConfig
from epo.extractors.canny import CannyEdgeDetector
from epo.lm_helpers import edges
from epo.lm_helpers.edges import FineGrey, reextract_edges
from epo.lm_helpers.oriented import oriented_fields
from epo.lm_helpers.photo import grey_canvas
from epo.lm_helpers.tangent import site_maps
from epo.modules.depth import DepthModule

HW, N_IMG, MAX_EDGES = (48, 64), 4, 400
COARSE = {"low_threshold": 0.15, "high_threshold": 0.20, "hysteresis": True}
COARSE.update(kernel_size=9, sigma=2)
FINE = {"sigma": 1.33, "kernel_size": 7}


def _images():
    """Blocky random images: a few hundred Canny edges each."""
    gen = torch.Generator().manual_seed(0)
    out = {}
    for i in range(N_IMG):
        blocks = torch.rand(1, 1, 6, 8, generator=gen)
        image = F.interpolate(blocks, size=HW, mode="nearest")[0].expand(3, -1, -1)
        depth = torch.linspace(2.0, 6.0, HW[1]).expand(HW).clone()
        depth[: 2 + i] = float("nan")  # some edges without depth
        out[f"img{i}.jpg"] = {"image": image.contiguous(), "depth": depth}
    return out


def _shell(detector_params, device="cpu", images=None):
    """An ``EPOLM`` holding the images, edges extracted with ``detector_params``."""
    lm = object.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    lm.device, lm.dtype = torch.device(device), torch.float32
    lm.verbose, lm.seed = False, 0
    lm.rng = torch.Generator(device=device).manual_seed(lm.seed)
    lm.max_edges = lm.max_edges_points = MAX_EDGES
    lm.use_depth_confidence = False
    lm.detector_params = dict(COARSE)
    p = {**COARSE, **detector_params}
    lm.edge_extractor = CannyEdgeDetector(device=device, **p)
    lm.images = _images() if images is None else images
    for data in lm.images.values():
        data["depth"] = data["depth"].to(device)
    lm.image_id_map = {n: i for i, n in enumerate(sorted(lm.images))}
    lm.z_lr, lm.max_num_iterations, lm.warmup_steps = 5e-3, 100, 25
    lm._rows = {"src": torch.zeros(2)}
    ones = torch.ones(N_IMG, 1)
    lm.sampled_depth = DepthModule(lm.image_id_map, ones, grad=False, device=device)
    lm._extract_edges()
    lm._compute_distance_fields()
    return lm


def _stacked(lm, key):
    return torch.stack([lm.images[n][key] for n in sorted(lm.images)])


def test_compaction_moves_every_per_edge_tensor_alike():
    """``_compact_edges``: each image's kept edges first, in order, every
    per-edge tensor (edges, validity, depth, ``a``, the oriented normals and
    per-row bins, the per-image copies) moved alike; the count cut to the
    largest kept count, padded to 16."""
    lm = _shell({})
    reextract_edges(lm, FINE)
    N, P = lm.pad_masks.params.shape
    gen = torch.Generator().manual_seed(1)
    pad0 = lm.pad_masks.params.clone()
    drop = pad0 & (torch.rand(N, P, generator=gen) < 0.3)
    lm.pad_masks.params &= ~drop
    a0 = torch.randn(N, P, generator=gen)
    lm.lm_params = {"a": a0.clone()}
    src = torch.randint(0, N, (9,), generator=gen)
    bins = torch.randint(0, 8, (9, P), generator=gen).to(torch.uint8)
    normals = torch.randn(N, P, 2, generator=gen)
    lm._rows = {"src": src}
    lm._on = {"normals": normals, "bins": bins, "k": 8}
    before = {
        "e": lm.edges_padded.params.clone(), "z": lm.sampled_depth.depth.clone(),
        "pad": lm.pad_masks.params.clone(),
    }  # fmt: skip
    out = lm._compact_edges(lm.lm_params)
    keep = before["pad"]
    n = int(keep.sum(1).max())
    assert lm.pad_masks.params.shape == (N, n + (-n % 16)) == (N, lm.max_edges)
    assert out["a"] is lm.lm_params["a"]
    for i in range(N):
        k = keep[i].nonzero()[:, 0]
        m = k.shape[0]
        pairs = (
            (lm.edges_padded.params, before["e"]), (lm.sampled_depth.depth, before["z"]),
            (out["a"], a0), (lm._on["normals"], normals),
            (lm.pad_masks.params, before["pad"]),
        )  # fmt: skip
        for new, old in pairs:
            assert torch.equal(new[i, :m], old[i, k])
        live = int(lm._live_bound()[i])
        assert not lm.pad_masks.params[i, live:].any()
        assert live == m
        name = sorted(lm.images)[i]
        d = lm.images[name]
        assert torch.equal(d["edges_padded"], lm.edges_padded.params[i])
        assert torch.equal(d["pad_mask"].bool(), lm.pad_masks.params[i])
    for r in range(9):
        k = keep[src[r]].nonzero()[:, 0]
        assert torch.equal(lm._on["bins"][r, : k.shape[0]], bins[r, k])


def test_bad_options_fail_up_front():
    """Options the stages cannot run are rejected before any LM work."""
    lm = object.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    lm.edge_extractor = CannyEdgeDetector(device="cpu")
    lm.fixed_mask = torch.zeros(N_IMG, dtype=torch.bool)
    check = lm._check_last_stage_options
    for mutual in (None, True, {"tau0": 2.0}, {"tau0": 2.0, "kpar": 0.1}):
        check(FINE, mutual)
    check(None, None, ORIENTED)
    for args in ((None, False), (None, {"tau": 2.0})):
        with pytest.raises(ValueError):
            check(*args)
    lm.fixed_mask[1] = True
    with pytest.raises(ValueError, match="fixed"):
        check(FINE, None)
    check(None, True)
    lm.fixed_mask[1], lm.edge_extractor = False, torch.nn.Identity()
    with pytest.raises(ValueError, match="Canny"):
        check(FINE, None)
    with pytest.raises(ValueError, match="Canny"):
        check(None, None, ORIENTED)


def test_reextraction_matches_a_fresh_extraction():
    """In place, after a coarse pass, the same tensors as a fresh fine object."""
    lm, fresh = _shell({}), _shell(FINE)
    assert lm.max_edges < MAX_EDGES  # the coarse pass lowered the cap
    torch.randperm(1000, generator=lm.rng)  # and the generator moved on
    reextract_edges(lm, FINE)
    assert lm.edge_extractor.canny.sigma == (1.33, 1.33)
    assert lm.edge_extractor.canny.low_threshold == COARSE["low_threshold"]
    assert torch.equal(lm.edges_padded.params, _stacked(fresh, "edges_padded"))
    assert torch.equal(lm.pad_masks.params, _stacked(fresh, "pad_mask").bool())
    # cv2's CPU distance transform (the fallback off the GPU) was seen to
    # differ by an ulp between calls on equal edge maps.
    torch.testing.assert_close(
        lm.dt_fields.params[:, 0], _stacked(fresh, "dt_field"), rtol=0, atol=1e-5
    )
    assert torch.equal(lm.sampled_depth.depth, _stacked(fresh, "sampled_depth"))


def test_many_rows_lower_the_fine_edge_cap(monkeypatch):
    """rows x edges stays under the limit; the constructor's cap is kept."""
    monkeypatch.setattr(epo_lm, "_FINE_SAMPLES", 12 * 100)
    lm = _shell({})
    for rows, edges_kept in ((12, 100), (2, MAX_EDGES), (24, 50)):
        lm._rows = {"src": torch.zeros(rows)}
        lm._reextract_fine_edges(FINE)
        assert lm.max_edges == edges_kept
        assert lm.edges_padded.params.shape == (N_IMG, edges_kept, 2)
    assert lm.max_edges_points == MAX_EDGES


def test_reextraction_shapes_and_depth_module():
    """New edge count everywhere; the depth correction restarts at 0."""
    lm = _shell({})
    reextract_edges(lm, FINE)
    P = lm.max_edges
    assert P == MAX_EDGES  # the fine images have more edges than the cap
    assert lm.edges_padded.params.shape == (N_IMG, P, 2)
    assert lm.pad_masks.params.shape == (N_IMG, P)
    assert lm.pad_masks.params.dtype == torch.bool
    assert lm.dt_fields.params.shape == (N_IMG, 1, *HW)
    assert lm.sampled_depth.depth.shape == (N_IMG, P)
    assert lm.sampled_depth.per_pixel and not lm.sampled_depth.params.requires_grad
    assert torch.equal(lm.sampled_depth.params, torch.zeros(N_IMG, P, 2))
    # Edges without depth are folded into the padding.
    z = lm.sampled_depth.depth[lm.pad_masks.params]
    assert bool(torch.isfinite(z).all()) and bool((z > 0).all())


def _mixed_images():
    """Vary the RGB extents and insertion order, with depths already padded."""
    images = dict(reversed(_images().items()))
    gen = torch.Generator().manual_seed(7)
    for i, d in enumerate(images.values()):
        h, w = HW if i % 2 == 0 else (HW[0] - 6, HW[1] - 5)
        d["image"] = torch.rand(3, h, w, generator=gen)
    return images


def test_cached_grey_matches_rgb_for_mixed_sizes():
    """The batch hook maps each grey image to its name and keeps its extent."""
    lm = _shell({}, images=_mixed_images())
    cache = FineGrey(
        {n: torch.empty_like(d["image"][:1]) for n, d in lm.images.items()}
    )
    reextract_edges(lm, FINE, on_batch=cache.copy_batch)
    args = (FINE["sigma"], FINE["kernel_size"], HW)
    grey, sites = grey_canvas(lm, HW), site_maps(lm, *args)
    masks = _stacked(lm, "pad_mask").clone()
    lm._fine_grey = cache
    lm._park_inputs()

    assert torch.equal(grey_canvas(lm, HW).view(torch.int32), grey.view(torch.int32))
    assert torch.equal(site_maps(lm, *args).view(torch.int32), sites.view(torch.int32))
    assert torch.equal(_stacked(lm, "pad_mask"), masks)
    assert all(d["edges_map"].dtype == torch.bool for d in lm.images.values())
    assert all("dt_field" not in d for d in lm.images.values())


def _fine_consumer_tensors(lm):
    """Inputs reaching the solver's oriented, tangent and photo paths."""
    args = (FINE["sigma"], FINE["kernel_size"], HW)
    fields, normals = oriented_fields(lm, 8, True, 2.0, *args)
    return grey_canvas(lm, HW), fields, normals, site_maps(lm, *args)


def _inject_conversion_oom(monkeypatch):
    """Fail on the second tile so the first tile reaches the cache."""
    convert = edges.rgb_to_grey
    calls = []

    def fail_after_one(tile):
        calls.append(tile.shape)
        if len(calls) == 2:
            raise torch.OutOfMemoryError("simulated grey conversion OOM")
        return convert(tile)

    monkeypatch.setattr(edges, "rgb_to_grey", fail_after_one)
    return calls


def test_conversion_oom_discards_partial_cache(monkeypatch):
    """An OOM after the first tile discards the cache and stops later writes."""
    monkeypatch.setattr(edges, "_GREY_TILE_PIXELS", 8)
    calls = _inject_conversion_oom(monkeypatch)
    first, second = torch.zeros(1, 4, 4), torch.zeros(1, 4, 4)
    cache = FineGrey({"a": first, "b": second}, canvas=first)
    rgb = torch.ones(1, 3, 4, 4)
    cache.copy_batch(["a"], rgb)
    cache.copy_batch(["b"], rgb)
    assert len(calls) == 2
    assert first[:, :2].count_nonzero() == 8 and not first[:, 2:].any()
    assert not second.any()
    assert not cache.images and cache.canvas is None


def _inject_host_cache_oom(monkeypatch, images):
    """Fail only the packed CPU greyscale allocation."""
    empty = torch.empty
    pixels = sum(d["image"][0].numel() for d in images.values())
    attempts = []

    def fail_cache(*args, **kwargs):
        if args == (pixels,) and kwargs == {"dtype": torch.float32, "device": "cpu"}:
            attempts.append(pixels)
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fail_cache)
    return attempts


@pytest.mark.parametrize(
    ("group_count", "host_oom", "cached"),
    [(32, False, False), (40, False, False), (64, False, True), (64, True, False)],
)
def test_host_grey_allocation(monkeypatch, group_count, host_oom, cached):
    """The host cache requires net stack savings and a successful allocation."""
    full, small = torch.empty(3, *HW), torch.empty(3, HW[0] - 6, HW[1] - 5)
    images = {str(i): {"image": full} for i in range(group_count)}
    images.update({f"small{i}": {"image": small} for i in range(8)})
    lm = SimpleNamespace(
        images=images,
        image_id_map={n: i for i, n in enumerate(images)},
        device="cuda",
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    attempts = _inject_host_cache_oom(monkeypatch, images) if host_oom else []
    cache = edges.make_fine_grey(lm, device_budget=0, host_budget=1024**3)
    assert (cache is not None) == cached
    assert len(attempts) == int(host_oom)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fine grey cache needs CUDA")
@pytest.mark.parametrize(
    "storage",
    ["resident", "pageable", "budget", "from_ff", "host_oom", "conversion_oom"],
)
def test_cuda_fine_grey_matches_original_readers(monkeypatch, storage):
    """Run the production fine preparation and all readers on mixed extents."""
    lm = _shell({}, device="cuda", images=_mixed_images())
    if storage != "from_ff":
        lm.image_path_list = list(lm.images)  # disk-backed in production
    lm._on_cfg = ORIENTED
    monkeypatch.setattr(edges, "_GREY_TILE_PIXELS", 1024)  # split each image
    resident = storage in ("resident", "from_ff")
    monkeypatch.setattr(
        epo_lm, "_FINE_GREY_DEVICE_BUDGET", float("inf") if resident else 0
    )
    if storage == "budget":
        monkeypatch.setattr(epo_lm, "_FINE_GREY_HOST_BUDGET", 0)
    # Force host eligibility for this tiny mixed-size fixture.
    monkeypatch.setattr(edges, "_host_stack_saving", lambda images: 1024**3)
    reextract_edges(lm, FINE)
    for d in lm.images.values():
        d["edges_map"] = d["edges_map"].cpu()  # original float parking
    reference = _fine_consumer_tensors(lm)

    calls = _inject_conversion_oom(monkeypatch) if storage == "conversion_oom" else None
    attempts = (
        _inject_host_cache_oom(monkeypatch, lm.images) if storage == "host_oom" else []
    )
    lm._prepare_fine_stage({}, FINE, None)
    lm._sync()  # the production fine stage synchronizes before its consumers
    cache = lm._fine_grey
    if storage == "resident":
        assert cache.canvas.is_cuda and grey_canvas(lm, HW) is cache.canvas
    elif storage == "pageable":
        assert cache.canvas is None and all(
            g.device.type == "cpu" for g in cache.images.values()
        )
    else:
        assert cache is None
    if calls is not None:
        assert len(calls) == 2
    assert len(attempts) == int(storage == "host_oom")
    for expected, actual in zip(reference, _fine_consumer_tensors(lm), strict=True):
        if actual.is_floating_point():
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        else:
            assert torch.equal(actual, expected)


def test_photo_rebuild_releases_obsolete_profiles(monkeypatch):
    """Only grey survives a profile rebuild after the pad mask changes."""
    lm = _shell({})
    reextract_edges(lm, FINE)
    lm._site = torch.zeros(N_IMG, *HW, 3)
    lm._ph_cfg = {"half": 2, "weight": None}
    lm._rows = {"src": torch.zeros(1, dtype=torch.long)}
    lm.rx_info = {}
    lm._geo = lambda: {}
    lm._triton_rows = lambda: False
    grey = torch.zeros(N_IMG, *HW)
    xy, pad = lm.edges_padded.params, lm.pad_masks.params
    lm._ph_ctx = {
        "key": (id(lm._site), xy.data_ptr(), xy._version, pad._version),
        "grey": grey,
        "prof": torch.zeros(1),
        "pok": torch.zeros(1, dtype=torch.bool),
    }
    prof, pok = (weakref.ref(lm._ph_ctx[k]) for k in ("prof", "pok"))
    pad.logical_not_()

    def rebuild(canvas, site, xy, pad, half):
        assert canvas is grey and lm._ph_ctx is None
        assert prof() is None and pok() is None
        return torch.zeros(1), torch.zeros(1, dtype=torch.bool)

    monkeypatch.setattr(epo_lm, "source_profiles", rebuild)
    monkeypatch.setattr(epo_lm, "photo_shifts", lambda *args: None)
    lm._photo_stage({}, 1.0, 1)
    assert lm._ph_ctx["grey"] is grey


def test_fine_stage_restarts_the_depth_on_the_new_edges():
    """``_fine_stage``: new ``a``, stored at once; one stage logged later."""
    lm = _shell({})
    P0 = lm.max_edges
    lm.timings = {"lm_compile": 0.5, "total_loading": 1.0}
    lm.last_stage_info = {}
    lm.lm_params = {"a": torch.ones(N_IMG, P0), "q": torch.zeros(N_IMG, 4)}
    seen = {}

    def warm_up(params, clamp, huber_delta, chunk_rows):
        seen["warm"] = (params["a"].shape, clamp, lm._lm_warm)
        lm.timings["lm_compile"] = 0.25

    def last_stage(params, step, iters, auc, opts, last, prefix=""):
        seen["last"] = (step, iters, last, prefix)
        return params, step + 7, 0.0

    lm._warm_up, lm._last_stage = warm_up, last_stage
    opts = {"huber_delta": 0.5, "chunk_rows": 512}
    out, step, untimed = lm._fine_stage(
        lm.lm_params, FINE, 30, 100, (None, None, 5), opts, (3.0, 2, True)
    )
    P = lm.max_edges
    assert P != P0
    assert torch.equal(out["a"], torch.zeros(N_IMG, P))
    # The object never pairs the new edges with the old ``a``, even if the
    # stage raises.
    assert out["q"] is lm.lm_params["q"] and out["a"] is lm.lm_params["a"]
    assert seen["warm"] == ((N_IMG, P), 3.0, False)
    assert seen["last"] == (30, 100, (3.0, 3, True), "fine_")
    assert step == 37 and lm.last_stage_info["fine_iterations"] == 7
    assert lm.timings["lm_compile"] == 0.75
    assert lm.timings["total_loading"] == 1.0 + lm.timings["fine_edges"]
    assert untimed >= lm.timings["fine_edges"] > 0


def _tiered_ff():
    """Three synthetic views with strong, medium and faint contrast rectangles."""
    im = torch.full((3, 64, 64), 0.5)
    im[:, 8:28, 8:28] = 0.85
    im[:, 34:56, 8:28] = 0.575
    im[:, 8:56, 36:58] = 0.515
    K = torch.tensor([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]])
    ff = {}
    for i, tx in enumerate((-0.05, 0.0, 0.05)):
        pose = torch.eye(4)[:3]
        pose[0, 3] = tx
        ff[f"0/{i}.png"] = {
            "image": im.clone(),
            "depth": torch.full((64, 64), 2.0),
            "pose": pose,
            "intrinsic": K.clone(),
        }
    return ff


def _build_tiered(ff, **kwargs):
    return EPOLM.from_ff(
        ff,
        device="cpu",
        warm_start_steps=0,
        edge_boost=None,
        min_points=1,
        sampling_factor=2,
        **kwargs,
    )


def _run_short_lm(lm, **kwargs):
    cfg = SolverConfig(
        clamp_max=(10.0, 3.0),
        max_num_iterations=1,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
    ).replace(**kwargs)
    return lm(cfg)


def _canny_thresholds(lm):
    c = lm.edge_extractor.canny
    return (c.low_threshold, c.high_threshold)


def test_short_scene_takes_halved_step_in_fine_stage_only():
    """With ``fine_step=True``, a short scene halves thresholds in the fine stage."""
    ff = _tiered_ff()
    # Default EDGE_GATE leaves the extra fine half-step off.
    lm_def = _build_tiered(ff)
    assert "_fine_thresholds" not in lm_def._ctor
    _run_short_lm(lm_def)
    assert _canny_thresholds(lm_def) == (0.025, 0.05)
    assert "fine_thresholds" not in lm_def.edge_gate_info

    lm = _build_tiered(ff, edge_gate={**EDGE_GATE, "fine_step": True})
    assert lm.edge_gate_info["triggered"] is True
    assert lm.edge_gate_info["steps"] == 3
    assert lm.edge_gate_info["median_after"] < EDGE_GATE["median_below"]
    assert "fine_thresholds" not in lm.edge_gate_info
    assert _canny_thresholds(lm) == (0.025, 0.05)

    seen = []
    orig = lm._last_stage

    def record(params, step, iters, auc, opts, last, prefix=""):
        seen.append((prefix, *_canny_thresholds(lm)))
        return orig(params, step, iters, auc, opts, last, prefix=prefix)

    lm._last_stage = record
    _run_short_lm(lm)
    assert seen == [("", 0.025, 0.05), ("fine_", 0.0125, 0.025)]
    assert lm.edge_gate_info["fine_thresholds"] == (0.0125, 0.025)
    assert lm.edge_gate_info["fine_median"] > lm.edge_gate_info["median_after"]
    assert (
        lm.detector_params["low_threshold"],
        lm.detector_params["high_threshold"],
    ) == (0.025, 0.05)


def test_fallback_ctor_preserves_late_fine_thresholds():
    """Rebuilding from ``_ctor`` keeps coarse at the ladder end and halves in fine."""
    ff = _tiered_ff()
    lm = _build_tiered(ff, edge_gate={**EDGE_GATE, "fine_step": True})
    assert lm._ctor["edge_gate"] is None
    assert lm._ctor["_fine_thresholds"] == (0.0125, 0.025)
    rebuilt = EPOLM.from_ff(ff, **lm._ctor)
    assert rebuilt.edge_gate is None and rebuilt.edge_gate_info is None
    assert _canny_thresholds(rebuilt) == (0.025, 0.05)
    _run_short_lm(rebuilt)
    assert _canny_thresholds(rebuilt) == (0.0125, 0.025)
    assert rebuilt.edge_gate_info["fine_thresholds"] == (0.0125, 0.025)


@pytest.mark.parametrize(
    ("median_below", "expected", "steps"),
    [(50, (0.15, 0.20), 0), (100, (0.05, 0.10), 2)],
)
def test_non_short_scene_keeps_ladder_thresholds_in_fine_stage(
    median_below, expected, steps
):
    """Scenes meeting ``median_below`` never take an extra fine-stage step."""
    lm = _build_tiered(
        _tiered_ff(),
        edge_gate={**EDGE_GATE, "median_below": median_below, "fine_step": True},
    )
    assert lm.edge_gate_info["steps"] == steps
    assert "_fine_thresholds" not in lm._ctor
    _run_short_lm(lm)
    assert _canny_thresholds(lm) == expected
    assert "fine_thresholds" not in lm.edge_gate_info


def test_late_fine_step_respects_fine_edges_overrides():
    """``fine_edges=None`` and explicit thresholds override the late fine step."""
    lm = _build_tiered(_tiered_ff(), edge_gate={**EDGE_GATE, "fine_step": True})
    _run_short_lm(lm, fine_edges=None)
    assert _canny_thresholds(lm) == (0.025, 0.05)
    assert "fine_thresholds" not in lm.edge_gate_info

    # Custom fine_edges without thresholds keeps sigma/kernel and halves thresholds.
    lm._prepare_fine_stage({}, {"sigma": 1.0, "kernel_size": 5}, None)
    c = lm.edge_extractor.canny
    assert _canny_thresholds(lm) == (0.0125, 0.025)
    assert c.sigma == (1.0, 1.0) and c.kernel_size == (5, 5)
    assert lm.edge_gate_info["fine_thresholds"] == (0.0125, 0.025)

    # Explicit thresholds in fine_edges take precedence over the gate's late step.
    explicit = {
        "sigma": 1.33,
        "kernel_size": 7,
        "low_threshold": 0.08,
        "high_threshold": 0.12,
    }
    lm._prepare_fine_stage({}, explicit, None)
    assert _canny_thresholds(lm) == (0.08, 0.12)
    assert "fine_thresholds" not in lm.edge_gate_info


def test_late_fine_step_respects_custom_edge_gate_and_non_canny():
    """Custom ladders halve their own last step; opt-outs and non-Canny skip it."""
    ff = _tiered_ff()
    custom = _build_tiered(
        ff,
        edge_gate={
            "median_below": 6000,
            "low_threshold": 0.10,
            "high_threshold": 0.15,
            "steps": ((0.10, 0.15), (0.04, 0.08)),
            "fine_step": True,
        },
    )
    custom._prepare_fine_stage({}, FINE, None)
    assert _canny_thresholds(custom) == (0.02, 0.04)
    assert custom.edge_gate_info["fine_thresholds"] == (0.02, 0.04)

    for gate, expected in (
        (dict(EDGE_GATE), (0.025, 0.05)),
        ({**EDGE_GATE, "fine_step": False}, (0.025, 0.05)),
        (
            {"median_below": 6000, "low_threshold": 0.12, "high_threshold": 0.17},
            (0.12, 0.17),
        ),
        (None, (0.15, 0.20)),
    ):
        other = _build_tiered(ff, edge_gate=gate)
        other._prepare_fine_stage({}, FINE, None)
        assert _canny_thresholds(other) == expected
        assert not (other.edge_gate_info and "fine_thresholds" in other.edge_gate_info)

    shell = object.__new__(EPOLM)
    torch.nn.Module.__init__(shell)
    shell.device = torch.device("cpu")
    shell.edge_extractor = torch.nn.Identity()
    shell.edge_gate = {**EDGE_GATE, "fine_step": True}
    shell.edge_gate_info = {"triggered": True, "steps": 3, "median_after": 100.0}
    shell._fine_thresholds = (0.0125, 0.025)
    assert shell._fine_gate_thresholds() is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
