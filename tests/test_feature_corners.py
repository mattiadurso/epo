"""Unit tests for 2D feature-structure-tensor corners (``lm_helpers.feature_corners``)."""

from types import SimpleNamespace

import pytest
import torch

from epo.epolm import EPOLM, FEATURE_STAGE
from epo.lm_helpers.feature_corners import (
    FEATURE_CORNERS_DEFAULTS,
    parse_feature_corners,
    restore_feature_corners,
    swap_feature_corners,
)


def test_parse_feature_corners_validation():
    assert parse_feature_corners(None) is None
    assert parse_feature_corners(False) is None
    assert parse_feature_corners({"frac": 0.0}) is None

    cfg_true = parse_feature_corners(True)
    assert cfg_true == dict(FEATURE_CORNERS_DEFAULTS)

    cfg_custom = parse_feature_corners({"frac": 0.4, "grid": 8, "nms_px": 3.0})
    assert cfg_custom["frac"] == pytest.approx(0.4)
    assert cfg_custom["grid"] == 8
    assert cfg_custom["nms_px"] == pytest.approx(3.0)
    assert cfg_custom["depth_rng"] == pytest.approx(
        FEATURE_CORNERS_DEFAULTS["depth_rng"]
    )

    with pytest.raises(ValueError, match="unknown"):
        parse_feature_corners({"bad_key": 1})
    with pytest.raises(ValueError, match="frac"):
        parse_feature_corners({"frac": 1.5})
    with pytest.raises(ValueError, match="frac"):
        parse_feature_corners({"frac": True})
    with pytest.raises(ValueError, match="grid"):
        parse_feature_corners({"grid": 0})
    with pytest.raises(ValueError, match="nms_px"):
        parse_feature_corners({"nms_px": -1.0})
    with pytest.raises(ValueError, match="depth_rng"):
        parse_feature_corners({"depth_rng": float("nan")})
    with pytest.raises(ValueError, match="None, bool, or mapping"):
        parse_feature_corners(0.5)


def _make_synthetic_epo(device, mixed_res=False):
    """Build a lightweight EPOLM-like holder with checkerboard corners + vertical edges.

    When ``mixed_res=True``, image 1 has smaller working size (80x112) inside a
    common (96x128) depth canvas padded bottom/right with NaNs and spatially
    varying depth so mixed-resolution indexing is strictly verified.
    """
    N, P = 2, 64
    H_f, W_f = 96, 128
    yy, xx = torch.meshgrid(
        torch.arange(H_f, device=device, dtype=torch.float32),
        torch.arange(W_f, device=device, dtype=torch.float32),
        indexing="ij",
    )
    # Left half: pure vertical stripes (rank-1); right half: 2D checkerboard (rank-2).
    maps = torch.zeros((N, H_f, W_f, 8), device=device, dtype=torch.float32)
    right = xx >= (W_f // 2)
    for c in range(8):
        phase = 0.4 * c
        s_c = torch.sin(xx * 0.5 + phase)
        chk_c = torch.sin(xx * 0.5 + phase) * torch.sin(yy * 0.5 + phase * 0.7)
        maps[:, :, :, c] = torch.where(right, chk_c, s_c)

    hw_list = (
        [[H_f, W_f], [H_f - 16, W_f - 16]] if mixed_res else [[H_f, W_f], [H_f, W_f]]
    )
    hw = torch.tensor(hw_list, device=device, dtype=torch.int64)
    hw_w = hw.clone()

    # Place initial Canny edges on the rank-1 left half inside each image's valid region.
    xy = torch.zeros((N, P, 2), device=device, dtype=torch.float32)
    pad = torch.zeros((N, P), device=device, dtype=torch.bool)
    for i in range(N):
        hi, wi = hw_list[i]
        n_v = 40
        pad[i, :n_v] = True
        xy[i, :n_v, 0] = torch.linspace(10.0, min(50.0, wi - 10.0), n_v, device=device)
        xy[i, :n_v, 1] = torch.linspace(12.0, min(72.0, hi - 10.0), n_v, device=device)

    # Spatially varying depth map with a sharp depth cliff and NaN bottom/right padding.
    depths = {}
    yy_cpu, xx_cpu = torch.meshgrid(
        torch.arange(H_f, dtype=torch.float32),
        torch.arange(W_f, dtype=torch.float32),
        indexing="ij",
    )
    for i in range(N):
        hi, wi = hw_list[i]
        d = torch.full((H_f, W_f), float("nan"), dtype=torch.float32)
        d_valid = 3.0 + 0.01 * xx_cpu[:hi, :wi] + 0.015 * yy_cpu[:hi, :wi]
        if hi >= 76 and wi >= 100:
            d_valid[60:72, 70:96] = 12.0  # > 0.10 log-depth cliff
        d[:hi, :wi] = d_valid
        depths[f"img_{i}.png"] = {"depth": d}

    scale = torch.ones((N, 2), device=device, dtype=torch.float32)
    z_edge = torch.full((N, P), 4.0, device=device, dtype=torch.float32)
    a_edge = torch.full((N, P), 0.10, device=device, dtype=torch.float32)
    sd_params = torch.zeros((N, P, 2), device=device, dtype=torch.float32)
    sd_params[..., 0] = a_edge

    epo = SimpleNamespace(
        depth_mode="pixel",
        use_depth_confidence=False,
        fixed_mask=torch.zeros(N, device=device, dtype=torch.bool),
        _rows={"free_depth": torch.ones(N, device=device, dtype=torch.bool)},
        images=depths,
        image_id_map={f"img_{i}.png": i for i in range(N)},
        edges_padded=SimpleNamespace(params=xy),
        pad_masks=SimpleNamespace(params=pad),
        sampled_depth=SimpleNamespace(depth=z_edge, params=sd_params, min_depth=0.1),
        images_hw=SimpleNamespace(params=hw_w),
    )
    params = {"a": a_edge}
    return epo, params, maps, hw, scale


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
@pytest.mark.parametrize("mixed_res", [False, True])
def test_swap_and_restore_feature_corners(device, mixed_res):
    epo, params, maps, hw, scale = _make_synthetic_epo(device, mixed_res=mixed_res)
    orig_xy = epo.edges_padded.params.clone()
    orig_z = epo.sampled_depth.depth.clone()
    orig_a = params["a"].clone()

    cfg = parse_feature_corners({"frac": 0.5, "grid": 8, "nms_px": 4.0})
    new_params, restore = swap_feature_corners(epo, params, maps, hw, scale, cfg)

    assert restore is not None
    assert restore["frac"] > 0.0
    swapped = restore["swapped"]
    # Swapped corners should land primarily on the 2D checkerboard right half (x >= 64).
    swapped_x = epo.edges_padded.params[swapped, 0]
    assert (swapped_x >= 60.0).float().mean().item() > 0.8
    # Swapped corners should inherit the ~+0.10 depth scale ratio from refined edges.
    assert torch.allclose(
        new_params["a"][swapped],
        torch.full_like(new_params["a"][swapped], 0.10),
        atol=0.05,
    )
    # Mixed-resolution NaN-padded depth accuracy: every swapped corner's depth must
    # exactly match the unpadded depth map at its working pixel (round(y), round(x)).
    for i in range(2):
        sw_i = swapped[i]
        if not sw_i.any():
            continue
        hi, wi = int(hw[i, 0].item()), int(hw[i, 1].item())
        d_true = epo.images[f"img_{i}.png"]["depth"][:hi, :wi].to(device)
        xs = epo.edges_padded.params[i, sw_i, 0].round().long()
        ys = epo.edges_padded.params[i, sw_i, 1].round().long()
        expected_z = d_true[ys, xs]
        assert torch.allclose(epo.sampled_depth.depth[i, sw_i], expected_z, atol=1e-5)

    # Original caller params dict was not mutated in-place.
    assert torch.equal(params["a"], orig_a)

    # Simulate feature optimization + mid-stage _track_auc writeback modifying a.
    opt_params = {"a": new_params["a"] + 0.05}
    epo.sampled_depth.params[..., 0].copy_(opt_params["a"])
    restored = restore_feature_corners(epo, opt_params, restore)

    # Canny edges, base depths, and sampled_depth.params are atomically restored.
    assert torch.equal(epo.edges_padded.params, orig_xy)
    assert torch.equal(epo.sampled_depth.depth, orig_z)
    assert torch.equal(restored["a"][swapped], orig_a[swapped])
    assert torch.equal(epo.sampled_depth.params[..., 0][swapped], orig_a[swapped])
    retained = epo.pad_masks.params & ~swapped
    assert torch.allclose(restored["a"][retained], orig_a[retained] + 0.05)


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else []),
)
def test_swap_feature_corners_deterministic(device):
    epo, params, maps, hw, scale = _make_synthetic_epo(device, mixed_res=True)
    cfg = parse_feature_corners(True)

    p1, r1 = swap_feature_corners(epo, params, maps, hw, scale, cfg)
    xy1 = epo.edges_padded.params.clone()
    z1 = epo.sampled_depth.depth.clone()
    a1 = p1["a"].clone()
    restore_feature_corners(epo, p1, r1)

    p2, r2 = swap_feature_corners(epo, params, maps, hw, scale, cfg)
    xy2 = epo.edges_padded.params.clone()
    z2 = epo.sampled_depth.depth.clone()
    a2 = p2["a"].clone()
    restore_feature_corners(epo, p2, r2)

    assert torch.equal(xy1, xy2)
    assert torch.equal(z1, z2)
    assert torch.equal(a1, a2)


def test_swap_feature_corners_guards_confidence_nan_and_roles():
    # 1. Fixed images (localization / reloc) -> clean no-op
    epo, params, maps, hw, scale = _make_synthetic_epo("cpu")
    epo.fixed_mask = torch.tensor([True, False])
    p_fix, r_fix = swap_feature_corners(
        epo, params, maps, hw, scale, parse_feature_corners(True)
    )
    assert r_fix is None and p_fix is params

    # 2. free_depth as Python list (matching lm_helpers.rows.build_rows) -> only
    #    image 1 may swap; also verify real build_rows() output works cleanly.
    from epo.lm_helpers.rows import build_rows

    epo, params, maps, hw, scale = _make_synthetic_epo("cpu")
    epo._rows = build_rows(
        torch.tensor([[0, 1, 0, 0]], dtype=torch.long),
        2,
        1,
        device="cpu",
        free_depth=torch.tensor([False, True]),
        ext=False,
    )
    assert isinstance(epo._rows["free_depth"], list)
    p_fd, r_fd = swap_feature_corners(
        epo, params, maps, hw, scale, parse_feature_corners(True)
    )
    assert r_fd is not None
    assert not r_fd["swapped"][0].any()
    assert r_fd["swapped"][1].any()
    restore_feature_corners(epo, p_fd, r_fd)

    # 3. Nonfinite active anchors must never contaminate corner corrections
    epo, params, maps, hw, scale = _make_synthetic_epo("cpu")
    params["a"][0, :5] = float("nan")
    epo.sampled_depth.depth[0, 5:10] = float("inf")
    epo.sampled_depth.depth[1, :5] = -2.0
    p_nan, r_nan = swap_feature_corners(
        epo, params, maps, hw, scale, parse_feature_corners(True)
    )
    assert r_nan is not None
    assert torch.isfinite(p_nan["a"][r_nan["swapped"]]).all()
    restore_feature_corners(epo, p_nan, r_nan)

    # 4. use_depth_confidence=True matches EPO's 0.2 normalized threshold:
    #    normalized confidence 0.15 on the right half must be excluded!
    epo, params, maps, hw, scale = _make_synthetic_epo("cpu")
    epo.use_depth_confidence = True
    for entry in epo.images.values():
        c = torch.full((96, 128), 0.15, dtype=torch.float32)
        c[:, :58] = 1.0
        c[0, 0] = 0.0  # pins c_min=0.0, c_max=1.0 -> right half has norm=0.15 <= 0.2
        entry["confidence"] = c
    p_cf, r_cf = swap_feature_corners(
        epo, params, maps, hw, scale, parse_feature_corners(True)
    )
    if r_cf is not None:
        assert not (epo.edges_padded.params[..., 0][r_cf["swapped"]] >= 58.0).any()
        restore_feature_corners(epo, p_cf, r_cf)

    # 5. Non-pixel depth & missing depth map -> clean no-op
    epo.depth_mode = "image"
    assert (
        swap_feature_corners(
            epo, {"ab": torch.zeros(2, 2)}, maps, hw, scale, parse_feature_corners(True)
        )[1]
        is None
    )
    epo.depth_mode = "pixel"
    epo.images = {"img_0.png": {}}
    assert (
        swap_feature_corners(epo, params, maps, hw, scale, parse_feature_corners(True))[
            1
        ]
        is None
    )


def test_swap_atomic_commit_rollback_on_depth_copy_failure():
    """If sampled_depth.depth.copy_ fails, edges_padded.params is rolled back."""
    epo, params, maps, hw, scale = _make_synthetic_epo("cpu")
    orig_xy = epo.edges_padded.params.clone()
    orig_depth_t = epo.sampled_depth.depth
    call_n = {"n": 0}

    class _DepthSubclass(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def copy_(self, src, non_blocking=False):
            call_n["n"] += 1
            if call_n["n"] == 1:
                raise RuntimeError("injected depth copy failure")
            return super().copy_(src, non_blocking=non_blocking)

    epo.sampled_depth.depth = _DepthSubclass(orig_depth_t.clone())
    with pytest.raises(RuntimeError, match="injected depth copy failure"):
        swap_feature_corners(epo, params, maps, hw, scale, parse_feature_corners(True))
    assert torch.equal(epo.edges_padded.params, orig_xy)


def test_feature_stage_defaults_rollback_and_cleanup_independence(monkeypatch):
    """Default FEATURE_STAGE enables corners + scale_q=(0.75, 0.5, 0.5),
    restores state atomically on failure, and runs solver cleanup even if
    restore_feature_corners raises.
    """
    assert FEATURE_STAGE["scale_q"] == (0.75, 0.5, 0.5)
    assert FEATURE_STAGE["corners"] == FEATURE_CORNERS_DEFAULTS
    assert FEATURE_STAGE["pca_center"] is False
    assert FEATURE_STAGE["pca_whiten"] == 0.0
    assert FEATURE_STAGE["coarse_pass0"] is None
    assert FEATURE_STAGE["pair_cutoff"] is None

    def _make_dummy():
        epo_ns, params, maps, hw, _ = _make_synthetic_epo("cpu", mixed_res=False)
        d = object.__new__(EPOLM)
        d.device = torch.device("cpu")
        d.dtype = torch.float32
        d.num_images = 2
        d.depth_mode = "pixel"
        d.use_depth_confidence = False
        d.fixed_mask = epo_ns.fixed_mask
        d.images = epo_ns.images
        d.image_id_map = epo_ns.image_id_map
        d.edges_padded = epo_ns.edges_padded
        d.pad_masks = epo_ns.pad_masks
        d.sampled_depth = epo_ns.sampled_depth
        d.images_hw = epo_ns.images_hw
        d.lm_backend = "torch"
        d.lm_compiled = False
        d._rows = {
            "src": torch.tensor([0, 1], dtype=torch.long),
            "starts": torch.tensor([0, 1, 2], dtype=torch.long),
            "free_depth": torch.tensor([True, True]),
            "groups": [(slice(0, 2), 0, 2, True)],
        }
        d._on = d._site = d._ph = d._pw = d._ph_ctx = None
        d._prior_on = False
        d._prior_ref = None
        d._prior_sigma = 1.0
        d._hold_intr = False
        d._fstage = None
        d._fprefetch = None
        d.last_stage_info = {}
        d._sync = lambda: None
        d._drop_graphs = lambda: None
        d._triton_rows = lambda: False
        return d, params, maps, hw

    import epo.epolm as epolm_mod

    # 1. Normal cutoff failure restores edges and depths atomically.
    d, params, maps, hw = _make_dummy()
    orig_xy = d.edges_padded.params.clone()
    orig_z = d.sampled_depth.depth.clone()
    monkeypatch.setattr(epolm_mod, "_feature_images", lambda _e, _sz: [])
    monkeypatch.setattr(
        epolm_mod, "dense_feature_maps", lambda *a, **kw: (maps.clone(), hw.clone())
    )

    def _fail_cutoff(*a, **kw):
        assert not torch.equal(d.edges_padded.params, orig_xy)
        raise RuntimeError("injected corner rollback test")

    monkeypatch.setattr(epolm_mod.EPOLM, "_feature_cutoff", _fail_cutoff)
    with pytest.raises(RuntimeError, match="injected corner rollback test"):
        d._feature_stage(
            params, dict(FEATURE_STAGE), 1.0, 0, 0, 5, None, {"huber_delta": 0.5}
        )
    assert torch.equal(d.edges_padded.params, orig_xy)
    assert torch.equal(d.sampled_depth.depth, orig_z)
    assert d._fstage is None
    assert d._hold_intr is False

    # 2. Even if restore_feature_corners raises, solver state cleanup still runs.
    d2, params2, maps2, hw2 = _make_dummy()
    monkeypatch.setattr(
        epolm_mod,
        "restore_feature_corners",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("injected restore OOM")),
    )
    with pytest.raises(RuntimeError, match="injected restore OOM"):
        d2._feature_stage(
            params2, dict(FEATURE_STAGE), 1.0, 0, 0, 5, None, {"huber_delta": 0.5}
        )
    assert d2._fstage is None
    assert d2._hold_intr is False
    assert d2._prior_on is False
