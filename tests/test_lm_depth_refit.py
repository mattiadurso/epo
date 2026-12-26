"""Dense depth refit of the export (``lm_helpers.depth_refit``,
``to_colmap(depth_refit=...)``).

Synthetic images whose dense depth is off by a known factor: the solver
against a sparse direct solve, the robust fit against outliers, both modes
against the known answer, and the export's wiring on a bare object. No scene,
no GPU.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import spsolve

from epo.epo_modules.reconstruct import ReconstructModule
from epo.epolm import EPOLM, SolverConfig
from epo.lm_helpers.depth_refit import (
    CONF,
    FILL_CONF,
    refit_depth_maps,
    robust_affine,
    solve_field,
)
from epo.lm_helpers.visibility import refit_edge_mask
from epo.modules.base_module import BaseModule
from epo.modules.depth import DepthModule

HW, SCALE = (48, 64), 1.5


def _item(n=600, seed=0, hw=HW):
    """An image whose refined edge depths are ``SCALE`` times its dense depth."""
    g = torch.Generator().manual_seed(seed)
    dense = 2 + 3 * torch.rand(hw, generator=g)
    x = torch.randint(hw[1], (n,), generator=g)
    y = torch.randint(hw[0], (n,), generator=g)
    return {
        "xy": torch.stack([x, y], 1),
        "t": SCALE * dense[y, x],
        "depth": dense,
        "confidence": None,
        "image": torch.full((3, *hw), 0.5),
    }


def _direct(cnt, rhs, wx, wy):
    """``(diag(cnt) + L) f = rhs`` of one image by a sparse direct solve."""
    h, w = cnt.shape
    idx = np.arange(h * w).reshape(h, w)
    i = np.concatenate([idx[:, :-1].ravel(), idx[:-1].ravel()])
    j = np.concatenate([idx[:, 1:].ravel(), idx[1:].ravel()])
    wgt = np.concatenate([wx.ravel(), wy.ravel()])
    rows, cols = np.r_[i, j, i, j], np.r_[i, j, j, i]
    lap = sp.coo_matrix((np.r_[wgt, wgt, -wgt, -wgt], (rows, cols)))
    return spsolve((sp.diags(cnt.ravel()) + lap).tocsc(), rhs.ravel()).reshape(h, w)


def test_field_solver_matches_a_direct_solve():
    g = torch.Generator().manual_seed(0)
    h, w = 12, 16
    cnt = (torch.rand(3, h, w, generator=g) < 0.2).double()
    cnt *= torch.randint(1, 4, (3, h, w), generator=g)
    cnt[2] = 0  # an image without data
    rhs = cnt * 0.1 * torch.randn(3, h, w, generator=g, dtype=torch.float64)
    wx = 0.1 + 30 * torch.rand(3, h, w - 1, generator=g, dtype=torch.float64)
    wy = 0.1 + 30 * torch.rand(3, h - 1, w, generator=g, dtype=torch.float64)
    f = solve_field(cnt, rhs, wx, wy, tol=1e-12)
    for b in range(2):
        ref = _direct(*(v[b].numpy() for v in (cnt, rhs, wx, wy)))
        assert np.abs(f[b].numpy() - ref).max() < 1e-8
    assert not f[2].any()


def test_robust_affine_ignores_outliers():
    g = torch.Generator().manual_seed(0)
    z = 1 + 4 * torch.rand(2000, generator=g, dtype=torch.float64)
    t = 1.2 * z + 0.3
    t[:50] *= 2.0
    t[50:100] *= 0.5
    a, b = robust_affine(z, t, torch.Generator().manual_seed(42))
    assert abs(a - 1.2) < 1e-9 and abs(b - 0.3) < 1e-9


@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_global_scale_is_recovered_despite_outlier_edges(mode):
    item = _item()
    item["t"][:12] *= 2.0  # 4 % of the edges are wrong, the field must gate them
    item["t"][12:24] *= 0.5
    (out,) = refit_depth_maps([item], mode)
    assert torch.allclose(out, SCALE * item["depth"], rtol=1e-4)


@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_subpixel_edges_are_read_at_their_own_pixel(mode):
    """EPO-LM's edges sit up to half a pixel off their pixel's centre."""
    item = _item()
    item["xy"] = item["xy"] - 0.3  # a truncation would read the pixel up-left
    (out,) = refit_depth_maps([item], mode)
    assert torch.allclose(out, SCALE * item["depth"], rtol=1e-4)


def test_field_follows_a_scale_that_varies_over_the_image():
    """A 2 % left-to-right drift of the scale: beyond one affine in depth."""
    item = _item(n=4000)
    x = item["xy"][:, 0].float()
    drift = 0.02 * (2 * x / (HW[1] - 1) - 1)
    item["t"] = item["t"] * torch.exp(drift)
    cols = torch.arange(HW[1]).float()
    truth = item["depth"] * SCALE * torch.exp(0.02 * (2 * cols / (HW[1] - 1) - 1))
    err = {
        mode: ((refit_depth_maps([item], mode)[0] - truth).abs() / truth).mean()
        for mode in ("lstsq", "field")
    }
    assert err["lstsq"] > 0.008  # the affine cannot follow it
    assert err["field"] < 0.25 * err["lstsq"]


@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_no_edges_keeps_the_dense_map_and_invalid_pixels_are_zero(mode):
    item = _item(n=0)
    item["depth"][:3] = float("nan")
    item["depth"][3:5] = -1.0
    item["confidence"] = torch.full(HW, CONF + 1)
    item["confidence"][:, :7] = CONF - 1
    (out,) = refit_depth_maps([item], mode)
    assert not out[:5].any() and not out[:, :7].any()
    assert torch.equal(out[5:, 7:], item["depth"][5:, 7:])


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        refit_depth_maps([_item()], "none")


class _Export(ReconstructModule):
    """What ``to_colmap(depth_refit=...)`` reads of an EPO object: two images
    of different heights, their depth maps padded to a common shape.
    """

    def __init__(self, shift=0.0):
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.depths_path, self.verbose = None, False
        items = {"1/a.jpg": _item(seed=1), "1/b.x.png": _item(seed=2, hw=(40, 64))}
        self.image_id_map = {n: i for i, n in enumerate(items)}
        self.images, n_max = {}, 640  # 40 padded edge slots per image
        edges = torch.zeros(len(items), n_max, 2)
        keep = torch.zeros(len(items), n_max, dtype=torch.bool)
        depth = torch.full((len(items), n_max), 1e3)  # padding: never read
        for i, (name, it) in enumerate(items.items()):
            n, (h, w) = it["t"].shape[0], it["depth"].shape
            edges[i, :n], keep[i, :n], depth[i, :n] = it["xy"] + shift, True, it["t"]
            padded = torch.full(HW, float("nan"))
            padded[:h, :w] = it["depth"]
            self.images[name] = {"depth": padded, "hw": (h, w), "image": it["image"]}
        ids = self.image_id_map
        self.edges_padded = BaseModule(ids, edges, "cpu")
        self.pad_masks = BaseModule(ids, keep, "cpu")
        self.sampled_depth = DepthModule(ids, depth, grad=False, device="cpu")


@pytest.mark.parametrize("shift", [0.0, -0.3])  # -0.3: sub-pixel edges (EPO-LM)
@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_export_entries(mode, shift):
    epo = _Export(shift)
    out = epo._dense_refit(mode)
    assert list(out) == ["1/a", "1/b.x"]
    for name, key in zip(epo.images, out, strict=True):
        h, w = epo.images[name]["hw"]
        dense = epo.images[name]["depth"][:h, :w]
        assert torch.allclose(out[key]["depth"], SCALE * dense, rtol=1e-4)


@pytest.mark.parametrize("shift", [0.0, 0.3, -0.3])  # a truncation fails -0.3
def test_edge_only_export_writes_each_depth_at_its_own_pixel(shift):
    epo = _Export(shift)
    out = epo._edge_depths()
    assert list(out) == ["1/a", "1/b.x"]
    for name, key in zip(epo.images, out, strict=True):
        i, (h, w) = epo.image_id_map[name], epo.images[name]["hw"]
        xy = epo.edges_padded.params[i][epo.pad_masks.params[i]] - shift
        x, y = xy.round().long().unbind(1)
        expected = torch.zeros(h, w)
        expected[y, x] = SCALE * epo.images[name]["depth"][y, x]
        assert torch.equal(out[key]["depth"], expected)


def test_dense_export_marks_the_edge_pixels():
    epo = _Export(-0.3)
    out, dense = epo._dense_export("field"), epo._dense_refit("field")
    for key, edges in epo._edge_depths().items():
        assert out[key]["edges"].dtype == torch.bool
        assert torch.equal(out[key]["edges"], edges["depth"] > 0)
        assert torch.equal(out[key]["depth"], dense[key]["depth"])
        assert "confidence" not in out[key]  # the input has none


def test_dense_export_keeps_the_input_confidence():
    epo = _Export()
    for d in epo.images.values():
        d["confidence"] = torch.full(d["hw"], CONF + 1)
    out = epo._dense_export("lstsq")
    for name, key in zip(epo.images, out, strict=True):
        assert torch.equal(out[key]["confidence"], epo.images[name]["confidence"])
        assert out[key]["confidence"].shape == out[key]["depth"].shape


def test_export_uses_the_confidence_the_object_holds():
    epo = _Export()
    for d in epo.images.values():
        d["confidence"] = torch.full(d["hw"], CONF + 1)
        d["confidence"][:, :9] = CONF - 1
    for entry in epo._dense_refit("lstsq").values():
        assert not entry["depth"][:, :9].any() and entry["depth"][:, 9:].all()


def test_export_reads_the_confidence_of_the_depth_file(tmp_path):
    epo = _Export()
    epo.images_size, epo.max_workers, epo.load_with_pad = 64, 2, False
    epo.depths_path = str(tmp_path / "depths.pth")
    entries = {}
    for name, d in epo.images.items():
        h, w = d["hw"]
        d["coords"] = torch.tensor([0, 0, w, h, w, h])
        half = torch.full((h // 2, w // 2), CONF + 1)
        half[:, :4] = CONF - 1  # the left 8 px of the working grid
        key = os.path.splitext(name)[0]
        entries[key] = {"depth": torch.ones(h // 2, w // 2), "confidence": half}
    torch.save(entries, epo.depths_path)
    confidence = epo._export_confidence()
    assert {n: tuple(c.shape) for n, c in confidence.items()} == {
        n: d["hw"] for n, d in epo.images.items()
    }
    for entry in epo._dense_refit("lstsq").values():
        assert not entry["depth"][:, :7].any() and entry["depth"][:, 9:].all()
    for entry in epo._dense_refit("field").values():
        assert not entry["depth"][:, :7].any() and entry["depth"][:, 9:].all()
    for entry in epo._dense_refit("field", fill=True).values():
        assert torch.isfinite(entry["depth"]).all() and (entry["depth"] > 0).all()
    torch.save({k: {"depth": v["depth"]} for k, v in entries.items()}, epo.depths_path)
    assert epo._export_confidence() == {}


@pytest.mark.parametrize(
    "kwargs", [{"depth_refit": "bogus", "save_depth": True}, {"depth_refit": "field"}]
)
def test_export_rejects_bad_options_before_clearing_the_folder(tmp_path, kwargs):
    (tmp_path / "keep.txt").write_text("previous export")
    with pytest.raises(ValueError, match="depth_refit"):
        _Export().to_colmap(str(tmp_path), **kwargs)
    assert (tmp_path / "keep.txt").exists()


def test_chunked_export_handles_missing_confidence(tmp_path, monkeypatch):
    """ChunkedSfM.export skips copying confidence when absent from ff entries."""
    from types import SimpleNamespace

    import epo.chunks as chunks_mod

    held = SimpleNamespace(
        images={"a.png": {}, "b.png": {}},
        lm_params={},
        _write_back_lens=lambda _p: None,
        to_colmap=lambda out, **kw: os.makedirs(out, exist_ok=True),
    )
    monkeypatch.setattr(chunks_mod.EPOLM, "from_ff", staticmethod(lambda *a, **k: held))

    sfm = object.__new__(chunks_mod.ChunkedSfM)
    sfm.device = "cpu"
    sfm.keys = ["a.png", "b.png"]
    sfm.entries = {
        "a.png": {"depth": torch.ones(4, 4)},
        "b.png": {"depth": torch.ones(4, 4), "confidence": torch.full((4, 4), 3.0)},
    }
    sfm.info = {}
    sfm.camera = None
    sfm.epo_kwargs = {}
    sfm.summary = lambda: {"timings": {"solve": 0.1}}

    out = tmp_path / "chunk_out"
    sfm.export(str(out))
    assert "confidence" not in held.images["a.png"]
    assert "confidence" in held.images["b.png"]
    assert (out / "large.json").is_file()


def test_benchmark_depth_handles_missing_confidence(tmp_path, monkeypatch):
    """_resize_pred and eval_scene_depth keep all valid pixels without confidence."""
    import importlib.util
    from types import SimpleNamespace

    bench_path = os.path.join(
        os.path.dirname(__file__), "..", "benchmark", "benchmark_depth.py"
    )
    spec = importlib.util.spec_from_file_location("benchmark_depth", bench_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    entry = {"depth": torch.full((8, 12), 2.0)}
    d, c = mod._resize_pred(entry, (16, 24))
    assert d.shape == (16, 24) and c is None

    entry_lb = {"depth": torch.full((12, 12), 2.0), "letterbox_box": [0, 2, 12, 8]}
    d_lb, c_lb = mod._resize_pred(entry_lb, (16, 24))
    assert d_lb.shape == (16, 24) and c_lb is None

    depths_pth = tmp_path / "depths.pth"
    torch.save({"frame0": entry}, depths_pth)
    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    np.save(gt_dir / "frame0.npy", np.full((16, 24), 4.0, dtype=np.float32))

    monkeypatch.setattr(mod, "scene_scale", lambda *a, **k: 2.0)
    monkeypatch.setattr(
        mod.pycolmap,
        "Reconstruction",
        lambda _p: SimpleNamespace(images={1: SimpleNamespace(name="frame0.png")}),
    )
    res = mod.eval_scene_depth(
        tmp_path / "pred", depths_pth, tmp_path / "gt_m", gt_dir, eval_long_side=0
    )
    assert res["cov"] == pytest.approx(100.0)
    assert res["abs_rel"] == pytest.approx(0.0)
    assert res["delta_105"] == pytest.approx(100.0)
    assert res["num_images"] == 1


def test_mixed_confidence_in_memory_export_preserves_present_maps():
    """One confidence-free image must not discard confidence on other images."""
    epo = _Export()
    # Image B has confidence 1.0 (< CONF=2.5); image A has no confidence.
    epo.images["1/b.x.png"]["confidence"] = torch.ones(40, 64)
    out = epo._dense_export("field")
    assert int(out["1/a"]["depth"].count_nonzero()) == 48 * 64
    assert int(out["1/b.x"]["depth"].count_nonzero()) == 0
    assert "confidence" not in out["1/a"]
    assert "confidence" in out["1/b.x"]
    out_fill = epo._dense_export("field", fill=True)
    assert int(out_fill["1/a"]["depth"].count_nonzero()) == 48 * 64
    assert int(out_fill["1/b.x"]["depth"].count_nonzero()) == 40 * 64
    # Image B had no edges >= CONF, so its filled depth keeps unit scale.
    assert torch.allclose(
        out_fill["1/b.x"]["depth"], epo.images["1/b.x.png"]["depth"][:40]
    )
    out_ls = epo._dense_export("lstsq")
    assert int(out_ls["1/a"]["depth"].count_nonzero()) == 48 * 64
    assert int(out_ls["1/b.x"]["depth"].count_nonzero()) == 0


def _swapped_shell(xy, pad, hw):
    lm = object.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    n = xy.shape[0]
    ids = {f"{i}.jpg": i for i in range(n)}
    lm.edges_padded = BaseModule(ids, xy, "cpu")
    lm.pad_masks = BaseModule(ids, pad, "cpu")
    lm.images_hw = BaseModule(ids, torch.tensor([hw] * n, dtype=torch.int32), "cpu")
    return lm


def test_swapped_edges_take_over_pure_scale_and_tilt():
    hw, n_pts = (64, 80), 300
    g = torch.Generator().manual_seed(7)
    xy = torch.stack(
        [
            torch.rand(3, n_pts, generator=g) * hw[1],
            torch.rand(3, n_pts, generator=g) * hw[0],
        ],
        dim=-1,
    )
    pad = torch.ones(3, n_pts, dtype=torch.bool)
    swapped = torch.zeros(3, n_pts, dtype=torch.bool)
    swapped[0, :150] = True
    swapped[2, :260] = True  # only 40 unswapped (< 50): image 2 must stay untouched
    a_pre = -0.15 + 0.3 * torch.rand(3, n_pts, generator=g)
    xn = (xy[..., 0].double() / hw[1] - 0.5) * 2
    yn = (xy[..., 1].double() / hw[0] - 0.5) * 2
    swapped[1] = xn[1] > 0.3
    delta = torch.stack(
        [
            torch.full((n_pts,), 0.12, dtype=torch.double),
            0.05 + 0.08 * xn[1] - 0.06 * yn[1],
            torch.full((n_pts,), 0.25, dtype=torch.double),
        ]
    )
    target = ((1.0 + a_pre.double()) * torch.exp(delta) - 1.0).float()
    a_end = torch.where(swapped, a_pre, target)
    lm = _swapped_shell(xy, pad, hw)
    lm._pre_feature = {"a": a_pre.clone()}
    lm._feature_swapped = swapped.clone()
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3)
    out = lm._transfer_swapped_depth({"a": a_end.clone(), "q": q})
    assert torch.equal(out["q"], q)
    assert torch.equal(out["a"][~swapped], a_end[~swapped])
    assert torch.equal(out["a"][2], a_end[2])
    assert float((out["a"][0, swapped[0]] - target[0, swapped[0]]).abs().max()) < 1e-4
    lo, hi = delta[1, ~swapped[1]].min(), delta[1, ~swapped[1]].max()
    assert bool((delta[1, swapped[1]] > hi).any())
    want1 = (
        (1.0 + a_pre[1].double()) * torch.exp(delta[1].clamp(lo, hi)) - 1.0
    ).float()
    assert float((out["a"][1, swapped[1]] - want1[swapped[1]]).abs().max()) < 1e-4


def test_no_swapped_edges_leaves_params_unchanged():
    xy = torch.zeros(2, 60, 2)
    pad = torch.ones(2, 60, dtype=torch.bool)
    lm = _swapped_shell(xy, pad, (32, 32))
    a_pre = torch.zeros(2, 60)
    a_end = torch.full((2, 60), 0.1)
    lm._pre_feature = {"a": a_pre}
    for sw in (None, torch.zeros(2, 60, dtype=torch.bool)):
        lm._feature_swapped = sw
        out = lm._transfer_swapped_depth({"a": a_end.clone()})
        assert torch.equal(out["a"], a_end)


def _small_scene():
    h, w, f = 64, 64, 55.0
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    K = torch.tensor([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
    entries = {}
    for i, tx in enumerate((0.0, -0.35, -0.7)):
        img = torch.full((3, h, w), 0.2)
        bg_x = xx - int(round(tx * f / 6.0))
        img[:, (bg_x % 32) < 16] = 0.85
        pose = torch.eye(4)
        pose[0, 3] = tx
        entries[f"v{i}.png"] = {
            "image": img,
            "depth": torch.full((h, w), 6.0),
            "pose": pose,
            "intrinsic": K,
        }
    return EPOLM.from_ff(
        entries,
        device="cpu",
        min_points=1,
        max_edges_points=256,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
    )


def test_epipolar_outlier_edge_is_excluded_and_refit_ignores_it():
    epo = _small_scene()
    epo.set_pairs(None)
    pad = epo.pad_masks.params.bool()
    a = torch.zeros_like(epo.sampled_depth.depth)
    idx0 = torch.nonzero(pad[0], as_tuple=False).squeeze(-1)
    assert idx0.numel() >= 150
    # Push >60% of image 0's edges off by 4 px with a 2.5% depth bias (inside
    # depth_refit's 3% gate): without the epipolar mask they pull the refit down.
    bad, good = idx0[:-60], idx0[-60:]
    epo.edges_padded.params.data[0, bad, 0] = (
        epo.edges_padded.params.data[0, bad, 0] + 4.0
    ).clamp(0, 63)
    a[0, bad] = -0.025
    params = {**epo.lm_params, "a": a}
    mask = refit_edge_mask(epo, params, use_vis=False)
    assert mask is not None
    assert not bool(mask[0, bad].any())
    assert int(mask[0, good].sum()) >= 50

    epo._write_back(params)
    epo.lm_params = params
    # Without measurement, the biased edges pass the 3% gate and pull depth below 5.95.
    epo._refit_state = None
    unfiltered = epo._dense_refit("field")
    assert float(unfiltered["v0"]["depth"].mean()) < 5.95
    # With epipolar gating at export, the pushed-off edges are ignored -> exact 6.0.
    epo._refit_state = False
    gated = epo._dense_refit("field")
    assert float((gated["v0"]["depth"] - 6.0).abs().max()) < 1e-3


def test_feature_stage_sets_refit_state_and_export_uses_it(monkeypatch):
    import epo.epolm as epo_lm
    import epo.lm_helpers.visibility as vis_mod

    calls = []
    orig = vis_mod.refit_edge_mask

    def spy(*args, **kw):
        res = orig(*args, **kw)
        calls.append(res)
        return res

    monkeypatch.setattr(vis_mod, "refit_edge_mask", spy)
    monkeypatch.setattr(
        epo_lm,
        "_feature_images",
        lambda obj, _sz: [
            (obj.images[n]["image"].clamp(0, 1) * 255).byte().cpu()
            for n in sorted(obj.image_id_map, key=obj.image_id_map.get)
        ],
    )
    scene = _small_scene()
    scene.image_path_list = sorted(scene.images)
    scene.forward(
        SolverConfig(
            clamp_max=(3.0,),
            fine_edges=None,
            mutual_check=None,
            depth_field=None,
            oriented=None,
            tangent=None,
            photometric=False,
            visible_only=True,
            anneal=0,
            restart_last=0,
            max_num_iterations=2,
            max_coarse_iterations=1,
            max_total_iterations=4,
        ),
        feature_stage={"max_iters": 2, "max_edge": 64, "corners": False},
    )
    assert scene._refit_state is True
    assert len(calls) == 0  # not measured inside forward
    out = scene._dense_refit("field")
    assert len(calls) == 1 and calls[0] is not None
    for entry in out.values():
        assert torch.isfinite(entry["depth"]).all() and (entry["depth"] > 0).all()


def test_never_measured_uses_all_edges_and_fixed_images_skips_measurement():
    epo = _Export()
    for mode in ("lstsq", "field"):
        ref = refit_depth_maps(
            [
                {
                    "xy": epo.edges_padded.params[i][epo.pad_masks.params[i]],
                    "t": epo.sampled_depth.get_parameters(None)[i][
                        epo.pad_masks.params[i]
                    ],
                    "depth": epo.images[n]["depth"][
                        : epo.images[n]["hw"][0], : epo.images[n]["hw"][1]
                    ],
                    "confidence": None,
                    "image": epo.images[n]["image"],
                }
                for i, n in enumerate(epo.images)
            ],
            mode,
            fill=False,
        )
        out = epo._dense_refit(mode)
        for key, expected in zip(out, ref, strict=True):
            assert torch.equal(out[key]["depth"], expected)

    scene = _small_scene()
    scene.image_path_list = sorted(scene.images)
    scene.forward(
        SolverConfig(
            clamp_max=(3.0,),
            fine_edges=None,
            mutual_check=None,
            depth_field=None,
            oriented=None,
            tangent=None,
            photometric=False,
            anneal=0,
            restart_last=0,
            max_num_iterations=2,
            max_coarse_iterations=1,
            max_total_iterations=4,
        ),
        fixed_images=["v0.png"],
    )
    assert scene._refit_state is None


@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_holes_and_low_confidence_filled_from_surroundings(mode):
    item = _item(n=600, seed=11)
    item["depth"][:] = 4.0
    item["t"][:] = SCALE * 4.0
    item["depth"][12:24, 16:32] = float("nan")
    item["depth"][28:36, 40:52] = 0.0
    item["confidence"] = torch.full(HW, CONF + 1.0)
    item["confidence"][4:12, 4:16] = FILL_CONF - 0.5
    item["depth"][4:12, 4:16] = 99.0  # wild depth at < FILL_CONF must be replaced
    item["confidence"][4:12, 20:32] = (CONF + FILL_CONF) / 2
    (filled,) = refit_depth_maps([item], mode, fill=True)
    assert torch.isfinite(filled).all() and (filled > 0).all()
    assert torch.allclose(filled, torch.full(HW, SCALE * 4.0), rtol=1e-2)
    (unfilled,) = refit_depth_maps([item], mode, fill=False)
    assert not unfilled[12:24, 16:32].any() and not unfilled[28:36, 40:52].any()
    assert not unfilled[4:12, 4:16].any() and not unfilled[4:12, 20:32].any()
    keep = (unfilled > 0) & torch.isfinite(unfilled)
    assert torch.equal(unfilled[keep], filled[keep])


def test_hole_does_not_leak_across_strong_image_edge():
    hw = (64, 96)
    g = torch.Generator().manual_seed(13)
    img = torch.full((3, *hw), 0.1)
    img[:, :, :48] = 0.9  # strong vertical edge at x = 48
    dense = torch.full(hw, 10.0)
    dense[:, :48] = 2.0
    x = torch.randint(hw[1], (1500,), generator=g)
    y = torch.randint(hw[0], (1500,), generator=g)
    item = {
        "xy": torch.stack([x, y], 1),
        "t": SCALE * dense[y, x],
        "depth": dense.clone(),
        "confidence": torch.full(hw, CONF + 1.0),
        "image": img,
    }
    # Place a hole inside the dark right half immediately bordering the edge at x=48.
    item["depth"][20:44, 48:64] = float("nan")
    item["confidence"][20:44, 48:64] = 0.5
    (out,) = refit_depth_maps([item], "field", fill=True)
    assert torch.isfinite(out).all() and (out > 0).all()
    # Interior of the hole stays near right-half depth (15.0), far from left half (3.0).
    hole_interior = out[24:40, 52:62]
    assert float((hole_interior - SCALE * 10.0).abs().mean()) < 0.5
    assert float(hole_interior.min()) > 12.0


@pytest.mark.parametrize("mode", ["lstsq", "field"])
def test_no_confidence_map_fills_only_missing_depths(mode):
    item = _item(n=600, seed=17)
    item["depth"][:] = 3.0
    item["t"][:] = SCALE * 3.0
    item["confidence"] = None
    item["depth"][16:28, 20:36] = float("nan")
    item["depth"][32:36, 8:16] = -1.0
    (filled,) = refit_depth_maps([item], mode, fill=True)
    assert torch.isfinite(filled).all() and (filled > 0).all()
    assert torch.allclose(filled, torch.full(HW, SCALE * 3.0), rtol=1e-2)
    (unfilled,) = refit_depth_maps([item], mode, fill=False)
    assert not unfilled[16:28, 20:36].any() and not unfilled[32:36, 8:16].any()
    valid = torch.isfinite(item["depth"]) & (item["depth"] > 0)
    assert torch.equal(unfilled[valid], filled[valid])


def test_forward_transfers_swapped_depth_after_feature_stage(monkeypatch):
    """``EPOLM.forward`` invokes ``_transfer_swapped_depth`` after ``_feature_stage``."""
    lm = _small_scene()
    lm.image_path_list = sorted(lm.images)
    pad0 = lm.pad_masks.params[0].bool()
    idx0 = torch.nonzero(pad0, as_tuple=False).squeeze(-1)
    assert idx0.numel() >= 120
    sw_idx, keep_idx = idx0[:60], idx0[60:]
    a_pre_box = {}

    def fake_feature(params, cfg, clamp, stage, step, iters, auc, opts):
        a_pre_box["a"] = params["a"].clone()
        sw = torch.zeros_like(lm.pad_masks.params, dtype=torch.bool)
        sw[0, sw_idx] = True
        lm._feature_swapped = sw
        a_new = params["a"].clone()
        a_new[0, keep_idx] = (1.0 + a_new[0, keep_idx]) * 1.15 - 1.0
        return {**params, "a": a_new}, step + 1, 0.0

    monkeypatch.setattr(lm, "_feature_stage", fake_feature)
    lm.forward(
        SolverConfig(
            clamp_max=(3.0,),
            fine_edges=None,
            mutual_check=None,
            depth_field=None,
            oriented=None,
            tangent=None,
            photometric=False,
            anneal=0,
            restart_last=0,
            max_num_iterations=1,
            max_coarse_iterations=1,
            max_total_iterations=2,
        ),
        feature_stage=True,
    )
    expected = (1.0 + a_pre_box["a"][0, sw_idx]) * 1.15 - 1.0
    got = lm.lm_params["a"][0, sw_idx]
    assert lm._feature_swapped is None
    assert float((got - expected).abs().max()) < 1e-4
    assert float((got - a_pre_box["a"][0, sw_idx]).abs().min()) > 0.1


def test_to_colmap_fill_depth_default_leaves_zeros_and_keyword_fills(tmp_path):
    """``to_colmap`` leaves invalid/low-conf pixels 0 by default; ``fill_depth=True`` fills."""
    epo = _small_scene()
    for d in epo.images.values():
        h, w = d["hw"]
        d["depth"] = d["depth"].clone()
        d["depth"][:4, :4] = float("nan")
        conf = torch.full((h, w), CONF + 1.0)
        conf[:, :8] = CONF - 1.0
        d["confidence"] = conf

    out_def = tmp_path / "default"
    epo.to_colmap(str(out_def), save_points=False, save_depth=True, depth_refit="field")
    d_def = torch.load(out_def / "depths.pth", weights_only=False)
    for entry in d_def.values():
        assert not entry["depth"][:4, :4].any() and not entry["depth"][:, :8].any()
        assert (entry["depth"][4:, 8:] > 0).all()

    out_fill = tmp_path / "filled"
    epo.to_colmap(
        str(out_fill), save_points=False, save_depth=True, depth_refit="field",
        fill_depth=True,
    )  # fmt: skip
    d_fill = torch.load(out_fill / "depths.pth", weights_only=False)
    for stem, entry in d_fill.items():
        assert torch.isfinite(entry["depth"]).all() and (entry["depth"] > 0).all()
        valid = d_def[stem]["depth"] > 0
        assert torch.equal(entry["depth"][valid], d_def[stem]["depth"][valid])

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "keep.txt").write_text("keep")
    with pytest.raises(ValueError, match="depth_refit"):
        epo.to_colmap(str(bad), save_depth=True, depth_refit="none", fill_depth=True)
    assert (bad / "keep.txt").exists()
