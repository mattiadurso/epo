"""Tests for per-lane depth visibility weights (``lm_helpers.visibility``)."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo import epolm as epo_lm
from epo.epolm import EPOLM, SolverConfig
from epo.lm_helpers import build_rows, lm_system
from epo.lm_helpers.residuals import _reproject_rows
from epo.lm_helpers.rotations import quat_to_rotmat
from epo.lm_helpers.visibility import visible_edges


def _make_lm(depths, edges, src_z, k_params=None, aspect=None, hw=(64, 64), dev="cpu"):
    """Minimal ``EPOLM`` for unit-testing ``visible_edges``."""
    device = torch.device(dev)
    N = len(depths)
    E = torch.as_tensor(edges, dtype=torch.float32, device=device)
    Z = torch.as_tensor(src_z, dtype=torch.float32, device=device)
    P = E.shape[1]
    pad = torch.ones((N, P), dtype=torch.bool, device=device)
    kp = [[50.0, 31.5, 31.5]] if k_params is None else k_params
    kp_t = torch.as_tensor(kp, dtype=torch.float32, device=device)
    asp_t = (
        torch.ones(kp_t.shape[0], device=device)
        if aspect is None
        else torch.as_tensor(aspect, dtype=torch.float32, device=device)
    )
    lm = object.__new__(EPOLM)
    lm.device, lm.dtype = device, torch.float32
    lm.num_images, lm.num_pairs = N, 1
    lm.intrinsics = SimpleNamespace(k_params=kp_t, aspect=asp_t)
    lm.edges_padded = SimpleNamespace(params=E)
    lm.pad_masks = SimpleNamespace(params=pad)
    lm.sampled_depth = SimpleNamespace(depth=Z, min_depth=1e-3)
    lm.images_hw = SimpleNamespace(
        params=torch.tensor([hw] * N, dtype=torch.int32, device=device)
    )
    lm.dt_fields = SimpleNamespace(params=torch.zeros((N, 1, *hw), device=device))
    names = [f"img_{i}.png" for i in range(N)]
    lm.image_id_map = {n: i for i, n in enumerate(names)}
    lm.images = {
        n: ({} if d is None else {"depth": d.to(device)})
        for n, d in zip(names, depths, strict=True)
    }
    cam1 = min(1, kp_t.shape[0] - 1)
    lm._rows = build_rows(
        torch.tensor([[0, 1, 0, cam1]], device=device), N, kp_t.shape[0], device
    )
    return lm


def _base_params(lm, tx1=0.0, alpha=0.0, c=None, k1=None, k2=None, a=None):
    """Identity-rotation camera state with optional translation and intrinsics."""
    dev = lm.device
    N, P = lm.pad_masks.params.shape
    C = lm.intrinsics.k_params.shape[0]
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev).repeat(N, 1)
    t = torch.zeros((N, 3), device=dev)
    t[1, 0] = tx1
    al = torch.as_tensor(alpha, dtype=torch.float32, device=dev)
    if al.ndim == 0:
        al = al.repeat(C)
    params = {"q": q, "t": t, "alpha": al}
    if c is not None:
        params["c"] = torch.as_tensor(c, dtype=torch.float32, device=dev)
    if k1 is not None:
        params["k1"] = torch.as_tensor(k1, dtype=torch.float32, device=dev)
    if k2 is not None:
        params["k2"] = torch.as_tensor(k2, dtype=torch.float32, device=dev)
    params["a"] = (
        torch.zeros((N, P), device=dev)
        if a is None
        else torch.as_tensor(a, dtype=torch.float32, device=dev)
    )
    return params


def _synthetic_scene(occluder=True, max_edges=64):
    """Small 3-view synthetic scene (with occluder or tilted wall depth)."""
    H, W, f = 64, 64, 55.0
    z_bg, step_x = (10.0, 0.4) if occluder else (6.0, 0.35)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    K = torch.tensor([[f, 0.0, W / 2], [0.0, f, H / 2], [0.0, 0.0, 1.0]])
    entries = {}
    for i in range(3):
        tx = -step_x * i
        img = torch.full((3, H, W), 0.2)
        bg_x = xx - int(round(tx * f / z_bg))
        img[:, ((bg_x // 8) + (yy // 8)) % 2 == 0] = 0.85
        if occluder:
            depth = torch.full((H, W), z_bg)
            occ = (xx >= 10 + i * 3) & (xx < 28 + i * 3) & (yy >= 16) & (yy < 48)
            depth[occ] = 4.0
            img[:, occ] = 0.5
        else:
            depth = (z_bg / (1.0 + 0.08 + 0.04 * (xx / W - 0.5))).float()
        pose = torch.eye(4)
        pose[0, 3] = tx
        entries[f"v{i}.png"] = {
            "image": img, "depth": depth, "pose": pose, "intrinsic": K,
        }  # fmt: skip
    return EPOLM.from_ff(
        entries, device="cpu", min_points=1, max_edges_points=max_edges,
        warm_start_steps=0, edge_gate=None, edge_boost=None,
    )  # fmt: skip


def _pad_surface(edges, src_z, xy=(48.0, 32.0), z=10.0, n=20):
    """Append ``n`` visible surface points so per-row noise has enough samples."""
    return (
        [e + [list(xy)] * n for e in edges],
        [s + [z] * n for s in src_z],
    )


def test_occluder_and_self_surface():
    """Occluded background drops, visible and self-surface points stay."""
    d0 = torch.full((64, 64), 10.0)
    d1 = torch.full((64, 64), 10.0)
    d1[:, :32] = 5.0  # foreground occluder covering left half of view 1
    # Row 0 (0 -> 1): left-bg (hidden), right-bg (visible), left-front (own surface)
    edges, src_z = _pad_surface(
        [
            [[12.0, 32.0], [48.0, 32.0], [16.0, 20.0], [40.0, 40.0]],
            [[16.0, 32.0], [48.0, 32.0], [16.0, 20.0], [40.0, 40.0]],
        ],
        [[10.0, 10.0, 5.0, 10.0], [5.0, 10.0, 5.0, 10.0]],
    )
    lm = _make_lm([d0, d1], edges, src_z)
    params = _base_params(lm)
    drops = []
    w = visible_edges(lm, params, drops)
    assert w.dtype == torch.uint8 and w.shape == (2, 24)
    # 0 -> 1: edge 0 hidden by d1=5; edges 1, 2 (self surface), 3.. visible
    assert w[0, :4].tolist() == [0, 1, 1, 1] and (w[0, 4:] == 1).all()
    # 1 -> 0: all points <= d0=10, nothing hidden
    assert (w[1] == 1).all()
    assert drops == [pytest.approx(1.0 / 48.0)]
    # Slanted plane seen in both views: surface points never hide themselves
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    slanted = 6.0 + 0.05 * xx + 0.03 * yy
    pts = [[15.0 + i, 20.0 + i] for i in range(24)]
    z_pts = [[float(slanted[int(y), int(x)]) for x, y in pts]] * 2
    lm_s = _make_lm([slanted, slanted], [pts, pts], z_pts)
    assert (visible_edges(lm_s, _base_params(lm_s)) == 1).all()


def test_noisy_plane_keeps_points():
    """A noisy plane never hides its own points, whatever the depth noise."""
    gx, gy = torch.meshgrid(
        torch.linspace(8.0, 55.0, 16), torch.linspace(8.0, 55.0, 16), indexing="ij"
    )
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)
    xi, yi = pts[:, 0].round().long(), pts[:, 1].round().long()
    for sigma in (0.01, 0.05, 0.15):
        gen = torch.Generator().manual_seed(int(sigma * 1000))
        d0 = 10.0 * torch.exp(torch.randn((64, 64), generator=gen) * sigma)
        d1 = 10.0 * torch.exp(torch.randn((64, 64), generator=gen) * sigma)
        lm = _make_lm(
            [d0, d1], torch.stack([pts, pts]), torch.stack([d0[yi, xi], d1[yi, xi]])
        )
        assert (visible_edges(lm, _base_params(lm)) == 1).all()


def test_thin_box_adapts_to_noise():
    """A thin 3D box's back side is hidden at low noise and kept at high noise."""
    gx, gy = torch.meshgrid(
        torch.linspace(8.0, 55.0, 16), torch.linspace(8.0, 55.0, 16), indexing="ij"
    )
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)
    xi, yi = pts[:, 0].round().long(), pts[:, 1].round().long()
    box = (pts[:, 0] >= 18) & (pts[:, 0] <= 45) & (pts[:, 1] >= 18) & (pts[:, 1] <= 45)
    wall = (pts[:, 0] <= 14.0) | (pts[:, 0] >= 49.0)
    yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    base_d = torch.where((xx >= 16) & (xx <= 47) & (yy >= 16) & (yy <= 47), 10.0, 10.2)
    for sigma, expect_hide in ((0.003, True), (0.04, False)):
        gen = torch.Generator().manual_seed(42)
        d0 = base_d * torch.exp(torch.randn((64, 64), generator=gen) * sigma)
        d1 = base_d * torch.exp(torch.randn((64, 64), generator=gen) * sigma)
        lm = _make_lm(
            [d0, d1], torch.stack([pts, pts]), torch.stack([d0[yi, xi], d1[yi, xi]])
        )
        p = _base_params(lm)
        p["q"][1] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        p["t"][1] = torch.tensor([0.0, 0.0, 20.4])
        w0 = visible_edges(lm, p)[0]
        assert (w0[wall] == 1).all()
        assert (
            (w0[box] == 0).float().mean().item() > 0.9
            if expect_hide
            else (w0[box] == 1).all()
        )


def test_missing_depth_hides_nothing():
    """Absent, NaN, or zero target depth hides no edges."""
    d0 = torch.full((64, 64), 10.0)
    edges = [[[16.0, 32.0], [48.0, 32.0]]] * 2
    src_z = [[10.0, 10.0]] * 2
    for bad in (None, torch.full((64, 64), float("nan")), torch.zeros((64, 64))):
        lm = _make_lm([d0, bad], edges, src_z)
        drops = []
        w = visible_edges(lm, _base_params(lm), drops)
        assert (w[0] == 1).all()
        assert drops == [0.0]


def test_learned_depth_applied():
    """Learned per-pixel affine ``a`` scales target depth."""
    d0 = torch.full((64, 64), 10.0)
    d1 = torch.full((64, 64), 5.0)
    probes = [[16.0, 32.0], [32.0, 32.0], [48.0, 32.0]]
    edges, src_z = _pad_surface(
        [probes, probes], [[10.0, 10.0, 10.0]] * 2, xy=(16.0, 20.0), z=5.0
    )
    lm = _make_lm([d0, d1], edges, src_z)
    # Without learned depth, view 1's d=5 hides the three view 0 probes at z=10
    assert (visible_edges(lm, _base_params(lm))[0, :3] == 0).all()
    # Learned a_1 = 1.0 doubles target depth (5 -> 10): probes become visible
    a_up = torch.zeros((2, 23))
    a_up[1] = 1.0
    assert (visible_edges(lm, _base_params(lm, a=a_up))[0, :3] == 1).all()
    # Spatial gradient on view 1: x=16 stays near 5 (hides), x=48 -> ~12 (visible)
    xs = lm.edges_padded.params[1, :, 0]
    a_grad = torch.zeros((2, 23))
    a_grad[1] = torch.expm1(((xs - 16.0) / 32.0) * torch.log(torch.tensor(2.4)))
    w_grad = visible_edges(lm, _base_params(lm, a=a_grad))
    assert w_grad[0, 0].item() == 0 and w_grad[0, 2].item() == 1
    # Reverse: raw d1=10, learned a_1 = -0.5 halves target depth -> hides z=10
    lm2 = _make_lm([torch.full((64, 64), 5.0), d0.clone()], edges, src_z)
    a_dn = torch.zeros((2, 23))
    a_dn[1] = -0.5
    assert (visible_edges(lm2, _base_params(lm2, a=a_dn))[0, :3] == 0).all()


def test_camera_model_and_level_rows():
    """Free focal, shifted centre, non-square pixels, radial terms and level rows."""
    d0, d1 = torch.full((64, 64), 10.0), torch.full((64, 64), 10.0)
    d1[:, :32] = 4.0  # left half occluded, right half visible
    pts = torch.stack(
        [torch.linspace(12.0, 52.0, 48), torch.linspace(14.0, 50.0, 48)], -1
    )
    lm = _make_lm(
        [d0, d1], [pts.tolist(), pts.tolist()], [[10.0] * 48, [10.0] * 48],
        k_params=[[50.0, 30.0, 30.0], [55.0, 34.0, 28.0]], aspect=[1.0, 1.25],
    )  # fmt: skip
    params = _base_params(
        lm, tx1=0.5, alpha=[0.1, -0.15], c=[[31.0, 32.0], [29.0, 33.0]],
        k1=[0.08, -0.12], k2=[-0.02, 0.04],
    )  # fmt: skip
    w, R = visible_edges(lm, params), quat_to_rotmat(params["q"])
    g = _reproject_rows(
        pts[None], torch.full((1, 48), 10.0), torch.zeros((1, 48)), torch.zeros((1, 1)),
        torch.tensor([[50.0, 31.0, 32.0]]), params["alpha"][0:1],
        torch.tensor([[55.0, 29.0, 33.0]]), params["alpha"][1:2],
        R[0:1], params["t"][0:1], R[1:2], params["t"][1:2], 1e-3,
        params["k1"][0:1], params["k1"][1:2], params["k2"][0:1], params["k2"][1:2],
        lm.intrinsics.aspect[0:1], lm.intrinsics.aspect[1:2],
    )  # fmt: skip
    u, v = g["u"][0], g["v"][0]
    ok = g["valid"][0] & (u >= 0) & (u < 64) & (v >= 0) & (v < 64)
    # 5x5 max pool shifts the x=32 edge 2 px left (columns <= 29 stay 4.0)
    expected = (~(ok & (u.round() <= 29))).to(torch.uint8)
    assert (w[0] == 0).any() and (w[0] == 1).any() and torch.equal(w[0], expected)
    # Level rows (dt_idx >= N, lvl = 1) still test against the base depth map
    lm._rows["lvl"] = torch.tensor([1, 0], dtype=torch.int32)
    lm._rows["dt_idx"] = torch.tensor([2, 0], dtype=torch.int64)
    lm._rows["hw_t"] = torch.tensor([[32, 32], [64, 64]], dtype=torch.int32)
    assert torch.equal(visible_edges(lm, params), w)


def test_wrong_pose_pair_hides_nothing_while_good_pair_hides_occluder():
    """A misaligned pair hides nothing even beside several clean pairs."""
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    d0 = 10.0 + 0.08 * (xx - 31.5)
    d1 = d0.clone()
    d1[:, :28] = 5.0  # real occluder on the left of view 1
    gx, gy = torch.meshgrid(
        torch.linspace(10.0, 54.0, 12), torch.linspace(12.0, 52.0, 12), indexing="ij"
    )
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1)
    z0 = d0[pts[:, 1].round().long(), pts[:, 0].round().long()]
    # Views 0, 1, 2 form a well-aligned group; view 3 has a 15 deg roll error
    depths = [d0, d1, d0.clone(), d0.clone()]
    lm = _make_lm(depths, pts[None].repeat(4, 1, 1), z0[None].repeat(4, 1))
    pairs = torch.tensor([[0, 1, 0, 0], [0, 2, 0, 0], [1, 2, 0, 0], [0, 3, 0, 0]])
    lm._rows = build_rows(pairs, 4, 1, torch.device("cpu"))
    p = _base_params(lm)
    ang = torch.tensor(15.0 * 3.14159265 / 180.0)
    p["q"][3] = torch.tensor([torch.cos(ang / 2), 0.0, 0.0, torch.sin(ang / 2)])
    w = visible_edges(lm, p)
    src, tgt = lm._rows["src"], lm._rows["tgt"]
    r01 = int(((src == 0) & (tgt == 1)).nonzero().item())
    r03 = int(((src == 0) & (tgt == 3)).nonzero().item())
    r30 = int(((src == 3) & (tgt == 0)).nonzero().item())
    left, right = pts[:, 0] <= 25.0, pts[:, 0] >= 31.0
    assert (w[r01, left] == 0).all() and (w[r01, right] == 1).all()
    assert (w[r03] == 1).all() and (w[r30] == 1).all()


def test_sparse_negative_row_hides_nothing():
    """A row with too few non-positive depth errors hides nothing."""
    d0 = torch.full((64, 64), 10.0)
    d1 = torch.full((64, 64), 5.0)
    d1[:, 40:] = 10.0
    edges = [[[16.0, 32.0]] * 30 + [[48.0, 32.0]] * 10] * 2
    src_z = [[10.0] * 40] * 2
    lm = _make_lm([d0, d1], edges, src_z)
    assert (visible_edges(lm, _base_params(lm))[0] == 1).all()


def test_off_bit_for_bit_and_on_lifecycle(monkeypatch):
    """Off is bit-for-bit identical; on logs hidden shares and cleans up."""
    cfg = SolverConfig(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        max_num_iterations=3,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        photometric=False,
    )
    lm = _synthetic_scene()
    init = {k: v.clone() for k, v in lm.lm_params.items()}
    c_off = lm(cfg.replace(visible_only=False))
    out_off = {k: v.clone() for k, v in lm.lm_params.items()}
    assert "hidden" not in lm.last_stage_info

    lm.lm_params = {k: v.clone() for k, v in init.items()}
    monkeypatch.setattr(
        epo_lm, "visible_edges", lambda *a, **k: pytest.fail("called when off")
    )
    c_ref = lm(cfg)
    assert c_off == c_ref
    for k in out_off:
        assert torch.equal(out_off[k], lm.lm_params[k])

    monkeypatch.undo()
    lm.lm_params = {k: v.clone() for k, v in init.items()}
    lm(cfg.replace(visible_only=True))
    hidden = lm.last_stage_info.get("hidden")
    assert isinstance(hidden, list) and len(hidden) == 2
    assert all(0.0 <= h <= 1.0 for h in hidden) and any(h > 0.0 for h in hidden)
    assert lm._vis is None and lm._vis_pw is None

    # Second forward() with visible_only=False stays bit-for-bit identical to off.
    lm.lm_params = {k: v.clone() for k, v in init.items()}
    assert lm(cfg.replace(visible_only=False)) == c_off
    for k in out_off:
        assert torch.equal(out_off[k], lm.lm_params[k])

    # Exception inside a stage cleans up _vis, _vis_pw and _last_h.
    lm.lm_params = {k: v.clone() for k, v in init.items()}

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(lm, "_jacobian", boom)
    with pytest.raises(RuntimeError, match="boom"):
        lm(cfg.replace(visible_only=True, carry_depth=True))
    assert lm._vis is None and lm._vis_pw is None and lm._last_h is None


def test_query_depth_false_ignores_query_depth():
    """With ``query_depth=False``, non-fixed target depths hide nothing."""
    d0, d1 = torch.full((64, 64), 10.0), torch.full((64, 64), 10.0)
    d1[:, :32] = 4.0
    edges, src_z = _pad_surface([[[16.0, 32.0]]] * 2, [[10.0]] * 2)
    lm = _make_lm([d0, d1], edges, src_z)
    assert visible_edges(lm, _base_params(lm))[0, 0].item() == 0
    lm.query_depth = False
    lm.fixed_mask = torch.tensor([True, False])
    assert (visible_edges(lm, _base_params(lm))[0] == 1).all()


def test_no_weights_in_feature_stage():
    """Visibility weights stay absent in the feature stage."""
    d0, d1 = torch.full((64, 64), 10.0), torch.full((64, 64), 10.0)
    d1[:, :32] = 4.0
    edges, src_z = _pad_surface([[[16.0, 32.0]]] * 2, [[10.0]] * 2)
    lm = _make_lm([d0, d1], edges, src_z)
    lm._vis, lm._vis_pw = [], torch.ones((2, 21), dtype=torch.uint8)
    lm._fstage = {"pad": torch.zeros_like(lm.pad_masks.params)}
    assert "pw" not in lm._geo()
    # End-to-end forward with a stub feature stage sees no visibility weights
    seen = []
    lm2 = _synthetic_scene()

    class _WithFeat(EPOLM):
        def _feature_stage(self, p, cfg, cl, st, step, it, auc, o):
            seen.append((self._vis, self._vis_pw, "pw" in self._geo()))
            return p, step, 0.0

    lm2.__class__ = _WithFeat
    lm2(
        SolverConfig(
            clamp_max=(10.0,),
            schedule="pose",
            max_num_iterations=1,
            fine_edges=None,
            mutual_check=None,
            oriented=None,
            tangent=None,
            anneal=0,
            restart_last=0,
            photometric=False,
            visible_only=True,
        ),
        feature_stage=True,
    )
    assert seen == [(None, None, False)] and len(lm2.last_stage_info["hidden"]) == 1


@pytest.mark.parametrize("photometric", [False, True])
def test_refit_depth_applies_visibility_weights(monkeypatch, photometric):
    """``_refit_depth`` applies visibility weights with or without ``photometric``."""
    lm, seen, in_refit = _synthetic_scene(), [], [False]
    orig_refit, orig_eval = lm._refit_depth, lm._evaluate

    def spy_refit(*a, **k):
        in_refit[0] = True
        try:
            return orig_refit(*a, **k)
        finally:
            in_refit[0] = False

    def spy_eval(*a, **k):
        if in_refit[0]:
            pw = lm._geo().get("pw")
            seen.append((pw is not None, 0 if pw is None else int((pw == 0).sum())))
        return orig_eval(*a, **k)

    monkeypatch.setattr(lm, "_refit_depth", spy_refit)
    monkeypatch.setattr(lm, "_evaluate", spy_eval)
    lm(
        SolverConfig(
            clamp_max=(10.0, 3.0),
            schedule="depth_last",
            max_num_iterations=3,
            fine_edges=None,
            mutual_check=None,
            oriented=None,
            tangent={"stages": "anneal", "source": True} if photometric else None,
            depth_field="affine",
            anneal=2,
            restart_last=0,
            photometric=photometric,
            visible_only=True,
        )
    )
    assert seen and all(has and zeros > 0 for has, zeros in seen)
    assert lm._vis_pw is None


def test_triton_prime_key_tracks_vis_pw(monkeypatch):
    """``_triton_prime_key`` tracks ``_vis_pw`` and untimed priming exposes it."""
    d0 = torch.full((64, 64), 10.0)
    lm = _make_lm([d0, d0], [[[16.0, 32.0], [48.0, 32.0]]] * 2, [[10.0, 10.0]] * 2)
    params = _base_params(lm)
    lm._triton_rows = lambda: True
    lm._sync = lambda: None
    lm._depth_free = True
    lm._on = lm._site = lm._fstage = lm._ph = lm._pw = lm._vis_pw = None
    k_none = lm._triton_prime_key(params)
    k_flag = lm._triton_prime_key(params, vis_pw=True)
    lm._vis_pw = torch.ones((2, 2), dtype=torch.uint8)
    k_vis = lm._triton_prime_key(params)
    assert k_flag == k_vis and k_vis != k_none
    lm._vis_pw = None
    lm._site = torch.zeros((2, 64, 64, 3))
    lm._ph = torch.zeros((2, 2))
    lm._pw = torch.ones((2, 2), dtype=torch.float32)
    assert lm._triton_prime_key(params) != k_vis
    lm._site = lm._ph = lm._pw = None

    primed_bak = set(epo_lm._TRITON_PRIMED)
    try:
        epo_lm._TRITON_PRIMED.clear()
        seen_pw = []
        lm._vis = []
        lm._on_primed = False
        lm._on_untimed = 0.0
        lm._evaluate = lambda *a, **k: seen_pw.append(
            None if lm._vis_pw is None else (tuple(lm._vis_pw.shape), lm._vis_pw.dtype)
        )
        lm._prime_oriented(params, {})
        assert seen_pw == [((2, 2), torch.uint8)] * 3
        assert lm._vis_pw is None and k_vis in epo_lm._TRITON_PRIMED
        # Second call with same key is skipped.
        lm._prime_oriented(params, {})
        assert len(seen_pw) == 3
    finally:
        epo_lm._TRITON_PRIMED.clear()
        epo_lm._TRITON_PRIMED.update(primed_bak)


def _all_bad(h_tt, *_a, **_k):
    return torch.ones(h_tt.shape[0], device=h_tt.device, dtype=torch.uint8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("path", ["direct", "depth_only", "dt_tgt", "dt_fallback"])
def test_torch_triton_row_terms_agree(monkeypatch, path):
    """With ``geo['pw']`` from ``visible_edges``, torch and Triton agree on CUDA."""
    from test_lm_triton import _cuda_problem

    from epo.lm_helpers import system as lms
    from epo.triton_dev.lm_helpers.system import blocks as tblocks

    if path in ("dt_tgt", "dt_fallback"):
        monkeypatch.setattr(lms, "_DT_TGT_MIN_TARGET_BYTES", 0)
    if path == "dt_fallback":
        monkeypatch.setattr(tblocks, "_adjoint_bad_rows", _all_bad)
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        base, geo, rows, num_pairs = _cuda_problem(seed=17)
        M, P = rows["src"].shape[0], geo["pad"].shape[1]
        pw_u8 = (torch.arange(M * P, device="cuda").view(M, P) % 3 != 0).to(torch.uint8)
        n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
        d_only = path == "depth_only"
        kw = dict(clamp_max=10.0, huber_delta=1.0, min_depth=1e-3, need_jac=True)
        tkw = {**kw, "depth_only": d_only}
        for pw in (pw_u8, pw_u8.float() * 0.5):
            g_pw = {**geo, "pw": pw}
            c0, H0, g0, l0 = lm_system(
                base, g_pw, rows, n_c, num_pairs, backend="torch", **kw
            )
            c1, H1, g1, l1 = lm_system(
                base, g_pw, rows, n_c, num_pairs, backend="triton", **tkw
            )
            assert abs(float(c1 - c0)) < 1e-5 * max(abs(float(c0)), 1.0)
            for k in ("h", "g") if d_only else ("h", "g", "V"):
                tol = 1e-4 * l0[k].abs().max().clamp(min=1e-6)
                assert (l1[k] - l0[k]).abs().max() < tol
            if not d_only:
                assert (H1 - H0).abs().max() < 1e-4 * H0.abs().max()
                assert (g1 - g0).abs().max() < 1e-4 * g0.abs().max()
    finally:
        torch.set_float32_matmul_precision(prev)
