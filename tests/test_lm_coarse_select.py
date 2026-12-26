"""Automatic smooth coarse subspace and oriented-field setup (``EPOLM._run_coarse``).

Verifies that:
1. ``EPOLM.forward`` and ``SolverConfig`` expose no smooth-subspace knob.
2. With ``schedule="depth_last"`` and strictly more than 4 free cameras, coarse
   stage 0 automatically uses the smooth pose subspace, coarse stage 1 does not,
   and the last stage builds its oriented fields and bins once.
3. With ``<= 4`` free cameras (including via ``fixed_images``, ``dropped_images``,
   ``fixed_poses``, or single-query localization) or a non-``depth_last``
   schedule, coarse stage 0 leaves ``_smooth_Q`` off.
4. ``_oriented_setup`` builds oriented fields and bins for ``prefix=""`` and
   ``prefix="fine_"``, respects ``from="fine"``, attaches tele-level fields,
   and primes oriented kernels outside the timing.
"""

from __future__ import annotations

import dataclasses
import inspect
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo import epolm as epo_lm
from epo.epolm import _FIX_FIRST_POSE, EPOLM, SolverConfig
from epo.lm_helpers import build_rows, rotmat_to_quat
from epo.losses.dt_loss import compute_distance_field

HW, FOCAL, DEPTH, BASE = (64, 64), 50.0, 10.0, 2.0
YS = torch.arange(12.0, 52.0)
N_PAD = 2
ON_CFG = {"bins": 8, "polarity": True, "tol": 2.0}


def _vertical_step_image(cols_signs, hw=HW):
    """``(3, H, W)`` synthetic image with vertical step edges and edge map."""
    H, W = hw
    img = torch.full((H, W), 0.5)
    emap = torch.zeros((H, W), dtype=torch.bool)
    for col, sign in cols_signs:
        c = int(round(col))
        img[:, max(0, c - 4) : c] = 0.0 if sign > 0 else 1.0
        img[:, c : min(W, c + 4)] = 1.0 if sign > 0 else 0.0
        emap[int(YS[0]) : min(H, int(YS[-1]) + 1), c] = True
    return img.expand(3, H, W).contiguous(), emap


def _pack_edges(spec, dev):
    """Build padded edges, pad masks, images, edge maps, DTs and depth maps."""
    ims, emaps, raw, dts, maps = [], [], [], [], []
    for cols_signs in spec:
        im, em = _vertical_step_image(cols_signs)
        ims.append(im)
        emaps.append(em)
        pts = [torch.stack([torch.full_like(YS, c), YS], -1) for c, _ in cols_signs]
        raw.append(torch.cat(pts))
        dts.append(compute_distance_field(em.float(), device=dev))
        maps.append(torch.full(HW, DEPTH))
    max_e = max(e.shape[0] for e in raw) + N_PAD
    E = torch.zeros(len(spec), max_e, 2)
    pad = torch.zeros(len(spec), max_e, dtype=torch.bool)
    for i, e in enumerate(raw):
        E[i, : e.shape[0]], pad[i, : e.shape[0]] = e, True
    return E, pad, ims, emaps, torch.stack(dts)[:, None], maps


def _build_lm(spec, oriented_cfg=None):
    """Minimal ``EPOLM`` for ``_oriented_setup`` unit tests."""
    dev = torch.device("cpu")
    E, pad, ims, emaps, dts, maps = _pack_edges(spec, dev)
    lm = object.__new__(EPOLM)
    lm.device, lm.dtype = dev, torch.float32
    lm.num_images, lm.num_pairs, lm.n_params = len(spec), 1, 6 * len(spec) + 5
    ns = SimpleNamespace
    lm.intrinsics = ns(
        k_params=torch.tensor([[FOCAL, 31.5, 31.5]]), aspect=torch.ones(1)
    )
    lm.edges_padded, lm.pad_masks = ns(params=E), ns(params=pad)
    lm.sampled_depth = ns(depth=torch.full(E.shape[:2], DEPTH), min_depth=1e-3)
    lm.images_hw = ns(params=torch.tensor([HW] * len(spec), dtype=torch.int32))
    lm.dt_fields = ns(params=dts)
    lm.edge_extractor = ns(canny=ns(sigma=(1.0, 1.0), kernel_size=(5, 5)))
    names = ["b.jpg", "a.jpg"]
    lm.image_id_map = {n: i for i, n in enumerate(names)}
    lm.images = {
        names[i]: {
            "image": ims[i], "edges_map": emaps[i], "edges_padded": E[i],
            "depth": maps[i],
        }
        for i in range(len(spec))
    }  # fmt: skip
    lm._rows = build_rows(torch.tensor([[0, 1, 0, 0]]), 2, 1, dev)
    lm._on_cfg, lm._on = oriented_cfg, None
    lm._on_primed, lm._on_untimed = True, 0.0
    lm._prior_on, lm._pp_prior, lm.rx_info = False, None, {}
    return lm


def _params(tx1, n_edges):
    """Two-camera state: camera 0 at origin, camera 1 shifted along x."""
    R = torch.eye(3).expand(2, 3, 3).clone()
    return {
        "q": rotmat_to_quat(R),
        "t": torch.tensor([[0.0, 0.0, 0.0], [tx1, 0.0, 0.0]]),
        "alpha": torch.zeros(1),
        "k1": torch.zeros(1),
        "a": torch.zeros(2, n_edges),
    }


_SYNTHETIC_OFFSETS = (
    (0.0, 0.0),
    (-0.15, 0.0),
    (-0.10, -0.12),
    (0.12, -0.08),
    (-0.05, 0.14),
    (0.14, 0.10),
)
_BASE_CFG = SolverConfig(
    clamp_max=(25.0, 10.0, 3.0),
    schedule="depth_last",
    oriented=ON_CFG,
    fine_edges=None,
    mutual_check=True,
    tangent=None,
    photometric=False,
    anneal=0,
    restart_last=0,
    max_num_iterations=2,
    max_coarse_iterations=4,
    max_total_iterations=10,
)


def _synthetic_scene(n_views=5):
    """Small synthetic scene on CPU (3..6 views) for end-to-end ``forward`` checks."""
    if not (3 <= n_views <= len(_SYNTHETIC_OFFSETS)):
        raise ValueError(f"n_views must be in 3..{len(_SYNTHETIC_OFFSETS)}")
    h, w, f = 64, 64, 80.0
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    K = torch.tensor([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
    entries = {}
    for i, (tx, ty) in enumerate(_SYNTHETIC_OFFSETS[:n_views]):
        img = torch.full((3, h, w), 0.15)
        bx = xx - int(round(tx * f / 6.0))
        by = yy - int(round(ty * f / 6.0))
        img[:, ((bx // 8) + (by // 8)) % 2 == 0] = 0.8
        pose = torch.eye(4)
        pose[0, 3], pose[1, 3] = tx, ty
        entries[f"v{i}.png"] = {
            "image": img,
            "depth": torch.full((h, w), 6.0),
            "pose": pose,
            "intrinsic": K,
        }
    return EPOLM.from_ff(
        entries,
        device="cpu",
        backend="torch",
        fuse_reduction=False,
        use_amp=False,
        warm_start_steps=0,
        min_points=1,
        max_edges_points=256,
        edge_gate=None,
        edge_boost=None,
    )


def _attach_tele_level(lm):
    """Attach one level-1 slot (slot 2, 32x32) and a matching level row to ``lm``."""
    im_lvl, em_lvl = _vertical_step_image(((10.0, 1),), hw=(32, 32))
    dt_lvl = compute_distance_field(em_lvl.float(), device=lm.device)
    dt_pad = F.pad(dt_lvl[None], (0, 32, 0, 32), mode="replicate")[0]
    lm._lvl_dt = dt_pad[None, None]
    lm._lvl_src = [(im_lvl[None], em_lvl.float())]
    rows = build_rows(
        torch.tensor([[0, 1, 0, 0]]), 2, 1, lm.device,
        extra=torch.tensor([[0, 1, 0, 0, 0]]),
    )  # fmt: skip
    tag, tgt = rows["row_tag"], rows["tgt"]
    lvl = torch.where(tag >= 0, torch.ones_like(tgt), torch.zeros_like(tgt))
    dt_idx = torch.where(tag >= 0, torch.full_like(tgt, 2), tgt)
    hw_t = lm.images_hw.params[tgt].clone()
    hw_t[tag >= 0] = torch.tensor([32, 32], dtype=hw_t.dtype)
    rows.update(lvl=lvl, dt_idx=dt_idx, hw_t=hw_t)
    lm._rows, lm.num_pairs = rows, 2


def _spy_oriented_calls(monkeypatch):
    """Count calls to ``oriented_fields``, ``transported_bins`` and levels."""
    calls = {"fields": 0, "bins": 0, "lvl": 0}
    for key, attr in (
        ("fields", "oriented_fields"),
        ("bins", "transported_bins"),
        ("lvl", "oriented_level_fields"),
    ):
        orig = getattr(epo_lm, attr)

        def make(k, fn):
            def wrapped(*args, **kwargs):
                calls[k] += 1
                return fn(*args, **kwargs)

            return wrapped

        monkeypatch.setattr(epo_lm, attr, make(key, orig))
    return calls


def _record_stages(lm, monkeypatch):
    """Spy on ``_run_stage`` and record ``(clamp, stage, has_smooth, has_on)``."""
    seen, orig_stage = [], lm._run_stage

    def spy_stage(params, clamp, stage, step, iters, auc, **o):
        seen.append((clamp, stage, lm._smooth_Q is not None, lm._on is not None))
        return orig_stage(params, clamp, stage, step, iters, auc, **o)

    monkeypatch.setattr(lm, "_run_stage", spy_stage)
    return seen


def test_smooth_subspace_removed_from_public_api():
    """``EPOLM.forward`` and ``SolverConfig`` expose no smooth-subspace knob."""
    params = inspect.signature(EPOLM.forward).parameters
    fields = {f.name for f in dataclasses.fields(SolverConfig)}
    assert not any("smooth" in name for name in params)
    assert not any("smooth" in name for name in fields)
    assert _FIX_FIRST_POSE is True


def test_five_free_views_enables_smooth_and_builds_oriented_fields(monkeypatch):
    """5 free views enable smooth stage 0 and oriented fields."""
    lm = _synthetic_scene(5)
    calls = _spy_oriented_calls(monkeypatch)
    seen = _record_stages(lm, monkeypatch)
    lm.forward(_BASE_CFG)
    assert seen == [
        (25.0, 0, True, False),
        (10.0, 1, False, False),
        (3.0, 2, False, True),
    ]
    assert calls == {"fields": 1, "bins": 1, "lvl": 0}
    assert "t_oriented" in lm.rx_info and "on_moved_frac" in lm.rx_info
    assert lm._on is None and lm._smooth_Q is None
    assert lm.completed_iterations == len(lm.lm_log)


@pytest.mark.parametrize(
    ("n_views", "fixed", "dropped", "expect_smooth"),
    [
        (3, None, None, False),
        (4, None, None, False),
        (5, ["v0.png"], None, False),
        (5, None, ["v0.png"], False),
        (6, ["v0.png"], ["v1.png"], False),
        (6, ["v0.png"], None, True),
        (6, None, ["v0.png"], True),
    ],
)
def test_smooth_subspace_free_camera_boundary(
    monkeypatch, n_views, fixed, dropped, expect_smooth
):
    """Coarse stage 0 enables smooth subspace iff strictly more than 4 views are free."""
    lm = _synthetic_scene(n_views)
    seen = _record_stages(lm, monkeypatch)
    lm.forward(_BASE_CFG, fixed_images=fixed, dropped_images=dropped)
    assert seen == [
        (25.0, 0, expect_smooth, False),
        (10.0, 1, False, False),
        (3.0, 2, False, True),
    ]
    assert lm._smooth_Q is None


@pytest.mark.parametrize(
    ("schedule", "fixed_poses"),
    [("pose", False), ("joint", True)],
)
def test_smooth_subspace_off_for_non_depth_last_and_fixed_poses(
    monkeypatch, schedule, fixed_poses
):
    """Non-``depth_last`` schedules and ``fixed_poses=True`` keep ``_smooth_Q`` off."""
    lm = _synthetic_scene(5)
    seen = _record_stages(lm, monkeypatch)
    lm.forward(_BASE_CFG.replace(schedule=schedule), fixed_poses=fixed_poses)
    assert seen == [
        (25.0, 0, False, False),
        (10.0, 1, False, False),
        (3.0, 2, False, True),
    ]
    assert lm._smooth_Q is None


def test_localize_single_query_keeps_smooth_off(monkeypatch):
    """Single-query ``EPOLM.localize`` (1 free of 5) passes no smooth knob or basis."""
    lm, loc_calls = _synthetic_scene(5), []
    raw = {"q": lm.lm_params["q"].clone(), "t": lm.lm_params["t"].clone()}
    orig_forward = lm.forward
    seen = _record_stages(lm, monkeypatch)

    def spy_forward(config=None, **kw):
        loc_calls.append((config, kw))
        return orig_forward(config, **kw)

    monkeypatch.setattr(lm, "forward", spy_forward)
    lm.localize(
        ["v4.png"],
        raw=raw,
        config={"max_num_iterations": 2, "restart_last": 0},
    )
    params = inspect.signature(EPOLM.forward).parameters
    assert len(loc_calls) == 1
    loc_cfg, loc_kw = loc_calls[0]
    assert isinstance(loc_cfg, SolverConfig)
    assert not any("smooth" in k for k in loc_kw)
    assert set(loc_kw) <= set(params)
    assert seen == [(10.0, 0, False, False), (3.0, 1, False, False)]
    assert lm._smooth_Q is None


def test_reloc_solve_query_omits_smooth_option(monkeypatch):
    """``epo.reloc.solve.solve_query`` passes SolverConfig presets and valid kwargs."""
    import numpy as np

    from epo.reloc import solve as reloc_solve

    reloc_calls = []

    class _CallableEpo(SimpleNamespace):
        def __call__(self, config=None, **kw):
            reloc_calls.append((config, kw))

    epo = _CallableEpo(
        viewgraph=[("0/000", "0/001")],
        lm_params={"t": torch.zeros(3, 3)},
        reanchor_queries=lambda *a, **k: None,
        add_queries=lambda queries, **k: {queries[0]: 2},
    )
    monkeypatch.setattr(
        reloc_solve,
        "ransac_gauge",
        lambda pred, known, floor_m: ((1.0, np.eye(3), np.zeros(3)), np.ones(2, bool)),
    )
    monkeypatch.setattr(reloc_solve, "to_world", lambda pred, sim: pred)
    monkeypatch.setattr(
        reloc_solve, "_build", lambda *a: (epo, ["0/000", "0/001"], "0/002")
    )
    monkeypatch.setattr(reloc_solve, "_write_poses", lambda *a: None)
    monkeypatch.setattr(reloc_solve, "_read_pose", lambda *a: np.zeros((3, 4)))
    res = reloc_solve.solve_query(
        {}, np.zeros((3, 3, 4)), np.zeros((2, 4, 4)), np.ones(3) * 50.0, device="cpu"
    )
    params = inspect.signature(EPOLM.forward).parameters
    assert res.refined is True and len(reloc_calls) == 2
    assert reloc_calls[0][0] == SolverConfig.reloc_map()
    assert reloc_calls[1][0] == SolverConfig.reloc_query()
    assert all(not any("smooth" in k for k in kw) for _, kw in reloc_calls)
    assert all(set(kw) <= set(params) for _, kw in reloc_calls)


def test_oriented_setup_builds_for_last_fine_and_respects_from_fine(monkeypatch):
    """``_oriented_setup`` builds fields/bins once per stage and skips ``from='fine'``."""
    spec = (((30.0, 1),), ((20.0, 1),))
    opts = {"huber_delta": 0.5, "chunk_rows": 64}
    calls = _spy_oriented_calls(monkeypatch)

    lm = _build_lm(spec, oriented_cfg=ON_CFG)
    p = _params(-BASE + 0.05, lm.edges_padded.params.shape[1])
    lm._oriented_setup(p, 3.0, opts, prefix="")
    assert calls == {"fields": 1, "bins": 1, "lvl": 0}
    assert lm._on is not None and "t_oriented" in lm.rx_info
    assert "on_moved_frac" in lm.rx_info

    lm._oriented_setup(p, 3.0, opts, prefix="fine_")
    assert calls == {"fields": 2, "bins": 2, "lvl": 0}
    assert "fine_t_oriented" in lm.rx_info

    lm_ff = _build_lm(spec, oriented_cfg={**ON_CFG, "from": "fine"})
    lm_ff._oriented_setup(p, 3.0, opts, prefix="")
    assert calls == {"fields": 2, "bins": 2, "lvl": 0} and lm_ff._on is None


def test_oriented_setup_tele_levels_and_untimed_priming(monkeypatch):
    """Tele level fields attach cleanly and kernel priming stays untimed."""
    spec = (((30.0, 1),), ((20.0, 1),))
    opts = {"huber_delta": 0.5, "chunk_rows": 64}
    calls = _spy_oriented_calls(monkeypatch)

    lm = _build_lm(spec, oriented_cfg=ON_CFG)
    _attach_tele_level(lm)
    p = _params(-BASE + 0.05, lm.edges_padded.params.shape[1])
    lm._on_primed = False
    eval_calls = []
    orig_eval = lm._evaluate

    def spy_eval(params, need_jac, **kw):
        eval_calls.append((need_jac, kw.get("landmarks", True)))
        return orig_eval(params, need_jac, **kw)

    lm._evaluate = spy_eval
    lm._oriented_setup(p, 3.0, opts, prefix="")
    assert calls == {"fields": 1, "bins": 1, "lvl": 1}
    assert lm._on["fields"].shape[0] == 3 * ON_CFG["bins"]
    assert lm._on["bins"].shape[0] == 3
    assert lm._on_primed and lm._on_untimed > 0
    assert eval_calls == [(True, True), (False, True), (True, False)]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
