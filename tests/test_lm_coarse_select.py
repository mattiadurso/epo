"""Coarse-start selection (``EPOLM._run_coarse`` / ``_select_start``).

Verifies that multi-start selection:
1. Scores every start on one common edge set (the union of the hard mutual
   check's survivors across starts), removing the bias toward a start that
   drops more edges (including all-dropped images scoring 0) while still
   dropping edges that fail every start.
2. Uses distinct per-start oriented bins in both the mutual check and the cost
   when the last stage uses oriented fields, leaves coarse stages isotropic,
   and caches the built fields/bins for ``_oriented_setup`` (including
   ``magnified_attach`` level-field extension and already-attached reuse).
3. Stays isotropic for ``oriented=None`` / ``from="fine"``, does nothing for a
   single start, primes oriented kernels outside timing, restores state on
   error, and matches between Triton and torch backends on CUDA.
"""

from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo import epolm as epo_lm
from epo.epolm import EPOLM
from epo.lm_helpers import build_rows, rotmat_to_quat
from epo.losses.dt_loss import compute_distance_field

HW, FOCAL, DEPTH, BASE = (64, 64), 50.0, 10.0, 2.0  # shift f b / Z = 10 px
YS = torch.arange(12.0, 52.0)
N_PAD = 2
KW = {"clamp_max": 3.0, "huber_delta": 0.5, "chunk_rows": 64}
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
        ims.append(im.to(dev))
        emaps.append(em.to(dev))
        pts = [torch.stack([torch.full_like(YS, c), YS], -1) for c, _ in cols_signs]
        raw.append(torch.cat(pts).to(dev))
        dts.append(compute_distance_field(em.float(), device=dev))
        maps.append(torch.full(HW, DEPTH, device=dev))
    max_e = max(e.shape[0] for e in raw) + N_PAD
    E = torch.zeros(len(spec), max_e, 2, device=dev)
    pad = torch.zeros(len(spec), max_e, dtype=torch.bool, device=dev)
    for i, e in enumerate(raw):
        E[i, : e.shape[0]], pad[i, : e.shape[0]] = e, True
    return E, pad, ims, emaps, torch.stack(dts)[:, None], maps


def _build_lm(spec, device="cpu", oriented_cfg=None):
    """Minimal ``EPOLM`` for real ``_select_start`` / ``_oriented_setup`` runs."""
    dev = torch.device(device)
    E, pad, ims, emaps, dts, maps = _pack_edges(spec, dev)
    lm = object.__new__(EPOLM)
    lm.device, lm.dtype = dev, torch.float32
    lm.num_images, lm.num_pairs, lm.n_params = len(spec), 1, 6 * len(spec) + 5
    lm.lm_backend = "triton" if dev.type == "cuda" else "torch"
    lm.lm_compiled, lm.depth_mode = False, "pixel"
    ns = SimpleNamespace
    lm.intrinsics = ns(
        k_params=torch.tensor([[FOCAL, 31.5, 31.5]], device=dev),
        aspect=torch.ones(1, device=dev),
    )
    lm.edges_padded, lm.pad_masks = ns(params=E), ns(params=pad)
    lm.sampled_depth = ns(
        depth=torch.full(E.shape[:2], DEPTH, device=dev), min_depth=1e-3
    )
    lm.images_hw = ns(
        params=torch.tensor([HW] * len(spec), dtype=torch.int32, device=dev)
    )
    lm.dt_fields = ns(params=dts)
    lm.edge_extractor = ns(canny=ns(sigma=(1.0, 1.0), kernel_size=(5, 5)))
    # Reversed alphabetical mapping (b.jpg -> 0, a.jpg -> 1) tests image-name indexing.
    names = ["b.jpg", "a.jpg"]
    lm.image_id_map = {n: i for i, n in enumerate(names)}
    lm.images = {
        names[i]: {
            "image": ims[i], "edges_map": emaps[i], "edges_padded": E[i],
            "depth": maps[i],
        }
        for i in range(len(spec))
    }  # fmt: skip
    lm._rows = build_rows(torch.tensor([[0, 1, 0, 0]], device=dev), 2, 1, dev)
    lm._on_cfg, lm._on, lm._on_cache = oriented_cfg, None, None
    lm._on_primed, lm._on_untimed = True, 0.0
    lm._prior_on, lm._pp_prior, lm.rx_info = False, None, {}
    return lm


def _params(tx1, n_edges, device="cpu", roll_deg=0.0):
    """Two-camera state: camera 0 at origin, camera 1 shifted/rolled."""
    dev = torch.device(device)
    th = math.radians(roll_deg)
    c, s = math.cos(th), math.sin(th)
    R1 = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev)
    R = torch.stack([torch.eye(3, device=dev), R1])
    return {
        "q": rotmat_to_quat(R),
        "t": torch.tensor([[0.0, 0.0, 0.0], [tx1, 0.0, 0.0]], device=dev),
        "alpha": torch.zeros(1, device=dev),
        "k1": torch.zeros(1, device=dev),
        "a": torch.zeros(2, n_edges, device=dev),
    }


def _attach_tele_level(lm):
    """Attach one level-1 slot (slot 2, 32x32) and a matching level row to ``lm``."""
    dev = lm.device
    im_lvl, em_lvl = _vertical_step_image(((10.0, 1),), hw=(32, 32))
    im_lvl, em_lvl = im_lvl.to(dev), em_lvl.to(dev)
    dt_lvl = compute_distance_field(em_lvl.float(), device=dev)
    dt_pad = F.pad(dt_lvl[None], (0, 32, 0, 32), mode="replicate")[0]
    lm._lvl_dt = dt_pad[None, None]
    lm._lvl_src = [(im_lvl[None], em_lvl.float())]
    rows = build_rows(
        torch.tensor([[0, 1, 0, 0]], device=dev), 2, 1, dev,
        extra=torch.tensor([[0, 1, 0, 0, 0]], device=dev),
    )  # fmt: skip
    tag, tgt = rows["row_tag"], rows["tgt"]
    lvl = torch.where(tag >= 0, torch.ones_like(tgt), torch.zeros_like(tgt))
    dt_idx = torch.where(tag >= 0, torch.full_like(tgt, 2), tgt)
    hw_t = lm.images_hw.params[tgt].clone()
    hw_t[tag >= 0] = torch.tensor([32, 32], dtype=hw_t.dtype, device=dev)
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


def test_common_edge_set_blocks_drop_all_zero_bias():
    """A start that drops every edge via a bad pose cannot beat a good start."""
    # Image 0 col 30 <-> image 1 col 20 at true shift -BASE (10 px);
    # image 0 col 50 and image 1 col 45 are unmatched clutter in both starts.
    lm = _build_lm((((30.0, 1), (50.0, 1)), ((20.0, 1), (45.0, 1))))
    n_e = lm.edges_padded.params.shape[1]
    pad_orig = lm.pad_masks.params.clone()
    p_bad = _params(-BASE - 1.4, n_e)  # shift -17 px: drops all valid edges
    p_good = _params(-BASE + 0.08, n_e)  # 0.4 px off true match

    # Confirm the old per-start rule would pick p_bad (0.0 < good_cost).
    drop_bad = lm._mutual_mask(p_bad, {})
    assert torch.equal(drop_bad, pad_orig)
    lm.pad_masks.params &= ~drop_bad
    old_bad_cost = float(lm._evaluate(p_bad, False, **KW)[0])
    lm.pad_masks.params.copy_(pad_orig)
    lm.pad_masks.params &= ~lm._mutual_mask(p_good, {})
    old_good_cost = float(lm._evaluate(p_good, False, **KW)[0])
    lm.pad_masks.params.copy_(pad_orig)
    assert old_bad_cost == 0.0 < old_good_cost

    seen_masks = []
    orig_eval = lm._evaluate

    def spy_eval(p, need_jac, **kw):
        seen_masks.append(lm.pad_masks.params.clone())
        return orig_eval(p, need_jac, **kw)

    lm._evaluate = spy_eval
    winner = lm._select_start([p_bad, p_good], KW, mutual=True)
    assert winner is p_good
    assert torch.equal(lm.pad_masks.params, pad_orig)
    assert len(seen_masks) == 2 and torch.equal(seen_masks[0], seen_masks[1])
    kept_i0 = lm.edges_padded.params[0, seen_masks[0][0], 0]
    kept_i1 = lm.edges_padded.params[1, seen_masks[0][1], 0]
    assert bool((kept_i0 == 30.0).all()) and kept_i0.numel() == YS.numel()
    assert bool((kept_i1 == 20.0).all()) and kept_i1.numel() == YS.numel()


def test_oriented_selection_switches_per_start_bins_in_mutual_and_cost():
    """Distinct per-start bins reach both ``_mutual_mask`` and ``_evaluate``,
    rejecting a 180-deg rolled false match that beats the true start under the
    isotropic field (even with ``mutual=True``)."""
    # All edges are +1 steps: 180-deg roll flips the transported normal to -1,
    # landing img 0 col 30 exactly on img 1 col 42 (isotropic residual 0,
    # mutual-consistent isotropically, but opposite polarity on oriented fields).
    spec = (((30.0, 1),), ((20.0, 1), (42.0, 1)))
    lm_iso = _build_lm(spec, oriented_cfg=None)
    n_e = lm_iso.edges_padded.params.shape[1]
    p_wrong = _params(+1.8, n_e, roll_deg=180.0)
    p_right = _params(-BASE + 0.08, n_e)
    assert lm_iso._select_start([p_wrong, p_right], KW, mutual=True) is p_wrong

    lm_on = _build_lm(spec, oriented_cfg=ON_CFG)
    m_bins, e_bins = [], []
    orig_mutual, orig_eval = lm_on._mutual_mask, lm_on._evaluate

    def spy_mutual(p, opts, soft=False):
        m_bins.append(lm_on._geo()["dt_bins"].clone())
        return orig_mutual(p, opts, soft=soft)

    def spy_eval(p, need_jac, **kw):
        e_bins.append(lm_on._geo()["dt_bins"].clone())
        return orig_eval(p, need_jac, **kw)

    lm_on._mutual_mask, lm_on._evaluate = spy_mutual, spy_eval
    winner = lm_on._select_start([p_wrong, p_right], KW, mutual=True)
    assert winner is p_right and len(m_bins) == 2 and len(e_bins) == 2
    assert not torch.equal(m_bins[0], m_bins[1])
    assert torch.equal(m_bins[0], e_bins[0]) and torch.equal(m_bins[1], e_bins[1])
    assert lm_on._on is None and lm_on._on_cache["params"] is p_right


def test_run_coarse_keeps_coarse_stages_isotropic_and_skips_single_start():
    """All coarse starts run with ``_on is None``; single start skips selection."""
    lm = _build_lm((((30.0, 1),), ((20.0, 1),)), oriented_cfg=ON_CFG)
    n_e = lm.edges_padded.params.shape[1]
    p0 = _params(-BASE, n_e)
    on_during = []

    def fake_start(params, clamps, smooth, step, caps, auc, opts):
        on_during.append(lm._on)
        return _params(-BASE + (0.05 if smooth else 1.5), n_e), step + 1, 0.0

    lm._coarse_start = fake_start
    lm._prior_ref = None
    opts = {"schedule": "depth_last", "huber_delta": 0.5, "chunk_rows": 64}
    caps = (5, 5, 20)
    _, step, _ = lm._run_coarse(p0, (10.0, 3.0), (False,), caps, None, opts, True)
    assert step == 1 and lm._on is None and lm._on_cache is None

    on_during.clear()
    best, step, _ = lm._run_coarse(
        p0, (10.0, 3.0), (False, True), caps, None, opts, True
    )
    assert step == 2 and on_during == [None, None]
    assert lm._on is None and lm._on_cache is not None
    assert float(best["t"][1, 0]) == pytest.approx(-BASE + 0.05)


def test_oriented_setup_reuses_cache_on_last_and_rebuilds_on_fine(monkeypatch):
    """``_oriented_setup`` reuses cached fields/bins on the last stage and
    rebuilds from scratch on ``prefix='fine_'``."""
    spec = (((30.0, 1),), ((20.0, 1),))
    opts = {"huber_delta": 0.5, "chunk_rows": 64}
    lm = _build_lm(spec, oriented_cfg=ON_CFG)
    n_e = lm.edges_padded.params.shape[1]
    p0, p1 = _params(-BASE + 0.8, n_e), _params(-BASE + 0.05, n_e)
    winner = lm._select_start([p0, p1], KW, mutual=True)
    cached_fields, cached_bins = lm._on_cache["fields"], lm._on_cache["bins"]

    calls = _spy_oriented_calls(monkeypatch)
    lm._oriented_setup(winner, 3.0, opts, prefix="")
    assert calls == {"fields": 0, "bins": 0, "lvl": 0}
    assert lm._on["fields"] is cached_fields and lm._on["bins"] is cached_bins
    assert lm._on_cache is None and "on_moved_frac" in lm.rx_info

    lm_fine = _build_lm(spec, oriented_cfg=ON_CFG)
    w_fine = lm_fine._select_start([p0, p1], KW, mutual=True)
    calls.update(fields=0, bins=0, lvl=0)
    lm_fine._oriented_setup(w_fine, 3.0, opts, prefix="fine_")
    assert calls == {"fields": 1, "bins": 1, "lvl": 0}


def test_oriented_setup_extends_tele_levels_and_reuses_when_attached(monkeypatch):
    """Tele rigs: extending level fields + rebinning after ``magnified_attach``
    and direct reuse when already attached both match building from scratch."""
    spec = (((30.0, 1),), ((20.0, 1),))
    opts = {"huber_delta": 0.5, "chunk_rows": 64}
    lm_tele = _build_lm(spec, oriented_cfg=ON_CFG)
    n_e = lm_tele.edges_padded.params.shape[1]
    p0, p1 = _params(-BASE + 0.8, n_e), _params(-BASE + 0.05, n_e)
    w_tele = lm_tele._select_start([p0, p1], KW, mutual=True)

    calls = _spy_oriented_calls(monkeypatch)
    _attach_tele_level(lm_tele)
    lm_tele._oriented_setup(w_tele, 3.0, opts, prefix="")
    assert calls == {"fields": 0, "bins": 1, "lvl": 1}
    assert lm_tele._on["fields"].shape[0] == 3 * ON_CFG["bins"]
    assert lm_tele._on["bins"].shape[0] == 3

    lm_ref = _build_lm(spec, oriented_cfg=ON_CFG)
    _attach_tele_level(lm_ref)
    lm_ref._oriented_setup(w_tele, 3.0, opts, prefix="")
    assert torch.allclose(lm_tele._on["fields"], lm_ref._on["fields"], atol=1e-5)
    assert torch.equal(lm_tele._on["bins"], lm_ref._on["bins"])
    c_tele = float(lm_tele._evaluate(w_tele, False, **KW)[0])
    c_ref = float(lm_ref._evaluate(w_tele, False, **KW)[0])
    assert c_tele == pytest.approx(c_ref, abs=1e-5)

    # Already attached before _select_start (e.g. second forward call): 0 extra work.
    lm_att = _build_lm(spec, oriented_cfg=ON_CFG)
    _attach_tele_level(lm_att)
    w_att = lm_att._select_start([p0, p1], KW, mutual=True)
    calls.update(fields=0, bins=0, lvl=0)
    lm_att._oriented_setup(w_att, 3.0, opts, prefix="")
    assert calls == {"fields": 0, "bins": 0, "lvl": 0}
    assert lm_att._on["fields"].shape[0] == 3 * ON_CFG["bins"]
    assert float(lm_att._evaluate(w_att, False, **KW)[0]) == pytest.approx(
        c_ref, abs=1e-5
    )


def test_from_fine_priming_and_error_cleanup():
    """``from="fine"`` stays isotropic; priming is untimed; errors restore state."""
    spec = (((30.0, 1),), ((20.0, 1), (42.0, 1)))
    lm_ff = _build_lm(spec, oriented_cfg={**ON_CFG, "from": "fine"})
    n_e = lm_ff.edges_padded.params.shape[1]
    p_wrong = _params(+1.8, n_e, roll_deg=180.0)
    p_right = _params(-BASE + 0.08, n_e)
    assert lm_ff._select_start([p_wrong, p_right], KW, mutual=True) is p_wrong
    assert lm_ff._on_cache is None

    lm_p = _build_lm(spec, oriented_cfg=ON_CFG)
    lm_p._on_primed = False
    eval_calls = []
    orig_eval = lm_p._evaluate

    def spy_eval(p, need_jac, **kw):
        eval_calls.append((need_jac, kw.get("landmarks", True)))
        return orig_eval(p, need_jac, **kw)

    lm_p._evaluate = spy_eval
    winner = lm_p._select_start([p_wrong, p_right], KW, mutual=None)
    assert winner is p_right and lm_p._on_primed and lm_p._on_untimed > 0
    assert eval_calls == [
        (True, True), (False, True), (True, False), (False, True), (False, True),
    ]  # fmt: skip

    pad_orig = lm_p.pad_masks.params.clone()
    lm_p._on_cache = None
    lm_p._evaluate = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        lm_p._select_start([p_wrong, p_right], KW, mutual=True)
    assert torch.equal(lm_p.pad_masks.params, pad_orig)
    assert lm_p._on is None and lm_p._on_cache is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
def test_oriented_select_start_triton_matches_torch():
    """CUDA: Triton and torch backends pick the same start and reuse fields."""
    spec = (((30.0, 1), (50.0, 1)), ((20.0, 1), (42.0, 1), (45.0, 1)))
    lm_t = _build_lm(spec, device="cuda", oriented_cfg=ON_CFG)
    lm_r = _build_lm(spec, device="cuda", oriented_cfg=ON_CFG)
    lm_r.lm_backend = "torch"
    n_e = lm_t.edges_padded.params.shape[1]
    cands = [
        _params(+1.8, n_e, "cuda", roll_deg=180.0),
        _params(-BASE + 0.08, n_e, "cuda"),
    ]
    w_t = lm_t._select_start(cands, KW, mutual=True)
    w_r = lm_r._select_start(cands, KW, mutual=True)
    assert w_t is cands[1] and w_r is cands[1]
    assert torch.equal(lm_t._on_cache["fields"], lm_r._on_cache["fields"])
    assert torch.equal(lm_t._on_cache["bins"], lm_r._on_cache["bins"])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
