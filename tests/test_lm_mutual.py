"""The mutual nearest-edge check of ``forward(mutual_check=...)``, on CPU.

A two-camera scene with a pure sideways baseline over a fronto-parallel
plane: every edge moves by ``f b / Z`` px between the images, so an edge with
a counterpart in the other image maps back onto itself, and one without
returns onto another edge. Distance fields are written out analytically for
vertical lines, so the step to the nearest edge is exact.
"""

import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

from epo.epolm import EPOLM
from epo.lm_helpers import build_rows, rotmat_to_quat
from epo.lm_helpers.mutual import mutual_drop, vote

HW, FOCAL, DEPTH, BASE = (64, 64), 50.0, 10.0, 2.0  # shift f b / Z = 10 px
LINES = ((20.0, 30.0), (10.0, 45.0))  # image 0: 20 <-> 10 in image 1
YS = torch.arange(10.0, 51.0)
N_PAD = 2  # padding entries per image


def test_vote_drops_at_half_of_the_valid_rows():
    """Half the rows or more fail: dropped; fewer, no row, or padding: kept."""
    fail = torch.tensor([[1.0, 2.0, 1.0, 0.0, 3.0]])
    tot = torch.tensor([[2.0, 3.0, 3.0, 0.0, 3.0]])
    pad = torch.tensor([[True, True, True, True, False]])
    assert vote(fail, tot, pad).tolist() == [[True, True, False, False, False]]


def _scene():
    """``(params, geo, rows, depth_maps)`` of the two-image scene."""
    edges, dts = [], []
    x = torch.arange(float(HW[1]))
    for cols in LINES:
        pts = [torch.stack([torch.full_like(YS, c), YS], -1) for c in cols]
        edges.append(torch.cat(pts + [torch.zeros(N_PAD, 2)]))
        dist = torch.stack([(x - c).abs() for c in cols]).amin(0)
        dts.append(dist.expand(HW))
    E = torch.stack(edges)
    pad = torch.ones(E.shape[:2], dtype=torch.bool)
    pad[:, -N_PAD:] = False
    geo = {
        "k_params": torch.tensor([[FOCAL, (HW[1] - 1) / 2, (HW[0] - 1) / 2]]),
        "edges": E, "depth": torch.full(E.shape[:2], DEPTH), "pad": pad,
        "hw": torch.tensor([HW, HW], dtype=torch.int32),
        "dt_fields": torch.stack(dts)[:, None],
    }  # fmt: skip
    # Camera 1's centre is BASE to the right of camera 0's.
    params = {
        "q": rotmat_to_quat(torch.eye(3).repeat(2, 1, 1)),
        "t": torch.tensor([[0.0, 0.0, 0.0], [-BASE, 0.0, 0.0]]),
        "alpha": torch.zeros(1), "k1": torch.zeros(1),
        "a": torch.zeros(E.shape[:2]),
    }  # fmt: skip
    rows = build_rows(torch.tensor([[0, 1, 0, 0]]), 2, 1, torch.device("cpu"))
    maps = [torch.full(HW, DEPTH), torch.full(HW, DEPTH)]
    return params, geo, rows, maps


def _line_mask(img, col):
    """``(P,)`` bool: the valid edges of image ``img`` on column ``col``."""
    _, geo, _, _ = _scene()
    return geo["pad"][img] & (geo["edges"][img, :, 0] == col)


def test_unmatched_edges_are_dropped():
    """Edges with a counterpart stay; each image's unmatched line goes."""
    params, geo, rows, maps = _scene()
    drop = mutual_drop(params, geo, rows, maps, 1e-3)
    assert torch.equal(drop[0], _line_mask(0, 30.0))
    assert torch.equal(drop[1], _line_mask(1, 45.0))


def test_invalid_target_depth_fails_the_check():
    """A return point lifted from invalid depth counts against the edge."""
    params, geo, rows, maps = _scene()
    maps[1][:, 10] = float("nan")  # under image 0's matched line in image 1
    drop = mutual_drop(params, geo, rows, maps, 1e-3)
    assert torch.equal(drop[0], geo["pad"][0])


def test_threshold_grows_with_the_baseline():
    """``kpar`` scales the allowed return distance by ``f b / z`` (10 px here)."""
    params, geo, rows, maps = _scene()
    # Unmatched lines miss by 10 / 25 px: 1 + 1.1 * 10 = 12 px spares 10 only.
    drop = mutual_drop(params, geo, rows, maps, 1e-3, kpar=1.1)
    assert not bool(drop[0].any())
    assert torch.equal(drop[1], _line_mask(1, 45.0))


def _lm(geo, rows, maps):
    """A bare ``EPOLM`` holding just what ``_mutual_check`` / ``_release`` read."""
    lm = object.__new__(EPOLM)
    lm.intrinsics = SimpleNamespace(k_params=geo["k_params"], aspect=torch.ones(1))
    lm.edges_padded = SimpleNamespace(params=geo["edges"])
    lm.sampled_depth = SimpleNamespace(depth=geo["depth"], min_depth=1e-3)
    lm.pad_masks = SimpleNamespace(params=geo["pad"])
    lm.images_hw = SimpleNamespace(params=geo["hw"])
    lm.dt_fields = SimpleNamespace(params=geo["dt_fields"])
    lm.image_id_map = {"b.jpg": 1, "a.jpg": 0}
    lm.images = {"a.jpg": {"depth": maps[0]}, "b.jpg": {"depth": maps[1]}}
    lm._rows = rows
    lm._last_drop = None
    return lm


def test_mutual_check_drops_in_place():
    """``EPOLM._mutual_check`` edits the pad mask the kernels read, for good."""
    params, geo, rows, maps = _scene()
    lm = _lm(geo, rows, maps)
    pad = lm.pad_masks.params
    n_valid = int(pad.sum())
    frac = lm._mutual_check(params, {})
    assert lm.pad_masks.params is pad
    assert frac == (n_valid - int(pad.sum())) / n_valid == 0.5
    assert not bool((pad[0] & _line_mask(0, 30.0)).any())


def test_release_undoes_the_check_and_keeps_the_median_depth():
    """``EPOLM._release``: the dropped edges count again, ``a`` is per-image medians."""
    params, geo, rows, maps = _scene()
    lm = _lm(geo, rows, maps)
    pad = lm.pad_masks.params
    full = pad.clone()
    params["a"] = torch.linspace(-0.2, 0.3, pad.numel()).reshape(pad.shape)
    lm._mutual_check(params, {})
    kept = pad.clone()
    out = lm._release(params)
    assert lm.pad_masks.params is pad and torch.equal(pad, full)
    for i in range(pad.shape[0]):
        med = params["a"][i][kept[i]].median()
        assert torch.equal(out["a"][i], torch.full_like(out["a"][i], float(med)))
    assert lm._last_drop is None and out["q"] is params["q"]


def _aspect_scene():
    """Two cameras with ``f_y = f aspect`` (0.8 and 1.2) and a vertical baseline.

    Horizontal lines; image 0's row 26 is image 1's row 11 only with each
    camera's own ``f_y`` (``v_1 = c + 1.5 (v_0 - c) - f 1.2 b / Z``);
    rows 50 and 58 have no counterpart. With square pixels, or the two
    aspects swapped, the matched rows miss each other by 5 px or more.
    """
    asp, rows_px, c = (0.8, 1.2), ((26.0, 50.0), (11.0, 58.0)), 32.0
    xs, y = torch.arange(10.0, 51.0), torch.arange(float(HW[0]))
    edges, dts = [], []
    for r in rows_px:
        pts = [torch.stack([xs, torch.full_like(xs, v)], -1) for v in r]
        edges.append(torch.cat(pts + [torch.zeros(N_PAD, 2)]))
        dist = torch.stack([(y - v).abs() for v in r]).amin(0)
        dts.append(dist[:, None].expand(HW))
    E = torch.stack(edges)
    pad = torch.ones(E.shape[:2], dtype=torch.bool)
    pad[:, -N_PAD:] = False
    geo = {
        "k_params": torch.tensor([[FOCAL, c, c], [FOCAL, c, c]]),
        "aspect": torch.tensor(asp), "edges": E,
        "depth": torch.full(E.shape[:2], DEPTH), "pad": pad,
        "hw": torch.tensor([HW, HW], dtype=torch.int32),
        "dt_fields": torch.stack(dts)[:, None],
    }  # fmt: skip
    # Camera 1's centre is BASE below camera 0's (image y points down).
    params = {
        "q": rotmat_to_quat(torch.eye(3).repeat(2, 1, 1)),
        "t": torch.tensor([[0.0, 0.0, 0.0], [0.0, -BASE, 0.0]]),
        "alpha": torch.zeros(2), "k1": torch.zeros(2),
        "a": torch.zeros(E.shape[:2]),
    }  # fmt: skip
    rows = build_rows(torch.tensor([[0, 1, 0, 1]]), 2, 2, torch.device("cpu"))
    maps = [torch.full(HW, DEPTH), torch.full(HW, DEPTH)]
    return params, geo, rows, maps


def test_check_uses_each_cameras_aspect():
    """Both trips use each camera's own ``f_y``: matched rows stay, the others
    go; without the aspects the matched rows go too."""
    params, geo, rows, maps = _aspect_scene()
    square = {k: v for k, v in geo.items() if k != "aspect"}
    drop = mutual_drop(params, geo, rows, maps, 1e-3)
    drop_sq = mutual_drop(params, square, rows, maps, 1e-3)
    for img, (kept, dropped) in enumerate(((26.0, 50.0), (11.0, 58.0))):
        row = geo["edges"][img, :, 1]
        assert not bool(drop[img][row == kept].any()), img
        assert bool(drop[img][geo["pad"][img] & (row == dropped)].all()), img
        assert bool(drop_sq[img][row == kept].all()), img


def _stage_shell(events):
    """An ``EPOLM`` whose check and stage only log what they see."""
    lm = object.__new__(EPOLM)
    lm._rows, lm.last_stage_info = {}, {}
    lm._geo = lambda: None
    lm.sampled_depth = SimpleNamespace(min_depth=1e-3)

    def check(params, opts):
        events.append(("check", opts))
        return 0.25

    def run_stage(params, clamp, stage, step, iters, auc, **o):
        events.append(("stage", clamp, stage))
        return params, step + iters, 0.0

    def compact(params):
        events.append(("compact",))
        return params

    lm._mutual_check, lm._run_stage = check, run_stage
    lm._compact_edges = compact
    return lm


def test_last_stage_checks_only_when_asked():
    """No option: the plain stage; ``True``: the defaults; a dict passes
    through. The edges are compacted after every check."""
    events = []
    lm = _stage_shell(events)
    out = lm._last_stage("p", 5, 10, None, {}, (3.0, 2, None))
    assert out == ("p", 15, 0.0)
    assert events == [("stage", 3.0, 2)] and lm.last_stage_info == {}
    events.clear()
    lm._last_stage("p", 5, 10, None, {}, (3.0, 2, True), prefix="fine_")
    lm._last_stage("p", 5, 10, None, {}, (3.0, 2, {"tau0": 2.0}))
    assert [e[1] for e in events if e[0] == "check"] == [{}, {"tau0": 2.0}]
    assert [e[0] for e in events] == ["check", "compact", "stage"] * 2
    info = {"fine_mutual_drop_frac": 0.25, "mutual_drop_frac": 0.25}
    assert lm.last_stage_info == info


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
