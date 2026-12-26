"""2D feature-structure-tensor corners for :meth:`EPOLM._feature_stage`.

Canny edges are predominantly rank-1 in 8-channel feature space
(``lambda_min(G_F) / lambda_max(G_F) < 0.05`` on 35-63 % of edges), which leaves
only one constraint per view along the edge normal and lets featuremetric BA
slide along flat directions. Replacing the weakest rank-1 Canny edges in-place
with spatially balanced ``lambda_min(G_F)`` 2D corners (computed on the
already-extracted dense feature maps, filtered away from depth discontinuities
and low-confidence pixels, and initialized with a local smooth depth-ratio field
anchored to the refined edge depths) keeps ``P`` and all Triton kernel shapes
unchanged while adding full 2D constraints per view.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType

import torch
import torch.nn.functional as F

from epo.triton_dev.dispatch import dispatch, kernel

structure_lmin_triton = kernel(
    "epo.triton_dev.lm_helpers.feature_corners", "structure_lmin_triton"
)

FEATURE_CORNERS_DEFAULTS = MappingProxyType(
    {
        "frac": 0.55,
        "grid": 16,
        "nms_px": 4.0,
        "depth_rng": 0.10,
    }
)
# Matches EPO's edge-extraction confidence floor (epo.py:2409) when
# use_depth_confidence=True.
_DEFAULT_CONF_THRESHOLD = 0.2


def parse_feature_corners(raw):
    """Validate and normalise ``feature_stage['corners']``."""
    if raw is None or raw is False:
        return None
    if raw is True:
        cfg = dict(FEATURE_CORNERS_DEFAULTS)
    elif isinstance(raw, Mapping):
        unknown = set(raw) - set(FEATURE_CORNERS_DEFAULTS)
        if unknown:
            raise ValueError(
                f"unknown feature_stage['corners'] keys: {sorted(unknown)}"
            )
        cfg = {**FEATURE_CORNERS_DEFAULTS, **raw}
    else:
        raise ValueError(
            f"feature_stage['corners'] must be None, bool, or mapping, got {raw!r}"
        )
    frac = float(cfg["frac"])
    grid = int(cfg["grid"])
    nms_px = float(cfg["nms_px"])
    depth_rng = float(cfg["depth_rng"])
    if isinstance(cfg["frac"], bool) or not (
        math.isfinite(frac) and 0.0 <= frac <= 1.0
    ):
        raise ValueError(
            f"feature_stage['corners']['frac'] must be in [0, 1], got {cfg['frac']!r}"
        )
    if isinstance(cfg["grid"], bool) or grid < 1:
        raise ValueError(
            f"feature_stage['corners']['grid'] must be >= 1, got {cfg['grid']!r}"
        )
    if isinstance(cfg["nms_px"], bool) or not (math.isfinite(nms_px) and nms_px > 0.0):
        raise ValueError(
            "feature_stage['corners']['nms_px'] must be positive finite, "
            f"got {cfg['nms_px']!r}"
        )
    if isinstance(cfg["depth_rng"], bool) or not (
        math.isfinite(depth_rng) and depth_rng > 0.0
    ):
        raise ValueError(
            "feature_stage['corners']['depth_rng'] must be positive finite, "
            f"got {cfg['depth_rng']!r}"
        )
    if frac == 0.0:
        return None
    return {"frac": frac, "grid": grid, "nms_px": nms_px, "depth_rng": depth_rng}


def _grid_rank_select(xw, yw, scores, wi_w, hi_w, grid_n, keep_cap):
    """Deterministic round-robin rank selection across a ``grid_n x grid_n`` grid."""
    if scores.numel() == 0:
        return torch.empty(0, device=scores.device, dtype=torch.long)
    tx = (xw * (grid_n / max(wi_w, 1))).long().clamp(0, grid_n - 1)
    ty = (yw * (grid_n / max(hi_w, 1))).long().clamp(0, grid_n - 1)
    tile_id = ty * grid_n + tx
    sc_norm = scores / (scores.max().clamp(min=1e-12) * 1.0001)
    idx_by_tile = torch.argsort(
        tile_id.double() + (1.0 - sc_norm.double()), stable=True
    )
    t_sorted = tile_id[idx_by_tile]
    counts = torch.bincount(t_sorted, minlength=grid_n * grid_n)
    starts = torch.cumsum(counts, 0) - counts
    pos_in_tile = (
        torch.arange(t_sorted.numel(), device=scores.device) - starts[t_sorted]
    )
    bal_key = pos_in_tile.double() + (1.0 - sc_norm[idx_by_tile].double())
    return idx_by_tile[torch.argsort(bal_key, stable=True)][:keep_cap]


def _crop_working_map(m, hi_w, wi_w):
    """Strip bottom/right batch padding from a per-image dense map (depth/conf)."""
    if m.ndim == 3:
        m = m.squeeze(0)
    if m.shape[0] >= hi_w and m.shape[1] >= wi_w:
        return m[:hi_w, :wi_w]
    return m


def _structure_lmin_torch(maps_chunk, stride_ds):
    """Torch reference for structure-tensor ``lambda_min(G_F)`` on NHWC maps."""
    f_ch = maps_chunk.permute(0, 3, 1, 2)
    if stride_ds > 1 and f_ch.shape[2] >= stride_ds and f_ch.shape[3] >= stride_ds:
        f_ch = F.avg_pool2d(f_ch, stride_ds, stride=stride_ds)
        eff_ds = stride_ds
    else:
        eff_ds = 1
    f_ch = F.normalize(f_ch.float(), dim=1, eps=1e-6)
    b, _, h, w = f_ch.shape
    g3 = f_ch.new_zeros((b, 3, h, w))
    gx = 0.5 * (f_ch[:, :, :, 2:] - f_ch[:, :, :, :-2]) if w >= 3 else None
    gy = 0.5 * (f_ch[:, :, 2:, :] - f_ch[:, :, :-2, :]) if h >= 3 else None
    if gx is not None:
        g3[:, 0, :, 1:-1] = (gx * gx).sum(1)
    if gy is not None:
        g3[:, 2, 1:-1, :] = (gy * gy).sum(1)
    if gx is not None and gy is not None:
        g3[:, 1, 1:-1, 1:-1] = (gx[:, :, 1:-1, :] * gy[:, :, :, 1:-1]).sum(1)
    del f_ch, gx, gy
    s = F.avg_pool2d(g3, 5, stride=1, padding=2)
    s11, s12, s22 = s[:, 0], s[:, 1], s[:, 2]
    str_tr = s11 + s22
    str_disc = ((s11 - s22) ** 2 + 4.0 * s12 * s12).clamp(min=0.0).sqrt()
    return 0.5 * (str_tr - str_disc).clamp(min=0.0), eff_ds


def _structure_lmin(maps_chunk, stride_ds):
    """Structure-tensor ``lambda_min(G_F)`` (Triton on CUDA power-of-two C)."""
    c = int(maps_chunk.shape[-1])
    ok_tri = c >= 1 and (c & (c - 1)) == 0 and stride_ds in (1, 2)
    return dispatch(
        structure_lmin_triton,
        _structure_lmin_torch,
        maps_chunk,
        stride_ds,
        on=maps_chunk,
        when=ok_tri,
    )


def _peak_conf_ok(entry, hi_w, wi_w, hd, wd, ydg, xdg, conf_thresh, device):
    """Evaluate confidence validity at NMS peaks without a full-map ``norm``."""
    cmap = _crop_working_map(
        entry["confidence"].to(device=device, dtype=torch.float32), hi_w, wi_w
    )
    if cmap.shape != (hd, wd):
        return None
    fin = torch.isfinite(cmap)
    if not bool(fin.any()):
        return torch.zeros(ydg.shape, device=device, dtype=torch.bool)
    fv = cmap[fin]
    c_min, c_max = fv.min(), fv.max()
    cp = cmap[ydg, xdg]
    if float(c_max - c_min) <= 1e-8:
        return torch.isfinite(cp) & (cp > 0)
    return torch.isfinite(cp) & ((cp - c_min) / (c_max - c_min) > conf_thresh)


def _peak_depth_ok(
    entry, hi_w, wi_w, xwg, ywg, min_d, depth_rng, use_conf, conf_thresh, device
):
    """Evaluate 3x3 log-depth range and optional confidence at NMS peaks only."""
    d_raw = _crop_working_map(entry["depth"], hi_w, wi_w)
    hd, wd = int(d_raw.shape[0]), int(d_raw.shape[1])
    xdg = (xwg * (wd / max(wi_w, 1))).round().long().clamp(0, wd - 1)
    ydg = (ywg * (hd / max(hi_w, 1))).round().long().clamp(0, hd - 1)
    offs = torch.tensor([-1, 0, 1], device=d_raw.device, dtype=torch.long)
    oy, ox = offs.repeat_interleave(3)[None, :], offs.repeat(3)[None, :]
    ny = ydg.to(d_raw.device)[:, None] + oy
    nx = xdg.to(d_raw.device)[:, None] + ox
    inb = ((ny >= 0) & (ny < hd) & (nx >= 0) & (nx < wd)).to(device)
    dv = d_raw[ny.clamp(0, hd - 1), nx.clamp(0, wd - 1)].to(
        device=device, dtype=torch.float32
    )
    v_ok = torch.isfinite(dv) & (dv > min_d)
    lz = torch.log(torch.where(v_ok, dv, dv.new_full((), min_d)))
    hi_z = torch.where(inb, lz, lz.new_full((), -float("inf"))).amax(1)
    lo_z = -torch.where(inb, -lz, lz.new_full((), -float("inf"))).amax(1)
    okg = (
        v_ok[:, 4]
        & ((hi_z - lo_z) <= depth_rng)
        & (xwg >= 2.0)
        & (xwg <= wi_w - 3.0)
        & (ywg >= 2.0)
        & (ywg <= hi_w - 3.0)
    )
    if use_conf and entry.get("confidence") is not None:
        cok = _peak_conf_ok(entry, hi_w, wi_w, hd, wd, ydg, xdg, conf_thresh, device)
        if cok is not None:
            okg = okg & cok
    return dv[:, 4], okg


@torch.no_grad()
def swap_feature_corners(epo, params, maps, hw, scale, cfg):
    """Replace weakest rank-1 Canny edges in-place with ``lambda_min(G_F)`` corners.

    Returns ``(new_params, restore_state)`` when active, or ``(params, None)``
    when the scene is ineligible (localization / fixed-map solve, missing dense
    depth maps, or zero-edge canvas). ``restore_state`` must be passed to
    :func:`restore_feature_corners` in a ``finally`` block.
    """
    if cfg is None or "a" not in params:
        return params, None
    # Never mutate fixed-map / localization solves (preserves fixed_images and
    # query_depth=False contracts in epo.reloc.solve and online windows).
    fixed_mask = getattr(epo, "fixed_mask", None)
    if fixed_mask is not None and bool(fixed_mask.any()):
        return params, None
    images = getattr(epo, "images", None)
    id_map = getattr(epo, "image_id_map", None)
    if not images or not id_map:
        return params, None
    N, Hf, Wf, _ = maps.shape
    xy = epo.edges_padded.params
    mask = epo.pad_masks.params
    P_max = xy.shape[1]
    if N == 0 or P_max == 0 or len(id_map) != N:
        return params, None
    inv_map = {idx_i: name for name, idx_i in id_map.items()}
    if len(inv_map) != N or any(
        "depth" not in images.get(inv_map[i], {}) for i in range(N)
    ):
        return params, None

    free_depth = (getattr(epo, "_rows", None) or {}).get("free_depth")
    if free_depth is not None:
        if torch.is_tensor(free_depth):
            free_list = [bool(x) for x in free_depth.detach().cpu().tolist()]
        else:
            free_list = [bool(x) for x in free_depth]
        if not any(free_list):
            return params, None
    else:
        free_list = [True] * N

    device = maps.device
    frac = float(cfg["frac"])
    grid_n = int(cfg["grid"])
    nms_px = float(cfg["nms_px"])
    depth_rng = float(cfg["depth_rng"])
    use_conf = bool(getattr(epo, "use_depth_confidence", False))
    conf_thresh = float(
        getattr(epo, "depth_confidence_threshold", _DEFAULT_CONF_THRESHOLD)
    )
    z_edge = epo.sampled_depth.depth
    a_edge = params["a"]
    hw_w = epo.images_hw.params
    min_d = float(epo.sampled_depth.min_depth)

    # Snapshot originals before any mutation so rollback is atomic.
    orig_xy = xy.detach().clone()
    orig_z = z_edge.detach().clone()
    orig_a = a_edge.detach().clone()

    # Downsample maps by 2x when >1600 px so the 5x5 structure tensor runs at
    # ~960-1600 px (~4x faster and ~4x lower VRAM, preserving full corner acuity).
    stride_ds = 2 if max(Hf, Wf) > 1600 else 1

    # Strictly filter active depth anchors for finiteness & positivity before
    # building the global scale and 64x64 local log-ratio field.
    anchor_ok = (
        mask
        & torch.isfinite(z_edge)
        & (z_edge > min_d)
        & torch.isfinite(a_edge)
        & torch.isfinite(xy[..., 0])
        & torch.isfinite(xy[..., 1])
    )
    z_safe = torch.where(anchor_ok, z_edge, torch.ones_like(z_edge))
    a_safe = torch.where(anchor_ok, a_edge, torch.zeros_like(a_edge))
    t_edge = (z_safe * (1.0 + a_safe)).clamp(min=min_d)
    ratio_e = (t_edge / z_safe).clamp(0.2, 5.0)
    ratio_nan = torch.where(anchor_ok, ratio_e, torch.full_like(ratio_e, float("nan")))
    s_med = torch.nanmedian(ratio_nan, dim=1).values
    s_med = torch.where(torch.isfinite(s_med), s_med, torch.ones_like(s_med))

    gH, gW = 64, 64
    r_e = torch.log((ratio_e / s_med[:, None]).clamp(0.5, 2.0))
    gx_e = (
        (xy[..., 0] * (gW / hw_w[:, 1:2].float().clamp(min=1.0)))
        .long()
        .clamp(0, gW - 1)
    )
    gy_e = (
        (xy[..., 1] * (gH / hw_w[:, 0:1].float().clamp(min=1.0)))
        .long()
        .clamp(0, gH - 1)
    )
    img_id = torch.arange(N, device=device)[:, None].expand(N, P_max)
    flat_all = (img_id * (gH * gW) + gy_e * gW + gx_e)[anchor_ok]
    # Deterministic CPU bincount (avoids CUDA fp32 atomic index_add_ jitter).
    if flat_all.numel() > 0:
        flat_cpu = flat_all.cpu()
        re_cpu = r_e[anchor_ok].double().cpu()
        r_sum = torch.bincount(flat_cpu, weights=re_cpu, minlength=N * gH * gW).to(
            device=device, dtype=torch.float32
        )
        r_cnt = torch.bincount(flat_cpu, minlength=N * gH * gW).to(
            device=device, dtype=torch.float32
        )
    else:
        r_sum = torch.zeros(N * gH * gW, device=device, dtype=torch.float32)
        r_cnt = torch.zeros(N * gH * gW, device=device, dtype=torch.float32)
    r_sum = r_sum.view(N, 1, gH, gW)
    r_cnt = r_cnt.view(N, 1, gH, gW)
    for _ in range(2):
        r_sum = F.avg_pool2d(r_sum, 5, stride=1, padding=2) * 25.0
        r_cnt = F.avg_pool2d(r_cnt, 5, stride=1, padding=2) * 25.0
    r_fields = (r_sum / (r_cnt + 5.0)).squeeze(1)

    new_xy = orig_xy.clone()
    new_z = orig_z.clone()
    new_a = orig_a.clone()
    swapped = torch.zeros((N, P_max), device=device, dtype=torch.bool)

    hw_cpu = hw.detach().cpu().tolist()
    hw_w_cpu = hw_w.detach().cpu().tolist()
    scale_cpu = scale.detach().cpu().tolist()

    # Dynamic VRAM-aware chunk sizing (target <= ~128 MiB working scratch).
    eff_h = max(1, Hf // stride_ds)
    eff_w = max(1, Wf // stride_ds)
    per_img_scratch = eff_h * eff_w * int(maps.shape[-1]) * 4 * 4  # f + gx + gy + tmp
    chunk = max(1, min(4, int((128 * 1024 * 1024) // max(per_img_scratch, 1))))

    n_swapped = 0
    n_total = 0

    for i0 in range(0, N, chunk):
        i1 = min(i0 + chunk, N)
        lmin_2d, eff_ds = _structure_lmin(maps[i0:i1], stride_ds)
        Hd_f, Wd_f = lmin_2d.shape[1], lmin_2d.shape[2]

        nms_ks = [
            max(
                3,
                int(round(nms_px * max(scale_cpu[j][0], scale_cpu[j][1]) / eff_ds)) | 1,
            )
            for j in range(i0, i1)
        ]
        uniform_nms = len(set(nms_ks)) == 1
        if uniform_nms:
            nk = nms_ks[0]
            pk_batch = (
                lmin_2d
                == F.max_pool2d(
                    lmin_2d.unsqueeze(1), nk, stride=1, padding=nk // 2
                ).squeeze(1)
            ) & (lmin_2d > 1e-6)
        else:
            pk_batch = None

        for local_i, i in enumerate(range(i0, i1)):
            if not free_list[i]:
                continue
            valid_idx = torch.nonzero(mask[i], as_tuple=True)[0]
            n_val = int(valid_idx.numel())
            n_total += n_val
            if n_val == 0:
                continue
            hi_f = min(max(int(hw_cpu[i][0]) // eff_ds, 1), Hd_f)
            wi_f = min(max(int(hw_cpu[i][1]) // eff_ds, 1), Wd_f)
            hi_w, wi_w = int(hw_w_cpu[i][0]), int(hw_w_cpu[i][1])
            sx_d = scale_cpu[i][0] / eff_ds
            sy_d = scale_cpu[i][1] / eff_ds
            if sx_d <= 0.0 or sy_d <= 0.0:
                continue
            lm_full = lmin_2d[local_i]

            nk = nms_ks[local_i]
            mg = max(3, nk // 2 + 1)
            if hi_f <= 2 * mg or wi_f <= 2 * mg:
                continue
            if uniform_nms:
                pk_i = pk_batch[local_i, mg : hi_f - mg, mg : wi_f - mg]
            else:
                lm_sub = lm_full[:hi_f, :wi_f][None, None]
                pk_sub = (
                    lm_sub == F.max_pool2d(lm_sub, nk, stride=1, padding=nk // 2)
                ) & (lm_sub > 1e-6)
                pk_i = pk_sub[0, 0, mg : hi_f - mg, mg : wi_f - mg]

            py_g, px_g = torch.nonzero(pk_i, as_tuple=True)
            if py_g.numel() == 0:
                continue
            py_g = py_g + mg
            px_g = px_g + mg
            sc_g = lm_full[py_g, px_g]

            xwg = (px_g.float() + 0.5) / sx_d - 0.5
            ywg = (py_g.float() + 0.5) / sy_d - 0.5

            name = inv_map[i]
            entry = images[name]
            d_cen, okg = _peak_depth_ok(
                entry, hi_w, wi_w, xwg, ywg, min_d, depth_rng,
                use_conf, conf_thresh, device,
            )  # fmt: skip
            xwg, ywg, sc_g, d_cen = xwg[okg], ywg[okg], sc_g[okg], d_cen[okg]
            k_cap = min(int(round(n_val * frac)), int(sc_g.numel()))
            if k_cap <= 0:
                continue

            ord_g = _grid_rank_select(xwg, ywg, sc_g, wi_w, hi_w, grid_n, k_cap)
            xwg, ywg = xwg[ord_g], ywg[ord_g]
            z_g = d_cen[ord_g].clamp(min=min_d)
            gnx = (xwg / max(wi_w - 1, 1)) * 2.0 - 1.0
            gny = (ywg / max(hi_w - 1, 1)) * 2.0 - 1.0
            grid_pts = torch.stack([gnx, gny], dim=-1).view(1, 1, -1, 2)
            r_loc = F.grid_sample(
                r_fields[i : i + 1, None],
                grid_pts,
                mode="bilinear",
                align_corners=True,
            ).view(-1)
            a_g = (s_med[i] * torch.exp(r_loc) - 1.0).clamp(-0.9, 5.0)
            a_g = torch.where(torch.isfinite(a_g), a_g, torch.zeros_like(a_g))

            ex_d = (
                ((orig_xy[i, valid_idx, 0] + 0.5) * sx_d - 0.5)
                .round()
                .long()
                .clamp(0, wi_f - 1)
            )
            ey_d = (
                ((orig_xy[i, valid_idx, 1] + 0.5) * sy_d - 0.5)
                .round()
                .long()
                .clamp(0, hi_f - 1)
            )
            edge_lmin_i = lm_full[ey_d, ex_d]
            worst = valid_idx[torch.argsort(edge_lmin_i, stable=True)[:k_cap]]

            new_xy[i, worst, 0] = xwg.to(new_xy.dtype)
            new_xy[i, worst, 1] = ywg.to(new_xy.dtype)
            new_z[i, worst] = z_g.to(new_z.dtype)
            new_a[i, worst] = a_g.to(new_a.dtype)
            swapped[i, worst] = True
            n_swapped += k_cap

    if n_swapped == 0:
        return params, None

    # Atomic commit: roll back edges_padded if depth copy raises.
    new_params = dict(params)
    new_params["a"] = new_a
    restore = {
        "xy": orig_xy,
        "z": orig_z,
        "a": orig_a,
        "swapped": swapped,
        "frac": n_swapped / max(n_total, 1),
    }
    try:
        epo.edges_padded.params.data.copy_(new_xy)
        epo.sampled_depth.depth.copy_(new_z)
    except BaseException:
        epo.edges_padded.params.data.copy_(orig_xy)
        epo.sampled_depth.depth.copy_(orig_z)
        raise
    return new_params, restore


def restore_feature_corners(epo, params, restore):
    """Allocation-free atomic restore of Canny edges, base depths, and swapped ``a``."""
    if restore is None:
        return params
    epo.edges_padded.params.data.copy_(restore["xy"])
    epo.sampled_depth.depth.copy_(restore["z"])
    swapped = restore["swapped"]
    orig_a = restore["a"]
    if params is not None and "a" in params:
        # Allocation-free in-place restore on the owned stage tensor (never
        # touches _pre_feature or caller's orig_a snapshot).
        if params["a"].data_ptr() != orig_a.data_ptr():
            torch.where(swapped, orig_a, params["a"], out=params["a"])
    # If _track_auc wrote corner corrections into sampled_depth.params mid-stage,
    # restore the swapped slots in-place as well.
    sd_params = getattr(getattr(epo, "sampled_depth", None), "params", None)
    if (
        sd_params is not None
        and sd_params.ndim >= 3
        and sd_params.shape[:2] == orig_a.shape
    ):
        a_view = sd_params.data[..., 0]
        torch.where(swapped, orig_a.to(a_view.dtype), a_view, out=a_view)
    return params
