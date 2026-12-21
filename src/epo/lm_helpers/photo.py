"""Photometric refinement of the point-to-tangent sites (``EPOLM.forward(photometric=...)``).

At the start of each stage with sub-pixel sites, every lane ``(row, edge)`` whose reprojection finds a site (the
point-to-tangent residual of :mod:`lm_helpers.tangent`) gets a fixed shift ``s*`` along the site normal ``n``: the
best normalised cross-correlation of the source edge's grey profile (``2 half + 1`` taps at 0.5 px along the source
normal, stretched by the source-to-target scale ``f_t z_s / (f_s Z_t)``) with the target's, searched at ``step`` px
within ``+-search`` px of the tangent foot point ``p - e n``, both polarities, refined by a parabola through the peak
and its neighbours. The residual of the stage is then ``e - s*`` (``e`` the tangent residual at the current site): the
site keeps its geometric association, the photometry moves its position along the normal, once per stage (the
objective stays fixed within a stage). Lanes with a peak below ``ncc_min``, or a best shift at the search border,
keep ``s* = 0``. With ``weight`` (default ``"half"``), a lane with a site but no usable match counts at half weight
in the stage's cost (the nearest-site association is the one the photometry could not confirm); lanes with a used
shift, or no site, keep weight 1.

Why: at GT poses and laser depth, ETH3D electro / office / meadow, the per-pair mean offset of the nearest-site
association from the true reprojection is 0.08-0.20 px, the NCC association's 0.06-0.08 px. On ETH3D (VGGT-Omega
416, fallback off) the photometric sites gain +0.67 / +0.28 / +0.17 AUC@1/3/5; matching at every Jacobian pass
instead collapsed five scenes by 8-30 AUC@1 (the match walks to neighbouring edges on repetitive texture). Direct
alignment after Pixel-Perfect SfM (Lindenberger et al., ICCV 2021) and DSO (Engel et al., TPAMI 2018), here 1-D
across the edge. A +-0.75 px search with half-weight unmatched lanes adds ETH3D +0.98 / +0.51 / +0.33 AUC@1/3/5,
every other dataset within -0.02..+0.09. The oracle's pooled pair bias (GT poses + laser depth, 6 ETH3D scenes) drops 0.84 -> 0.63 of the nearest-site
association's. Weighting the used lanes by the NCC peak (peak^2) or a floor of 0.25 lost office (-5.8) or
ScanNet++ (-0.15 @3).
"""

from __future__ import annotations

from types import MappingProxyType

import torch

from epo.lm_helpers.residuals import _reproject_rows, sample_dt_with_corners
from epo.lm_helpers.rotations import quat_to_rotmat
from epo.lm_helpers.system import (
    _kernel_args,
    _row_aspect,
    _row_inputs,
    _row_k1,
    _site_idx,
    with_principal_point,
)
from epo.lm_helpers.tangent import lookup_site
from epo.triton_dev.dispatch import on_triton

# forward(photometric=True) settings. Read-only.
# "weight": None, a key of WEIGHTS or a ``(power, floor)`` pair: the lanes' cost
# weight from the match.
PHOTOMETRIC = MappingProxyType(
    {
        "half": 8,
        "search": 0.75,
        "step": 0.1,
        "ncc_min": 0.6,
        "block": 1 << 20,
        "weight": "half",
    }
)

# Per-lane cost weight ``peak^power`` where the shift is used, ``floor`` where
# the lane has a site but no usable match (1 elsewhere): ``(power, floor)``.
WEIGHTS = MappingProxyType({"peak": (2, 0.25), "lin": (1, 0.5), "half": (0, 0.5)})


def weight_form(weight):
    """``(power, floor)`` of a ``cfg["weight"]`` (a key of :data:`WEIGHTS` or the pair)."""
    power, floor = WEIGHTS[weight] if isinstance(weight, str) else weight
    if power not in (0, 1, 2) or not 0.0 <= floor <= 1.0:
        raise ValueError(f"photometric weight {weight!r}")
    return int(power), float(floor)


def _bilinear(grey, b, x, y):
    """Samples of ``(N, H, W)`` ``grey`` at float pixels ``(x, y)`` of images ``b`` (same shape), border-clamped."""
    _, H, W = grey.shape
    x = x.clamp(0, W - 1.001)
    y = y.clamp(0, H - 1.001)
    x0, y0 = x.floor(), y.floor()
    wx, wy = x - x0, y - y0
    i = (b * H + y0.long()) * W + x0.long()
    f = grey.reshape(-1)
    d00, d01, d10, d11 = f[i], f[i + 1], f[i + W], f[i + W + 1]
    top = d00 + wx * (d01 - d00)
    bot = d10 + wx * (d11 - d10)
    return top + wy * (bot - top)


def _normalise(p):
    """Zero-mean, unit-std profiles along the last axis."""
    p = p - p.mean(-1, keepdim=True)
    return p / (p.std(-1, keepdim=True) + 1e-6)


@torch.no_grad()
def grey_canvas(epo, canvas_hw):
    """``(N, Hc, Wc)`` grey of every image (index order) on the field canvas, zeros in the padding."""
    grey = getattr(epo, "_fine_grey", None)
    if (
        grey is not None
        and grey.canvas is not None
        and grey.canvas.shape[-2:] == canvas_hw
    ):
        return grey.canvas
    names = sorted(epo.image_id_map, key=epo.image_id_map.get)
    out = torch.zeros(len(names), *canvas_hw, device=epo.device, dtype=torch.float32)
    for i, n in enumerate(names):
        if grey is None:
            im = epo.images[n]["image"].to(epo.device).float()
            h, w = im.shape[-2:]
            out[i, :h, :w] = 0.299 * im[0] + 0.587 * im[1] + 0.114 * im[2]
        else:
            pixels = grey.images[n][0]
            h, w = pixels.shape
            out[i, :h, :w].copy_(pixels)
    return out


# Images per chunk of source_profiles: its (N, P, T) temporaries for all
# images at once were the peak of the fine stage (about 4 GB at 300 images).
_PROFILE_CHUNK = 16


@torch.no_grad()
def source_profiles(grey, site, xy, pad, half):
    """``(prof (N, P, T), ok (N, P))``: the normalised grey profile of every source edge along its own normal."""
    N, Hc, Wc, _ = site.shape
    P = xy.shape[1]
    taps = torch.arange(-half, half + 1, device=site.device, dtype=torch.float32) * 0.5
    prof = torch.empty(N, P, len(taps), device=site.device, dtype=torch.float32)
    ok = torch.empty(N, P, device=site.device, dtype=torch.bool)
    for lo in range(0, N, _PROFILE_CHUNK):
        sl = slice(lo, min(lo + _PROFILE_CHUNK, N))
        n = sl.stop - lo
        b = torch.arange(lo, sl.stop, device=site.device)[:, None].expand(n, P)
        xi = torch.floor(xy[sl, :, 0] + 0.5).long().clamp(0, Wc - 1)
        yi = torch.floor(xy[sl, :, 1] + 0.5).long().clamp(0, Hc - 1)
        ns = site[b, yi, xi][..., :2]
        px = xy[sl, :, 0:1].float() + taps * ns[..., 0:1]
        py = xy[sl, :, 1:2].float() + taps * ns[..., 1:2]
        p = _bilinear(grey, b[..., None].expand_as(px), px, py)
        ok[sl] = pad[sl] & ((ns * ns).sum(-1) > 0.5) & (p.std(-1) > 1e-3)
        prof[sl] = _normalise(p)
    return prof, ok


@torch.no_grad()
def _search(grey, prof, src, tgt, cu, cv, nx, ny, mag, cfg):
    """Per lane: the refined NCC shift along ``(nx, ny)`` around ``(cu, cv)``, whether it is usable, and the peak."""
    taps = (
        torch.arange(
            -cfg["half"], cfg["half"] + 1, device=cu.device, dtype=torch.float32
        )
        * 0.5
    )
    shifts = torch.arange(
        -cfg["search"], cfg["search"] + 1e-6, cfg["step"], device=cu.device
    )
    p = prof
    pf = p.flip(-1)
    b = tgt[:, None].expand(-1, len(taps))
    off0 = taps[None] * mag.clamp(0.5, 2.0)[:, None]
    score = torch.empty(len(cu), len(shifts), device=cu.device)
    for k, s in enumerate(shifts):
        off = off0 + s
        q = _normalise(
            _bilinear(
                grey,
                b,
                cu[:, None] + off * nx[:, None],
                cv[:, None] + off * ny[:, None],
            )
        )
        score[:, k] = torch.maximum((p * q).mean(-1), (pf * q).mean(-1))
    best, kb = score.max(1)
    inner = (kb > 0) & (kb < len(shifts) - 1)
    sm = score.gather(1, (kb - 1).clamp(min=0)[:, None])[:, 0]
    sp = score.gather(1, (kb + 1).clamp(max=len(shifts) - 1)[:, None])[:, 0]
    den = sm - 2 * best + sp
    neg = inner & (den < 0)
    d = torch.where(
        neg,
        0.5 * (sm - sp) / torch.where(neg, den, -torch.ones_like(den)),
        torch.zeros_like(den),
    )
    shift = shifts[kb] + d.clamp(-0.5, 0.5) * cfg["step"]
    return shift, inner & (best >= cfg["ncc_min"]), best


@torch.no_grad()
def photo_shifts(
    params, geo, rows, ctx, clamp_max, min_depth, chunk_rows, out, backend="torch",
    wout=None,
):  # fmt: skip
    """Fill ``out`` (``(M, P)`` float32) with every lane's shift ``s*`` at ``params`` (0 where none).

    With ``wout`` (``(M, P)`` float32, ``cfg["weight"]`` a key of
    :data:`WEIGHTS`), also each lane's weight of its Huber cost: ``peak^power``
    (NCC peak) where the shift is used, ``floor`` where the lane has a site but
    no usable match, 1 elsewhere.

    ``backend="triton"``: one fused kernel over all rows
    (:func:`triton_dev.lm_helpers.system.photo.photo_shifts_triton`); this
    function's torch chain is its reference.

    ``ctx`` holds ``grey`` (:func:`grey_canvas`), ``prof`` / ``pok`` (:func:`source_profiles`) and ``cfg``
    (:data:`PHOTOMETRIC`). The lanes and their sites are those of the torch reference chain
    (:func:`lm_helpers.residuals._residual_terms`, :func:`lm_helpers.tangent.tangent_residual`).
    """
    geo = with_principal_point(params, geo)
    site = geo["site"]
    R, t = quat_to_rotmat(params["q"]), params["t"]
    if on_triton(out, when=backend == "triton"):
        from epo.triton_dev.lm_helpers.system.photo import photo_shifts_triton

        targs, kw = _kernel_args(
            params, geo, rows, slice(None), R, t, min_depth, clamp_max, 1.0
        )
        for k in ("clamp_max", "huber_delta", "min_depth", "site"):
            kw.pop(k, None)
        return photo_shifts_triton(
            *targs, ctx["prof"], ctx["pok"], ctx["grey"], site, out, clamp_max,
            min_depth, ctx["cfg"], wout=wout, order=rows.get("torder"), **kw,
        )  # fmt: skip
    out.zero_()
    if wout is not None:
        wout.fill_(1.0)
    M = rows["src"].shape[0]
    for lo in range(0, M, chunk_rows):
        sl = slice(lo, min(lo + chunk_rows, M))
        (xy, z, a, b, k_s, al_s, k_t, al_t, R_s, t_s, R_t, t_t, dt, fld, hw_t, pad) = (
            _row_inputs(params, geo, rows, sl, R, t)
        )
        k1_s, k1_t = _row_k1(params, rows, sl)
        k2_s, k2_t = _row_k1(params, rows, sl, "k2")
        asp_s, asp_t = _row_aspect(geo, rows, sl)
        g = _reproject_rows(xy, z, a, b, k_s, al_s, k_t, al_t, R_s, t_s, R_t, t_t, min_depth,
                            k1_s, k1_t, k2_s, k2_t, asp_s, asp_t)  # fmt: skip
        u, v = g["u"], g["v"]
        H_t, W_t = hw_t[:, 0:1].to(u.dtype), hw_t[:, 1:2].to(u.dtype)
        inside = (u >= 0) & (u < W_t) & (v >= 0) & (v < H_t)
        ok = pad & g["valid"] & inside & torch.isfinite(u) & torch.isfinite(v)
        u = torch.where(ok, u, torch.zeros_like(u))
        v = torch.where(ok, v, torch.zeros_like(v))
        val, gx, gy, corners = sample_dt_with_corners(dt, fld, u, v)
        idx = _site_idx(geo, rows, sl)
        has, sx, sy, nx, ny, o = lookup_site(
            site, idx, u, v, val, gx, gy, clamp_max, valid=ok, corners=corners
        )
        src = rows["src"][sl]
        has = has & ctx["pok"][src]
        e = nx * (u - sx) + ny * (v - sy) - o
        cu, cv = u - e * nx, v - e * ny  # the tangent foot point
        mag = g["f_t"] * g["zc"] / (g["f_s"] * g["Zs"])
        lanes = has.nonzero()
        blk = ctx["cfg"]["block"]
        for j in range(0, len(lanes), blk):
            r, c = lanes[j : j + blk, 0], lanes[j : j + blk, 1]
            s, use, peak = _search(ctx["grey"], ctx["prof"][src[r], c], src[r], idx[r], cu[r, c], cv[r, c],
                             nx[r, c], ny[r, c], mag[r, c], ctx["cfg"])  # fmt: skip
            out[lo + r[use], c[use]] = s[use].to(out.dtype)
            if wout is not None:
                power, floor = weight_form(ctx["cfg"]["weight"])
                w = torch.where(
                    use, peak.clamp(min=0) ** power, torch.full_like(peak, floor)
                )
                wout[lo + r, c] = w.to(wout.dtype)
    return out
