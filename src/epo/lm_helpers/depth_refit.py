"""Dense depth for the export: the 3DFM's depth map refit onto the edge depths.

The optimisation refines the depth at the edge pixels only (about 1 % of an
image). The 3DFM's dense map has the right shape and a scale that is off by a
slowly varying factor, so it is corrected with the refined edge depths of the
same image as the only data (no ground truth, no other image):

``"lstsq"``  one affine ``z' = a z + b`` per image: RANSAC over small subsets
             of the edges, then least squares on the consensus set.
``"field"``  ``z' = exp(f) z`` with a log-scale field ``f`` on a coarse grid.
             The edges within ``gate`` of that affine fit are the data, an
             image-guided smoothness prior carries ``f`` to the other pixels.

With ``fill=False`` (default) invalid and ``< conf`` pixels stay 0; with
``fill=True`` missing and ``< FILL_CONF`` pixels are filled from their
surroundings. Everything runs on the device of the inputs. Poses, intrinsics
and 3D points are not touched.
"""

from collections import defaultdict

import torch
import torch.nn.functional as F

MODES = ("none", "lstsq", "field")
# VGGT-Omega's depth-confidence floor: below it the dense map is not trusted.
CONF = 2.5
# Hole-filling settings when fill=True (pixels < FILL_CONF are filled in).
FILL_CONF, FILL_LAM, FILL_WEIGHT = 1.1, 4.0, 1e3
# Fewer usable edges than this: a median scale instead of the affine fit.
MIN_EDGES = 50
RANSAC = {"hypotheses": 200, "subset": 300, "threshold": 0.03}
# ``down``: grid of the field, 1/down of the image. ``sigma``: image contrast
# (grey levels in [0, 1]) that halves the smoothness between two cells.
# ``lam``: weight of the smoothness against one edge. ``gate``: relative
# residual to the affine fit above which an edge is left out.
FIELD = {"down": 4, "sigma": 0.05, "lam": 30.0, "gate": 0.03}


def _least_squares(z, t):
    """``(a, b)`` of ``t ~ a z + b`` along the last dim."""
    zm, tm = z.mean(-1, keepdim=True), t.mean(-1, keepdim=True)
    dz = z - zm
    a = (dz * (t - tm)).sum(-1) / (dz * dz).sum(-1).clamp(min=1e-30)
    return a, tm[..., 0] - a * zm[..., 0]


def robust_affine(z, t, generator, hypotheses=200, subset=300, threshold=0.03):
    """RANSAC fit of ``t ~ a z + b`` over ``(N,)`` float64 samples.

    Every hypothesis is the least-squares fit of ``subset`` samples drawn
    with replacement, all hypotheses at once; the one with the most samples
    within ``threshold`` (relative to ``t``) wins and is refit on them
    (Fischler & Bolles, 1981, with a least-squares final step).

    Returns:
        ``(a, b)`` 0-d float64 tensors.
    """
    size = (hypotheses, min(subset, z.numel()))
    idx = torch.randint(z.numel(), size, generator=generator, device=z.device)
    a, b = _least_squares(z[idx], t[idx])
    inliers = (t - (a[:, None] * z + b[:, None])).abs() < threshold * t
    best = inliers.sum(1).argmax()
    keep = inliers[best]
    if keep.sum() < 2:
        return a[best], b[best]
    return _least_squares(z[keep], t[keep])


def _fit_image(item, generator, seed, conf):
    """One image's usable edges and its affine fit.

    Returns:
        ``(valid, y, x, z, t, a, b)``: the ``(H, W)`` mask of the trusted
        dense pixels, the edges on them (cell indices, dense depth ``z`` and
        refined depth ``t``, float64) and the fit ``t ~ a z + b``.
    """
    dense = item["depth"]
    valid = torch.isfinite(dense) & (dense > 0)
    if item.get("confidence") is not None:
        valid &= item["confidence"].to(dense.device) >= conf
    # The nearest pixel: EPO-LM moves the edges by up to half a pixel per axis
    # (lm_helpers.tangent.source_shift), a truncation would read a neighbour.
    h, w = dense.shape
    x = torch.floor(item["xy"][:, 0] + 0.5).long().clamp(0, w - 1)
    y = torch.floor(item["xy"][:, 1] + 0.5).long().clamp(0, h - 1)
    t = item["t"]
    ok = torch.isfinite(t) & (t > 0) & valid[y, x]
    y, x, t = y[ok], x[ok], t[ok].double()
    z = dense[y, x].double()
    one = torch.ones((), dtype=torch.float64, device=dense.device)
    if z.numel() >= MIN_EDGES:
        generator.manual_seed(seed)  # per image: independent of the others
        a, b = robust_affine(z, t, generator, **RANSAC)
    else:
        a, b = ((t / z).median() if z.numel() else one), 0 * one
    return valid, y, x, z, t, a, b


def _smoothness(image, hh, ww, lam, device):
    """Perona-Malik edge-stopping smoothness weights on an ``(hh, ww)`` grid."""
    if image is None:
        return (
            torch.full((hh, max(ww - 1, 0)), lam, device=device),
            torch.full((max(hh - 1, 0), ww), lam, device=device),
        )
    # ITU-R BT.601 luma, averaged over each cell.
    rgb = image.to(device)[:3].float()
    luma = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    g = F.interpolate(luma[None, None], size=(hh, ww), mode="area")[0, 0]
    # Edge-stopping function of Perona & Malik (1990): the field may jump
    # where the image does.
    wx = lam / (1 + ((g[:, 1:] - g[:, :-1]) / FIELD["sigma"]) ** 2)
    wy = lam / (1 + ((g[1:] - g[:-1]) / FIELD["sigma"]) ** 2)
    return wx, wy


def _field_system(item, fit):
    """One image's field problem on the coarse grid.

    Returns:
        ``(cnt, rhs, wx, wy)`` float32: per cell the number of gated edges
        and the sum of their log-scales, and the smoothness weights between
        horizontal and vertical neighbours (``lam`` included).
    """
    _, y, x, z, t, a, b = fit
    down, hw = FIELD["down"], item["depth"].shape
    hh, ww = hw[0] // down, hw[1] // down
    keep = (y // down < hh) & (x // down < ww)
    if t.numel() >= MIN_EDGES:
        keep &= (t - (a * z + b)).abs() < FIELD["gate"] * t
    cell = (y // down * ww + x // down)[keep]
    val = torch.log(t[keep] / z[keep]).float()
    cnt = torch.zeros(hh * ww, device=t.device)
    rhs = cnt.clone().index_add_(0, cell, val)
    cnt.index_add_(0, cell, torch.ones_like(val))
    wx, wy = _smoothness(item["image"], hh, ww, FIELD["lam"], t.device)
    return cnt.view(hh, ww), rhs.view(hh, ww), wx, wy


def _diagonal(cnt, wx, wy):
    """The diagonal of ``diag(cnt) + L``, ``L`` the Laplacian of the
    4-neighbour grid graph with edge weights ``wx``, ``wy``.
    """
    diag = cnt.clone()
    diag[..., :, :-1] += wx
    diag[..., :, 1:] += wx
    diag[..., :-1, :] += wy
    diag[..., 1:, :] += wy
    return diag


def _apply(x, diag, wx, wy):
    """``(diag(cnt) + L) x`` with ``diag`` from :func:`_diagonal`."""
    out = diag * x
    out[..., :, :-1].addcmul_(wx, x[..., :, 1:], value=-1)
    out[..., :, 1:].addcmul_(wx, x[..., :, :-1], value=-1)
    out[..., :-1, :].addcmul_(wy, x[..., 1:, :], value=-1)
    out[..., 1:, :].addcmul_(wy, x[..., :-1, :], value=-1)
    return out


def solve_field(cnt, rhs, wx, wy, tol=1e-5, max_iter=5000):
    """The fields of a batch of images of one shape.

    Per image the minimiser of ``sum_i cnt_i (f_i - t_i)^2 + sum_ij w_ij
    (f_i - f_j)^2`` with ``rhs = cnt * t``: sparse constraints propagated
    with image-dependent affinities, as in Levin et al., "Colorization using
    Optimization" (2004). The normal equations ``(diag(cnt) + L) f = rhs``
    are solved by conjugate gradients with the Jacobi preconditioner
    (Hestenes & Stiefel, 1952), every image at its own step lengths, started
    at the image's mean log-scale, in the dtype of the inputs. An image
    without data gets ``f = 0``.

    Args:
        cnt: ``(B, h, w)`` data weights (edges per cell).
        rhs: ``(B, h, w)`` weighted data (sum of the cell's log-scales).
        wx: ``(B, h, w - 1)`` weights between horizontal neighbours.
        wy: ``(B, h - 1, w)`` weights between vertical neighbours.
        tol: Stop when every residual is below ``tol`` times its ``rhs``
            (tested every 25 iterations; an image that passed is left alone).
        max_iter: Iteration cap.

    Returns:
        ``(B, h, w)`` fields.
    """

    def dot(u, v):
        return (u * v).sum((-2, -1), keepdim=True)

    tiny = torch.finfo(cnt.dtype).tiny
    diag = _diagonal(cnt, wx, wy)
    inv = 1 / diag.clamp(min=tiny)
    edges = cnt.sum((-2, -1), keepdim=True).clamp(min=1)
    x = (rhs.sum((-2, -1), keepdim=True) / edges).expand_as(rhs).clone()
    r = rhs - cnt * x  # L x = 0: x is constant per image
    z = r * inv
    p, rz, stop = z.clone(), dot(r, z), tol**2 * dot(rhs, rhs)
    for it in range(max_iter):
        if it % 25 == 0:
            live = dot(r, r) > stop
            if not live.any():
                break
        Ap = _apply(p, diag, wx, wy)
        alpha = torch.where(live, rz / dot(p, Ap).clamp(min=tiny), 0.0)
        x.addcmul_(alpha, p)
        r.addcmul_(alpha, Ap, value=-1)
        z = r * inv
        rz_new = dot(r, z)
        p = torch.addcmul(z, torch.where(live, rz_new / rz.clamp(min=tiny), 0.0), p)
        rz = rz_new
    return x


def _fill_holes(items, preds):
    """Fill missing or low-confidence pixels with image-guided log-depth diffusion."""
    down, out, groups = FIELD["down"], [p.cpu() for p in preds], defaultdict(list)
    for i, (item, pred) in enumerate(zip(items, preds, strict=True)):
        ok, conf = torch.isfinite(pred) & (pred > 0), item.get("confidence")
        keep = ok if conf is None else ok & (conf.to(pred.device) >= FILL_CONF)
        if bool(keep.all()) or not bool(keep.any()):
            continue
        hh, ww = max(pred.shape[0] // down, 1), max(pred.shape[1] // down, 1)
        lz = torch.where(keep, pred.clamp(min=1e-6).float().log(), 0.0)
        pair = torch.stack([keep.float(), lz])[None]
        mc, ls = F.interpolate(pair, (hh, ww), mode="area")[0]
        lm = ls / mc.clamp(min=1e-6)
        has = (mc > 0.75) if bool((mc > 0.75).any()) else (mc > 0)
        lz0 = (lm * has.float()).sum() / has.float().sum().clamp(min=1)
        cnt = torch.where(has, FILL_WEIGHT, 0.0)
        wx, wy = _smoothness(item.get("image"), hh, ww, FILL_LAM, pred.device)
        lo, hi = float(lz[keep].min()), float(lz[keep].max())
        groups[(hh, ww)].append((i, keep, lz0, lo, hi, cnt, cnt * (lm - lz0), wx, wy))
    for grp in groups.values():
        stacked = (torch.stack([g[k] for g in grp]) for k in range(5, 9))
        for (i, keep, lz0, lo, hi, *_), f in zip(
            grp, solve_field(*stacked, tol=1e-6), strict=True
        ):
            p = preds[i]
            up = F.interpolate(
                (f + lz0)[None, None], p.shape, mode="bilinear", align_corners=False
            )[0, 0].clamp(lo, hi)
            out[i] = torch.where(keep, p, torch.exp(up).to(p.dtype)).cpu()
    return out


def _field_maps(items, fits, fill=False):
    """The ``"field"`` depth maps: one system per image, solved per shape."""
    systems = [_field_system(item, fit) for item, fit in zip(items, fits, strict=True)]
    groups = defaultdict(list)
    for i, system in enumerate(systems):
        groups[tuple(system[0].shape)].append(i)
    out = [None] * len(items)
    for members in groups.values():
        stacked = (torch.stack([systems[i][k] for i in members]) for k in range(4))
        for i, f in zip(members, solve_field(*stacked), strict=True):
            dense = items[i]["depth"]
            up = F.interpolate(
                f[None, None].to(dense.dtype), size=tuple(dense.shape),
                mode="bilinear", align_corners=False,
            )[0, 0]  # fmt: skip
            keep = torch.isfinite(dense) & (dense > 0) if fill else fits[i][0]
            pred = torch.where(keep, torch.exp(up) * dense, 0.0)
            out[i] = pred if fill else pred.cpu()
    return _fill_holes(items, out) if fill else out


def refit_depth_maps(items, mode, conf=CONF, seed=42, fill=False):
    """Dense depth maps that agree with the refined edge depths.

    Args:
        items: One dict per image, tensors on one device: ``"xy"`` ``(N, 2)``
            edge positions ``(x, y)`` in pixels (sub-pixel ones are read at
            the nearest pixel), ``"t"`` ``(N,)`` their refined depths,
            ``"depth"`` ``(H, W)`` the 3DFM's dense depth on the same grid
            (NaN or non-positive where invalid), ``"confidence"`` ``(H, W)``
            or ``None``, and for ``"field"`` ``"image"`` ``(3, h, w)`` RGB in
            ``[0, 1]`` at any size.
        mode: ``"lstsq"`` or ``"field"`` (module docstring).
        conf: Dense pixels with a confidence below it are skipped by the fit
            (and zeroed when ``fill`` is False).
        seed: Seed of the RANSAC draws, the same for every image.
        fill: If True, fill missing and ``< FILL_CONF`` pixels from their
            surroundings instead of zeroing invalid or ``< conf`` pixels.

    Returns:
        One ``(H, W)`` CPU tensor per image (0 where invalid unless ``fill``).

    Raises:
        ValueError: If ``mode`` is not one of the two.
    """
    if mode not in MODES[1:]:
        raise ValueError(f"mode: one of {MODES[1:]}, got {mode!r}")
    if not items:
        return []
    generator = torch.Generator(device=items[0]["depth"].device)
    fits = [_fit_image(item, generator, seed, conf) for item in items]
    if mode == "field":
        return _field_maps(items, fits, fill=fill)
    out = []
    for item, (valid, *_, a, b) in zip(items, fits, strict=True):
        dense = item["depth"]
        fitted = (a.to(dense.dtype) * dense + b.to(dense.dtype)).clamp(min=0)
        keep = torch.isfinite(dense) & (dense > 0) if fill else valid
        pred = torch.where(keep, fitted, 0.0)
        out.append(pred if fill else pred.cpu())
    return _fill_holes(items, out) if fill else out
