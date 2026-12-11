"""Sub-pixel point-to-tangent residual for the precise LM stages (``EPOLM.forward(tangent=...)``).

The bilinear distance-field value and gradient at a projected edge ``u``
are replaced by the signed distance of ``u`` to the tangent line of its
nearest target edge, at that edge's sub-pixel position: the point-to-tangent
residual of Canny-VO (Zhou, Li, Kneip, "Canny-VO", IEEE T-RO 2019, Sec. IV,
eq. 6) and of PL-ICP (Censi, ICRA 2008); an edge is a normal-only
measurement, as SVO's edgelets (Forster et al., IEEE T-RO 2017, eq. 6); the
sub-pixel offset is the vertex of the parabola through the gradient norm
along the normal (Devernay, "A non-maxima suppression method for edge
detection with sub-pixel accuracy", INRIA RR-2724, 1995).

Why: the distance field is the distance to integer edge pixels and its
bilinear interpolant is corrugated below one pixel, so the field residual is
quantised at the pixel grid; the tangent residual is signed and sub-pixel.

The nearest edge pixel (the site) ``s`` is read off the distance field
itself, so no site field is stored: for the continuous exact Euclidean
distance transform, the gradient at ``u`` points away from ``u``'s nearest
seed, hence ``s = round(u - d(u) grad d(u) / |grad d(u)|)`` (with the
oriented fields of :mod:`lm_helpers.oriented`, the nearest seed of ``u``'s
own orientation bin). On the bilinear interpolant of the pixel-sampled EDT,
a diagonal step of an oblique edge forms a saddle cell where that step can
overshoot onto a non-edge pixel (or ``|grad d|`` can vanish at the centre);
when the gradient step misses (or ``|grad d| <= 1e-6``), the lookup falls
back to the nearest zero corner of ``u``'s cell that has a site entry (fixed
tie order ``00, 01, 10, 11``). Per target image a map (:func:`site_maps`)
holds, at its edge pixels only, the unit image-gradient normal ``n`` and the
Devernay offset ``delta`` along it (zeros elsewhere; channels last, so a
site is one memory sector). Where a site is found and the field value is
within the stage clamp, ``e = n . (u - s) - delta`` is the residual: ``|e|``
replaces the field value and ``sign(e) n`` its gradient
(:func:`tangent_residual`, mirrored by ``triton_dev.lm_helpers.system.common._tangent``);
elsewhere the field residual stands, so the inlier set stays the field's.
Optionally (:func:`source_shift`) the source edges move to their own
sub-pixel position before they are lifted.
"""

import kornia
import torch
import torch.nn.functional as F

_RUN = 32  # images per front-end batch (~0.3 GB of fp32 maps at 777 px)


_CONST = {}  # canny_front_end's constants, per device / dtype (/ sigma)


def _const(key, make):
    """``_CONST[key]``, built by ``make()`` on first use."""
    if key not in _CONST:
        _CONST[key] = make()
    return _CONST[key]


def _gaussian_kernels(sigma, kernel_size, dev, dt):
    """``gaussian_blur2d``'s ``(kernel_x, kernel_y)`` for a ``(sigma, sigma)``."""
    s = torch.tensor([(sigma, sigma)], device=dev, dtype=dt)
    return (
        kornia.filters.get_gaussian_kernel1d(kernel_size, s[:, 1].view(1, 1)),
        kornia.filters.get_gaussian_kernel1d(kernel_size, s[:, 0].view(1, 1)),
    )


def rgb_to_grey(image):
    """Convert RGB to grey with Kornia's weights and operation order."""
    dev, dt = image.device, image.dtype
    w = _const(
        ("grey", dev, dt),
        lambda: torch.tensor([0.299, 0.587, 0.114], device=dev, dtype=dt).unbind(),
    )
    grey = w[0] * image[..., 0:1, :, :] + w[1] * image[..., 1:2, :, :]
    return grey + w[2] * image[..., 2:3, :, :]


def canny_front_end(image, sigma, kernel_size):
    """Compute ``(B, 1, 2, H, W)`` gradients from float RGB or greyscale.

    Use Kornia's Gaussian and unnormalised Sobel ops in the same order,
    with their kernels cached per device to avoid blocking uploads.
    """
    grey = image if image.shape[-3] == 1 else rgb_to_grey(image)
    dev, dt = grey.device, grey.dtype
    kx, ky = _const(
        ("blur", float(sigma), kernel_size, dev, dt),
        lambda: _gaussian_kernels(sigma, kernel_size, dev, dt),
    )
    blur = kornia.filters.filter2d_separable(grey, kx, ky, "reflect")
    k = _const(
        ("sobel", dev, dt),
        lambda: kornia.filters.get_spatial_gradient_kernel2d(
            "sobel", 1, device=dev, dtype=dt
        ),
    )
    b, c, h, wd = blur.shape
    pad = [k.size(1) // 2, k.size(1) // 2, k.size(2) // 2, k.size(2) // 2]
    x = F.pad(blur.reshape(b * c, 1, h, wd), pad, "replicate")
    return F.conv2d(x, k[:, None], groups=1, padding=0, stride=1).reshape(
        b, c, 2, h, wd
    )


def _front_end(images, sigma, kernel_size):
    """``(gx, gy)``, each ``(G, H, W)`` fp32: Sobel gradient of the blurred
    grey images, the Canny front end of :func:`lm_helpers.oriented.edge_orientation`.

    One image at a time: the convolutions then run at the shape the oriented
    fields already warmed in this process (cuDNN builds a plan per input
    shape; a cold batched plan costs ~0.1-0.5 s inside the timed stage).
    """
    gx, gy = [], []
    for im in images:
        g = canny_front_end(im[None].float(), sigma, kernel_size)
        gx.append(g[0, 0, 0])
        gy.append(g[0, 0, 1])
    return torch.stack(gx), torch.stack(gy)


def _bilinear(M, b, x, y):
    """Bilinear sample of ``(G, H, W)`` ``M`` at float pixel coordinates
    ``(x, y)`` of images ``b`` (all the same shape), corners clamped.
    """
    G, H, W = M.shape
    x0, y0 = torch.floor(x), torch.floor(y)
    wx, wy = x - x0, y - y0
    x0i, y0i = x0.long().clamp(0, W - 1), y0.long().clamp(0, H - 1)
    x1i, y1i = (x0i + 1).clamp(max=W - 1), (y0i + 1).clamp(max=H - 1)
    top = M[b, y0i, x0i] + wx * (M[b, y0i, x1i] - M[b, y0i, x0i])
    bot = M[b, y1i, x0i] + wx * (M[b, y1i, x1i] - M[b, y1i, x0i])
    return top + wy * (bot - top)


def edge_normals(images, edge_maps, sigma, kernel_size, subpixel=True):
    """``(G, H, W, 3)`` fp32 ``(n_x, n_y, delta)`` at the edge pixels of
    ``edge_maps`` (``(G, H, W)`` bool), zeros elsewhere.

    ``n`` is the unit image gradient at the Canny scale; ``delta`` the
    vertex of the parabola through ``|grad|`` at ``p - n, p, p + n``
    (bilinear taps), kept for a concave fit and clipped to ``[-0.5, 0.5]``
    (Devernay, INRIA RR-2724, 1995); 0 without ``subpixel``.
    """
    gx, gy = _front_end(images, sigma, kernel_size)
    M = torch.sqrt(gx * gx + gy * gy)
    inv = 1.0 / M.clamp(min=1e-12)
    nx, ny = gx * inv, gy * inv
    delta = torch.zeros_like(M)
    if subpixel:
        # At the edge pixels only (the output keeps nothing else; 5-10 % of
        # the pixels); the taps still read |grad| at their neighbours.
        b, yi, xi = edge_maps.nonzero(as_tuple=True)
        xx, yy = xi.to(M.dtype), yi.to(M.dtype)
        ex, ey, m0 = nx[b, yi, xi], ny[b, yi, xi], M[b, yi, xi]
        Mm = _bilinear(M, b, xx - ex, yy - ey)
        Mp = _bilinear(M, b, xx + ex, yy + ey)
        den = Mm - 2 * m0 + Mp
        concave = den < 0
        d = 0.5 * (Mm - Mp) / torch.where(concave, den, -torch.ones_like(den))
        delta[b, yi, xi] = torch.where(concave, d, 0.0).clamp(-0.5, 0.5)
    out = torch.stack([nx, ny, delta], -1)
    return torch.where(edge_maps[..., None], out, torch.zeros_like(out))


def read_front_end_image(epo, name):
    """Read an image for the Canny front end, using fine-stage grey if cached."""
    grey = getattr(epo, "_fine_grey", None)
    if grey is not None:
        return grey.images[name].to(epo.device).contiguous()
    return epo.images[name]["image"].to(epo.device)


@torch.no_grad()
def site_maps(epo, sigma, kernel_size, canvas_hw, subpixel=True):
    """``(N, Hc, Wc, 3)`` fp32 maps of :func:`edge_normals` for every image
    of ``epo`` (index order), on the padded canvas (zeros in the padding).

    ``edges_map`` of each image is the full Canny map the distance fields
    were built from, so a site found through a field is an edge pixel of
    these maps. Images of one size are processed ``_RUN`` at a time.
    """
    Hc, Wc = canvas_hw
    names = sorted(epo.image_id_map, key=epo.image_id_map.get)
    dev = epo.device
    out = torch.zeros(len(names), Hc, Wc, 3, device=dev, dtype=torch.float32)
    lo = 0
    while lo < len(names):
        hw = epo.images[names[lo]]["image"].shape[-2:]
        hi = lo + 1
        while hi < len(names) and hi - lo < _RUN:
            if epo.images[names[hi]]["image"].shape[-2:] != hw:
                break
            hi += 1
        ims = torch.stack([read_front_end_image(epo, n) for n in names[lo:hi]])
        em = torch.stack([epo.images[n]["edges_map"].to(dev) > 0 for n in names[lo:hi]])
        maps = edge_normals(ims, em, sigma, kernel_size, subpixel)
        out[lo:hi, : hw[0], : hw[1]] = maps
        lo = hi
    return out


def _corner_fallback(site, idx, u, v, miss, corners, sx, sy, nx, ny, o, has):
    """Nearest zero corner of ``(u, v)``'s cell that has a site entry.

    Uses squared distance to the clamped cell corners in fixed tie order
    ``00, 01, 10, 11``, mirroring ``triton_dev.lm_helpers.system.common._site_lookup``.
    """
    _, Hc, Wc, _ = site.shape
    x0i = torch.floor(u).long().clamp(0, Wc - 1)
    y0i = torch.floor(v).long().clamp(0, Hc - 1)
    x1i = (x0i + 1).clamp(max=Wc - 1)
    y1i = (y0i + 1).clamp(max=Hc - 1)
    best_d2 = torch.zeros_like(u)
    cells = ((x0i, y0i), (x1i, y0i), (x0i, y1i), (x1i, y1i))
    for (cx, cy), d in zip(cells, corners, strict=True):
        m = miss & (d == 0)
        at = site[idx, cy, cx]
        cnx, cny, co = at[..., 0], at[..., 1], at[..., 2]
        cxf, cyf = cx.to(u.dtype), cy.to(u.dtype)
        du, dv = u - cxf, v - cyf
        d2 = du * du + dv * dv
        take = m & (cnx * cnx + cny * cny > 0.5) & (~has | (d2 < best_d2))
        best_d2 = torch.where(take, d2, best_d2)
        sx = torch.where(take, cxf, sx)
        sy = torch.where(take, cyf, sy)
        nx = torch.where(take, cnx, nx)
        ny = torch.where(take, cny, ny)
        o = torch.where(take, co, o)
        has = has | take
    return has, sx, sy, nx, ny, o


def lookup_site(site, img_idx, u, v, val, gx, gy, clamp_max, valid=None, corners=None):
    """Nearest edge site ``(has, sx, sy, nx, ny, o)`` for ``(u, v)``.

    Steps along the field gradient ``round(u - val grad / |grad|)``. When
    that misses (or ``|grad| <= 1e-6``) and ``corners`` ``(d00, d01, d10,
    d11)`` are given, falls back to the nearest zero corner with a site entry
    (tie order ``00, 01, 10, 11``). Mirrors
    ``triton_dev.lm_helpers.system.common._site_lookup``.
    """
    N, Hc, Wc, _ = site.shape
    gn = torch.sqrt(gx * gx + gy * gy)
    in_range = (val <= clamp_max) & (img_idx < N)[:, None]
    if valid is not None:
        in_range = valid & in_range
    ok = in_range & (gn > 1e-6)
    gn = torch.where(ok, gn, torch.ones_like(gn))
    sx = torch.floor(u - val * (gx / gn) + 0.5).clamp(0, Wc - 1)
    sy = torch.floor(v - val * (gy / gn) + 0.5).clamp(0, Hc - 1)
    idx = img_idx.clamp(max=N - 1)[:, None].expand_as(sx)
    at = site[idx, sy.long(), sx.long()]  # (m, P, 3)
    zero = torch.zeros_like(u)
    nx = torch.where(ok, at[..., 0], zero)
    ny = torch.where(ok, at[..., 1], zero)
    o = torch.where(ok, at[..., 2], zero)
    has = ok & (nx * nx + ny * ny > 0.5)
    if corners is not None:
        has, sx, sy, nx, ny, o = _corner_fallback(
            site, idx, u, v, in_range & ~has, corners, sx, sy, nx, ny, o, has
        )
    return has, sx, sy, nx, ny, o


def tangent_residual(
    site, img_idx, u, v, val, gx, gy, clamp_max, shift=None, corners=None
):
    """Torch reference of ``triton_dev.lm_helpers.system.common._tangent``: ``(val, gx, gy)``
    with the point-to-tangent residual where a site is found (module doc).

    Args:
        site: ``(N, Hc, Wc, 3)`` maps of :func:`site_maps`.
        img_idx: ``(m,)`` field slot of each row (its target image; slots
            ``>= N`` have no map and keep the field residual).
        u: ``(m, P)`` projected columns (finite).
        v: ``(m, P)`` projected rows (finite).
        val: ``(m, P)`` bilinear field value at ``(u, v)``.
        gx: ``(m, P)`` its in-cell gradient along ``u``.
        gy: ``(m, P)`` its in-cell gradient along ``v``.
        clamp_max: the stage clamp (px); residuals past it are left alone.
        shift: ``(m, P)`` per-lane photometric shift along the site normal
            (:mod:`lm_helpers.photo`): ``e - shift``; ``None``: none.
        corners: optional ``(d00, d01, d10, d11)`` cell corner values from
            :func:`lm_helpers.residuals.sample_dt_with_corners` for the
            zero-corner fallback on oblique-edge saddles.

    Returns:
        ``(value, d/du, d/dv)``, each ``(m, P)``.
    """
    has, sx, sy, nx, ny, o = lookup_site(
        site, img_idx, u, v, val, gx, gy, clamp_max, corners=corners
    )
    e = nx * (u - sx) + ny * (v - sy) - o
    if shift is not None:  # the lane's photometric shift (lm_helpers.photo)
        e = e - shift
    sgn = torch.where(e >= 0, torch.ones_like(e), -torch.ones_like(e))
    return (
        torch.where(has, e.abs(), val),
        torch.where(has, sgn * nx, gx),
        torch.where(has, sgn * ny, gy),
    )


@torch.no_grad()
def source_shift(site, edges, pad):
    """``(N, P, 2)`` sub-pixel shift ``delta n`` of every source edge, read
    from its own image's map at the edge's (integer) pixel; 0 where the edge
    is padding or has no map entry.

    ``edges`` must hold the integer edge pixels (as extracted); the shift is
    applied once per edge set.
    """
    N, P, _ = edges.shape
    Hc, Wc = site.shape[1:3]
    xi = torch.floor(edges[..., 0] + 0.5).long().clamp(0, Wc - 1)
    yi = torch.floor(edges[..., 1] + 0.5).long().clamp(0, Hc - 1)
    b = torch.arange(N, device=edges.device)[:, None].expand(N, P)
    at = site[b, yi, xi]  # (N, P, 3)
    n, d = at[..., :2], at[..., 2]
    shift = n * d[..., None]
    keep = pad & ((n * n).sum(-1) > 0.5)
    return torch.where(keep[..., None], shift.to(edges.dtype), torch.zeros_like(edges))
