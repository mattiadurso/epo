"""Feature points and the featuremetric residual's reduction (EPO-LM).

The 3DFM's dense head carries a per-pixel feature map (VGGT-Omega: the fused
map of its DPT-style head, 4 px cells, PCA-whitened and upsampled by the
wrapper, ``features.pth`` next to ``depths.pth``). EPO-LM can add a second
point set to the coarse stages, measured by the difference between a point's
source feature and the target map sampled at its reprojection: a
featuremetric residual (BA-Net, Tang & Tan, ICLR 2019; GN-Net, von Stumberg
et al., RA-L 2020; Pixel-Perfect SfM, Lindenberger et al., ICCV 2021) on the
model's own features. The edges keep the distance-field residual; the feature
points are picked where the map's gradient constrains both directions.

A ``C``-channel residual enters Gauss-Newton only through the ``2 x 2``
structure tensor ``G = w sum_c g_c g_c^T`` and ``b = w sum_c g_c r_c`` of its
per-channel gradients, so :func:`whitened_tuples` turns it into two scalar
``(gradient, residual)`` samples that the row chain treats like two distance
field samples; the normal equations are the same, whatever ``C``.
"""

import torch
import torch.nn.functional as F


def min_eigenvalue(feat):
    """``(N, H, W)`` smallest eigenvalue of the structure tensor of ``feat``
    (``(N, C, H, W)``): central differences per channel, summed over the
    channels. Large where the map constrains a displacement in every
    direction (corner-like), zero along a straight feature edge or on a
    flat region; the border pixels are zero.
    """
    gx = torch.zeros_like(feat)
    gy = torch.zeros_like(feat)
    gx[..., 1:-1] = 0.5 * (feat[..., 2:] - feat[..., :-2])
    gy[..., 1:-1, :] = 0.5 * (feat[..., 2:, :] - feat[..., :-2, :])
    g11, g22, g12 = (gx * gx).sum(1), (gy * gy).sum(1), (gx * gy).sum(1)
    tr, det = g11 + g22, g11 * g22 - g12 * g12
    disc = (0.25 * tr * tr - det).clamp(min=0).sqrt()
    return (0.5 * tr - disc).clamp(min=0)


def feature_points(feat, depth, hw, count, exclude=None, border=2, nms=5):
    """Pick ``count`` points per image where the feature map constrains both
    directions and the depth is valid.

    Args:
        feat: ``(N, C, Hc, Wc)`` feature maps on the images' canvas.
        depth: ``(N, Hc, Wc)`` depth maps (NaN / non-positive: invalid).
        hw: ``(N, 2)`` real ``(H, W)`` of each image on the canvas.
        count: points per image.
        exclude: optional ``(N, Hc, Wc)`` bool, pixels not to pick (e.g. the
            edges' neighbourhood, which the distance field already measures).
        border: pixels left out along each image's border.
        nms: side of the square window a point must be the maximum of
            (one point per ``nms x nms`` neighbourhood).

    Returns:
        ``xy (N, count, 2)`` pixel coordinates (EPO's integer-centre
        convention) and ``ok (N, count)`` bool: ``False`` pads the images
        with fewer candidates (their ``xy`` is 0).
    """
    N, _, Hc, Wc = feat.shape
    score = min_eigenvalue(feat.float())
    ys = torch.arange(Hc, device=feat.device)[None, :, None]
    xs = torch.arange(Wc, device=feat.device)[None, None, :]
    rows = (ys >= border) & (ys < hw[:, 0, None, None] - border)
    cols = (xs >= border) & (xs < hw[:, 1, None, None] - border)
    valid = rows & cols & torch.isfinite(depth) & (depth > 0)
    if exclude is not None:
        valid &= ~exclude
    score = torch.where(valid, score, torch.zeros_like(score))
    peak = F.max_pool2d(score[:, None], nms, stride=1, padding=nms // 2)[:, 0]
    score = torch.where((score == peak) & (score > 0), score, torch.zeros_like(score))
    top, idx = score.flatten(1).topk(min(count, Hc * Wc), dim=1)
    ok = top > 0
    xy = torch.stack([idx % Wc, idx // Wc], -1).to(feat.dtype)
    xy = torch.where(ok[..., None], xy, torch.zeros_like(xy))
    if xy.shape[1] < count:  # tiny canvas: pad to the requested count
        pad = count - xy.shape[1]
        xy = F.pad(xy, (0, 0, 0, pad))
        ok = F.pad(ok, (0, pad))
    return xy, ok


def sample_at(feat, img_idx, xy):
    """``(N, P, C)`` feature vectors at the integer pixels ``xy`` (``(N, P,
    2)``) of the images ``img_idx`` (``(N,)``), clamped to the canvas.
    """
    _, C, Hc, Wc = feat.shape
    x = xy[..., 0].long().clamp(0, Wc - 1)
    y = xy[..., 1].long().clamp(0, Hc - 1)
    return feat[img_idx[:, None], :, y, x]


def whitened_tuples(gx, gy, r, w, eps=1e-12):
    """Two scalar ``(gradient, residual)`` samples with the Gauss-Newton
    terms of a weighted ``C``-channel residual.

    Args:
        gx: ``(..., C)`` d residual_c / d u (the field gradient per channel).
        gy: ``(..., C)`` d residual_c / d v.
        r: ``(..., C)`` residuals.
        w: ``(...)`` IRLS weight of the point (0 where invalid).
        eps: a factor below it counts as an unconstrained direction.

    Returns:
        ``((g1x, g1y, r1), (g2x, g2y, r2))``, each ``(...)``: with ``J_k =
        g_kx J_u + g_ky J_v``, ``sum_k J_k^T J_k = J_uv^T G J_uv`` and
        ``sum_k J_k r_k = J_uv^T b`` for ``G = w sum_c g_c g_c^T``, ``b = w
        sum_c g_c r_c`` (the Cholesky factor ``L`` of ``G``: ``(g_1, g_2)``
        are its columns, ``r~ = L^-1 b``). A direction the channels do not
        constrain gives a zero sample.
    """
    G11 = w * (gx * gx).sum(-1)
    G12 = w * (gx * gy).sum(-1)
    G22 = w * (gy * gy).sum(-1)
    b1 = w * (gx * r).sum(-1)
    b2 = w * (gy * r).sum(-1)
    l11 = G11.clamp(min=0).sqrt()
    ok1 = l11 > eps
    l11s = torch.where(ok1, l11, torch.ones_like(l11))
    l21 = torch.where(ok1, G12 / l11s, torch.zeros_like(l11))
    r1 = torch.where(ok1, b1 / l11s, torch.zeros_like(b1))
    l22 = (G22 - l21 * l21).clamp(min=0).sqrt()
    ok2 = l22 > eps * torch.maximum(l11, torch.ones_like(l11))
    l22s = torch.where(ok2, l22, torch.ones_like(l22))
    r2 = torch.where(ok2, (b2 - l21 * r1) / l22s, torch.zeros_like(b2))
    l22 = torch.where(ok2, l22, torch.zeros_like(l22))
    zero = torch.zeros_like(l11)
    return (l11, l21, r1), (zero, l22, r2)
