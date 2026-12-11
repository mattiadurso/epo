"""Oriented nearest-neighbour distance fields for the precise LM stages.

Oriented nearest-neighbour (distance) fields after Canny-VO (Zhou, Li,
Kneip, "Canny-VO: Visual Odometry with RGB-D Cameras based on Geometric
3D-2D Edge Alignment", IEEE T-RO 2019, Sec. V): the target's edge pixels are
split by the orientation of the image gradient at the Canny scale into ``K``
bins (with angular overlap) and one exact distance field is built per bin.
A source edge carries its own gradient normal; at each stage start it is
transported into the target through the current warp (the perpendicular of
the projected tangent, polarity from the projected normal) and the edge is
measured, for that row, only against the field of its bin: edges of another
orientation cannot capture it, and an edge with no compatible target within
the clamp becomes a clamped outlier instead of being pulled to an unrelated
edge (the partial-observation bias of model-to-data chamfer objectives,
Nurutdinova & Fitzgibbon, ICCV 2015).
"""

import math

import torch
import torch.nn.functional as F

from epo.lm_helpers.residuals import (
    _reproject_from,
    _reproject_rows,
    _target_points,
    pack_dt,
    sample_dt_with_grad,
)
from epo.lm_helpers.rotations import quat_to_rotmat, relative_pose
from epo.lm_helpers.system import (
    _image_sources,
    _row_aspect,
    _row_inputs,
    _row_k1,
    _target_args,
    row_cameras,
    with_principal_point,
)
from epo.lm_helpers.tangent import canny_front_end, read_front_end_image
from epo.losses.dt_loss import compute_distance_field
from epo.triton_dev.dispatch import kernel, on_triton

association_terms_triton = kernel(
    "epo.triton_dev.lm_helpers.oriented", "association_terms_triton"
)
transported_normals_triton = kernel(
    "epo.triton_dev.lm_helpers.oriented", "transported_normals_triton"
)


def edge_orientation(image, sigma, kernel_size):
    """``(H, W)`` gradient angle ``atan2(gy, gx)`` of the blurred grey image.

    The Canny front end (Gaussian blur, Sobel) in fp32: the target orientation
    is the edge pixel's own image gradient, not the distance field's.
    """
    g = canny_front_end(image[None].float(), sigma, kernel_size)
    return torch.atan2(g[0, 0, 1], g[0, 0, 0])


def bin_index(theta, K, polarity):
    """``(…,)`` long bin of each angle: ``K`` bins over 2 pi (``polarity``) or pi."""
    period = 2 * math.pi if polarity else math.pi
    th = torch.remainder(theta + (math.pi if polarity else 0.0), period)
    return torch.floor(th / (period / K)).long().clamp(0, K - 1)


@torch.no_grad()
def oriented_fields(epo, K, polarity, tol, sigma, kernel_size, canvas_hw):
    """``(N K, 1, Hc, Wc)`` binned fields (image-major) and ``(N, P, 2)`` normals.

    Field ``b`` stores biased ``int16`` squared distances (:func:`pack_dt`,
    exact through 255.99 px) to edge pixels whose gradient angle is within
    ``tol`` half-bin widths of bin ``b``'s centre (``tol`` 2: the bin plus half
    of each neighbour). The normals are the source edges' gradient directions
    at the padded edge pixels.
    """
    names = sorted(epo.image_id_map, key=epo.image_id_map.get)
    ims = [read_front_end_image(epo, n) for n in names]
    emaps = [epo.images[n]["edges_map"].to(epo.device) > 0 for n in names]
    # One (N K, 1, Hc, Wc) buffer filled run by run: torch.cat would hold the
    # runs and the result at once (2x the fields' memory at the fine stage).
    fields = torch.empty(
        len(ims) * K, 1, *canvas_hw, device=epo.device, dtype=torch.int16
    )
    normals = []
    args = (K, polarity, tol, sigma, kernel_size, canvas_hw)
    for sl, theta, f in _binned_runs(ims, emaps, *args):
        fields[sl.start * K : sl.stop * K] = f.reshape(-1, 1, *canvas_hw)
        xy = [epo.images[n]["edges_padded"].to(epo.device) for n in names[sl]]
        xy = torch.stack(xy)
        xi = xy[..., 0].long().clamp(0, theta.shape[2] - 1)
        yi = xy[..., 1].long().clamp(0, theta.shape[1] - 1)
        t = theta[torch.arange(len(xy), device=xy.device)[:, None], yi, xi]
        normals.append(torch.stack([torch.cos(t), torch.sin(t)], -1))
    return fields, torch.cat(normals).to(epo.dtype)


def _binned_runs(ims, emaps, K, polarity, tol, sigma, kernel_size, canvas_hw):
    """``(slice, (G, H, W) gradient angles, (G, K, Hc, Wc) binned fields)``
    of each run of consecutive images of one size (at most ``_RUN``
    fields per run), in order.

    The orientation runs per image (its convolutions as before); the
    binning and the exact EDTs of a run's ``G K`` fields go in one batch:
    elementwise ops and per-line EDTs, so each image's fields are the ones
    it would get alone, with ~``G`` times fewer launches.
    """
    lo = 0
    while lo < len(ims):
        hw, hi = ims[lo].shape[-2:], lo + 1
        while hi < len(ims) and ims[hi].shape[-2:] == hw and (hi - lo + 1) * K <= _RUN:
            hi += 1
        theta = [edge_orientation(im, sigma, kernel_size) for im in ims[lo:hi]]
        theta = torch.stack(theta)
        emap = torch.stack(emaps[lo:hi])
        f = _binned_fields(theta, emap, K, polarity, tol, canvas_hw)
        yield slice(lo, hi), theta, f
        lo = hi


_RUN = 32  # fields per EDT batch: ~120 MB per (fields, H, W) buffer at 777 px


def _binned_fields(theta, emap, K, polarity, tol, canvas_hw):
    """``(..., K, Hc, Wc)`` biased ``int16`` squared EDTs per bin (:func:`pack_dt`).

    ``theta`` and ``emap`` both have shape ``(..., H, W)``.
    """
    period = 2 * math.pi if polarity else math.pi
    w = period / K
    centres = (torch.arange(K, device=theta.device, dtype=torch.float32) + 0.5) * w
    Hc, Wc = canvas_hw
    th = torch.remainder(theta + (math.pi if polarity else 0.0), period)
    d = (th[..., None, :, :] - centres[:, None, None]).abs()
    d = torch.minimum(d, period - d)
    seeds = emap[..., None, :, :] & (d <= tol * 0.5 * w)  # (..., K, H, W)
    H, W = seeds.shape[-2:]
    flat = seeds.reshape(-1, H, W)
    sq = compute_distance_field(flat.float(), device=theta.device, squared=True)
    # Empty bins keep a distinct sentinel (65535 -> 1e4 px, zero grad) from
    # saturated non-empty pixels (65534 -> >= 256 px, mutual-check fail).
    f = pack_dt(sq, ~flat.any(dim=(-2, -1)))
    pad = (0, Wc - W, 0, Hc - H)
    if pad[1] or pad[3]:
        f = F.pad(f.reshape(-1, K, H, W), pad, mode="replicate")
    return f.reshape(*seeds.shape[:-2], Hc, Wc)


@torch.no_grad()
def oriented_level_fields(levels, K, polarity, tol, sigma, kernel_size, canvas_hw):
    """``(L K, 1, Hc, Wc)`` binned fields of pyramid-level images (slot-major).

    ``levels`` holds, per level slot of ``EPOLM``'s ``magnified_attach``, the
    pooled ``(1, C, h, w)`` image and its ``(h, w)`` edge map; each slot gets
    the same ``K`` orientation-binned fields as a full image
    (:func:`oriented_fields`), so a level row's oriented field index is
    ``slot K + bin`` after the images' own ``N K`` fields.
    """
    ims, emaps = [im[0] for im, _ in levels], [e > 0 for _, e in levels]
    args = (K, polarity, tol, sigma, kernel_size, canvas_hw)
    fields = [f for _, _, f in _binned_runs(ims, emaps, *args)]
    return torch.cat(fields).reshape(-1, 1, *canvas_hw).contiguous()


def _transported_angle(xy, n, z, aa, b, cams, zmin, eps=1.0):
    """``(m, P)`` target angle of each source normal, and the base projection.

    The normal of a curve transforms as the perpendicular of the transported
    tangent (not as the warp of the normal itself: the warp is not
    conformal); its sign (polarity) follows the warp of ``p + eps n``.
    """

    def proj(pts):
        return _reproject_rows(pts, z, aa, b, *cams[:8], zmin, *cams[8:])

    g0 = proj(xy)
    gt, gn = (proj(p) for p in _probe_points(xy, n, eps))
    return _normal_angle(g0, gt, gn), g0


def _probe_points(xy, n, eps):
    """The points ``p + eps t`` (``t`` the tangent) and ``p + eps n``."""
    tvec = torch.stack([-n[..., 1], n[..., 0]], -1)
    return xy + eps * tvec, xy + eps * n


def _normal_angle(g0, gt, gn):
    """Target angle of the normal from the projections of ``p``, ``p + eps
    t`` and ``p + eps n`` (see :func:`_transported_angle`).
    """
    dtx, dty = gt["u"] - g0["u"], gt["v"] - g0["v"]
    nx, ny = -dty, dtx
    sgn = torch.sign(nx * (gn["u"] - g0["u"]) + ny * (gn["v"] - g0["v"]))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    return _finite_angle(ny * sgn, nx * sgn)


def _finite_angle(y, x):
    """``atan2(y, x)``, 0 where it is not finite."""
    theta = torch.atan2(y, x)
    return torch.where(torch.isfinite(theta), theta, torch.zeros_like(theta))


@torch.no_grad()
def transported_bins(params, geo, rows, normals, K, polarity, min_depth, chunk=128):
    """``(m, P)`` uint8 field index of every source edge in its row's target.

    ``geo`` is the base geometry (isotropic field, no ``dt_bins``). The bins
    are :func:`_transported_angle`'s, bit for bit, but the source half of its
    three projections (:func:`lm_helpers.residuals._source_points`: the
    undistortion, most of the work) depends on the source image only, so it
    runs once per image and the rows gather it; the relative poses keep the
    ``chunk``-row batches of their matmuls.
    """
    geo = with_principal_point(params, geo)
    R, t = quat_to_rotmat(params["q"]), params["t"]
    M, P = rows["src"].shape[0], normals.shape[1]
    X_s = _image_points(params, geo, rows, normals, min_depth)
    angles, cams = _chunk_angles, None
    if on_triton(normals, when=X_s[0].dtype == torch.float32):
        angles, cams = _chunk_angles_fused, row_cameras(params, geo, rows)
    out = torch.zeros(M, P, dtype=torch.uint8, device=normals.device)
    for s0 in range(0, M, chunk):
        sl = slice(s0, min(s0 + chunk, M))
        src, tgt = rows["src"][sl], rows["tgt"][sl]
        rel = relative_pose(R[src], t[src], R[tgt], t[tgt])
        theta = angles(params, geo, rows, sl, X_s, rel, cams)
        out[sl] = bin_index(theta, K, polarity).to(torch.uint8)
    return out


def _chunk_angles(params, geo, rows, sl, X_s, rel, cams):
    """Target angle of every edge normal of the rows ``sl``
    (:func:`_transported_angle`'s), from the source camera points ``X_s``
    and the rows' relative poses ``rel``.
    """
    src, tgt, cam_t = rows["src"][sl], rows["tgt"][sl], rows["cam_t"][sl]
    k_t = _target_args(geo, rows, sl, tgt, cam_t)[0]
    cam = (k_t, params["alpha"][cam_t], _row_k1(params, rows, sl)[1])
    cam += (_row_k1(params, rows, sl, "k2")[1], _row_aspect(geo, rows, sl)[1])
    return _normal_angle(*(_target_points(X[src], *rel, *cam) for X in X_s))


def _chunk_angles_fused(params, geo, rows, sl, X_s, rel, cams):
    """:func:`_chunk_angles` with the projections and the normal in one
    kernel (:mod:`triton_dev.lm_helpers.oriented`): the same angles.
    ``cams``: :func:`lm_helpers.system.row_cameras` of all rows.
    """
    k_t, c_t = cams["k_t"][sl], cams["c_t"][sl]
    yx = transported_normals_triton(X_s, rows["src"][sl], rel, k_t, c_t, "k2" in params)
    return _finite_angle(*yx)


def _image_points(params, geo, rows, normals, min_depth, eps=1.0):
    """Source camera points ``X_s`` (``(N, P, 3)``) of every image's edges
    ``p``, ``p + eps t``, ``p + eps n`` (:func:`_transported_angle`).
    """
    xy = geo["edges"]
    pts = (xy, *_probe_points(xy, normals, eps))
    return [_image_sources(params, geo, rows, min_depth, p)["X_s"] for p in pts]


@torch.no_grad()
def association_diag(params, geo, rows, bins, fields, K, clamp, min_depth, chunk=128):
    """GT-free mechanism check: how many edges the oriented field re-associates.

    Returns the fraction of valid edges whose residual moves by more than
    0.5 px between the isotropic field (``geo["dt_fields"]``) and the
    oriented one (``fields``, ``bins``), the fraction newly at or beyond the
    clamp, and the mean residual under both fields.
    """
    geo = with_principal_point(params, geo)
    R, t = quat_to_rotmat(params["q"]), params["t"]
    M = rows["src"].shape[0]
    tot = torch.zeros(4, dtype=torch.float64, device=bins.device)
    src_img = _image_sources(params, geo, rows, min_depth)  # once per image
    terms, cams = _chunk_association, None
    if on_triton(bins, when=src_img["X_s"].dtype == torch.float32):
        terms, cams = _chunk_association_fused, _association_rows(params, geo, rows)
    for s0 in range(0, M, chunk):
        sl = slice(s0, min(s0 + chunk, M))
        args = (params, geo, rows, sl, R, t, src_img, bins, fields, K, clamp, cams)
        ok, moved, newly, dres = terms(*args)
        # no boolean index: it would wait on the GPU every chunk
        parts = [ok.sum(), moved.sum(), newly.sum(), torch.where(ok, dres, 0.0).sum()]
        tot += torch.stack([x.double() for x in parts])
    n = max(float(tot[0]), 1.0)
    return {
        "on_moved_frac": float(tot[1]) / n,
        "on_newclamp_frac": float(tot[2]) / n,
        "on_mean_dres": float(tot[3]) / n,
    }


def _chunk_association(
    params, geo, rows, sl, R, t, src_img, bins, fields, K, clamp, cams
):
    """``(ok, moved, newly, dres)``, ``(m, P)``, of the rows ``sl``: the edge
    is scored, its residual moved by more than 0.5 px, it is newly at the
    clamp, and the residual change (:func:`association_diag`).
    """
    inputs = _row_inputs(params, geo, rows, sl, R, t)
    src = {k: v[rows["src"][sl]] for k, v in src_img.items()}
    cam = (inputs[6], inputs[7], _row_k1(params, rows, sl)[1])
    cam += (_row_k1(params, rows, sl, "k2")[1], _row_aspect(geo, rows, sl)[1])
    g = _reproject_from(src, *relative_pose(*inputs[8:12]), *cam)
    dt, tgt, hw_t, pad_s = inputs[12:]
    u, v = g["u"], g["v"]
    Ht, Wt = hw_t[:, 0:1].to(u.dtype), hw_t[:, 1:2].to(u.dtype)
    ok = pad_s & g["valid"] & torch.isfinite(u) & torch.isfinite(v)
    ok &= (u >= 0) & (u < Wt) & (v >= 0) & (v < Ht)
    u0, v0 = torch.where(ok, u, 0 * u), torch.where(ok, v, 0 * v)
    r0 = sample_dt_with_grad(dt, tgt, u0, v0)[0]
    fld = tgt[:, None] * K + bins[sl].long()
    r1 = sample_dt_with_grad(fields, fld, u0, v0)[0]
    dres = r1 - r0
    return ok, ok & (dres.abs() > 0.5), ok & (r1 >= clamp) & (r0 < clamp), dres


def _association_rows(params, geo, rows):
    """Every row's inputs to the fused kernel (``_chunk_association_fused``)."""
    _, fld, hw_t = _target_args(geo, rows, slice(None), rows["tgt"], rows["cam_t"])
    cams = row_cameras(params, geo, rows)
    return {"src": rows["src"], "fld": fld.contiguous(), "hw_t": hw_t.contiguous(),
            "k_t": cams["k_t"], "c_t": cams["c_t"]}  # fmt: skip


def _chunk_association_fused(
    params, geo, rows, sl, R, t, src_img, bins, fields, K, clamp, cams
):
    """:func:`_chunk_association` with the per-edge chain in one kernel
    (:mod:`triton_dev.lm_helpers.oriented`): the same terms. ``cams``:
    :func:`_association_rows` of all rows.
    """
    src, tgt = rows["src"][sl], rows["tgt"][sl]
    rel = relative_pose(R[src], t[src], R[tgt], t[tgt])
    cols = {k: v[sl] for k, v in cams.items()}
    cols["has_k2"] = "k2" in params
    return association_terms_triton(src_img, geo, cols, rel, bins[sl], fields, K, clamp)
