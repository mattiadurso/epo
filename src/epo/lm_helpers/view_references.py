"""Reference features of the feature stage, redrawn for each target view.

Resamples each ``5 x 5`` source patch through the local affine warp from the
cameras, refined depth and depth slope, adding the warped-minus-unwarped
feature delta to the full-image reference.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import dense_features as df
from .feature_corners import _crop_working_map
from .residuals import _first_branch, relative_pose
from .rotations import quat_to_rotmat
from .system import _image_sources, row_cameras, with_principal_point

# Max warp stretch/shrink, max log-depth slant, min corner motion (px), patch chunk.
MAX_SCALE, MAX_SLANT, MIN_CHANGE, CHUNK = 2.5, 3.0, 0.1, 1 << 18


def surface_slopes(epo, params, xy, geo):
    """``(N, P, 2)`` log-depth slope ``d log z / d px`` at ``xy``."""
    names = {i: n for n, i in epo.image_id_map.items()}
    hw, cam = epo.images_hw.params.tolist(), epo.images_cams_ids[:, 1]
    fx = (geo["k_params"][cam, 0] * (1.0 + params["alpha"][cam])).tolist()
    asp = geo["aspect"][cam].tolist() if "aspect" in geo else [1.0] * len(fx)
    min_d, out = float(epo.sampled_depth.min_depth), torch.zeros_like(xy)
    shift = xy.new_tensor([[0, 0], [3, 0], [-3, 0], [0, 3], [0, -3]])
    for i in range(xy.shape[0]):
        depth = epo.images.get(names[i], {}).get("depth")
        if depth is None:
            continue
        h, w = int(hw[i][0]), int(hw[i][1])
        d = _crop_working_map(depth.to(xy.device, torch.float32), h, w)
        lz = torch.where(torch.isfinite(d) & (d > min_d), d, torch.nan).log()
        g = (2 * (xy[i][None] + shift[:, None]) + 1) / xy.new_tensor([w, h]) - 1
        z = F.grid_sample(lz[None, None], g[None].float(), "bilinear", "border", False)
        z = z[0, 0]
        fwd = torch.stack([z[1] - z[0], z[3] - z[0]], -1) / 3.0
        bwd = torch.stack([z[0] - z[2], z[0] - z[4]], -1) / 3.0
        # Minmod slope: take the smaller agreeing one-sided difference, else 0 at steps.
        sl = torch.where(fwd * bwd > 0, torch.where(fwd.abs() < bwd.abs(), fwd, bwd), 0)
        lim = xy.new_tensor([MAX_SLANT / fx[i], MAX_SLANT / (fx[i] * asp[i])])
        out[i] = torch.nan_to_num(sl).clamp(-lim, lim)
    return out


def _patch_layers(device):
    """``conv1_1`` / ``conv1_2`` matrices plus patch grid and RGB norm constants."""
    model = df._model(device)
    half = torch.float16 if device.type == "cuda" else torch.float32
    pixels = torch.eye(75, device=device).view(75, 3, 5, 5)
    m1 = F.conv2d(pixels, model[0].weight.float()).flatten(1)
    b1 = model[0].bias.repeat_interleave(9)
    mats = [m.to(half) for m in (m1, b1, model[2].weight.flatten(1).T, model[2].bias)]
    g = torch.arange(-2.0, 3.0, device=device)
    off = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(25, 2)
    return (*mats, off, *df._norm_consts(device, torch.float32))


def _moved_sources(epo, params, geo):
    """Unprojected 3D points, pixel-step surface tangents, and source validity."""
    zmin = float(epo.sampled_depth.min_depth)
    xy, slope = geo["edges"], surface_slopes(epo, params, geo["edges"], geo)
    s0 = _image_sources(params, geo, epo._rows, zmin)
    d0, zc = s0["d_s"], s0["zc"][..., None]
    s1 = _image_sources(params, geo, epo._rows, zmin, xy=xy + xy.new_tensor((1.0, 0.0)))
    s2 = _image_sources(params, geo, epo._rows, zmin, xy=xy + xy.new_tensor((0.0, 1.0)))
    eu = zc * (s1["d_s"] - d0 + slope[..., 0:1] * d0)
    ev = zc * (s2["d_s"] - d0 + slope[..., 1:2] * d0)
    ok = s0.get("src_ok")
    if ok is not None:
        ok = ok & s1["src_ok"] & s2["src_ok"]
    return s0["X_s"], eu, ev, ok


def _row_warps(ctx, src_pts, i, r):
    """Inverse warps ``(m, P, 2, 2)`` and usability mask via one projection."""
    r_all, t_all, k_all, c_all, hw_all, sc, tgt = ctx
    x0, eu, ev, src_ok = src_pts
    r_ts, k_t, c_t, hw_t = r_all[r], k_all[r], c_all[r], hw_all[r]
    e_all = torch.cat([x0[i], eu[i] / sc[i, 0], ev[i] / sc[i, 1]])
    q = (r_ts.reshape(-1, 3) @ e_all.T).view(len(r_ts), 3, 3, -1)
    xt, d = q[:, :, 0] + t_all[r, :, None], q[:, :, 1:]
    front = xt[:, 2] > 0
    iz = torch.where(front, 1.0 / xt[:, 2].clamp(min=1e-12), 0.0)
    x, y = xt[:, 0] * iz, xt[:, 1] * iz
    r2, k1, k2 = x * x + y * y, c_t[:, 1:2], c_t[:, 2:3]
    s, sp = 1.0 + (k1 + k2 * r2) * r2, k1 + 2.0 * k2 * r2
    fx = k_t[:, 0:1] * (1.0 + c_t[:, 0:1])
    fy = fx * c_t[:, 3:4]
    u, v = fx * x * s + k_t[:, 1:2], fy * y * s + k_t[:, 2:3]
    seen = front & _first_branch(r2, k1, k2) & (u >= 0) & (v >= 0)
    seen = seen & (u < hw_t[:, 1:2]) & (v < hw_t[:, :1])
    seen = seen if src_ok is None else seen & src_ok[i]
    dx = (d[:, 0] - x[:, None] * d[:, 2]) * iz[:, None]
    dy = (d[:, 1] - y[:, None] * d[:, 2]) * iz[:, None]
    ds = 2.0 * sp[:, None] * (x[:, None] * dx + y[:, None] * dy)
    au = (fx * sc[tgt[r], 0:1])[:, None] * (s[:, None] * dx + x[:, None] * ds)
    av = (fy * sc[tgt[r], 1:2])[:, None] * (s[:, None] * dy + y[:, None] * ds)
    det = au[:, 0] * av[:, 1] - au[:, 1] * av[:, 0]
    safe = torch.where(det > 1e-6, det, 1.0)
    inv = torch.stack([av[:, 1], -au[:, 1], -av[:, 0], au[:, 0]], -1)
    inv = (inv.unflatten(-1, (2, 2)) / safe[..., None, None]).float()
    # Largest singular values of inv and its inverse (det = 1 / sf) stay < MAX_SCALE.
    sq, sf = inv.square().sum((-1, -2)), safe.float()
    big = ((sq + (sq.square() - 4 / sf.square()).clamp(min=0).sqrt()) / 2).sqrt()
    return inv, seen & (det > 1e-6) & (big < MAX_SCALE) & (big * sf < MAX_SCALE)


def _redraw(image, at, own, inv, idx, layers, proj, out_dtype):
    """Redrawn features ``(K, C)`` of ``image`` at ``at`` for ``(m_idx, p_idx)``."""
    m1, b1, m2, b2, off, mean, std = layers
    size = at.new_tensor([image.shape[-1], image.shape[-2]], dtype=torch.float32)
    at_g, scale_g = (2.0 * at.float() + 1.0) / size - 1.0, 2.0 / size
    im = ((df._to_float_device(image, at.device).float() - mean) / std)[None]

    def _feats(grid):
        """Projected unit features of ``5 x 5`` patches at ``grid``."""
        rgb = F.grid_sample(im, grid[None], "bilinear", "border", False)[0]
        x = torch.addmm(b1, rgb.transpose(0, 1).flatten(1).to(m1.dtype), m1).relu_()
        x = F.normalize(torch.addmm(b2, x, m2).relu_().float(), dim=1) @ proj[0].float()
        return F.normalize(x if proj[1] is None else x + proj[1], dim=1)

    still, out = _feats(at_g[:, None] + off * scale_g), []
    for m, p in zip(idx[0].split(CHUNK), idx[1].split(CHUNK), strict=True):
        grid = torch.matmul(off, (inv[m, p] * scale_g[:, None]).transpose(-1, -2))
        new = _feats(grid.add_(at_g[p, None]))
        out.append(F.normalize(own[p].float() + new - still[p], dim=1).to(out_dtype))
    return torch.cat(out)


@torch.no_grad()
def redrawn_references(epo, params, plain, images, scale, proj, min_change=MIN_CHANGE):
    """Per-row ``(M, P, C)`` reference features redrawn for each target view.

    Args:
        epo: Solver instance with row table, geometry and depth maps.
        params: Current camera and per-edge depth parameters.
        plain: ``(N, P, C)`` unwarped per-image reference features.
        images: Source RGB tensors at the feature map's resolution.
        scale: ``(N, 2)`` feature-map-to-working pixel scale per image.
        proj: ``(U, bias)`` PCA projection from :func:`dense_features.dense_feature_maps`.
        min_change: Minimum patch-corner shift (px) required to redraw a patch.
    """
    rows, geo = epo._rows, with_principal_point(params, epo._geo())
    pad = geo["feat"]["mask"] if "feat" in geo else geo["pad"]
    src, tgt = rows["src"], rows["tgt"]
    src_pts = _moved_sources(epo, params, geo)
    sc, rot = scale.to(src_pts[0].dtype), quat_to_rotmat(params["q"])
    r_all, t_all = relative_pose(rot[src], params["t"][src], rot[tgt], params["t"][tgt])
    cam = row_cameras(params, geo, rows)
    hw_t = rows.get("hw_t", geo["hw"][tgt])
    ctx = (r_all, t_all, cam["k_t"], cam["c_t"], hw_t, sc, tgt)
    layers, eye = _patch_layers(plain.device), torch.eye(2, device=plain.device)
    out = plain[src].to(torch.float16 if plain.is_cuda else plain.dtype)
    st = rows["starts"]
    for i in range(len(images)):
        if st[i] == st[i + 1]:
            continue
        r = slice(st[i], st[i + 1])
        inv, ok = _row_warps(ctx, src_pts, i, r)
        moved = ((inv - eye).abs().sum(-1) * 2).amax(-1) > min_change
        idx = (ok & moved & pad[i]).nonzero(as_tuple=True)
        if idx[0].numel():
            at = (geo["edges"][i] + 0.5) * sc[i] - 0.5
            out[idx[0] + st[i], idx[1]] = _redraw(
                images[i], at, plain[i], inv, idx, layers, proj, out.dtype
            )
    return out
