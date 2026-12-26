"""Per-row, per-edge visibility weights from target depth maps."""

import torch
import torch.nn.functional as F

from epo.lm_helpers.residuals import _reproject_from, _residual_terms
from epo.lm_helpers.rotations import quat_to_rotmat, relative_pose
from epo.lm_helpers.system import _image_sources, _row_inputs, with_principal_point

# Row chunk size and minimum negative-side samples for pair noise.
_CHUNK, _MIN_NEG = 128, 20


def _depth_basis(xy, hw):
    """Normalised ``(1, x, y)`` affine basis in ``[-1, 1]`` for ``xy``."""
    xy, hw = xy.double(), hw.double()
    x, y = (xy[..., 0] / hw[:, 1:2] - 0.5) * 2, (xy[..., 1] / hw[:, 0:1] - 0.5) * 2
    return torch.stack([torch.ones_like(x), x, y], -1)


def _affine_bounds(A, coef, use):
    """Evaluate ``A @ coef`` and its per-image ``(lo, hi)`` over ``use``."""
    pred = (A @ coef[..., None])[..., 0]
    lo = torch.where(use, pred, float("inf")).amin(dim=1, keepdim=True)
    hi = torch.where(use, pred, float("-inf")).amax(dim=1, keepdim=True)
    return pred, lo, hi


def _fit_depth_affine(epo, a, ok, use=None):
    """Per-image affine basis and Huber-IRLS coefficients of ``log(1 + a)``.

    Fits over ``use`` only (zero weight outside it), initialised at the
    per-image median offset and scaled each step by ``1.4826 * MAD(|r|)`` with
    a ``1e-6`` ridge.
    """
    A = _depth_basis(epo.edges_padded.params, epo.images_hw.params)
    la = torch.log1p(a.clamp(min=-0.9).double())
    u = (ok if use is None else ok & use) & torch.isfinite(la)
    la0 = torch.where(u, la, 0.0)
    w0, eye = u.double(), 1e-6 * torch.eye(3, device=A.device, dtype=A.dtype)
    c0 = torch.nanmedian(torch.where(u, la0, torch.nan), dim=1).values.nan_to_num(0.0)
    coef = torch.stack([c0, torch.zeros_like(c0), torch.zeros_like(c0)], dim=-1)
    for _ in range(4):
        res = (la0 - (A @ coef[..., None])[..., 0]).abs()
        mad = torch.nanmedian(torch.where(u, res, torch.nan), dim=1).values
        scale = (1.4826 * mad.nan_to_num(0.0)).clamp(min=1e-3)[:, None]
        w = w0 * (1.345 * scale / res.clamp(min=1e-12)).clamp(max=1.0)
        At = (A * w[..., None]).transpose(1, 2)
        coef = torch.linalg.solve(At @ A + eye, At @ la0[..., None])[..., 0]
    return A, coef


def _depth_canvas(epo):
    """``(raw, max5)`` ``(N, H, W)`` float16 target depth maps."""
    names = sorted(epo.image_id_map, key=epo.image_id_map.get)
    hw, zmin = epo.images_hw.params, float(epo.sampled_depth.min_depth)
    hc, wc = hw.amax(0).tolist() if names else (0, 0)
    # float16 halves canvas memory; depths >65504 become inf (harmless: hides nothing).
    raw = hw.new_full((len(names), hc, wc), float("inf"), dtype=torch.float16)
    pooled = raw.clone()
    mask = (
        None if getattr(epo, "query_depth", True) else getattr(epo, "fixed_mask", None)
    )
    fixed = None if mask is None else mask.tolist()
    for i, (n, (h, w)) in enumerate(zip(names, hw.tolist(), strict=True)):
        if fixed is not None and not fixed[i]:
            continue
        d = epo.images.get(n, {}).get("depth")
        if d is not None:
            d = d.to(hw.device, torch.float32).reshape(-1, *d.shape[-2:])[0, :h, :w]
            ds = torch.where(torch.isfinite(d) & (d > zmin), d, float("inf"))
            dh, dw = ds.shape
            raw[i, :dh, :dw] = ds.half()
            pooled[i, :dh, :dw] = F.max_pool2d(ds[None, None], 5, 1, 2)[0, 0].half()
    return raw, pooled


def _hidden_mask(canvases, coef, tgt, u, v, ok, hw_t, zmin, zs):
    """Per-row mask of ``ok`` edges hidden behind the target depth map."""
    u0, v0 = torch.where(ok, u, 0.0), torch.where(ok, v, 0.0)
    ui = u0.round().long().minimum((hw_t[:, 1:2] - 1).clamp(min=0))
    vi = v0.round().long().minimum((hw_t[:, 0:1] - 1).clamp(min=0))
    d1 = canvases[0][tgt[:, None], vi, ui].float()
    d5 = canvases[1][tgt[:, None], vi, ui].float()
    if coef is not None:
        c = coef[tgt]
        f = c[:, :1] + c[:, 1:2] * (u0 / hw_t[:, 1:2] * 2 - 1)
        m = torch.exp((f + c[:, 2:] * (v0 / hw_t[:, 0:1] * 2 - 1)).clamp(-4, 4))
        d5, d1 = d5 * m, d1 * m
    zs = zs.float().clamp(min=zmin)
    er = (zs / d1).log()
    # Noise scale from the non-occluded side (zs <= d1): robust half-normal MAD.
    neg = ok & torch.isfinite(er) & (er <= 0)
    med = torch.nanmedian(torch.where(neg, -er, torch.nan), dim=1).values
    s = torch.where(
        neg.sum(dim=1) >= _MIN_NEG, (1.4826 * med).clamp(min=1e-3), float("inf")
    )
    return ok & ((zs / d5).log() > 3.0 * s[:, None])


@torch.no_grad()
def visible_edges(epo, params, hidden=None):
    """Return ``(M, P)`` uint8 visibility weights (1 visible, 0 hidden).

    An edge is hidden in a photo when it lies behind that photo's depth map by
    more than three times the usual disagreement of the pair.
    """
    geo = with_principal_point(params, epo._geo())
    rows, pad, hw = epo._rows, geo["pad"], geo["hw"]
    zmin, a, coef = float(epo.sampled_depth.min_depth), params.get("a"), None
    if a is not None and bool((a[pad] != 0).any()):
        coef = _fit_depth_affine(epo, a, pad)[1].float()
    pts, canvases = _image_sources(params, geo, rows, zmin), _depth_canvas(epo)
    R, t = quat_to_rotmat(params["q"]), params["t"]
    opt = (params.get("k1"), params.get("k2"), geo.get("aspect"))
    w = pad.new_ones((rows["src"].shape[0], pad.shape[1]), dtype=torch.uint8)
    acc = pad.new_zeros(2, dtype=torch.int64)
    for lo in range(0, w.shape[0] if w.shape[1] else 0, _CHUNK):
        sl = slice(lo, min(lo + _CHUNK, w.shape[0]))
        src, tgt, ct = rows["src"][sl], rows["tgt"][sl], rows["cam_t"][sl]
        g = _reproject_from(
            {k: v[src] for k, v in pts.items()},
            *relative_pose(R[src], t[src], R[tgt], t[tgt]), geo["k_params"][ct],
            params["alpha"][ct], *(None if x is None else x[ct] for x in opt),
        )  # fmt: skip
        u, v, hw_t = g["u"], g["v"], hw[tgt]
        ok = pad[src] & g["valid"] & (u >= 0) & (u < hw_t[:, 1:2])
        ok = ok & (v >= 0) & (v < hw_t[:, 0:1])
        drop = _hidden_mask(canvases, coef, tgt, u, v, ok, hw_t, zmin, g["Zs"])
        w[sl] = (~drop).to(torch.uint8)
        acc[0], acc[1] = acc[0] + drop.sum(), acc[1] + ok.sum()
    if hidden is not None:
        hidden.append(float(acc[0] / acc[1].clamp(min=1)))
    return w


@torch.no_grad()
def refit_edge_mask(epo, params, use_vis):
    """Keep edges whose median visible error is at most 1.4826x the scene median.

    Args:
        epo: Solved ``EPOLM`` with isotropic distance fields.
        params: Final solver parameters (poses, intrinsics, per-edge depths).
        use_vis: Exclude projections hidden by :func:`visible_edges`.

    Returns:
        ``(N, P)`` bool mask, or ``None`` without visible residuals.
    """
    vw = visible_edges(epo, params) if use_vis else None
    geo = with_principal_point(params, epo._geo())
    rows, pad = epo._rows, geo["pad"].bool()
    R, t = quat_to_rotmat(params["q"]), params["t"]
    zmin, starts = float(epo.sampled_depth.min_depth), rows["starts"]
    cams = (params.get("k1"), params.get("k2"), geo.get("aspect"))
    med, all_r = torch.full(pad.shape, float("nan"), device=pad.device), []
    for i in range(pad.shape[0]):
        sel = pad[i]
        if not bool(sel.any()) or starts[i] == starts[i + 1]:
            continue
        rs = []
        for lo in range(starts[i], starts[i + 1], _CHUNK):
            sl = slice(lo, min(lo + _CHUNK, starts[i + 1]))
            args = _row_inputs(params, geo, rows, sl, R, t)
            cs, ct = rows["cam_s"][sl], rows["cam_t"][sl]
            opt = [None if v is None else v[c] for v in cams for c in (cs, ct)]
            out = _residual_terms(*args, 1.0, 1.0, zmin, *opt, need_jac=False)
            ok_v = out[3] & (out[1] < 1e3) & (True if vw is None else vw[sl] > 0)
            rs.append(torch.where(ok_v[:, sel], out[1][:, sel].float(), float("nan")))
        rc = torch.cat(rs, 0)
        med[i, sel] = torch.nanmedian(rc, dim=0).values
        all_r.append(rc[torch.isfinite(rc)].cpu())
    cat = torch.cat(all_r) if all_r else torch.empty(0)
    if not cat.numel():
        return None
    return pad & torch.isfinite(med) & (med <= max(1.4826 * float(cat.median()), 1e-3))
