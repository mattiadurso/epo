"""Mutual nearest-edge check: which edges to drop before the last stage.

Per row (source -> target) and edge: project the edge into the target with
the current cameras and depth, step to the nearest target edge along the
distance field's gradient (``s = p - r grad / |grad|``), lift ``s`` with the
target's 3DFM depth (times the target's median edge correction ``1 + a``)
and project it back into the source. The row votes against the edge when
the return point misses it by more than ``tau = tau0 + kpar f b / z`` px
(``f`` the source focal, ``b`` the baseline, ``z`` the row's median edge
depth: a relative depth error ``kpar`` moves the return point by about
``kpar f b / z``). An edge voted against by at least half of its valid rows
(each row counted with its pair's cost weight ``rows["w"]``) is dropped: its
nearest target edge is, mostly, another edge's.

:func:`mutual_weights` is the same check without its two cuts, for the soft
check of ``EPOLM.forward``'s ``mutual_check={"soft": True}``: a row's vote
rises smoothly from 0 at ``d = tau / 2`` to 1 at ``1.5 tau``, and an edge's
weight falls smoothly from 1 at a quarter of failing votes to 0 at three
quarters. Why: with the cut, a 1e-6 change of the cameras before the check
flips 1-2 % of the decisions and moves ETH3D lounge's end anywhere in 42-62
AUC@1; with the same decisions replayed it ends within 0.3.
"""

import torch
import torch.nn.functional as F

from epo.lm_helpers.residuals import (
    _reproject_from,
    _reproject_rows,
    sample_dt_with_grad,
)
from epo.lm_helpers.rotations import quat_to_rotmat, relative_pose
from epo.lm_helpers.scatter import scatter_add, scatter_plan
from epo.lm_helpers.system import (
    _image_sources,
    _row_aspect,
    _row_inputs,
    _row_k1,
    _target_args,
    row_cameras,
    with_principal_point,
)
from epo.triton_dev.dispatch import kernel, on_triton

mutual_codes_triton = kernel("epo.triton_dev.lm_helpers.mutual", "mutual_codes_triton")

# The soft check's bands (module doc): a row's vote over d / tau, an edge's
# weight over its failing fraction of the votes.
ROW_BAND = (0.5, 1.5)
EDGE_BAND = (0.25, 0.75)


@torch.no_grad()
def mutual_drop(params, geo, rows, depth_maps, min_depth, **kw):
    """``(N, P)`` bool: the valid edges failing the mutual check.

    Arguments as :func:`_vote_sums`.
    """
    return vote(*_vote_sums(params, geo, rows, depth_maps, min_depth, **kw))


@torch.no_grad()
def mutual_weights(params, geo, rows, depth_maps, min_depth, **kw):
    """``(N, P)`` float: each valid edge's weight in the soft check (module
    doc; 0 on the invalid edges, 1 on a valid edge without a vote).

    Arguments as :func:`_vote_sums`.
    """
    fail, tot, pad = _vote_sums(
        params, geo, rows, depth_maps, min_depth, soft=True, **kw
    )
    w = 1 - _smoothstep(fail / tot.clamp(min=1e-12), *EDGE_BAND)
    return torch.where(tot > 0, w, torch.ones_like(w)) * pad


def _vote_sums(
    params, geo, rows, depth_maps, min_depth, tau0=1.0, kpar=0.05, chunk=128,
    soft=False,
):  # fmt: skip
    """``(fail, tot, pad)``: per edge, the weighted failing and valid votes.

    Args:
        params: the LM state (``q``, ``t``, ``alpha``, per-pixel ``a``;
            optionally ``k1``, ``k2``, ``c``).
        geo: the fixed inputs of :func:`lm_helpers.system.lm_system`.
        rows: the rows of :func:`lm_helpers.rows.build_rows`.
        depth_maps: per-image ``(H, W)`` 3DFM depth maps, in image index
            order; NaN or non-positive where invalid.
        min_depth: lower clamp of the corrected depth.
        tau0: return distance allowed at zero baseline, px.
        kpar: relative depth error the threshold allows for (module doc).
        chunk: rows per batch (memory knob).
        soft: the rows' votes are the soft check's (module doc).
    """
    geo = with_principal_point(params, geo)
    R, t = quat_to_rotmat(params["q"]), params["t"]
    pad = geo["pad"]
    maps = [m.to(pad.device).float() for m in depth_maps]
    Hm, Wm = max(m.shape[0] for m in maps), max(m.shape[1] for m in maps)
    nan = float("nan")
    Dm = torch.stack(
        [F.pad(m, (0, Wm - m.shape[1], 0, Hm - m.shape[0]), value=nan) for m in maps]
    )
    a = torch.where(pad, params["a"], torch.nan)
    ctx = {"Dm": Dm, "a_med": torch.nanmedian(a, dim=1).values.nan_to_num(0.0)}
    # Camera centres (a TF32 matmul under EPO's precision, as measured).
    ctx["C"] = -(R.transpose(1, 2) @ t[..., None])[..., 0]
    ctx.update(min_depth=min_depth, tau0=tau0, kpar=kpar, soft=soft)
    # The forward projections' source half, once per image (not per row).
    ctx["src_img"] = _image_sources(params, geo, rows, min_depth)
    votes = _chunk_votes
    if on_triton(pad, when=params["a"].dtype == torch.float32):
        ctx["row_cols"] = _row_columns(params, geo, rows, ctx)
        votes = _chunk_votes_fused
    fail = torch.zeros(pad.shape, device=pad.device)
    tot = torch.zeros(pad.shape, device=pad.device)
    M = rows["src"].shape[0]
    w = rows.get("w")  # a down-weighted pair votes with its cost weight
    src_all = rows["src"]
    try:
        src_ver = src_all._version
    except RuntimeError:
        src_ver = None
    plan_key = (chunk, M)
    plans_cache = rows.setdefault("mutual_plans", {})
    cached = plans_cache.get(plan_key)
    if (
        src_ver is not None
        and cached is not None
        and cached[0] is src_all
        and cached[1] == src_ver
    ):
        chunk_plans = cached[2]
    else:
        chunk_plans = [
            scatter_plan(src_all[s0 : min(s0 + chunk, M)]) for s0 in range(0, M, chunk)
        ]
        if src_ver is not None:
            plans_cache[plan_key] = (src_all, src_ver, chunk_plans)
    for ci, s0 in enumerate(range(0, M, chunk)):
        sl = slice(s0, min(s0 + chunk, M))
        bad, ok = votes(params, geo, rows, sl, R, t, ctx)
        bad, ok = bad.float(), ok.float()
        if w is not None:
            ws = w[sl].float()[:, None]
            bad, ok = bad * ws, ok * ws
        # Planned scatter, not index_add_: its float atomics summed the
        # weighted votes in a run-dependent order, and the >= 0.5 vote flips
        # on last-bit differences -> EPO-LM's only run-to-run variation.
        plan = chunk_plans[ci]
        scatter_add(fail, plan, bad)
        scatter_add(tot, plan, ok)
    return fail, tot, pad


def vote(fail, tot, pad):
    """Drop a valid edge failing in at least half of its valid rows (none: keep)."""
    return (tot > 0) & (fail >= 0.5 * tot) & pad


def _chunk_votes(params, geo, rows, sl, R, t, ctx):
    """``(bad, ok)``, ``(m, P)``: the check ran / failed, for the rows ``sl``."""
    inputs = _row_inputs(params, geo, rows, sl, R, t)
    xy, z, aa, b, k_s, al_s, k_t, al_t, R_s, t_s, R_t, t_t = inputs[:12]
    dt, tgt, hw_t, pad_s = inputs[12:]
    k1_s, k1_t = _row_k1(params, rows, sl)
    k2_s, k2_t = _row_k1(params, rows, sl, "k2")
    as_s, as_t = _row_aspect(geo, rows, sl)
    zmin = ctx["min_depth"]
    src = {k: v[rows["src"][sl]] for k, v in ctx["src_img"].items()}
    rel = relative_pose(R_s, t_s, R_t, t_t)
    g = _reproject_from(src, *rel, k_t, al_t, k1_t, k2_t, as_t)
    u, v = g["u"], g["v"]
    Ht, Wt = hw_t[:, 0:1].to(u.dtype), hw_t[:, 1:2].to(u.dtype)
    inside = (u >= 0) & (u < Wt) & (v >= 0) & (v < Ht)
    ok = pad_s & g["valid"] & torch.isfinite(u) & torch.isfinite(v) & inside
    u0, v0 = torch.where(ok, u, 0 * u), torch.where(ok, v, 0 * v)
    # ``tgt`` is the per-edge field index with oriented fields (the check
    # then steps along the oriented field); the depth lookup needs the image.
    r, gx, gy, sat = sample_dt_with_grad(dt, tgt, u0, v0, return_sat=True)
    gn = torch.sqrt(gx * gx + gy * gy).clamp(min=1e-6)
    su, sv = u0 - r * gx / gn, v0 - r * gy / gn
    zt, zok = _target_depth(ctx, rows["tgt"][sl], su, sv)
    # Back into the source: every source / target argument swapped.
    gb = _reproject_rows(
        torch.stack([su, sv], -1), zt, torch.zeros_like(zt),
        torch.zeros_like(zt[:, :1]), k_t, al_t, k_s, al_s, R_t, t_t, R_s, t_s,
        zmin, k1_t, k1_s, k2_t, k2_s, as_t, as_s,
    )  # fmt: skip
    d = torch.hypot(gb["u"] - xy[..., 0], gb["v"] - xy[..., 1])
    zc = torch.where(ok, g["zc"], torch.nan)
    tau = _threshold(ctx, rows, sl, zc, g["f_s"][:, 0])
    hard = ~zok | ~gb["valid"] | ~torch.isfinite(d) | sat
    return _row_votes(ctx, ok, hard, d, tau), ok


def _row_columns(params, geo, rows, ctx):
    """Every row's inputs to the fused kernel (``_chunk_votes_fused``): the
    gathers and elementwise ops ``_chunk_votes`` runs per batch, run once.
    """
    tgt = rows["tgt"]
    _, fld, hw_t = _target_args(geo, rows, slice(None), tgt, rows["cam_t"])
    return {
        "src": rows["src"], "tgt": tgt, "fld": fld.contiguous(),
        "bins": geo.get("dt_bins"), **row_cameras(params, geo, rows),
        "hw_t": hw_t.contiguous(), "zscale": 1 + ctx["a_med"][tgt],
        "f_s": ctx["src_img"]["f_s"][rows["src"]][:, 0], "has_k2": "k2" in params,
    }  # fmt: skip


def _chunk_votes_fused(params, geo, rows, sl, R, t, ctx):
    """:func:`_chunk_votes` with its per-edge chain in one kernel
    (:mod:`triton_dev.lm_helpers.mutual`): the same ``(bad, ok)``.
    """
    src, tgt = rows["src"][sl], rows["tgt"][sl]
    R_s, t_s, R_t, t_t = R[src], t[src], R[tgt], t[tgt]
    rel_f = relative_pose(R_s, t_s, R_t, t_t)
    rel_b = relative_pose(R_t, t_t, R_s, t_s)
    cols = {k: v[sl] if torch.is_tensor(v) else v for k, v in ctx["row_cols"].items()}
    code, du, dv, zc = mutual_codes_triton(
        ctx["src_img"], geo, cols, rel_f, rel_b, ctx["Dm"], ctx["min_depth"]
    )
    d = torch.hypot(du, dv)
    tau = _threshold(ctx, rows, sl, zc, cols["f_s"])
    ok = code > 0
    return _row_votes(ctx, ok, (code == 1) | ~torch.isfinite(d), d, tau), ok


def _row_votes(ctx, ok, hard, d, tau):
    """``(m, P)`` votes against the checked edges ``ok``: 1 where ``hard``
    (no return point), else ``d > tau`` (bool), or with ``ctx["soft"]`` its
    smooth version (float, module doc).
    """
    if not ctx["soft"]:
        return ok & (hard | (d > tau[:, None]))
    x = _smoothstep(d / tau[:, None], *ROW_BAND)
    return torch.where(hard, torch.ones_like(x), x) * ok


def _smoothstep(x, lo, hi):
    """0 below ``lo``, 1 above ``hi``, the cubic ``3u^2 - 2u^3`` between."""
    u = ((x - lo) / (hi - lo)).clamp(0, 1)
    return u * u * (3 - 2 * u)


def _target_depth(ctx, tgt, su, sv):
    """Corrected 3DFM depth of the target at the nearest pixel of ``(su, sv)``.

    Returns ``(depth, valid)``; an invalid depth is replaced by 1 (finite)
    and fails the check through ``valid``.
    """
    Dm = ctx["Dm"]
    Hm, Wm = Dm.shape[1:]
    ui = (su + 0.5).floor().long().clamp(0, Wm - 1)
    vi = (sv + 0.5).floor().long().clamp(0, Hm - 1)
    zt = Dm[tgt[:, None].expand_as(ui), vi, ui] * (1 + ctx["a_med"][tgt])[:, None]
    zok = torch.isfinite(zt) & (zt > 0)
    return torch.where(zok, zt, torch.ones_like(zt)), zok


def _threshold(ctx, rows, sl, zc, f_s):
    """Per-row ``tau = tau0 + kpar f b / z`` (module doc), from the source
    depths ``zc`` of the checked edges (NaN elsewhere) and focals ``f_s``.
    """
    C = ctx["C"]
    base = (C[rows["src"][sl]] - C[rows["tgt"][sl]]).norm(dim=-1)
    zbar = torch.nanmedian(zc, dim=1).values.nan_to_num(1.0)
    return ctx["tau0"] + ctx["kpar"] * f_s * base / zbar
