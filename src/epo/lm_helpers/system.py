"""Assembly of the normal equations from the rows.

Walks the rows in groups, turns each row into its ``16 x 16`` block
``sum_p w J^T J`` and its ``16`` gradient entries ``sum_p w J^T r`` (22 in
the extended layout of :mod:`lm_helpers.layout`), and scatters them into the
dense camera system of ``6N + 5C`` unknowns (pose; focal scale, radial
``k1``, ``k2`` and principal point per camera; plus ``2N`` with per-image
depth). The global
Jacobian is never materialised. With per-pixel depth each edge's own terms
(``h = sum w J_a^2``, ``g_a = sum w J_a r`` and the coupling ``V = sum w
J_a J_c``) go into the landmark storage that
:func:`lm_helpers.solve.solve_schur` eliminates.
"""

import torch

from epo.lm_helpers.residuals import _source_points, lm_row_blocks, lm_row_terms
from epo.lm_helpers.rotations import quat_to_rotmat, relative_pose
from epo.lm_helpers.scatter import scatter_add, scatter_plan
from epo.triton_dev.dispatch import kernel, on_triton

lm_rows_blocks_triton = kernel(
    "epo.triton_dev.lm_helpers.system.blocks", "lm_rows_blocks_triton"
)
lm_rows_dt_tgt_triton = kernel(
    "epo.triton_dev.lm_helpers.system.blocks", "lm_rows_dt_tgt_triton"
)
lm_rows_feat_pose_tgt_triton = kernel(
    "epo.triton_dev.lm_helpers.system.blocks", "lm_rows_feat_pose_tgt_triton"
)
lm_rows_depth_only_triton = kernel(
    "epo.triton_dev.lm_helpers.system.blocks", "lm_rows_depth_only_triton"
)
lm_rows_cost_triton = kernel(
    "epo.triton_dev.lm_helpers.system.cost", "lm_rows_cost_triton"
)
lm_feat_norms_triton = kernel(
    "epo.triton_dev.lm_helpers.system.cost", "lm_feat_norms_triton"
)
precompute_source_rays_triton = kernel(
    "epo.triton_dev.lm_helpers.system.common", "precompute_source_rays_triton"
)

_COMPILED = {}
_FEAT_TGT_CAP_BYTES = int(512 * 2**20)  # cap per-chunk (hp, gp) scratch VRAM
_DT_TGT_CAP_BYTES = int(512 * 2**20)  # cap per-chunk DT target-major scratch VRAM
# Per-target DT (+ optional site) lookup footprint above which target-major
# adjoint grouping pays off; below it, direct per-row blocks keep L2 hot and
# avoid FP32 adjoint rounding drift on small-canvas SLAM windows.
_DT_TGT_MIN_TARGET_BYTES = int(8 * 2**20)


def dt_tgt_target_bytes(dt_fields, dt_k=1, site=None):
    """Per-target DT (+ optional tangent site) lookup footprint in bytes."""
    n_bytes = (
        int(dt_k)
        * int(dt_fields.shape[-2])
        * int(dt_fields.shape[-1])
        * dt_fields.element_size()
    )
    if site is not None:
        n_bytes += (
            int(site.shape[-3])
            * int(site.shape[-2])
            * int(site.shape[-1])
            * site.element_size()
        )
    return n_bytes


def dt_tgt_eligible(dt_fields, dt_k=1, site=None):
    """Whether per-target lookup tables warrant target-major DT adjoint grouping."""
    return dt_tgt_target_bytes(dt_fields, dt_k, site) >= _DT_TGT_MIN_TARGET_BYTES


def lm_system(
    params, geo, rows, n_params, num_pairs, need_jac=True, clamp_max=10.0,
    huber_delta=1.0, min_depth=1e-3, chunk_rows=512, compiled=False,
    landmarks=True, backend="triton", row_cost=None, depth_only=False,
    pose_only=False, scale_only=False, scale_lens=None,
):  # fmt: skip
    """Full-batch EPO cost and, optionally, its Gauss-Newton system.

    Args:
        params: dict ``q (N, 4)``, ``t (N, 3)``, ``alpha (C,)`` and either
            ``ab (N, 2)`` (per-image depth) or ``a (N, P)`` (per-pixel);
            optionally ``k1``, ``k2`` (``(C,)`` radial terms) and ``c``
            (``(C, 2)`` principal point, replacing ``geo``'s).
        geo: dict ``k_params (C, 3)``, ``edges (N, P, 2)``, ``depth (N, P)``,
            ``pad (N, P)`` bool, ``hw (N, 2)``, ``dt_fields (N, 1, Hc, Wc)``
            and optionally ``aspect (C,)``, each camera's fixed ``f_y / f_x``
            (the image resize's anisotropy, EPO's ``CameraModule.aspect``;
            absent: square pixels), and ``live (N,)`` int32, image ``i``
            having no valid edge at ``p >= live[i]`` (the Triton passes skip
            those edge blocks), and ``site (N, Hc, Wc, 3)``, the maps of
            :func:`lm_helpers.tangent.site_maps` (sub-pixel point-to-tangent
            residual in place of the field's), and ``feat``, the
            featuremetric term's maps, point mask, source features and
            cutoff (:func:`_row_feat`). The torch chain adds the term to
            the field's; the Triton kernels score the feature points alone
            (``EPOLM._feature_stage`` empties ``pad``), and a pass that
            records the residual norms (``feat["record"]``) takes the torch
            chain.
        rows: output of :func:`lm_helpers.rows.build_rows`, optionally with
            ``w`` (``(M,)``), each row's pair weight
            (``EPOLM.retest_pairs``), which scales the row's cost and IRLS
            weights.
        n_params: size of the dense system: ``8N + 5C`` with per-image
            depth, ``6N + 5C`` (cameras only) with per-pixel depth.
        num_pairs: number of viewgraph pairs (cost normaliser, as EPO); the
            sum of the pair weights with ``rows["w"]``.
        need_jac: build the normal equations, not only the cost.
        clamp_max: Residual clamp in px, as EPO.
        huber_delta: Huber threshold in px, as EPO.
        min_depth: Lower clamp of the corrected depth.
        chunk_rows: Rows per chunk of the cost-only and per-image-depth passes
            (bounds the ``(m, P, 16)`` Jacobian of the torch path).
        compiled: Use the ``torch.compile`` version of the torch row chain.
        landmarks: With per-pixel depth, also build the landmark terms (not
            needed while the depths are frozen).
        backend: ``"triton"`` uses the fused kernels of
            ``triton_dev.lm_helpers.system`` where they run (per-pixel depth,
            :func:`triton_dev.dispatch.on_triton`) and the reference chain of
            :mod:`lm_helpers.residuals` elsewhere; ``"torch"`` always that chain.
        row_cost: A dict (Triton only). A pass that scores the rows stores
            each row's cost and valid count in it; a Jacobian pass at the same
            parameters, clamp and threshold takes them from it instead of
            scoring the rows again. Every Triton pass scores all rows in one
            batch, so the values (and the cost) are the same either way.
        depth_only: When ``True`` (with ``landmarks=True`` on Triton without
            ``feat``), build only ``land['h']`` and ``land['g']`` (cameras
            frozen, no ``H/g/V``).
        pose_only: When ``True`` (on Triton with per-pixel depth), intrinsics
            are held frozen so intrinsic Jacobian columns and ``EXT`` tiles are
            omitted and frozen intrinsic ``V`` rows are zeroed once.
        scale_only: When ``True`` (with ``landmarks=False`` on Triton DT),
            reduce per-edge depth scale terms directly per row and aggregate by
            source lens into ``{"h_s", "g_s", "Hcs"}`` without allocating ``V``.
        scale_lens: ``(image_lens (N,), n_lens)`` mapping each image to its
            lens group ``0..n_lens-1`` when ``scale_only=True``.

    Returns:
        ``(cost, H, g, land)`` with ``cost`` in float64 equal to EPO's loss
        (mean over pairs of the two per-direction masked-mean Huber terms).
        ``H``/``g`` (float64) are ``None`` without ``need_jac``; ``land`` is
        the landmark storage of :func:`_new_landmarks` with per-pixel depth
        and ``landmarks``, ``None`` otherwise. ``H``, ``g`` and ``land`` are
        all divided by ``num_pairs`` like the cost, except ``land["V"]``:
        a pass over it costs as much as the Schur GEMMs, so it stays
        unscaled and ``land["v_scale"]`` carries the ``1 / num_pairs``.
    """
    device, dtype = geo["edges"].device, geo["edges"].dtype
    geo = with_principal_point(params, geo)
    R, t = quat_to_rotmat(params["q"]), params["t"]
    per_pixel = "a" in params
    triton = on_triton(geo["edges"], when=backend == "triton" and per_pixel)
    feat = geo.get("feat")
    if feat is not None and (feat.get("record") is not None or not _feat_triton(feat)):
        triton = False
    # Multi-lens scale-only mode avoids allocating/writing per-edge V on Triton DT;
    # unsupported callers (torch backend, feat, or missing lens map) fall back to
    # full landmarks so _scale_direction still receives the depth coupling terms.
    triton_scale_only = bool(
        need_jac
        and per_pixel
        and scale_only
        and scale_lens is not None
        and not landmarks
        and not depth_only
        and triton
        and feat is None
    )
    build_land = (
        need_jac and per_pixel and (landmarks or (scale_only and not triton_scale_only))
    )
    if not triton:
        # 0-d tensors: a float would be baked in, recompiling every clamp stage
        clamp_max = torch.as_tensor(clamp_max, device=device, dtype=dtype)
        huber_delta = torch.as_tensor(huber_delta, device=device, dtype=dtype)
    land = None
    triton_depth_only = depth_only and build_land and triton and feat is None
    triton_pose_only = bool(pose_only and triton and not triton_depth_only)
    if triton_depth_only:
        N, P = params["a"].shape
        land = {
            "h": torch.zeros(N, P, device=device, dtype=dtype),
            "g": torch.zeros(N, P, device=device, dtype=dtype),
        }
    elif build_land:  # the Triton pass overwrites V's rows, the torch one adds
        # (edge lists write only their edges' entries: the rest must be zero)
        lst = None if feat is None else feat.get("list")
        over = triton and lst is None
        if lst is None or feat.get("list_generation") is None:
            list_gen = None
        else:
            l_ptr = lst["csr_p"].data_ptr() if "csr_p" in lst else lst["idx"].data_ptr()
            list_gen = (feat["list_generation"], l_ptr)
        live = lst.get("live") if lst is not None else geo.get("live")
        land = _new_landmarks(
            rows, *params["a"].shape, n_params, device, dtype, over,
            pose_only=triton_pose_only, live=live, triton=triton,
            list_gen=list_gen,
        )  # fmt: skip
    groups = (
        _scale_groups(rows, chunk_rows)
        if triton_scale_only
        else _groups(rows, build_land, chunk_rows)
    )
    kw = {"clamp_max": clamp_max, "huber_delta": huber_delta, "min_depth": min_depth}
    cost, blocks, scale_parts = (
        torch.zeros((), device=device, dtype=torch.float64),
        [],
        [],
    )
    if triton:
        # All rows in one batch: the relative poses, then the row costs and
        # valid counts (one launch), unless the line search's trial point
        # already scored them; the Jacobian kernels then walk the groups.
        src, tgt = rows["src"], rows["tgt"]
        rel = relative_pose(R[src], t[src], R[tgt], t[tgt])
        if not row_cost or "c" not in row_cost:
            row_cost = _triton_cost(params, geo, rows, rel, row_cost, **kw)
        c = row_cost["c"] if "w" not in rows else row_cost["c"] * rows["w"]
        cost = c.double().sum()
        if not need_jac:
            return cost / num_pairs, None, None, None
        if triton_depth_only:
            for group in groups:
                if group[3]:
                    _group_depth_only_triton(
                        params, geo, rows, group, rel, land, row_cost, **kw
                    )
            for k in ("h", "g"):
                land[k] /= num_pairs
            return cost / num_pairs, None, None, land
    feat_lst = None if feat is None else feat.get("list")
    use_feat_pose_tgt = bool(
        triton
        and need_jac
        and triton_pose_only
        and feat is not None
        and (feat_lst is None or "csr_p" in feat_lst)
    )
    use_dt_tgt = bool(
        triton
        and need_jac
        and not triton_depth_only
        and feat is None
        and dt_tgt_eligible(geo["dt_fields"], geo.get("dt_k", 1), geo.get("site"))
        and (
            not (build_land or triton_scale_only)
            or all(g[3] for g in groups)
            or not any(g[3] for g in groups)
        )
    )
    if use_feat_pose_tgt:
        tgt_land = land if (build_land and any(g[3] for g in groups)) else None
        blocks.append(
            _feat_pose_tgt_triton(params, geo, rows, rel, tgt_land, row_cost, **kw)
        )
    elif use_dt_tgt:
        any_free = any(g[3] for g in groups)
        tgt_land = land if (build_land and any_free) else None
        tgt_scale = bool(triton_scale_only and any_free)
        b = _dt_tgt_triton(
            params, geo, rows, rel, tgt_land, row_cost, **kw,
            pose_only=triton_pose_only, scale_only=tgt_scale,
        )  # fmt: skip
        if tgt_scale:
            scale_parts.append((slice(0, rows["src"].shape[0]), b[2]))
            b = b[:2]
        blocks.append(b)
    else:
        for group in groups:
            # Per group: the per-row local blocks (Hb, gb), scattered into the
            # global H, g through gidx (and the row costs on the torch path).
            g_land = land if build_land and group[3] else None
            g_scale = triton_scale_only and group[3]
            if triton:
                b = _group_triton(
                    params, geo, rows, group, rel, g_land, row_cost, **kw,
                    pose_only=triton_pose_only, scale_only=g_scale,
                )  # fmt: skip
                if g_scale:
                    scale_parts.append((group[0], b[2]))
                    b = b[:2]
            else:
                c_rows, b = _group_torch(
                    params, geo, rows, group, R, t, g_land, need_jac,
                    compiled=compiled, **kw,
                )  # fmt: skip
                cost += c_rows.double().sum()
            blocks.append(b)
    H = g = None
    if need_jac:
        H, g = _assemble(
            rows, blocks, per_pixel, (n_params, device, dtype), num_pairs,
            pose_only=triton_pose_only,
        )  # fmt: skip
    if triton_scale_only:
        n_sc = 16 if triton_pose_only else rows["n_cam"]
        land = _assemble_scale(
            rows, scale_parts, scale_lens, n_sc, (n_params, device, dtype), num_pairs
        )
    elif land is not None:
        for k in ("h", "g"):
            land[k] /= num_pairs
        land["v_scale"] = 1.0 / num_pairs
    return cost / num_pairs, H, g, land


def _scale_groups(rows, chunk_rows):
    """Chunked row groups preserving per-group ``free_depth`` for ``scale_only``."""
    out = []
    for sl, _, _, free in rows["groups"]:
        for s in range(sl.start, sl.stop, chunk_rows):
            out.append((slice(s, min(s + chunk_rows, sl.stop)), None, None, free))
    return out


def _groups(rows, landmark, chunk_rows):
    """The row slices a pass walks, ``(row slice, first image, last image +
    1, free depth)`` each.

    With ``landmark`` the landmark groups: runs of whole source images (rows
    are sorted by source), all with free or all with frozen depth, so a
    frozen group can skip the depth terms entirely. Without depth terms any
    slicing works: fixed chunks bound memory.
    """
    if landmark:
        return rows["groups"]
    starts = range(0, rows["src"].shape[0], chunk_rows)
    return [(slice(s, s + chunk_rows), None, None, False) for s in starts]


def _feat_triton(feat):
    """Whether the kernels take the featuremetric term: channel-last maps
    with a power-of-two channel count (the in-kernel tile).
    """
    C = feat["maps"].shape[-1]
    return C & (C - 1) == 0


def _row_feat_triton(geo, rows, sl):
    """The featuremetric term's per-row inputs of the kernels for rows
    ``sl`` (``triton_dev.lm_helpers.system.cost.lm_rows_cost_triton``): the
    maps and reference features whole, each row's map (``-1`` for a row
    sampling a pyramid level, which has no map: its points are masked, as
    :func:`_row_feat`), scale and the cutoff.
    """
    f = geo["feat"]
    tgt = rows["tgt"][sl]
    ftgt = tgt.to(torch.int32)
    if "dt_idx" in rows:
        if "slot_map" in f:
            ftgt = f["slot_map"][rows["dt_idx"][sl]].to(torch.int32)
        else:
            ftgt = torch.where(rows["dt_idx"][sl] == tgt, ftgt, ftgt.new_full((), -1))
    scale = f["scale"][tgt].to(torch.float32)
    lst = f.get("list")
    if lst is not None:  # the rows' edge lists (edge_lists)
        if sl == slice(None):
            lst_out = {
                "nidx": lst["nidx"],
                "n_off": lst["n_off"],
                "plan": lst.get("plans", {}).get((sl.start, sl.stop)),
            }
            if "idx" in lst:
                lst_out["idx"] = lst["idx"]
            if "csr_p" in lst:
                lst_out["csr_p"] = lst["csr_p"]
                lst_out["csr_off"] = lst["csr_off"]
                lst_out["tile_cache"] = lst.setdefault("tile_cache", {})
            lst = lst_out
        else:
            if "idx" not in lst:
                raise ValueError(
                    "csr_only edge list lacks 'idx'/'plans'; supported only with "
                    "full-slice CSR cost/pose_only kernels (partials=False)"
                )
            lst = {
                "idx": lst["idx"][sl],
                "nidx": lst["nidx"][sl],
                "n_off": lst["n_off"][sl],
                "plan": lst["plans"].get((sl.start, sl.stop)),
            }
    cut = f["cutoff_buf"][sl] if "cutoff_buf" in f else f["cutoff"]
    out = {"maps": f["maps"], "src": f["src"], "tgt": ftgt, "scale": scale,
           "cutoff": cut, "list": lst}  # fmt: skip
    if f.get("ray_x") is not None:
        out["ray_x"] = f["ray_x"]
        out["ray_y"] = f["ray_y"]
        out["ray_valid"] = f["ray_valid"]
    if sl == slice(None) and (lst is None or "csr_p" in lst):
        if f.get("handoff_write") is not None:
            out["handoff_write"] = f["handoff_write"]
        if f.get("handoff_read") is not None:
            out["handoff_read"] = f["handoff_read"]
    return out


def precompute_source_rays(params, geo, cam_idx, mask=None):
    """Precompute stage-wide SoA undistorted source rays ``(ray_x, ray_y,
    ray_valid)`` of shape ``(N, P)`` for fixed-intrinsics feature passes.

    Allocates a fresh ``ray_valid`` mask tensor without mutating ``mask`` or
    ``geo["pad"]``.
    """
    geo_pp = with_principal_point(params, geo)
    ci = cam_idx.to(geo_pp["k_params"].device)
    pad = geo_pp["pad"] if mask is None else mask
    k_img = geo_pp["k_params"][ci]
    al_img = params["alpha"][ci]
    asp = geo_pp.get("aspect")
    asp_img = None if asp is None else asp[ci]
    k1_img = params["k1"][ci] if "k1" in params else None
    k2_img = params["k2"][ci] if "k2" in params else None
    return precompute_source_rays_triton(
        geo_pp["edges"], pad, k_img, al_img, asp_img, k1_img, k2_img
    )


def lm_feat_norms(
    params, geo, rows, min_depth=1e-3, chunk_rows=2048, return_full=False
):
    """Valid featuremetric residual norms via Triton (for ``EPOLM._feature_cutoff``).

    Returns ``(n_compact, full)`` on eligible CUDA float32 per-pixel inputs
    (``full`` is ``None`` unless ``return_full=True``, in which case it is a
    list of ``(norms_chunk, valid_chunk)`` pairs covering all rows in ascending
    order), or ``None`` when the caller should use the torch recording path.
    """
    feat = geo.get("feat")
    per_pixel = "a" in params
    if (
        feat is None
        or not per_pixel
        or not on_triton(geo["edges"])
        or not _feat_triton(feat)
    ):
        return None
    geo = with_principal_point(params, geo)
    R, t = quat_to_rotmat(params["q"]), params["t"]
    src, tgt = rows["src"], rows["tgt"]
    M = src.shape[0]
    if M == 0:
        empty = torch.empty(0, device=geo["edges"].device, dtype=torch.float32)
        return empty, ([] if return_full else None)
    rel = relative_pose(R[src], t[src], R[tgt], t[tgt])
    compact = []
    full = [] if return_full else None
    lst = feat.get("list")
    if lst is not None and "idx" not in lst:
        raise ValueError(
            "csr_only edge list lacks 'idx'/'plans'; supported only with full-slice "
            "CSR cost/pose_only kernels (partials=False)"
        )
    L = geo["depth"].shape[1] if lst is None else lst["idx"].shape[1]
    # Bound per-chunk dense norm+valid scratch (~160 MiB max even at large P).
    step = max(1, min(int(chunk_rows), (1 << 25) // max(L, 1)))
    for lo in range(0, M, step):
        hi = min(lo + step, M)
        sl = slice(lo, hi)
        targs, kw = _kernel_args(
            params, geo, rows, sl, None, None, min_depth, 10.0, 1.0,
            tuple(x[sl] for x in rel),
        )  # fmt: skip
        order = (
            rows["torder"]
            if lo == 0 and hi == M
            else torch.argsort(tgt[sl], stable=True).to(torch.int32)
        )
        norms, valid = lm_feat_norms_triton(
            *targs,
            feat=kw["feat"],
            min_depth=min_depth,
            k1_s=kw["k1_s"],
            k1_t=kw["k1_t"],
            k2_s=kw["k2_s"],
            k2_t=kw["k2_t"],
            asp_s=kw["asp_s"],
            asp_t=kw["asp_t"],
            live=kw.get("live"),
            order=order,
        )
        compact.append(norms[valid])
        if return_full:
            full.append((norms, valid))
    n = torch.cat(compact) if len(compact) > 1 else compact[0]
    return n, full


def edge_lists(listed, valid, rows, *, csr_only=False, n_off=None):
    """Per-row edge lists of the featuremetric kernels, from an ``(M, P)``
    mask over all rows built outside them: a row projects and samples only
    its listed edges; its other ``valid`` edges count as past the Tukey
    cutoff (``n_off``, fixed), so the row's mean keeps its normaliser.
    ``geo["feat"]["list"] = None`` goes back to every edge.

    Always populates compact flat CSR fields (``csr_p``, ``csr_off``, ``nidx``,
    ``n_off``, ``live``, ``mask``, ``tile_cache``) without sorting ``(M, P)``.
    When ``csr_only=False`` (default), also populates legacy 2-D ``idx (M, K)``
    and per-group ``plans`` for non-pose-only / legacy callers.
    """
    M, P = listed.shape
    dev = listed.device
    nidx = listed.sum(1, dtype=torch.int32)
    csr_off = torch.zeros(M + 1, device=dev, dtype=torch.int64)
    if M > 0:
        torch.cumsum(nidx, 0, out=csr_off[1:])
    off_cpu = csr_off.tolist() if M > 0 else [0]
    total_nnz = int(off_cpu[-1])
    csr_p = torch.empty(total_nnz, device=dev, dtype=torch.int32)
    if total_nnz > 0:
        # Chunk nonzero() to bound transient (nnz_chunk, 2) int64 temp <= ~8 MB.
        chunk_rows = max(1, (512 * 1024) // max(P, 1))
        for r0 in range(0, M, chunk_rows):
            r1 = min(M, r0 + chunk_rows)
            s0, s1 = int(off_cpu[r0]), int(off_cpu[r1])
            if s1 > s0:
                csr_p[s0:s1] = listed[r0:r1].nonzero()[:, 1].to(torch.int32)
    if n_off is None:
        n_off = (valid & ~listed).sum(1, dtype=torch.int32)
    else:
        n_off = n_off.to(device=dev, dtype=torch.int32).contiguous()
    n_img = int(rows["vown"].shape[0])
    live = torch.zeros(n_img, device=dev, dtype=torch.int32)
    if M > 0 and csr_p.numel() > 0:
        has = nidx > 0
        last_pos = (csr_off[1:] - 1).clamp(min=0)
        row_max_p1 = torch.where(
            has,
            csr_p[last_pos] + 1,
            torch.zeros_like(nidx),
        )
        live.scatter_reduce_(
            0, rows["src"].long(), row_max_p1, reduce="amax", include_self=True
        )
    out = {
        "csr_p": csr_p,
        "csr_off": csr_off,
        "nidx": nidx,
        "n_off": n_off,
        "mask": listed,
        "live": live,
        "tile_cache": {},
    }
    if not csr_only:
        K = max(int(nidx.max().item()) if M > 0 else 0, 1)
        ar = torch.arange(P, device=dev, dtype=torch.int32)
        idx = torch.where(listed, ar, P).sort(1).values[:, :K].contiguous()
        slots = torch.arange(K, device=dev)
        plans = {}
        for sl, *_ in rows["groups"]:
            lo, hi = sl.start, min(sl.stop, M)
            on = slots[None] < nidx[lo:hi, None]  # the listed slots, row-major
            key = (rows["src"][lo:hi, None].long() * P + idx[lo:hi].long())[on]
            perm, uniq, counts = scatter_plan(key)
            flat = torch.nonzero(on.view(-1))[:, 0]  # row * K + slot, as key
            plans[(sl.start, sl.stop)] = (flat[perm], uniq, counts)
        out["idx"] = idx
        out["plans"] = plans
    return out


def _triton_cost(params, geo, rows, rel, row_cost, clamp_max, huber_delta, min_depth):
    """Every row's cost and valid count in one kernel launch, into
    ``row_cost`` (a dict; a new one when ``None``), which it returns.

    ``rel`` holds all rows' relative poses. Why one batch: the rounding of
    the batched 3x3 products of ``relative_pose`` and of the row sums of the
    per-block partials can change with the batch size, so values scored
    slice by slice would differ from pass to pass in the last bits; scored
    alike everywhere, a Jacobian pass can take the line search's. One launch
    also keeps the line search off the host (~0.25 ms per 512-row launch).
    """
    targs, kw = _kernel_args(
        params, geo, rows, slice(None), None, None, min_depth, clamp_max,
        huber_delta, rel,
    )  # fmt: skip
    kw["order"] = rows["torder"]  # target-major program order (L2 reuse)
    c_rows, cnt = lm_rows_cost_triton(*targs, **kw)
    row_cost = {} if row_cost is None else row_cost
    row_cost.update(c=c_rows, cnt=cnt)
    return row_cost


def _tgt_plan(rows, max_rows, use_dt_idx=False):
    """Cached immutable target-major chunk plan for target-major Jacobian kernels.

    Callers that replace or mutate ``rows["dt_idx"]`` must drop any captured
    CUDA graphs first (via :meth:`EPOLM._drop_graphs`), since cached plans are
    replaced in place on rebuild.
    """
    dt_idx = rows.get("dt_idx") if use_dt_idx else None
    plans = rows.setdefault("plans", {})
    key = ("tgt", max_rows, dt_idx is not None)
    cached = plans.get(key)
    if (
        cached is not None
        and cached[0] is dt_idx
        and (dt_idx is None or cached[1] == dt_idx._version)
    ):
        return cached[2]
    src = rows["src"]
    M = src.shape[0]
    dev = src.device
    if dt_idx is not None:
        torder = torch.argsort(dt_idx, stable=True).to(torch.int32)
    else:
        torder = rows.get("torder")
        if torder is None:
            torder = torch.argsort(rows["tgt"], stable=True).to(torch.int32)
    chunks = []
    max_c = 0
    for lo in range(0, M, max_rows):
        ord_c = torder[lo : min(lo + max_rows, M)]
        ord_c = ord_c.clone() if ord_c.data_ptr() % 16 != 0 else ord_c.contiguous()
        mc = ord_c.shape[0]
        if mc > max_c:
            max_c = mc
        s_c = src[ord_c]
        perm = torch.argsort(s_c.long() * max(M, 1) + ord_c.long())
        c_slots = perm.to(torch.int32).contiguous()
        s_sorted = s_c[perm]
        if mc > 0:
            cut = torch.nonzero(s_sorted[1:] != s_sorted[:-1])[:, 0] + 1
            ends = torch.tensor([mc], device=dev, dtype=cut.dtype)
            c_seg = torch.cat([cut.new_zeros(1), cut, ends]).to(torch.int32)
            c_src = s_sorted[c_seg[:-1]].to(torch.int32).contiguous()
        else:
            c_seg = torch.zeros(1, device=dev, dtype=torch.int32)
            c_src = torch.empty(0, device=dev, dtype=torch.int32)
        chunks.append((ord_c, c_slots, c_src, c_seg))
    seg_all = (
        _segments(rows, slice(0, M))
        if M > 0
        else torch.zeros(1, device=dev, dtype=torch.int32)
    )
    plan = (chunks, seg_all, max_c)
    plans[key] = (dt_idx, None if dt_idx is None else dt_idx._version, plan)
    return plan


def _feat_tgt_plan(rows, max_rows):
    """Cached partitioned target-major plan for :func:`lm_rows_feat_pose_tgt_triton`.

    Separates free-depth rows (``chunks_free``) from frozen-depth rows
    (``chunks_froz``) while preserving target-major L2 locality and 16-byte
    pointer alignment on every chunk slice.
    """
    plans = rows.setdefault("plans", {})
    key = ("feat_tgt_part", max_rows)
    plan = plans.get(key)
    if plan is not None:
        return plan
    src = rows["src"]
    M = int(src.shape[0])
    dev = src.device
    torder = rows.get("torder")
    if torder is None:
        torder = torch.argsort(rows["tgt"], stable=True).to(torch.int32)
    free_img = torch.tensor(rows["free_depth"], device=dev, dtype=torch.bool)
    row_free_b = (
        free_img[src] if M > 0 else torch.empty(0, device=dev, dtype=torch.bool)
    )
    row_free = row_free_b.to(torch.uint8).contiguous()
    if M > 0 and bool(row_free_b.all()):
        ord_free_all = torder.contiguous()
        ord_froz_all = torch.empty(0, device=dev, dtype=torch.int32)
    elif M > 0 and not bool(row_free_b.any()):
        ord_free_all = torch.empty(0, device=dev, dtype=torch.int32)
        ord_froz_all = torder.contiguous()
    else:
        mask_ord = row_free_b[torder.long()]
        ord_free_all = torder[mask_ord].contiguous()
        ord_froz_all = torder[~mask_ord].contiguous()

    chunks_free = []
    max_c = 0
    mf = int(ord_free_all.shape[0])
    for lo in range(0, mf, max_rows):
        ord_c = ord_free_all[lo : min(lo + max_rows, mf)]
        ord_c = ord_c.clone() if ord_c.data_ptr() % 16 != 0 else ord_c.contiguous()
        mc = int(ord_c.shape[0])
        if mc > max_c:
            max_c = mc
        s_c = src[ord_c.long()]
        perm = torch.argsort(s_c.long() * max(M, 1) + ord_c.long())
        c_slots = perm.to(torch.int32).contiguous()
        s_sorted = s_c[perm]
        if mc > 0:
            cut = torch.nonzero(s_sorted[1:] != s_sorted[:-1])[:, 0] + 1
            ends = torch.tensor([mc], device=dev, dtype=cut.dtype)
            c_seg = torch.cat([cut.new_zeros(1), cut, ends]).to(torch.int32)
            c_src = s_sorted[c_seg[:-1]].to(torch.int32).contiguous()
        else:
            c_seg = torch.zeros(1, device=dev, dtype=torch.int32)
            c_src = torch.empty(0, device=dev, dtype=torch.int32)
        chunks_free.append((ord_c, c_slots, c_src, c_seg))

    chunks_froz = []
    mz = int(ord_froz_all.shape[0])
    for lo in range(0, mz, max_rows):
        ord_f = ord_froz_all[lo : min(lo + max_rows, mz)]
        ord_f = ord_f.clone() if ord_f.data_ptr() % 16 != 0 else ord_f.contiguous()
        chunks_froz.append(ord_f)

    seg_all = (
        _segments(rows, slice(0, M))
        if M > 0
        else torch.zeros(1, device=dev, dtype=torch.int32)
    )
    plan_id = (id(rows), max_rows)
    plan = (chunks_free, chunks_froz, seg_all, row_free, max_c, plan_id)
    plans[key] = plan
    return plan


def _dt_tgt_triton(
    params, geo, rows, rel, land, row_cost, clamp_max, huber_delta, min_depth,
    pose_only=False, scale_only=False,
):  # fmt: skip
    """Full-row target-major DT pass with exact SE(3) adjoint elimination."""
    targs, kw = _kernel_args(
        params, geo, rows, slice(None), None, None, min_depth, clamp_max,
        huber_delta, rel,
    )  # fmt: skip
    inv_n = 1.0 / row_cost["cnt"].clamp(min=1).to(row_cost["c"].dtype)
    if "w" in rows:
        inv_n = inv_n * rows["w"]
    P = geo["depth"].shape[1]
    eff_ext = bool(rows["ext"] and not pose_only)
    eff_scale = bool(scale_only and land is None)
    n_red = 6 if pose_only else (16 if eff_ext else 10)
    n_own = 0 if land is None else (2 if pose_only else (7 if eff_ext else 4))
    nblk = max(1, (P + 127) // 128)
    per_row = nblk * (n_red * n_red + n_red + (2 + n_red if eff_scale else 0)) * 4
    if n_own:
        per_row += n_own * P * 4
    max_rows = min(65535, max(1, _DT_TGT_CAP_BYTES // max(per_row, 1)))
    plan = _tgt_plan(rows, max_rows, use_dt_idx=True)
    vdst = rows["vdst"] if land is not None else None
    if rows["ext"] and not pose_only and "lvl" in rows:
        kw["pp_scale_t"] = torch.exp2(-rows["lvl"].to(torch.float32))
    return lm_rows_dt_tgt_triton(
        *targs,
        inv_n,
        plan=plan,
        land=land,
        vdst=vdst,
        ext=rows["ext"],
        pose_only=pose_only,
        scale_only=eff_scale,
        **kw,
    )


def _feat_pose_tgt_triton(
    params, geo, rows, rel, land, row_cost, clamp_max, huber_delta, min_depth
):
    """Full-row target-major featuremetric pose-only pass."""
    targs, kw = _kernel_args(
        params, geo, rows, slice(None), None, None, min_depth, clamp_max,
        huber_delta, rel,
    )  # fmt: skip
    inv_n = 1.0 / row_cost["cnt"].clamp(min=1).to(row_cost["c"].dtype)
    if "w" in rows:
        inv_n = inv_n * rows["w"]
    P = geo["depth"].shape[1]
    max_rows = min(65535, max(1, _FEAT_TGT_CAP_BYTES // max(2 * P * 4, 1)))
    plan = _feat_tgt_plan(rows, max_rows)
    vdst = rows["vdst"] if land is not None else None
    return lm_rows_feat_pose_tgt_triton(
        *targs,
        inv_n,
        feat=kw["feat"],
        plan=plan,
        land=land,
        vdst=vdst,
        min_depth=min_depth,
        k1_s=kw["k1_s"],
        k1_t=kw["k1_t"],
        k2_s=kw["k2_s"],
        k2_t=kw["k2_t"],
        ext=rows["ext"],
        asp_s=kw["asp_s"],
        asp_t=kw["asp_t"],
        live=kw.get("live"),
    )


def _group_triton(
    params, geo, rows, group, rel, land, row_cost, clamp_max, huber_delta,
    min_depth, pose_only=False, scale_only=False,
):  # fmt: skip
    """``(Hb, gb)`` (or ``(Hb, gb, (hs, gs, vs))`` with ``scale_only``) of one
    group of rows with the fused kernel; with ``land``, it writes the depth
    terms into it directly.

    ``rel`` and ``row_cost`` are all rows' relative poses and row costs /
    valid counts (:func:`_triton_cost`): the kernel needs each row's
    valid-edge count (the ``1 / n_valid`` of the IRLS weight) up front.
    """
    sl = group[0]
    targs, kw = _kernel_args(
        params, geo, rows, sl, None, None, min_depth, clamp_max, huber_delta,
        tuple(x[sl] for x in rel),
    )  # fmt: skip
    inv_n = 1.0 / row_cost["cnt"][sl].clamp(min=1).to(row_cost["c"].dtype)
    if "w" in rows:  # the pair weights scale the IRLS weights of the row
        inv_n = inv_n * rows["w"][sl]
    vdst = rows["vdst"][sl] if land is not None else None
    if vdst is not None and rows["ext"] and not pose_only:
        # 11 int64 per row: a slice starting at an odd row is not 16-byte
        # aligned, and Triton would compile a second kernel for it mid-run.
        vdst = vdst.clone()
    has_list = "feat" in kw and kw["feat"].get("list") is not None
    if land is not None:
        kw["seg"] = _segments(rows, sl)
    elif not has_list:
        kw["seg"] = _segments(rows, sl, max_rows=8)
    else:
        kw["seg"] = None
    kw["ext"] = rows["ext"]
    kw["pose_only"] = pose_only
    kw["scale_only"] = scale_only
    if rows["ext"] and not pose_only and "lvl" in rows:
        kw["pp_scale_t"] = torch.exp2(-rows["lvl"][sl].to(torch.float32))
    return lm_rows_blocks_triton(*targs, inv_n, land=land, vdst=vdst, **kw)


def _group_depth_only_triton(
    params, geo, rows, group, rel, land, row_cost, clamp_max, huber_delta,
    min_depth,
):  # fmt: skip
    """Depth-only ``h, g`` pass for one free-depth group (:meth:`EPOLM._refit_depth`)."""
    sl = group[0]
    targs, kw = _kernel_args(
        params, geo, rows, sl, None, None, min_depth, clamp_max, huber_delta,
        tuple(x[sl] for x in rel),
    )  # fmt: skip
    inv_n = 1.0 / row_cost["cnt"][sl].clamp(min=1).to(row_cost["c"].dtype)
    if "w" in rows:
        inv_n = inv_n * rows["w"][sl]
    kw["seg"] = _segments(rows, sl)
    kw["ext"] = rows["ext"]
    lm_rows_depth_only_triton(*targs, inv_n, land, **kw)


def _kernel_args(
    params, geo, rows, sl, R, t, min_depth, clamp_max, huber_delta, rel=None
):  # fmt: skip
    """Positional and keyword arguments of the Triton row kernels for rows
    ``sl`` (``rel``: their relative poses, if already computed).
    """
    targs = _triton_row_args(params, geo, rows, sl, R, t, rel)
    kw = {"clamp_max": float(clamp_max), "huber_delta": float(huber_delta)}
    kw["min_depth"] = min_depth
    kw["k1_s"], kw["k1_t"] = _row_k1(params, rows, sl)
    kw["k2_s"], kw["k2_t"] = _row_k1(params, rows, sl, "k2")
    kw["asp_s"], kw["asp_t"] = _row_aspect(geo, rows, sl)
    if "dt_bins" in geo:  # oriented fields: per-edge field index
        kw["bins"], kw["n_fields"] = geo["dt_bins"][sl], geo["dt_k"]
    if "live" in geo:  # per image, no valid edge from there on: skipped
        kw["live"] = geo["live"]
    if "site" in geo:  # sub-pixel point-to-tangent residual
        kw["site"] = geo["site"]
    if "feat" in geo:  # the featuremetric term, on the feature points alone
        kw["feat"] = _row_feat_triton(geo, rows, sl)
    if "ew" in geo:  # the soft mutual check's per-edge weights
        kw["ew"] = geo["ew"]
    if "ph" in geo:  # the photometric shifts of the rows' lanes (lm_helpers.photo)
        kw["ph"] = geo["ph"][sl]
    if "pw" in geo:  # their cost weights (lm_helpers.photo)
        kw["pw"] = geo["pw"][sl]
    return targs, kw


def _segments(rows, sl, max_rows=None):
    """Boundaries of the runs of rows ``sl`` by source image, cached on ``rows``.

    From the Python row ranges ``rows["starts"]``, so no device sync; see
    :func:`triton_dev.lm_helpers.system.blocks.row_segments`. When ``max_rows``
    is set (valid only when ``NEED_LAND=False``), each source run is further
    subdivided into chunks of at most ``max_rows`` rows to balance source-lift
    reuse against SM parallelism.
    """
    cache = rows.setdefault("segments", {})
    lo, hi = sl.start, min(sl.stop, rows["starts"][-1])
    key = (lo, hi) if max_rows is None else (lo, hi, max_rows)
    if key not in cache:
        cuts = sorted({lo, hi, *(s for s in rows["starts"] if lo < s < hi)})
        if max_rows is not None:
            bounds = []
            for a, b in zip(cuts, cuts[1:], strict=False):
                bounds.extend(range(a, b, max_rows))
            bounds.append(hi)
            cuts = bounds
        seg = torch.tensor([c - lo for c in cuts], dtype=torch.int32)
        cache[key] = seg.to(rows["src"].device)
    return cache[key]


def _group_torch(
    params, geo, rows, group, R, t, land, need_jac, clamp_max, huber_delta,
    min_depth, compiled,
):  # fmt: skip
    """Cost and ``(Hb, gb)`` of one group of rows with the reference chain.

    ``clamp_max`` / ``huber_delta`` are 0-d tensors (see :func:`lm_system`).
    With ``land``, the per-edge depth terms are scattered into it by
    :func:`_landmark_group`.
    """
    args = _row_inputs(params, geo, rows, group[0], R, t)
    kw = {"clamp_max": clamp_max, "huber_delta": huber_delta, "min_depth": min_depth}
    kw["k1_s"], kw["k1_t"] = _row_k1(params, rows, group[0])
    kw["k2_s"], kw["k2_t"] = _row_k1(params, rows, group[0], "k2")
    kw["asp_s"], kw["asp_t"] = _row_aspect(geo, rows, group[0])
    if "site" in geo:  # sub-pixel point-to-tangent residual
        kw["site"], kw["site_idx"] = geo["site"], _site_idx(geo, rows, group[0])
        if "ph" in geo:  # the photometric shifts (lm_helpers.photo)
            kw["ph"] = geo["ph"][group[0]]
        if "pw" in geo:  # their cost weights (lm_helpers.photo)
            kw["pw"] = geo["pw"][group[0]]
    if "feat" in geo:  # the featuremetric term (EPOLM's coarse stages)
        kw["feat"] = _row_feat(geo, rows, group[0])
    if "ew" in geo:  # the soft mutual check's per-edge weights, per row
        kw["ew"] = geo["ew"][rows["src"][group[0]]]
    w = rows["w"][group[0]] if "w" in rows else None
    if not need_jac:
        c_rows = _row_terms_fn(compiled)(*args, **kw, need_jac=False)[0]
        return c_rows if w is None else c_rows * w, None
    kw["ext"] = rows["ext"]
    if rows["ext"] and "lvl" in rows:
        kw["pp_scale_t"] = torch.exp2(-rows["lvl"][group[0]].to(args[0].dtype))
    out = _row_terms_fn(compiled, blocks=True)(*args, **kw, need_land=land is not None)
    if w is not None:
        # Every output is linear in the row's IRLS weights, which the pair
        # weight scales (as the Triton kernel's inv_n).
        out = [x if x is None or i == 1 else x * w.view(-1, *[1] * (x.dim() - 1))
               for i, x in enumerate(out)]  # fmt: skip
    c_rows, _, Hb, gb, h_rows, ga_rows, Vt = out
    if land is not None:
        _landmark_group(land, rows, group, h_rows, ga_rows, Vt)
    return c_rows, (Hb, gb)


def _site_idx(geo, rows, sl):
    """``(m,)`` field slot (the target image, or a level slot) of rows ``sl``,
    the image index of :func:`lm_helpers.tangent.tangent_residual`.
    """
    tgt, cam_t = rows["tgt"][sl], rows["cam_t"][sl]
    return _target_args(geo, rows, sl, tgt, cam_t)[1]


def _row_feat(geo, rows, sl):
    """The featuremetric term's per-row inputs for rows ``sl``
    (:func:`lm_helpers.residuals._feature_terms`) from ``geo["feat"]``:
    ``maps (N, Hf, Wf, C)``, ``mask (N, P)`` (the measured edges), ``src (N,
    P, C)`` (their reference features), ``scale (N, 2)`` (map over working
    frame, per axis) and the Tukey ``cutoff``. A row that samples a pyramid
    level (``magnified_attach``) has no feature map there: its points are
    masked.
    """
    f = geo["feat"]
    src, tgt = rows["src"][sl], rows["tgt"][sl]
    mask = f["mask"][src]
    if "dt_idx" in rows:
        if "slot_map" in f:
            ftgt = f["slot_map"][rows["dt_idx"][sl]].long()
            mask = mask & (ftgt >= 0)[:, None]
            ftgt_safe = ftgt.clamp(min=0)
        else:
            mask = mask & (rows["dt_idx"][sl] == tgt)[:, None]
            ftgt_safe = tgt
    else:
        ftgt_safe = tgt
    out = {"maps": f["maps"], "tgt": ftgt_safe, "mask": mask, "src": f["src"][src]}
    cut = f["cutoff_buf"][sl] if "cutoff_buf" in f else f["cutoff"]
    out.update(scale=f["scale"][tgt], cutoff=cut, record=f.get("record"))
    out.update(record_full=f.get("record_full"))
    if f.get("list") is not None:  # the rows' edge lists (edge_lists)
        out.update(listed=f["list"]["mask"][sl], n_off=f["list"]["n_off"][sl])
    return out


def _row_terms_fn(compiled: bool, blocks: bool = False):
    """Return the row function, or its lazily built ``torch.compile`` version.

    Args:
        compiled: use ``torch.compile``.
        blocks: :func:`lm_row_blocks` (reduced in place) instead of
            :func:`lm_row_terms` (returns the Jacobian).
    """
    fn = lm_row_blocks if blocks else lm_row_terms
    if not compiled:
        return fn
    key = "blocks" if blocks else "terms"
    if key not in _COMPILED:
        _COMPILED[key] = torch.compile(fn, dynamic=True)
    return _COMPILED[key]


def _assemble(rows, blocks, per_pixel, shape, num_pairs, pose_only=False):
    """The dense ``(H, g)`` (float64, divided by ``num_pairs``) from the
    groups' per-row blocks; ``shape`` is ``(n_params, device, dtype)``.
    """
    n_params, device, dtype = shape
    if pose_only and per_pixel:
        n = 16
    else:
        n = rows["n_cam"] if per_pixel else rows["n_cam"] + 2  # per-image (a, b)
    # Accumulate in the working dtype (fp32 in EPO; each entry sums only
    # a few hundred terms); the solve upcasts.
    H = torch.zeros(n_params, n_params, device=device, dtype=dtype)
    g = torch.zeros(n_params, device=device, dtype=dtype)
    _accumulate_blocks(H, g, rows, blocks, n)
    H = H.double() / num_pairs
    H = 0.5 * (H + H.T)  # fp32 round-off leaves ~1e-5 relative asymmetry
    return H, g.double() / num_pairs


def _assemble_scale(rows, scale_parts, scale_lens, n, shape, num_pairs):
    """Aggregate per-row scale partials ``(hs, gs, vs)`` by source lens.

    Returns ``{"h_s": (C,), "g_s": (C,), "Hcs": (n_params, C)}`` in float64,
    divided once by ``num_pairs``. Accumulates in float64 using cached
    deterministic scatter plans on ``rows["plans"]`` (no host sync during CUDA
    graph replay).
    """
    n_params, device, _ = shape
    cams, C = scale_lens
    h_s = torch.zeros(C, device=device, dtype=torch.float64)
    g_s = torch.zeros(C, device=device, dtype=torch.float64)
    Hcs = torch.zeros(n_params * C, device=device, dtype=torch.float64)
    if scale_parts:
        hs_all = torch.cat([p[1][0] for p in scale_parts]).double()
        gs_all = torch.cat([p[1][1] for p in scale_parts]).double()
        vs_all = torch.cat([p[1][2][:, :n] for p in scale_parts]).double()
        free_sl = tuple((p[0].start, p[0].stop) for p in scale_parts)
        plans = rows.setdefault("plans", {})
        key = ("scale_only", n, n_params, C, free_sl)
        cached = plans.get(key)
        if cached is None or cached[0] is not cams or cached[1] != cams._version:
            src_free = torch.cat([rows["src"][p[0]] for p in scale_parts])
            gidx_free = torch.cat([rows["gidx"][p[0], :n] for p in scale_parts])
            lens = cams[src_free]
            p_l = scatter_plan(lens)
            p_cs = scatter_plan((gidx_free * C + lens[:, None]).reshape(-1))
            cached = (cams, cams._version, p_l, p_cs)
            plans[key] = cached
        _, _, p_l, p_cs = cached
        scatter_add(h_s, p_l, hs_all)
        scatter_add(g_s, p_l, gs_all)
        scatter_add(Hcs, p_cs, vs_all.reshape(-1))
    return {
        "h_s": h_s / num_pairs,
        "g_s": g_s / num_pairs,
        "Hcs": Hcs.view(n_params, C) / num_pairs,
    }


def _accumulate_blocks(H, g, rows, blocks, n):
    """Scatter-add the per-row ``n x n`` blocks of all groups into ``H``, ``g``.

    ``rows["gidx"]`` maps each local column to its global parameter; two
    local columns that share a parameter (a pair whose images share a camera)
    are summed, which is the correct Jacobian of the shared parameter. The
    groups cover the rows in order, so their blocks stack into one ``(M, n,
    n)``, scattered through a plan (:mod:`lm_helpers.scatter`) cached on
    ``rows``: deterministic, unlike ``index_add_``'s atomics.
    """
    Hb = torch.cat([b[0][:, :n, :n] for b in blocks])
    gb = torch.cat([b[1][:, :n] for b in blocks])
    plans = rows.setdefault("plans", {})
    key = ("H", n, H.shape[1])
    if key not in plans:
        gidx = rows["gidx"][:, :n]
        ri = gidx[:, :, None].expand(-1, -1, n).reshape(-1)
        ci = gidx[:, None, :].expand(-1, n, -1).reshape(-1)
        flat = ri * H.shape[1] + ci
        plans[key] = (scatter_plan(flat), scatter_plan(gidx.reshape(-1)))
    scatter_add(H.view(-1), plans[key][0], Hb.reshape(-1))
    scatter_add(g, plans[key][1], gb.reshape(-1))


def _new_landmarks(
    rows,
    N,
    P,
    n_c,
    device,
    dtype,
    overwrite=False,
    pose_only=False,
    live=None,
    triton=True,
    list_gen=None,
):
    """Landmark storage for one Jacobian pass, zero where the pass adds nothing.

    ``h``, ``g`` are ``(N, P)``: each edge's diagonal and gradient. ``V`` is
    the ``(n_vrows, P)`` coupling in the layout of
    :func:`lm_helpers.rows._landmark_layout`; ``gidx`` maps its rows to
    global parameters, padding to the dummy index ``n_c``.

    With ``overwrite`` (the Triton pass) only ``V``'s padding rows are
    zeroed: the kernel stores every other row over all ``P`` edges (each
    free-depth source runs with the depth terms, and a frozen source owns no
    rows), so a full zero-fill (4 GiB at 4096 pairs) would only be
    overwritten. For the same reason, row sets that carry a ``"land_buf"``
    dict (EPOLM's) reuse one ``V``: LM reads a pass's system only until the
    next pass, and a fresh ``V`` each pass kept two alive at once (the
    stage's first and the current one), 4 GiB more at the peak. Without it
    every pass returns its own ``V``. The torch path sums into ``V``: it
    zero-fills the reused one. The kernels never write a reused ``V``'s
    padding rows, so between Triton passes they stay zero
    (``"pad_zero"``).
    """
    gidx = torch.where(rows["land_gidx"] < 0, n_c, rows["land_gidx"])
    buf = rows.get("land_buf")
    if buf is not None:
        V = buf.get("V")
        if V is None or V.shape != (gidx.shape[0], P) or V.dtype != dtype:
            buf.clear()  # the old layout's buffer goes first
            V = buf["V"] = torch.empty(gidx.shape[0], P, device=device, dtype=dtype)
        if not overwrite:
            # With a Triton edge list and a monotonic list_generation key inside
            # the owning land_buf, every pass overwrites the exact same listed
            # (vrow, p) entries: zero V once per (list_gen, pose_only) before
            # graph capture and skip per-iteration full-V zeroing.
            gen_key = (
                (list_gen, bool(pose_only))
                if (triton and list_gen is not None)
                else None
            )
            if gen_key is not None and buf.get("list_gen") == gen_key:
                pass
            else:
                V.zero_()
                if gen_key is not None:
                    buf["list_gen"] = gen_key
                    buf["pad_zero"] = True
                    buf["intr_zero"] = bool(pose_only)
                else:
                    buf.pop("list_gen", None)
                    buf["pad_zero"] = False  # the torch path's writes are not checked
                    buf["intr_zero"] = bool(pose_only)
        else:
            buf.pop("list_gen", None)
    elif overwrite:
        V = torch.empty(gidx.shape[0], P, device=device, dtype=dtype)
    else:
        V = torch.zeros(gidx.shape[0], P, device=device, dtype=dtype)
    if overwrite and not (buf is not None and buf.get("pad_zero")):
        V.index_fill_(0, rows["land_pad"], 0.0)
        if buf is not None:
            buf["pad_zero"] = True
    if overwrite:
        if pose_only:
            if not (buf is not None and buf.get("intr_zero")):
                intr_rows = rows.get("land_intr")
                if intr_rows is None:
                    lg = rows["land_gidx"]
                    intr_rows = rows["land_intr"] = torch.nonzero(
                        lg >= 6 * N, as_tuple=False
                    ).squeeze(1)
                if intr_rows.numel():
                    V.index_fill_(0, intr_rows, 0.0)
                if buf is not None:
                    buf["intr_zero"] = True
        elif buf is not None:
            buf["intr_zero"] = False
    return {
        "h": torch.zeros(N, P, device=device, dtype=dtype),
        "g": torch.zeros(N, P, device=device, dtype=dtype),
        "V": V,
        "gidx": gidx,
        "n_c": n_c,
        "D": rows["D"],
        "buckets": rows["buckets"],
        "vown": rows["vown"],
        "live": live,
        "triton": bool(triton),
        "plans": rows.setdefault("plans", {}),  # solve_schur's scatter plans
    }


def _landmark_group(land, rows, group, h_rows, ga_rows, Vt):
    """Scatter one group's per-edge depth terms into ``land`` (torch path).

    Args:
        land: storage from :func:`_new_landmarks`.
        rows: output of :func:`lm_helpers.rows.build_rows`.
        group: ``(row slice, first image, last image + 1, free depth)``.
        h_rows: ``(m, P)`` per-row ``w J_a^2``.
        ga_rows: ``(m, P)`` per-row ``w J_a r``.
        Vt: ``(m, n_cam, P)`` per-row ``w J_a J_c`` coupling.
    """
    sl = group[0]
    src = rows["src"][sl]
    P = Vt.shape[2]
    land["h"].index_add_(0, src, h_rows)
    land["g"].index_add_(0, src, ga_rows)
    # The image's own W columns are shared by all its rows, so they are
    # summed; each row's target columns have their own V rows, but for the
    # intrinsics of a same-camera target, which are the own ones (vdst -1,
    # lm_helpers.rows._landmark_layout).
    own_c, tgt_c = rows["own"], rows["tgt_cols"]
    k = torch.arange(len(own_c), device=src.device)
    own = land["vown"][src][:, None] + k
    land["V"].index_add_(0, own.reshape(-1), Vt[:, own_c].reshape(-1, P))
    dst, Vd = rows["vdst"][sl], Vt[:, tgt_c]
    sep = dst >= 0
    land["V"].index_copy_(0, dst[sep], Vd[sep])
    land["V"].index_add_(0, own[~sep], Vd[~sep])


def with_principal_point(params, geo):
    """``geo`` with ``params["c"]`` (the optimised principal point) in ``k_params``."""
    if "c" not in params:
        return geo
    k = geo["k_params"]
    return {**geo, "k_params": torch.cat([k[:, :1], params["c"].to(k.dtype)], 1)}


def _row_k1(params, rows, sl, key="k1"):
    """Per-row ``(source, target)`` radial term ``key``, ``(None, None)`` without it."""
    if key not in params:
        return None, None
    return params[key][rows["cam_s"][sl]], params[key][rows["cam_t"][sl]]


def _row_aspect(geo, rows, sl):
    """Per-row ``(source, target)`` ``f_y / f_x``, ``(None, None)`` without one."""
    if "aspect" not in geo:
        return None, None
    return geo["aspect"][rows["cam_s"][sl]], geo["aspect"][rows["cam_t"][sl]]


def row_cameras(params, geo, rows):
    """Every row's source and target camera, for the fused kernels of
    :mod:`triton_dev.lm_helpers`: ``k_s`` / ``k_t`` = ``(f, c_x, c_y)``
    (the target's at its level, :func:`_target_args`) and ``c_s`` / ``c_t``
    = ``(alpha, k1, k2, aspect)``, absent terms as the torch path's defaults
    (zero, one). Gathers and elementwise ops only: per row, the values a
    batch of rows would get.
    """
    every, cam_s, cam_t = slice(None), rows["cam_s"], rows["cam_t"]
    k_t = _target_args(geo, rows, every, rows["tgt"], cam_t)[0]
    k1, k2 = _row_k1(params, rows, every), _row_k1(params, rows, every, "k2")
    asp = _row_aspect(geo, rows, every)
    cols = []
    for i, cam in enumerate((cam_s, cam_t)):
        al = params["alpha"][cam]
        zero, one = torch.zeros_like(al), torch.ones_like(al)
        c = (al, zero if k1[i] is None else k1[i], zero if k2[i] is None else k2[i])
        cols.append(torch.stack([*c, one if asp[i] is None else asp[i]], 1))
    k_s = geo["k_params"][cam_s].contiguous()
    return {"k_s": k_s, "k_t": k_t.contiguous(), "c_s": cols[0], "c_t": cols[1]}


def _target_args(geo, rows, sl, tgt, cam_t):
    """Per-row target intrinsics, distance-field index and size.

    Rows may sample a target at pyramid level ``k`` (``rows["lvl"]``, from
    :meth:`epo.EPOLM`'s ``magnified_attach``): intrinsics ``f 2^-k``,
    ``c_k = (c + 0.5) 2^-k - 0.5``, the level's distance field at
    ``rows["dt_idx"]`` and its size ``rows["hw_t"]``. Without those keys the
    target image's own ones. The target principal-point Jacobian columns are
    scaled by ``2^-k`` (``pp_scale_t``) in both Torch and Triton so level rows
    match the base-camera principal-point parameterization exactly.
    """
    k_t = geo["k_params"][cam_t]
    if "dt_idx" not in rows:
        return k_t, tgt, geo["hw"][tgt]
    s = torch.exp2(-rows["lvl"][sl].to(k_t.dtype))[:, None]
    k_t = torch.cat([k_t[:, :1] * s, (k_t[:, 1:] + 0.5) * s - 0.5], 1)
    return k_t, rows["dt_idx"][sl], rows["hw_t"][sl]


def _row_inputs(params, geo, rows, sl, R, t):
    """Gather the per-row tensors of ``rows[sl]`` for :func:`lm_row_terms`."""
    src, tgt = rows["src"][sl], rows["tgt"][sl]
    cam_s, cam_t = rows["cam_s"][sl], rows["cam_t"][sl]
    k_t, dt_idx, hw_t = _target_args(geo, rows, sl, tgt, cam_t)
    if "a" in params:  # per-pixel scale, no shift
        a = params["a"][src]
        b = torch.zeros_like(a[:, :1])
    else:
        ab = params["ab"][src]
        a, b = ab[:, 0:1], ab[:, 1:2]
    # Per-row field index (the level field's with magnified_attach rows);
    # per-edge with oriented fields: K fields per slot, slot-major.
    fld = dt_idx
    if "dt_bins" in geo:
        fld = dt_idx[:, None] * geo["dt_k"] + geo["dt_bins"][sl].long()
    return (
        geo["edges"][src], geo["depth"][src], a, b,
        geo["k_params"][cam_s], params["alpha"][cam_s],
        k_t, params["alpha"][cam_t],
        R[src], t[src], R[tgt], t[tgt],
        geo["dt_fields"], fld, hw_t, geo["pad"][src],
    )  # fmt: skip


def _image_sources(params, geo, rows, min_depth, xy=None):
    """Per-image source half (:func:`lm_helpers.residuals._source_points`)
    of the edges ``xy`` (``(N, P, 2)``, default ``geo["edges"]``), each image
    with its own camera, taken from its rows. ``{k: v[src]}`` gives a row
    batch exactly what :func:`_row_inputs` would make of it (elementwise ops
    on the same values), without recomputing it once per row.
    """
    a = params["a"]  # per-pixel depth only
    cam = torch.zeros(a.shape[0], dtype=torch.long, device=a.device)
    cam[rows["src"]] = rows["cam_s"]  # one camera per source image
    k1, k2 = (params[k][cam] if k in params else None for k in ("k1", "k2"))
    asp = geo["aspect"][cam] if "aspect" in geo else None
    return _source_points(
        geo["edges"] if xy is None else xy, geo["depth"], a, torch.zeros_like(a[:, :1]),
        geo["k_params"][cam], params["alpha"][cam], min_depth, k1, k2, asp,
    )  # fmt: skip


def _triton_row_args(params, geo, rows, sl, R, t, rel=None):
    """Per-row inputs of the Triton kernels (see ``triton_dev.lm_helpers.system``).

    Unlike :func:`_row_inputs`, the per-image tensors are passed whole and
    indexed inside the kernels; only the per-row scalars are gathered.
    ``rel``: the rows' ``(R_ts, t_ts)``, if already computed.
    """
    src, tgt = rows["src"][sl], rows["tgt"][sl]
    cam_s, cam_t = rows["cam_s"][sl], rows["cam_t"][sl]
    if rel is None:
        rel = relative_pose(R[src], t[src], R[tgt], t[tgt])
    R_ts, t_ts = rel
    k_t, dt_idx, hw_t = _target_args(geo, rows, sl, tgt, cam_t)
    # The featuremetric term measures the feature points (their mask is the
    # kernels' pad), not the edges.
    pad = geo["feat"]["mask"] if "feat" in geo else geo["pad"]
    return (
        geo["edges"], geo["depth"], params["a"], pad, src, dt_idx,
        geo["k_params"][cam_s], params["alpha"][cam_s],
        k_t, params["alpha"][cam_t],
        R_ts, t_ts, hw_t, geo["dt_fields"],
    )  # fmt: skip
