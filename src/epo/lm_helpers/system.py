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
lm_rows_cost_triton = kernel(
    "epo.triton_dev.lm_helpers.system.cost", "lm_rows_cost_triton"
)

_COMPILED = {}


def lm_system(
    params, geo, rows, n_params, num_pairs, need_jac=True, clamp_max=10.0,
    huber_delta=1.0, min_depth=1e-3, chunk_rows=512, compiled=False,
    landmarks=True, backend="triton", row_cost=None,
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
            ``w`` (``(M,)``), each row's pair weight (``EPOLM``'s degree
            top-up), which scales the row's cost and IRLS weights.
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
    build_land = need_jac and per_pixel and landmarks
    triton = on_triton(geo["edges"], when=backend == "triton" and per_pixel)
    feat = geo.get("feat")
    if feat is not None and (feat.get("record") is not None or not _feat_triton(feat)):
        triton = False
    if not triton:
        # 0-d tensors: a float would be baked in, recompiling every clamp stage
        clamp_max = torch.as_tensor(clamp_max, device=device, dtype=dtype)
        huber_delta = torch.as_tensor(huber_delta, device=device, dtype=dtype)
    land = None
    if build_land:  # the Triton pass overwrites V's rows, the torch one adds
        # (edge lists write only their edges' entries: the rest must be zero)
        over = triton and (feat is None or feat.get("list") is None)
        land = _new_landmarks(rows, *params["a"].shape, n_params, device, dtype, over)
    groups = _groups(rows, build_land, chunk_rows)
    kw = {"clamp_max": clamp_max, "huber_delta": huber_delta, "min_depth": min_depth}
    cost, blocks, cnts = torch.zeros((), device=device, dtype=torch.float64), [], []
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
    for group in groups:
        # Per group: the per-row local blocks (Hb, gb), scattered into the
        # global H, g through gidx (and the row costs on the torch path).
        g_land = land if build_land and group[3] else None
        if triton:
            b = _group_triton(params, geo, rows, group, rel, g_land, row_cost, **kw)
        else:
            c_rows, n_rows, b = _group_torch(
                params, geo, rows, group, R, t, g_land, need_jac, compiled=compiled,
                **kw,
            )  # fmt: skip
            cost += c_rows.double().sum()
            if row_cost is not None:
                cnts.append(n_rows)
        blocks.append(b)
    if not triton and row_cost is not None and cnts:
        row_cost["cnt"] = torch.cat(cnts)
    H = g = None
    if need_jac:
        H, g = _assemble(rows, blocks, per_pixel, (n_params, device, dtype), num_pairs)
    if land is not None:
        for k in ("h", "g"):
            land[k] /= num_pairs
        land["v_scale"] = 1.0 / num_pairs
    return cost / num_pairs, H, g, land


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
        ftgt = torch.where(rows["dt_idx"][sl] == tgt, ftgt, ftgt.new_full((), -1))
    scale = f["scale"][tgt].to(torch.float32)
    lst = f.get("list")
    if lst is not None:  # the rows' edge lists (edge_lists)
        lst = {"idx": lst["idx"][sl], "nidx": lst["nidx"][sl],
               "n_off": lst["n_off"][sl], "plan": lst["plans"].get((sl.start, sl.stop))}  # fmt: skip
    return {"maps": f["maps"], "src": f["src"], "tgt": ftgt, "scale": scale,
            "cutoff": f["cutoff"], "list": lst}  # fmt: skip


def edge_lists(listed, valid, rows):
    """Per-row edge lists of the featuremetric kernels, from an ``(M, P)``
    mask over all rows built outside them: a row projects and samples only
    its listed edges; its other ``valid`` edges count as past the Tukey
    cutoff (``n_off``, fixed), so the row's mean keeps its normaliser.
    ``geo["feat"]["list"] = None`` goes back to every edge.

    Returns:
        dict ``idx (M, K)`` int32 (each row's edges in increasing order,
        padded with ``P``; ``K`` the longest list), ``nidx (M,)`` and
        ``n_off (M,)`` int32, ``mask`` (``listed``, for the torch chain) and
        ``plans``: per landmark group (by its row range), the fixed-order
        sum of its rows' own depth terms
        (``triton_dev.lm_helpers.system.blocks._reduce_lists``).
    """
    M, P = listed.shape
    nidx = listed.sum(1, dtype=torch.int32)
    K = max(int(nidx.max()), 1)
    ar = torch.arange(P, device=listed.device, dtype=torch.int32)
    idx = torch.where(listed, ar, P).sort(1).values[:, :K].contiguous()
    slots = torch.arange(K, device=listed.device)
    plans = {}
    for sl, *_ in rows["groups"]:
        lo, hi = sl.start, min(sl.stop, M)
        on = slots[None] < nidx[lo:hi, None]  # the listed slots, row-major
        key = (rows["src"][lo:hi, None].long() * P + idx[lo:hi].long())[on]
        perm, uniq, counts = scatter_plan(key)
        flat = torch.nonzero(on.view(-1))[:, 0]  # row * K + slot, as key
        plans[(sl.start, sl.stop)] = (flat[perm], uniq, counts)
    n_off = (valid & ~listed).sum(1, dtype=torch.int32)
    return {"idx": idx, "nidx": nidx, "n_off": n_off, "mask": listed, "plans": plans}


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


def _group_triton(
    params, geo, rows, group, rel, land, row_cost, clamp_max, huber_delta,
    min_depth,
):  # fmt: skip
    """``(Hb, gb)`` of one group of rows with the fused kernel; with
    ``land``, it writes the depth terms into it directly.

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
    if vdst is not None and rows["ext"]:
        # 11 int64 per row: a slice starting at an odd row is not 16-byte
        # aligned, and Triton would compile a second kernel for it mid-run.
        vdst = vdst.clone()
    kw["seg"] = _segments(rows, sl) if land is not None else None
    kw["ext"] = rows["ext"]
    return lm_rows_blocks_triton(*targs, inv_n, land=land, vdst=vdst, **kw)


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


def _segments(rows, sl):
    """Boundaries of the runs of rows ``sl`` by source image, cached on ``rows``.

    From the Python row ranges ``rows["starts"]``, so no device sync; see
    :func:`triton_dev.lm_helpers.system.blocks.row_segments`.
    """
    cache = rows.setdefault("segments", {})
    lo, hi = sl.start, min(sl.stop, rows["starts"][-1])
    if (lo, hi) not in cache:
        cuts = sorted({lo, hi, *(s for s in rows["starts"] if lo < s < hi)})
        seg = torch.tensor([c - lo for c in cuts], dtype=torch.int32)
        cache[(lo, hi)] = seg.to(rows["src"].device)
    return cache[(lo, hi)]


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
        c_rows, n_rows = _row_terms_fn(compiled)(*args, **kw, need_jac=False)
        return (c_rows if w is None else c_rows * w), n_rows, None
    kw["ext"] = rows["ext"]
    out = _row_terms_fn(compiled, blocks=True)(*args, **kw, need_land=land is not None)
    if w is not None:
        # Every output is linear in the row's IRLS weights, which the pair
        # weight scales (as the Triton kernel's inv_n).
        out = [x if x is None or i == 1 else x * w.view(-1, *[1] * (x.dim() - 1))
               for i, x in enumerate(out)]  # fmt: skip
    c_rows, n_rows, Hb, gb, h_rows, ga_rows, Vt = out
    if land is not None:
        _landmark_group(land, rows, group, h_rows, ga_rows, Vt)
    return c_rows, n_rows, (Hb, gb)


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
        mask = mask & (rows["dt_idx"][sl] == tgt)[:, None]
    out = {"maps": f["maps"], "tgt": tgt, "mask": mask, "src": f["src"][src]}
    out.update(scale=f["scale"][tgt], cutoff=f["cutoff"], record=f.get("record"))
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


def _assemble(rows, blocks, per_pixel, shape, num_pairs):
    """The dense ``(H, g)`` (float64, divided by ``num_pairs``) from the
    groups' per-row blocks; ``shape`` is ``(n_params, device, dtype)``.
    """
    n_params, device, dtype = shape
    n = rows["n_cam"] if per_pixel else rows["n_cam"] + 2  # per-image (a, b)
    # Accumulate in the working dtype (fp32 in EPO; each entry sums only
    # a few hundred terms); the solve upcasts.
    H = torch.zeros(n_params, n_params, device=device, dtype=dtype)
    g = torch.zeros(n_params, device=device, dtype=dtype)
    _accumulate_blocks(H, g, rows, blocks, n)
    H = H.double() / num_pairs
    H = 0.5 * (H + H.T)  # fp32 round-off leaves ~1e-5 relative asymmetry
    return H, g.double() / num_pairs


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


def _new_landmarks(rows, N, P, n_c, device, dtype, overwrite=False):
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
            V.zero_()
            buf["pad_zero"] = False  # the torch path's writes are not checked
    elif overwrite:
        V = torch.empty(gidx.shape[0], P, device=device, dtype=dtype)
    else:
        V = torch.zeros(gidx.shape[0], P, device=device, dtype=dtype)
    if overwrite and not (buf is not None and buf.get("pad_zero")):
        V.index_fill_(0, rows["land_pad"], 0.0)
        if buf is not None:
            buf["pad_zero"] = True
    return {
        "h": torch.zeros(N, P, device=device, dtype=dtype),
        "g": torch.zeros(N, P, device=device, dtype=dtype),
        "V": V,
        "gidx": gidx,
        "n_c": n_c,
        "D": rows["D"],
        "buckets": rows["buckets"],
        "vown": rows["vown"],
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
    target image's own ones. Only the focal / pose derivatives of such a row
    are in its level's pixels: its target principal point must not move.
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
