"""Row bookkeeping: which rows exist, which parameters they touch.

Built once per :meth:`epo.EPOLM.set_pairs` and reused by every iteration:
the directed rows of the viewgraph, the global index of each local column,
the groups the Jacobian pass walks, and where each image's depth coupling
lives in the storage that the Schur complement eliminates. Nothing here
depends on the current parameters.
"""

import torch

from epo.lm_helpers.layout import N_INTR, local_layout


def build_rows(
    viewgraph_ids,
    n_images,
    n_cams,
    device,
    free_depth=None,
    src_ok=None,
    ext=False,
    extra=None,
):
    """Row (source -> target) indices for both directions of every pair.

    Rows are sorted by source image. Returns a dict with ``src``, ``tgt``,
    ``cam_s``, ``cam_t`` (``(M,)``), ``gidx`` (``(M, n_cam + 2)``: the global
    parameter index of each local column of :mod:`lm_helpers.layout` in the
    layout ``[6 per pose | alpha, k1, k2, cx, cy per camera (one block of C
    each) | (a, b) per image]``; the last two columns are unused with
    per-pixel depth), ``ext`` and the layout's ``n_cam``, ``own``, ``tgt``
    (:func:`lm_helpers.layout.local_layout`),
    ``starts`` (``N + 1`` Python ints: the row range of each source image)
    and ``groups`` (``(row slice, first image, last image + 1, free
    depth)`` of consecutive whole images with about ``512`` rows, the
    per-pixel Jacobian pass unit).

    Args:
        viewgraph_ids: ``(n_pairs, 4)`` ``(i, j, cam_i, cam_j)``.
        n_images: number of images.
        n_cams: number of cameras.
        device: device of the returned tensors.
        free_depth: ``(n_images,)`` bool, whether an image's depth is
            optimised (``None``: all of them). Images whose depth is frozen
            own no landmark block, and a group never mixes the two kinds, so
            their rows can skip the landmark work entirely.
        src_ok: ``(n_images,)`` bool, whether an image may act as the source
            of a row (``None``: all of them). An image with no depth of its
            own can only be a target, so its rows are dropped here.
        ext: use the extended layout (``k2``, ``cx``, ``cy`` columns too).
        extra: ``(m, 5)`` one-direction rows ``(src, tgt, cam_s, cam_t,
            tag)`` added to the pairs' rows; the result then also holds
            ``row_tag`` (``(M,)``: the row's ``tag``, ``-1`` for the pairs'
            rows).
    """
    vg = viewgraph_ids
    src = torch.cat([vg[:, 0], vg[:, 1]])
    tgt = torch.cat([vg[:, 1], vg[:, 0]])
    cam_s = torch.cat([vg[:, 2], vg[:, 3]])
    cam_t = torch.cat([vg[:, 3], vg[:, 2]])
    tag = None
    if extra is not None:
        tag = torch.cat([torch.full_like(src, -1), extra[:, 4]])
        src, tgt = torch.cat([src, extra[:, 0]]), torch.cat([tgt, extra[:, 1]])
        cam_s = torch.cat([cam_s, extra[:, 2]])
        cam_t = torch.cat([cam_t, extra[:, 3]])
    if src_ok is not None and not bool(src_ok.all()):
        keep = src_ok[src]
        src, tgt, cam_s, cam_t = src[keep], tgt[keep], cam_s[keep], cam_t[keep]
        tag = None if tag is None else tag[keep]
    order = torch.argsort(src, stable=True)
    src, tgt, cam_s, cam_t = src[order], tgt[order], cam_s[order], cam_t[order]
    tag = None if tag is None else tag[order]
    six = torch.arange(6, device=device)
    # Intrinsic j (alpha, k1, k2, cx, cy) of camera c is global 6N + j C + c.
    intr = 6 * n_images + n_cams * torch.arange(N_INTR, device=device)
    off_ab = 6 * n_images + N_INTR * n_cams
    cols = [
        6 * src[:, None] + six, intr[:2] + cam_s[:, None],
        6 * tgt[:, None] + six, intr[:2] + cam_t[:, None],
    ]  # fmt: skip
    if ext:
        cols += [intr[2:] + cam_s[:, None], intr[2:] + cam_t[:, None]]
    cols += [(off_ab + 2 * src)[:, None], (off_ab + 2 * src + 1)[:, None]]
    gidx = torch.cat(cols, dim=1)
    counts = torch.bincount(src, minlength=n_images).cpu()
    starts = [0] + torch.cumsum(counts, 0).tolist()
    free = [True] * n_images if free_depth is None else free_depth.cpu().tolist()
    groups = landmark_groups(starts, free)
    n_cam, own, tgt_cols = local_layout(ext)
    out = {
        "src": src, "tgt": tgt, "cam_s": cam_s, "cam_t": cam_t, "gidx": gidx,
        # The probe kernel takes the rows target-major (L2 reuse of the
        # fields, triton_dev.lm_helpers.system.cost.lm_rows_cost_triton); built here, never
        # inside a captured probe.
        "torder": torch.argsort(tgt, stable=True).to(torch.int32),
        "starts": starts, "groups": groups, "free_depth": free, "ext": ext,
        "n_cam": n_cam, "own": own, "tgt_cols": tgt_cols,
    }  # fmt: skip
    if tag is not None:
        out["row_tag"] = tag
    out.update(_landmark_layout(out, n_images, device))
    return out


def _buckets(D, n_buckets=16, min_size=8):
    """Group images with similar landmark widths ``D_i``, narrowest first.

    Why: the coupling blocks of the images differ in width. Padding every
    image to the widest one wasted about half of ``V`` and 3.4x the Schur
    GEMM work. Each bucket is padded to its own widest image only; 16
    buckets were 17% faster than 4 on a 150-image scene. Each bucket costs
    ~15 kernel launches per solve, so small scenes get fewer, fuller ones.

    Args:
        D: per-image widths ``D_i`` (a list); images with ``D_i = 0`` are
            left out.
        n_buckets: maximum number of buckets.
        min_size: minimum number of images per bucket.

    Returns:
        A list of ``(image indices, width)``.
    """
    order = sorted((d, i) for i, d in enumerate(D) if d)
    step = max(min_size, -(-len(order) // n_buckets))
    chunks = [order[s : s + step] for s in range(0, len(order), step)]
    return [([i for _, i in c], max(d for d, _ in c)) for c in chunks]


def _landmark_layout(rows, n_images, device):
    """Static layout of the per-edge depth coupling ``V`` of the Schur complement.

    A source image ``i`` with a free depth couples each of its edge scales to
    ``D_i`` camera columns, ``W`` the camera columns of one image (8, or 11
    in the extended layout): its own ``W`` (shared by all its rows), then
    each row's target columns. A row whose target has the source's camera
    gets only the target's 6 pose columns: its intrinsic columns are the
    same global parameters as the source's own, so the Jacobian pass sums
    them into the own rows. A row across cameras keeps all ``W``. Summing
    ``V`` rows that share a global parameter before the Gram gives the same
    reduced system (``A^T V D^-1 V^T A = (A^T V) D^-1 (A^T V)^T`` for the 0/1
    aggregation ``A``) on fewer rows; plain Schur-complement algebra.
    ``V`` stores these as rows of a flat ``(n_vrows, P)`` buffer, bucket by
    bucket (:func:`_buckets`), each image padded only to its bucket's width,
    so a bucket is one contiguous ``(n_b, D_b, P)`` block that the solve
    multiplies without copying. It depends on the viewgraph only, so it is
    built once per :meth:`epo.EPOLM.set_pairs`.

    Args:
        rows: the dict under construction in :func:`build_rows`.
        n_images: number of images.
        device: device of the row tensors.

    Returns:
        ``D`` (per-image ``D_i``, a list), ``buckets`` (``(image indices,
        width, first V row)`` each), ``vown`` (``(N,)`` first ``V`` row of
        each image), ``vdst`` (``(M, W)`` ``V`` rows of each row's target
        columns: ``-1`` for intrinsic columns summed into the own rows, 0
        for frozen sources), ``land_gidx`` (``(n_vrows,)`` global
        parameter index of each ``V`` row, ``-1`` for padding) and
        ``land_pad`` (the padding rows' indices: the only rows the Triton
        pass does not write, see :func:`lm_helpers.system._new_landmarks`).
    """
    starts, gidx, free = rows["starts"], rows["gidx"], rows["free_depth"]
    own_c, tgt_c = rows["own"], rows["tgt_cols"]
    W = len(own_c)
    row_free = torch.tensor(free, device=device)[rows["src"]]
    same = rows["cam_s"] == rows["cam_t"]
    width = torch.where(same, 6, W) * row_free  # V rows of each row's target
    cnt = [starts[i + 1] - starts[i] for i in range(n_images)]
    w_img = torch.zeros(n_images, dtype=torch.long, device=device)
    w_img.index_add_(0, rows["src"], width)
    D = [
        W + w if free[i] and c else 0
        for i, (c, w) in enumerate(zip(cnt, w_img.tolist(), strict=False))
    ]
    vown, buckets, off = [0] * n_images, [], 0
    for imgs, wb in _buckets(D):
        for pos, i in enumerate(imgs):
            vown[i] = off + pos * wb
        buckets.append((torch.tensor(imgs, device=device), wb, off))
        off += len(imgs) * wb
    vown = torch.tensor(vown, device=device)
    # The target columns of a row of source s start at vown[s] + W + the
    # widths of the source's earlier rows (rows are sorted by source).
    row_start = torch.tensor(starts[:-1], device=device)[rows["src"]]
    before = torch.cumsum(width, 0) - width
    k = torch.arange(W, device=device)
    vdst = vown[rows["src"]][:, None] + W + (before - before[row_start])[:, None] + k
    vdst = torch.where(same[:, None] & (k >= 6), -1, vdst)
    vdst = torch.where(row_free[:, None], vdst, torch.zeros_like(vdst))
    land_gidx = torch.full((off,), -1, device=device, dtype=torch.long)
    sel = row_free.nonzero().squeeze(1)
    dst = vdst[sel]
    land_gidx[dst[dst >= 0]] = gidx[sel][:, tgt_c][dst >= 0]
    has = [i for i in range(n_images) if D[i]]
    if has:
        own = vown[torch.tensor(has, device=device)][:, None] + k
        first = torch.tensor([starts[i] for i in has], device=device)
        land_gidx[own.reshape(-1)] = gidx[first][:, own_c].reshape(-1)
    return {
        "D": D, "buckets": buckets, "vown": vown, "vdst": vdst,
        "land_gidx": land_gidx, "land_pad": (land_gidx < 0).nonzero().squeeze(1),
    }  # fmt: skip


def landmark_groups(starts, free, max_rows=512):
    """Runs of whole source images, all free or all frozen depth, of at most
    ``max_rows`` rows (more only when one image has more), as
    ``(rows slice, first image, end image, free)``.
    """
    n_images = len(free)
    groups, lo = [], 0
    for hi in range(1, n_images + 1):
        if (
            hi == n_images
            or free[hi] != free[lo]
            or starts[hi + 1] - starts[lo] > max_rows
        ):
            if starts[hi] > starts[lo]:
                groups.append((slice(starts[lo], starts[hi]), lo, hi, free[lo]))
            lo = hi
    return groups
