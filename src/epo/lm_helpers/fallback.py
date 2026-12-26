"""Fallback: a second 3DFM forward on the part of the scene EPO-LM could not place, spliced into the result.

EPO-LM refines; a block of cameras the 3DFM placed far off (ETH3D bridge: 16
cameras ~2 steps back along the walk; TerraSky graz_university: the telephoto
lens 3.6 steps / 3.5 deg off with its depth 22 % off) stays off, because the
pair test rejects every pair across the error and the cost prefers the
displaced placement on the pairs it holds. GT-free facts at the solution tell
such a block apart: its candidate pairs to the rest (frustum overlap at the
final cameras) see common structure (round-trip inliers well above zero) yet
fail the pair test, while its own pairs pass. The detector is a trigger only:
a legitimately weakly-connected part (two facades) looks the same, so the
3DFM pass and its splice are the arbiter (anchor agreement, a move beyond
EPO-LM's own capture range), and the scene is left untouched otherwise.

Mechanism (one round): :func:`solution_facts` -> :func:`detect_block` ->
:func:`choose_anchors` -> the 3DFM on block + anchors (the caller runs the
wrapper; same export format as the main pass) -> :func:`splice` (robust
Sim(3) on the anchors) -> :func:`write_start` (the EPO-LM export with the
block at the spliced poses, the block's depth from the pass x scale, the
block's focal from the pass when it is a whole camera group) -> EPO-LM again
from that start.
"""

import os

import numpy as np
import pycolmap
import torch

from epo.helpers.frustum import build_view_graph_from_frustums

N_MIN = 20  # cross candidate pairs a block needs
R_MAX = 0.15  # cross pass rate at most
M_MIN = 0.5  # misaligned fraction at least (counts in [LO, min_points))
LO = 50
MIN_SIDE = 4
NC_RANK = 100  # blocks are ranked only with this many cross candidates
ROT_TOL, C_TOL = 2.0, 0.5  # anchor inlier: rotation (deg), centre (camera spacings)
INERT_ROT, INERT_C = (
    2.0,
    1.0,
)  # a block moving less is inside EPO-LM's own capture range


def solution_facts(epo, export_dir):
    """Frustum candidate pairs at the final cameras (EPO's construction rule)
    and their round-trip inlier counts with the final camera / depth scale.
    """
    cands = build_view_graph_from_frustums(
        pycolmap.Reconstruction(export_dir), max_view_angle_deg=30.0,
        distance_factor=2, verbose=False, images_with_depth=epo.images,
        dtype=epo.dtype,
    )  # fmt: skip
    cands = [tuple(p) for p in cands]
    with torch.no_grad():
        _, counts = epo._retest_counts(cands, epo._retest_camera(epo.lm_params))
    return cands, {p: float(counts.get(p, 0.0)) for p in cands}


def _matrices(names, counts):
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    cnt = np.zeros((n, n))
    cand = np.zeros((n, n), bool)
    for (a, b), c in counts.items():
        i, j = idx[a], idx[b]
        cand[i, j] = cand[j, i] = True
        cnt[i, j] = cnt[j, i] = c
    return cand, cnt


def _stats(S, cand, cnt, min_points):
    R = ~S
    ok = cnt >= min_points
    cross = cand & S[:, None] & R[None, :]
    n_c, n_p = int(cross.sum()), int((cross & ok).sum())
    mis = int((cross & (cnt >= LO) & ~ok).sum())
    return dict(
        size=int(S.sum()),
        n_c=n_c,
        n_p=n_p,
        r_cross=n_p / max(n_c, 1),
        m=mis / max(n_c, 1),
    )


def _fiedler_order(cand, cnt, min_points):
    n = len(cand)
    W = np.minimum(cnt / min_points, 1.0) * cand
    W = W + 1e-6 * (1 - np.eye(n))  # isolated images weakly attached
    Dm = np.diag(1 / np.sqrt(W.sum(1)))
    _, vecs = np.linalg.eigh(np.eye(n) - Dm @ W @ Dm)
    return np.argsort(Dm @ vecs[:, 1])


def detect_block(counts, cam_id, min_points):
    """The misaligned block, or ``None``.

    A camera group (lens; smaller side) comes first: it qualifies on
    ``NC_RANK`` cross candidates and cross pass rate <= ``R_MAX`` alone, and
    the lowest pass rate wins. A lens with its own wrong intrinsics fails its
    cross pairs as a unit, whether or not they keep ``LO`` inliers
    (graz_university's tele lens: pass rate 0.077 vs >= 0.42 for every other
    TerraSky lens, misaligned fraction 0.49 -- under ``M_MIN`` -- with the
    unpadded Omega start).

    Otherwise, among the camera groups and the contiguous segments of the
    Fiedler ordering of the count-weighted pass graph, the qualifying block
    (``N_MIN`` cross candidates, cross pass rate <= ``R_MAX``, misaligned
    fraction >= ``M_MIN``) with >= ``NC_RANK`` cross candidates and the
    lowest cross pass rate.
    ``counts``: :func:`solution_facts`' pair -> round-trip inliers;
    ``cam_id``: image name -> camera id (``epo.images[n]["cam_id"]``).
    Returns ``(block names, stats)``.
    """
    names = sorted(cam_id)
    n = len(names)
    cand, cnt = _matrices(names, counts)
    cams = np.array([cam_id[nm] for nm in names])
    blocks = []
    for c in sorted(set(cams.tolist())):
        S = np.flatnonzero(cams == c)
        if MIN_SIDE <= len(S) <= n // 2:
            blocks.append(S)
    stats = [_stats(_side(ids, n), cand, cnt, min_points) for ids in blocks]
    lens = [
        ((st["r_cross"], st["size"]), ids, st)
        for ids, st in zip(blocks, stats, strict=True)
        if st["n_c"] >= NC_RANK and st["r_cross"] <= R_MAX
    ]
    if lens:
        _, ids, st = min(lens, key=lambda b: b[0])
        return [names[i] for i in ids], st
    if n >= 2 * MIN_SIDE:
        order = _fiedler_order(cand, cnt, min_points)
        # At most half the scene: more is not a block, and the pass on it
        # (block + anchors, next to the live EPO-LM instance) is what ran out
        # of GPU memory on a 150-image scene.
        pre = _prefix_counts(order, cand, cnt, min_points)
        for L in range(MIN_SIDE, n // 2 + 1):
            seg = _segment_stats(pre, L)
            for s in range(0, n - L + 1):
                blocks.append(order[s : s + L])
                stats.append({k: v[s] for k, v in seg.items()})
    best = None
    for ids, st in zip(blocks, stats, strict=True):
        if st["n_c"] < N_MIN or st["r_cross"] > R_MAX or st["m"] < M_MIN:
            continue
        key = (st["r_cross"], st["size"])
        if st["n_c"] >= NC_RANK and (best is None or key < best[0]):
            best = (key, [names[i] for i in ids], st)
    return None if best is None else (best[1], best[2])


def _side(ids, n):
    """``(n,)`` bool, True on ``ids``."""
    S = np.zeros(n, bool)
    S[ids] = True
    return S


def _prefix_counts(order, cand, cnt, min_points):
    """2-D prefix sums, in the Fiedler ``order``, of the pair matrices
    :func:`_stats` counts: candidate, passing and misaligned pairs.
    """
    n = len(order)
    ok = cnt >= min_points
    out = {}
    for key, A in (
        ("n_c", cand),
        ("n_p", cand & ok),
        ("mis", cand & (cnt >= LO) & ~ok),
    ):
        cs = np.zeros((n + 1, n + 1), np.int64)
        cs[1:, 1:] = A[np.ix_(order, order)].astype(np.int64).cumsum(0).cumsum(1)
        out[key] = cs
    return out


def _segment_stats(pre, L):
    """:func:`_stats` of every segment ``order[s : s + L]`` (``pre``:
    :func:`_prefix_counts`), as per-key lists over ``s``. The counts are
    integers, so the values are the same as :func:`_stats`'; ~10 ms instead
    of 0.3 s over a 150-image scene's segments.
    """
    n = pre["n_c"].shape[0] - 1
    s = np.arange(0, n - L + 1)
    e = s + L
    out = {"size": [int(L)] * len(s)}
    for key, cs in pre.items():
        inside = cs[e, e] - cs[s, e] - cs[e, s] + cs[s, s]
        rows = cs[e, n] - cs[s, n]  # each segment image's pairs to anything
        out[key] = [int(x) for x in rows - inside]  # minus those inside
    out["r_cross"] = [
        p / max(c, 1) for p, c in zip(out["n_p"], out["n_c"], strict=True)
    ]
    out["m"] = [m / max(c, 1) for m, c in zip(out.pop("mis"), out["n_c"], strict=True)]
    return out


def choose_anchors(block, counts, k=None):
    """The non-block images seeing the block most (sum of round-trip counts
    over candidate pairs); ``k`` defaults to clamp(|block| / 2, 6, 16).
    """
    block = set(block)
    see = {}
    for (a, b), c in counts.items():
        if (a in block) != (b in block):
            o = b if a in block else a
            see[o] = see.get(o, 0.0) + c
    k = int(np.clip(len(block) // 2, 6, 16)) if k is None else k
    return sorted(see, key=lambda o: -see[o])[:k]


def poses_of(rec):
    """{name: (R, centre)} of a pycolmap reconstruction."""
    out = {}
    for im in rec.images.values():
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R, t = np.asarray(T.rotation.matrix()), np.asarray(T.translation)
        out[im.name] = (R, -R.T @ t)
    return out


def camera_spacing(poses):
    """Median distance from a camera centre to its nearest other centre."""
    Cc = np.array([v[1] for v in poses.values()])
    d = np.linalg.norm(Cc[:, None] - Cc[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(1)))


def _rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


def _sim3(Pm, Pp, names):
    """world_map = s Q world_pass + t: Q = SVD mean of R_m^T R_p, then s, t
    from the centres (rotations keep a collinear anchor set well posed).
    """
    M = sum(Pm[n][0].T @ Pp[n][0] for n in names)
    U, _, Vt = np.linalg.svd(M)
    Dg = np.eye(3)
    Dg[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Q = U @ Dg @ Vt
    X = np.array([Pp[n][1] for n in names])
    Y = np.array([Pm[n][1] for n in names])
    mx, my = X.mean(0), Y.mean(0)
    Xq = (X - mx) @ Q.T
    s = float((Xq * (Y - my)).sum() / max((Xq**2).sum(), 1e-12))
    return s, Q, my - s * Q @ mx


def apply_sim3(T, pose):
    """``(R, centre)`` moved by the Sim(3) ``T = (s, Q, t)``."""
    s, Q, t = T
    R, Cc = pose
    return R @ Q.T, s * Q @ Cc + t


def splice(Pm, Pp, anchors, spacing):
    """Robust Sim(3) pass -> map on the anchors: fit, drop the anchors beyond
    ``ROT_TOL`` / ``C_TOL`` (centre in camera spacings), refit, three times.
    Returns ``(T, inliers)``; ``T`` is ``None`` with fewer than 3 inliers.
    """
    anchors = [n for n in anchors if n in Pp]
    inl, T = list(anchors), None
    for _ in range(3):
        if len(inl) < 3:
            return None, []
        T = _sim3(Pm, Pp, inl)
        if not (np.isfinite(T[0]) and T[0] > 0):
            return None, []
        new = []
        for n in anchors:
            R, Cc = apply_sim3(T, Pp[n])
            if (
                _rot_err(R, Pm[n][0]) <= ROT_TOL
                and np.linalg.norm(Cc - Pm[n][1]) / spacing <= C_TOL
            ):
                new.append(n)
        if new == inl:
            break
        inl = new
    return T, inl


def block_move(Pm, Pp, T, block):
    """Median rotation (deg) and centre move (map units) of the block."""
    rots, cs = [], []
    for n in block:
        if n in Pp:
            R, Cc = apply_sim3(T, Pp[n])
            rots.append(_rot_err(R, Pm[n][0]))
            cs.append(np.linalg.norm(Cc - Pm[n][1]))
    return float(np.median(rots)), float(np.median(cs))


def write_start(export_dir, pass_dir, depths_path, block, moved, T, start_dir):
    """The EPO-LM export with ``moved`` (block + outlier anchors) at their
    spliced poses, pinhole cameras (EPO's loader; distortion is re-fitted),
    the focal of a camera group that is entirely in the block from the pass,
    and ``start_dir/depths.pth`` = the input depths with the block's from the
    pass x the splice scale. Returns the number of depths replaced.
    """
    Rm = pycolmap.Reconstruction(export_dir)
    Rp = pycolmap.Reconstruction(pass_dir)
    Pp = poses_of(Rp)
    block = set(block)
    for im in Rm.images.values():
        if im.name in moved and im.name in Pp:
            R, Cc = apply_sim3(T, Pp[im.name])
            Rm.frames[im.frame_id].rig_from_world = pycolmap.Rigid3d(
                pycolmap.Rotation3d(R), -R @ Cc
            )
    members = {}
    for im in Rm.images.values():
        members.setdefault(im.camera_id, set()).add(im.name)
    pass_f = {
        im.name: float(np.mean(im.camera.params[:2])) for im in Rp.images.values()
    }
    for cid, cam in Rm.cameras.items():
        p = np.array(
            cam.params
        )  # SIMPLE_PINHOLE / SIMPLE_RADIAL / RADIAL: f, cx, cy, ...; PINHOLE: fx, fy, cx, cy
        f, cx, cy = (
            (p[:2].mean(), p[2], p[3])
            if cam.model.name == "PINHOLE"
            else (p[0], p[1], p[2])
        )
        if members[cid] <= block and members[cid] & set(pass_f):
            f = float(np.median([pass_f[n] for n in members[cid] if n in pass_f]))
        cam.model = pycolmap.CameraModelId.PINHOLE
        cam.params = np.array([f, f, cx, cy])
    os.makedirs(start_dir, exist_ok=True)
    Rm.write(start_dir)
    depths = torch.load(depths_path, weights_only=False)
    dp = torch.load(os.path.join(pass_dir, "depths.pth"), weights_only=False)
    n_rep = 0
    for n in block:
        stem = os.path.splitext(n)[0]
        if stem in dp:
            d = dict(dp[stem])
            d["depth"] = d["depth"] * T[0]
            depths[stem] = d
            n_rep += 1
    torch.save(depths, os.path.join(start_dir, "depths.pth"))
    return n_rep


def _omega_forward(model, cuda_id):
    """The 3DFM ``model`` (a ``wrapper`` name) as ``forward(images_dir, out_dir)``."""
    from epo.wrapper import WRAPPERS, load_wrapper_class

    m = load_wrapper_class(model)(WRAPPERS[model][2], cuda_id=cuda_id)

    def forward(images_dir, out_dir):
        m.forward(images_dir, out_dir, max_images=-1, save=True, build_ff_data=False)

    return forward


def _plain(value):
    """Whether ``value`` is options only: numbers, strings, None, and
    containers of those. Nothing of the kind holds memory worth a release.
    """
    if isinstance(value, dict):
        return all(_plain(v) for v in value.values())
    if isinstance(value, list | tuple | set):
        return all(_plain(v) for v in value)
    return value is None or isinstance(value, bool | int | float | str)


def _remap_ctor_cameras(ctor, epo):
    """Remap per-camera intrinsic dicts to ``to_colmap``'s exported camera ids."""
    if getattr(epo, "single_camera_per_folder", True):
        return ctor
    idx = getattr(getattr(epo, "intrinsics", None), "image_to_tensor_idx", None)
    if not isinstance(idx, dict):
        return ctor
    remap = {k: str(v) for k, v in idx.items()}
    out = dict(ctor)
    for name in ("f", "cx", "cy", "k1", "k2"):
        spec = out.get(name)
        if isinstance(spec, dict) and isinstance(spec.get("value"), dict):
            out[name] = {
                **spec,
                "value": {remap.get(k, k): v for k, v in spec["value"].items()},
            }
    return out


def _release_gpu(epo):
    """Drop what ``epo`` holds on the GPU: every tensor attribute, every dict
    or list attribute (the per-image dicts, the rows, the fields; nested
    dicts included), and the child modules. The instance is finished
    with once the second run starts, and both do not fit a 24 GB card
    (ETH3D bridge at 1536 px). A dict of plain options is left
    as it is: those ``forward`` was called with are the caller's, who hands
    them to the second run too.
    """
    if hasattr(epo, "_drop_graphs"):
        epo._drop_graphs()
    if isinstance(getattr(epo, "_modules", None), dict):
        epo._modules.clear()
    for name, value in list(vars(epo).items()):
        if torch.is_tensor(value):
            setattr(epo, name, None)
        elif isinstance(value, dict) and not _plain(value):
            value.clear()
        elif isinstance(value, list | tuple | set):
            setattr(epo, name, None)
    import gc

    gc.collect()
    torch.cuda.empty_cache()


def run(
    epo,
    work_dir,
    images_path=None,
    depths=None,
    model="vggt_omega_416",
    omega=None,
    forward_kwargs=None,
    cuda_id=0,
    verbose=False,
    config=None,
):
    """The fallback on a finished EPO-LM run.

    Args:
        epo: the optimised :class:`EPOLM`.
        work_dir: scratch directory (first export, the pass, the new start).
        images_path: the images (default ``epo.images_path``).
        depths: the input depths, a ``depths.pth`` path or the dict (default
            ``epo.depths_path``).
        model: the ``wrapper`` model for the pass (the one the start came from).
        omega: ``forward(images_dir, out_dir)`` of a resident model; loaded
            from ``model`` when ``None`` (about 1 s).
        forward_kwargs: the second run's runtime ``forward`` kwargs (the first
            run's). With ``feature_stage`` in them, the decision is made on the
            first run's state before that stage (``epo._pre_feature``).
        cuda_id: device of a model loaded here.
        verbose: print what the fallback did.
        config: optional :class:`SolverConfig` (or mapping/TOML path) for the
            second run's :meth:`EPOLM.forward`.

    Returns:
        ``(epo, info)``: the second run's :class:`EPOLM` when the fallback
        acted (the first instance is then released and unusable), else
        ``epo`` itself; ``info`` has ``fired``, ``outcome``
        (``no block`` / ``rejected`` / ``inert`` / ``re-run``), the block and
        the times (``t_pass`` incl. model load, ``t_second``).
    """
    import shutil
    import time

    t0 = time.perf_counter()
    images_path = images_path or epo.images_path
    depths = epo.depths_path if depths is None else depths
    first = os.path.join(work_dir, "first")
    shutil.rmtree(work_dir, ignore_errors=True)
    # With forward's feature_stage, the decision (and a splice) is made on the
    # edge stages' result, as without the stage; a re-run gets the stage at
    # its end. ETH3D bridge: deciding on the featuremetric result found a
    # 42-camera block (24 without the stage) and re-ran: 87.3 -> 79.9 AUC@1.
    pre, post = getattr(epo, "_pre_feature", None), epo.lm_params
    if pre is not None:
        epo.lm_params = pre
        epo._write_back(pre)
    try:
        epo.to_colmap(first, save_points=False, verbose=False)
        _, counts = solution_facts(epo, first)
    finally:
        if pre is not None:  # the featuremetric result stays the run's
            epo.lm_params = post
            epo._write_back(post)
    det = detect_block(
        counts, {n: v["cam_id"] for n, v in epo.images.items()}, epo.min_points
    )
    info = dict(fired=det is not None, outcome="no block", t_pass=0.0, t_second=0.0)
    if det is None:
        info["secs"] = time.perf_counter() - t0
        return epo, info
    block, st = det
    anchors = choose_anchors(block, counts)
    info.update(block=len(block), block_stats=st, anchors=len(anchors))
    sub = os.path.join(work_dir, "images")
    source = os.path.abspath(images_path)  # a link's target is read from its folder
    for n in sorted(set(block) | set(anchors)):
        os.makedirs(os.path.dirname(os.path.join(sub, n)), exist_ok=True)
        os.symlink(os.path.join(source, n), os.path.join(sub, n))
    pass_dir = os.path.join(work_dir, "pass")
    torch.cuda.empty_cache()  # the first run's cached blocks, for the model
    t1 = time.perf_counter()
    (omega or _omega_forward(model, cuda_id))(sub, pass_dir)
    info["t_pass"] = time.perf_counter() - t1
    Pm = poses_of(pycolmap.Reconstruction(first))
    Pp = poses_of(pycolmap.Reconstruction(pass_dir))
    sp = camera_spacing(Pm)
    T, inl = splice(Pm, Pp, anchors, sp)
    info["inliers"] = len(inl)
    if T is None or len(inl) < max(3, len(anchors) / 2):
        info.update(outcome="rejected", secs=time.perf_counter() - t0)
        return epo, info
    rot, mv = block_move(Pm, Pp, T, block)
    info.update(move_rot=rot, move_c=mv / sp, scale=T[0])
    if rot < INERT_ROT and mv / sp < INERT_C:
        info.update(outcome="inert", secs=time.perf_counter() - t0)
        return epo, info
    if not isinstance(depths, str | os.PathLike):
        torch.save(depths, os.path.join(work_dir, "input_depths.pth"))
        depths = os.path.join(work_dir, "input_depths.pth")
    else:
        depths = os.fspath(depths)
    start = os.path.join(work_dir, "start")
    moved = set(block) | (set(anchors) - set(inl))
    info["depths_replaced"] = write_start(
        first, pass_dir, depths, block, moved, T, start
    )
    if verbose:
        print(
            f"fallback: block of {len(block)} moved {rot:.2f} deg / {mv / sp:.2f} spacings "
            f"(anchors {len(inl)}/{len(anchors)}); EPO-LM again from the spliced start"
        )
    t2 = time.perf_counter()
    # Read before the release, which clears every dict attribute.
    ctor = _remap_ctor_cameras(dict(epo._ctor), epo)
    _release_gpu(
        epo
    )  # the second instance needs the first one's memory (bridge at 1536 px: OOM otherwise)
    new = type(epo)(
        reconstruction_path=start, images_path=images_path,
        depths_path=os.path.join(start, "depths.pth"), **ctor,
    )  # fmt: skip
    if config is None:
        new(**(forward_kwargs or {}))
    else:
        new(config, **(forward_kwargs or {}))
    info.update(
        outcome="re-run",
        t_second=time.perf_counter() - t2,
        secs=time.perf_counter() - t0,
    )
    return new, info
