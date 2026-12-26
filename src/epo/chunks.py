"""Global reconstruction of a scene with more images than one feed-forward pass takes.

The images are split into overlapping chunks that each fit one VGGT-Omega pass and one EPO-LM solve:

1. retrieval descriptors (MegaLoc) give the similarity of every pair of images;
2. :func:`plan_chunks` groups the images into chunks of similar images. A share of every chunk (``shared``, a
   quarter by default) is images borrowed from the other chunks, those most similar to its own;
3. one VGGT-Omega pass and one EPO-LM solve per chunk (:func:`refine`), each in its own frame and scale, cut into
   the groups of cameras its verified pairs hold together; the parts of the scene that share no image with the
   rest get one more chunk across (:meth:`ChunkedSfM.bridge`);
4. :func:`average` brings the chunks to one frame and scale with GlueMap's motion averaging (:func:`merge`,
   ``lm_helpers.motion_averaging``): every group is a star of relative poses, the images several chunks hold tie
   the stars together, each edge under a robust loss; the cameras a star has away from where the result puts them
   leave it (:func:`clean_groups`) and it is averaged again. The cameras that then do not sit where the images
   most like them are get a pass of their own (:meth:`ChunkedSfM.register`);
5. :meth:`ChunkedSfM.tour`: a window of EPO-LM rolled over the view graph of the merged map, every window solved
   from the map's poses and depths (no pass of the model), a third of it shared with the windows before; the windows
   of a tour are then averaged as the chunks were (:func:`average`). The whole view graph is never solved at once;
6. :meth:`ChunkedSfM.leave_out`: the cameras still not tied to the images most like them are left out of the map.

No file name and no image order is used: the chunks come from the descriptors alone.

One lens is assumed for the scene.
"""

import functools
import json
import math
import os
import shutil
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from epo.epolm import EPOLM
from epo.lm_helpers import motion_averaging
from epo.online import (
    VGGT_OMEGA_RESOLUTION,
    camera_center,
    camera_kwargs,
    free_failed_solve,
    read_camera,
    read_depth_factor,
    read_poses,
    scale_pose,
    to4,
)

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# EPO-LM's constructor arguments of a block read from disk: fused kernels and mixed precision, as every benchmark run.
EPO_KWARGS = dict(detector="canny", fuse_reduction=True, backend="triton", use_amp=True, single_camera_per_folder=True,
                  verbose=False, log_granular_time=False)  # fmt: skip


# ----------------------------------------------------------------------------
# Retrieval
# ----------------------------------------------------------------------------
def check_image_shapes(paths: list[str], res: int = VGGT_OMEGA_RESOLUTION) -> None:
    """Refuse a scene whose images do not all crop to one letterbox shape.

    ``edge_agreement`` and ``map_viewgraph`` stack every image's depth and RGB
    tensor at its letterboxed model size, and the pipeline assumes one lens.
    Checking PIL headers up front refuses mixed orientations or aspect ratios
    before retrieval, VGGT-Omega or EPO-LM run.
    """
    from PIL import Image

    from epo.wrapper.base_wrapper import BaseWrapper

    shapes: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for path in paths:
        with Image.open(path) as im:
            w, h = im.size
        shape = BaseWrapper._letterbox_resize_hw(np.float32(w), np.float32(h), res)
        shapes.setdefault(shape, set()).add((w, h))
    if len(shapes) > 1:
        found = [f"{w}x{h}" for s in sorted(shapes) for w, h in sorted(shapes[s])]
        shown = ", ".join(found[:8]) + (
            f", ... ({len(found)} sizes)" if len(found) > 8 else ""
        )
        raise ValueError(
            "ChunkedSfM needs one image aspect ratio (one lens per scene); "
            f"found sizes {shown} (model shapes {sorted(shapes)}). "
            "Resize or crop all images to one size first."
        )


@torch.no_grad()
def megaloc_descriptors(paths: list[str], device: str, batch: int = 32) -> np.ndarray:
    """Unit-norm MegaLoc descriptors ``(N, D)`` of the images, at the 322 px square MegaLoc is evaluated at.

    # MegaLoc (Berton and Masone, CVPR 2025 workshops): the retrieval model, more robust than a DINO class token in
    # the relocalisation tests.
    """
    from PIL import Image

    local = os.path.expanduser("~/.cache/torch/hub/gmberton_MegaLoc_main")
    if os.path.isdir(local):
        model = torch.hub.load(local, "get_trained_model", source="local")
    else:
        model = torch.hub.load("gmberton/MegaLoc", "get_trained_model", trust_repo=True)
    model = model.to(device).eval()
    mean, std = (torch.tensor(v, device=device)[:, None, None] for v in IMAGENET)
    out = []
    for start in range(0, len(paths), batch):
        x = []
        for p in paths[start : start + batch]:
            im = Image.open(p).convert("RGB").resize((322, 322), Image.BILINEAR)
            x.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1))
        x = torch.stack(x).to(device).float() / 255
        out.append(F.normalize(model((x - mean) / std).float(), dim=-1).cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(out).numpy()


# A pair is placed when its edge test is over this: on a merged map it passes 96 % of the pairs within half a
# degree of the truth and 7 % of those more than two degrees off.
PLACED = 0.25


def exact(fn):
    """``fn`` run with float32 products computed in full, the process's setting given back after.

    EPO-LM's setup leaves TF32 on for the process (``set_float32_matmul_precision("high")``), so without this the
    map's pair tests would depend on whether a solve ran before them (on one map, 1884 pairs changed side).
    """

    @functools.wraps(fn)
    def run(*args, **kwargs):
        was = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return fn(*args, **kwargs)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = was

    return run


@exact
@torch.no_grad()
def edge_agreement(entries: dict, keys: list, ia, ib, device: str = "cuda:0", camera=None, near: float = 1.5,
                   points: int = 1024, least: int = 30, batch: int = 2048, seed: int = 42) -> np.ndarray:  # fmt: skip
    """Whether the pairs ``(ia[p], ib[p])`` of a map are placed, not merely overlapping: for each, how much more of
    one image's edge points fall on an edge of the other than chance would have, the smaller of the two directions.

    The edge points of an image (Canny on the model's input image, ``points`` of them) are carried into the other
    with the image's depth and the two poses; those the other's depth does not hide count, and of them the share
    that lands within ``near`` pixels of an edge there, less the share of the other's pixels that are that near an
    edge (chance), over one minus it. NaN with under ``least`` points seen.

    The round trip (:func:`map_viewgraph`) is a test of depth along the rays: indoors a camera turned by several
    degrees still sees walls at about the depth expected, and passes. This is EPO's own residual, edges on edges,
    read as a test: a pair one degree off is at chance (3 pixels at the model's 416-pixel input).
    """
    import cv2
    import kornia

    D = torch.stack([entries[k]["depth"].float() for k in keys]).to(device)
    K = torch.stack([entries[k]["intrinsic"].float() for k in keys]).to(device)
    if (
        camera is not None
    ):  # the scene's lens at the depth maps' size, as in map_viewgraph
        K = K.clone()
        K[:, 0, 0] = K[:, 1, 1] = (
            float(camera[0]) * float(K[:, 0, 2].median()) / float(camera[1])
        )
    T = torch.stack([entries[k]["pose"].float() for k in keys]).to(device)
    R, t, Ki = T[:, :3, :3], T[:, :3, 3], torch.linalg.inv(K)
    n, h, w = D.shape

    def gray(ks):
        return kornia.color.rgb_to_grayscale(
            torch.stack([entries[k]["image"].float() for k in ks]).to(device)
        )

    edges = (
        torch.cat(
            [kornia.filters.canny(gray(keys[s : s + 64]))[1] for s in range(0, n, 64)]
        )[:, 0]
        > 0
    )
    dist = np.stack(
        [
            cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 5)
            for e in edges.cpu().numpy()
        ]
    )
    close = (torch.from_numpy(dist).to(device) <= near).reshape(n, -1)
    chance = close.float().mean(1)
    gen = torch.Generator().manual_seed(seed)
    uv, valid = (
        torch.zeros(n, points, 2, dtype=torch.long),
        torch.zeros(n, points, dtype=torch.bool),
    )
    usable = (edges & (D > 0)).cpu()
    for i in range(n):
        yx = torch.nonzero(usable[i])
        yx = yx[torch.randperm(len(yx), generator=gen)[:points]]
        uv[i, : len(yx)], valid[i, : len(yx)] = yx.flip(1), True
    uv, valid = uv.to(device), valid.to(device)
    flat = D.reshape(n, -1)
    z0 = flat.gather(1, uv[..., 1] * w + uv[..., 0])
    rays = torch.einsum(
        "nij,npj->npi",
        Ki,
        torch.cat([uv.float() + 0.5, torch.ones(n, points, 1, device=device)], -1),
    )

    def one_way(a, b):
        world = torch.einsum(
            "bji,bpj->bpi", R[a], z0[a][..., None] * rays[a] - t[a][:, None]
        )
        p = torch.einsum(
            "bij,bpj->bpi",
            K[b],
            torch.einsum("bij,bpj->bpi", R[b], world) + t[b][:, None],
        )
        zb = p[..., 2]
        col, row = (
            (p[..., 0] / zb.clamp(min=1e-9)).floor().long(),
            (p[..., 1] / zb.clamp(min=1e-9)).floor().long(),
        )
        ok = valid[a] & (zb > 0) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
        at = row.clamp(0, h - 1) * w + col.clamp(0, w - 1)
        db = flat[b].gather(1, at)
        ok &= db > 0
        ratio = torch.where(
            ok, zb / db.clamp(min=1e-9), torch.nan
        )  # the depths of two passes: up to a scale
        ok &= (
            ratio / torch.nan_to_num(ratio.nanmedian(1).values, nan=1.0)[:, None] - 1
        ).abs() < 0.1
        seen = ok.float().sum(1)
        hit = (close[b].gather(1, at) & ok).float().sum(1) / seen.clamp(min=1)
        return torch.where(
            seen >= least, (hit - chance[b]) / (1 - chance[b]), torch.nan
        )

    ia, ib = (
        torch.as_tensor(ia, device=device, dtype=torch.long),
        torch.as_tensor(ib, device=device, dtype=torch.long),
    )
    out = torch.empty(len(ia), device=device)
    for s in range(0, len(ia), batch):
        a, b = ia[s : s + batch], ib[s : s + batch]
        out[s : s + batch] = torch.minimum(
            one_way(a, b), one_way(b, a)
        )  # (NaN if either is)
    return out.cpu().numpy()


@exact
@torch.no_grad()
def map_viewgraph(entries: dict, keys: list, device: str = "cuda:0", step: int = 8, tol: float = 3.0, batch: int = 4096,
                  camera=None, overlap: bool = False):  # fmt: skip
    """The verified view graph of a map: ``(N, N)``, for every pair of images the share of a grid of points of one
    that comes back within ``tol`` pixels from a round trip through the other (unprojected with its depth, projected
    into the other, unprojected with the other's depth, projected back); the smaller of the two directions, zero on
    the diagonal, and zero for a pair that is not placed: one whose edges do not fall on the other's
    (:func:`edge_agreement` over ``PLACED``). The round trip says that two images see the same surfaces, the edge
    test that they see them from where the map has them. With ``overlap`` the round trip alone is returned too,
    ``(overlap, verified)``: what a tour plans its windows on, as the cameras half a degree off, which a tour is
    there to bring in, are not placed yet.

    It is EPO's pair test (``filter_viewgraph_by_reprojection_batched``) on the poses and depths of the map, for all
    pairs at once and with a pinhole camera; the depth of the return trip is rescaled to the forward trip's (its
    ``scale_tolerant``), as the depth maps of a map come from several passes. One image size is assumed.
    ``camera`` (:func:`read_camera`: f, cx, cy, ... at EPO-LM's size): the scene's one lens, used for every image in
    place of the model's own focal length per image, which is a few percent off.
    """
    D = torch.stack([entries[k]["depth"].float() for k in keys]).to(device)
    K = torch.stack([entries[k]["intrinsic"].float() for k in keys]).to(device)
    if (
        camera is not None
    ):  # brought to the depth maps' size by the principal point, which both have at the centre
        r = float(K[:, 0, 2].median()) / float(camera[1])
        K = K.clone()
        K[:, 0, 0] = K[:, 1, 1] = float(camera[0]) * r
    T = torch.stack([entries[k]["pose"].float() for k in keys]).to(device)
    R, t, Ki = T[:, :3, :3], T[:, :3, 3], torch.linalg.inv(K)
    n, h, w = D.shape
    v, u = torch.meshgrid(
        torch.arange(step // 2, h, step, device=device),
        torch.arange(step // 2, w, step, device=device),
        indexing="ij",
    )
    uv1 = torch.stack(
        [
            u.reshape(-1) + 0.5,
            v.reshape(-1) + 0.5,
            torch.ones(u.numel(), device=device),
        ],
        1,
    )  # (P, 3)
    z0 = D[:, v.reshape(-1), u.reshape(-1)]  # (N, P)
    flat = D.reshape(n, -1)

    def move(x, a, b):  # points in a's camera -> b's camera
        world = torch.einsum("bji,bpj->bpi", R[a], x - t[a][:, None])
        return torch.einsum("bij,bpj->bpi", R[b], world) + t[b][:, None]

    def project(x, c):
        p = torch.einsum("bij,bpj->bpi", K[c], x)
        return p[..., :2] / p[..., 2:].clamp(min=1e-9), p[..., 2]

    out = torch.zeros(n, n, device=device)
    ia, ib = torch.triu_indices(n, n, 1, device=device)
    ia, ib = torch.cat([ia, ib]), torch.cat([ib, ia])
    for s in range(0, len(ia), batch):
        a, b = ia[s : s + batch], ib[s : s + batch]
        za = z0[a]
        xb = move(za[..., None] * torch.einsum("bij,pj->bpi", Ki[a], uv1), a, b)
        pb, zb = project(xb, b)
        col, row = pb[..., 0].floor().long(), pb[..., 1].floor().long()
        ok = (za > 0) & (zb > 0) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
        db = flat[b].gather(1, (row.clamp(0, h - 1) * w + col.clamp(0, w - 1)))
        ok &= db > 0
        ratio = torch.where(ok, zb / db.clamp(min=1e-9), torch.nan)
        db = db * torch.nan_to_num(ratio.nanmedian(1).values, nan=1.0)[:, None]
        back = torch.stack([col + 0.5, row + 0.5, torch.ones_like(db)], -1)
        xa = move(db[..., None] * torch.einsum("bij,bpj->bpi", Ki[b], back), b, a)
        pa, zz = project(xa, a)
        # the pixel of b the point was read at is up to half a pixel from where it fell: allowed for in the tolerance
        good = ok & (zz > 0) & ((pa - uv1[None, :, :2]).norm(dim=-1) < tol + 1.0)
        out[a, b] = good.float().mean(1)
    out = torch.minimum(out, out.T)
    seen = out.cpu().numpy() if overlap else None
    ia, ib = torch.nonzero(torch.triu(out, 1) > 0, as_tuple=True)
    lost = torch.from_numpy(
        ~(edge_agreement(entries, keys, ia, ib, device, camera) > PLACED)
    ).to(device)
    out[ia[lost], ib[lost]] = out[ib[lost], ia[lost]] = 0.0
    return (seen, out.cpu().numpy()) if overlap else out.cpu().numpy()


# ----------------------------------------------------------------------------
# Chunks
# ----------------------------------------------------------------------------
def farthest_points(desc: np.ndarray, k: int, first: int = 0) -> list[int]:
    """``k`` images spread over descriptor space: each next one is the least similar to those taken (``first`` the
    start).
    """
    taken, best = [first], desc @ desc[first]
    while len(taken) < min(k, len(desc)):
        nxt = int(np.argmin(best))
        taken.append(nxt)
        best = np.maximum(best, desc @ desc[nxt])
    return taken


def balanced_groups(
    desc: np.ndarray, k: int, seed: int = 42, rounds: int = 12
) -> np.ndarray:
    """``(N,)`` group of every image: ``k`` groups of similar images whose sizes differ by one at most.

    K-means on the unit descriptors, started from ``k`` images spread over descriptor space, with every assignment made
    under the size limit: the images are taken in the order of how much they prefer their best group to their second
    best, so an image with one clear group gets it before the group is full.
    """
    n = len(desc)
    if k <= 1:
        return np.zeros(n, int)
    cap = math.ceil(n / k)
    centres = desc[
        farthest_points(desc, k, first=int(np.random.default_rng(seed).integers(n)))
    ]
    group = np.full(n, -1)
    for _ in range(rounds):
        sim = desc @ centres.T
        top = np.sort(sim, 1)
        order = np.argsort(-(top[:, -1] - top[:, -2]))
        new, size = np.full(n, -1), np.zeros(k, int)
        for i in order:
            for g in np.argsort(-sim[i]):
                if size[g] < cap:
                    new[i], size[g] = g, size[g] + 1
                    break
        if (new == group).all():
            break
        group = new
        centres = np.stack(
            [
                desc[group == g].mean(0) if (group == g).any() else centres[g]
                for g in range(k)
            ]
        )
        centres /= np.linalg.norm(centres, axis=1, keepdims=True) + 1e-12
    return group


def plan_chunks(
    desc: np.ndarray, capacity: int, shared: float = 0.25, seed: int = 42
) -> dict:
    """The chunks of a scene: ``{"chunks": [[image, ...], ...], "home": (N,), "shared": [...]}``.

    Every image has one home chunk (``home``, :func:`balanced_groups` on the descriptors); a chunk holds its own
    images first, then images borrowed from the other chunks: those most similar to its own (an image's score is
    its mean similarity to the three of the chunk's own images most like it). ``shared[c]`` is the share of chunk
    ``c`` that is not its own: ``shared`` of ``capacity`` at least, unless the scene has too few other images. A scene
    that fits one chunk is one chunk.
    """
    n = len(desc)
    if n <= capacity:
        return dict(chunks=[list(range(n))], home=np.zeros(n, int), shared=[0.0])
    own = max(2, int(round(capacity * (1 - shared))))
    k = math.ceil(n / own)
    home = balanced_groups(desc, k, seed)
    sim = desc @ desc.T
    chunks, share = [], []
    for c in range(k):
        mine = np.flatnonzero(home == c).tolist()
        outside = np.flatnonzero(home != c)
        score = np.sort(sim[np.ix_(outside, mine)], 1)[:, -3:].mean(1)
        taken = [int(outside[j]) for j in np.argsort(-score)[: capacity - len(mine)]]
        chunks.append(mine + taken)
        share.append(len(taken) / len(chunks[-1]))
    return dict(chunks=chunks, home=home, shared=share)


# ----------------------------------------------------------------------------
# Poses
# ----------------------------------------------------------------------------
def plan_windows(
    affinity: np.ndarray, capacity: int, overlap: float = 0.33
) -> list[tuple[list, list]]:
    """A window rolling over the view graph of a map: ``[(images, new), ...]``, every image new in one window.

    A window takes ``capacity * (1 - overlap)`` images no window has had yet: one that touches the windows so far
    (the last one first), then, one by one, the image that overlaps most with those just taken. Its other
    ``capacity * overlap`` images are the ones already taken that overlap most with them, so each window is solved
    with a third of its cameras already refined, as a pair of EPO shares a camera with the next, one level up. The
    first window is
    ``capacity`` new images, grown from the image with the fewest partners, an end of the graph.
    Images that overlap with none are left to a window of their own kind: a window stops growing where the graph ends.
    """
    sim = np.maximum(affinity, affinity.T).astype(np.float64)
    np.fill_diagonal(sim, 0.0)
    n = len(sim)
    taken, last, windows = np.zeros(n, bool), [], []
    seed = int(np.argmin((sim > 0).sum(1) + 1e9 * (sim.sum(1) == 0)))
    while not taken.all():
        if windows:
            free = np.flatnonzero(~taken)
            near = sim[np.ix_(free, last)].max(1)
            anywhere = sim[np.ix_(free, np.flatnonzero(taken))].max(1)
            seed = int(free[np.argmax(near if near.max() > 0 else anywhere)])
        new, link = [seed], sim[seed].copy()
        taken[seed] = True
        while len(new) < (
            capacity if not windows else max(1, round(capacity * (1 - overlap)))
        ):
            link[taken] = -1.0
            j = int(np.argmax(link))
            if link[j] <= 0:
                break
            new.append(j)
            taken[j] = True
            link += sim[j]
        before = np.setdiff1d(np.flatnonzero(taken), new)
        score = sim[np.ix_(before, new)].sum(1) if len(before) else np.zeros(0)
        old = [
            int(before[k])
            for k in np.argsort(-score)[: capacity - len(new)]
            if score[k] > 0
        ]
        windows.append((old + new, new))
        last = old + new
    return windows


def similarity_between(new: dict, ref: dict, keys: list) -> tuple[float, np.ndarray]:
    """``(s, G_inv)`` with ``ref[k] ~ scale_pose(new[k], s) @ G_inv`` over the images ``keys`` both hold.

    The scale is the median ratio of the distances between camera centres; the rigid part is the median rotation
    (chordal mean of the per-image estimates within 3 MAD of their median angle) and the median translation, so a few
    cameras that moved do not carry it.
    """
    keys = list(keys)
    if len(keys) < 2:
        raise ValueError(
            "two shared images or more are needed to bring a block to the map"
        )
    a, b = (
        np.stack([camera_center(new[k]) for k in keys]),
        np.stack([camera_center(ref[k]) for k in keys]),
    )
    iu = np.triu_indices(len(keys), 1)
    da, db = (
        np.linalg.norm(a[:, None] - a[None], axis=-1)[iu],
        np.linalg.norm(b[:, None] - b[None], axis=-1)[iu],
    )
    ok = da > 1e-9
    s = float(np.median(db[ok] / da[ok])) if ok.any() else 1.0
    G = np.stack([np.linalg.inv(scale_pose(new[k], s)) @ ref[k] for k in keys])
    R0 = _chordal(G[:, :3, :3])
    ang = np.degrees(
        np.arccos(np.clip((np.einsum("nij,ij->n", G[:, :3, :3], R0) - 1) / 2, -1, 1))
    )
    keep = (
        ang
        <= np.median(ang) + 3 * 1.4826 * np.median(np.abs(ang - np.median(ang))) + 1e-9
    )
    out = np.eye(4)
    out[:3, :3] = _chordal(G[keep, :3, :3])
    out[:3, 3] = np.median(G[keep, :3, 3], axis=0)
    return s, out


def _chordal(R: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(R.sum(0))
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def pose_change(a: dict, b: dict, keys: list) -> tuple[np.ndarray, np.ndarray]:
    """Per image, the rotation between its two poses (degrees) and the distance between its two centres."""
    rot = [
        np.degrees(
            np.arccos(np.clip((np.trace(a[k][:3, :3] @ b[k][:3, :3].T) - 1) / 2, -1, 1))
        )
        for k in keys
    ]
    return np.array(rot), np.array(
        [np.linalg.norm(camera_center(a[k]) - camera_center(b[k])) for k in keys]
    )


# ----------------------------------------------------------------------------
# One block: EPO-LM
# ----------------------------------------------------------------------------
def refine(entries: dict, images: str, out: str, device: str, epo_kwargs: dict | None = None, camera=None) -> tuple[dict, np.ndarray, dict, list, list]:  # fmt: skip
    """EPO-LM on the images of ``entries`` (ff_data with their start poses): ``({key: T_cw}, camera, {key: depth
    factor}, groups, edges)``. ``edges``: the pairs that pass EPO's pair test at the solved cameras
    (:func:`verified_groups`) and are placed (:func:`edge_agreement`); ``groups``: the block's images in the groups
    those pairs tie together (:func:`split_groups`), the largest first.

    The pairs must also be placed: the pair test alone kept the parts of a block that had come apart in one group
    (on one scene, 86 cameras several degrees off inside their groups).

    The block is written to ``out`` as a COLMAP model with its depth maps and read back from disk, so that EPO-LM's
    fine stages see the images of ``images`` at full size, as an offline run does. Every pose is free; the camera is
    free too, or held at ``camera`` (the scene's lens, once the chunks have given it). The poses returned are in the
    frame and scale of the start poses: the export moves and rescales the block, and the similarity that brings it
    back is taken on all its images.
    """
    keys = list(entries)
    # One lens for the scene. EPO-LM gives the images of a folder one camera
    # and an image outside any folder a camera of its own (epo.py, single_camera_per_folder), so a scene whose images
    # sit right in ``images`` was solved with a camera per image and the same images in a
    # camera folder with one. The block's images are handed to EPO-LM as one folder of links, named by their order.
    rank = {k: i for i, k in enumerate(sorted(keys))}
    name = {k: f"lens/{rank[k]:06d}{os.path.splitext(k)[1]}" for k in keys}
    names, key_of = [name[k] for k in keys], {name[k]: k for k in keys}
    kw = dict(
        device=device,
        single_camera_per_folder=True,
        verbose=False,
        camera_model="SIMPLE_PINHOLE",
    )
    # Keep the initial viewgraph and edge selection in the export's original precision.
    kw["use_amp"] = False
    start = EPOLM.from_ff({name[k]: entries[k] for k in keys}, **kw)
    shutil.rmtree(out, ignore_errors=True)
    start.to_colmap(
        out, verbose=False, save_points=False, save_depth=True, depth_refit="lstsq"
    )
    del start
    links = os.path.join(out, "images")
    os.makedirs(os.path.join(links, "lens"))
    for k in keys:
        os.symlink(
            os.path.abspath(os.path.join(images, k)), os.path.join(links, name[k])
        )
    torch.cuda.empty_cache()
    epo_kw = dict(
        EPO_KWARGS, device=device, camera_model="RADIAL", **(epo_kwargs or {})
    )
    if camera is not None:  # one lens for the scene, known
        epo_kw.update(camera_kwargs(camera, optim=False))
    epo = EPOLM(
        reconstruction_path=out,
        images_path=links,
        depths_path=os.path.join(out, "depths.pth"),
        **epo_kw,
    )
    by_key = lambda d: {key_of[n]: v for n, v in d.items()}  # noqa: E731
    before = by_key(read_poses(epo, names))
    epo()
    poses, cam, factor = (
        by_key(read_poses(epo, names)),
        read_camera(epo),
        by_key(read_depth_factor(epo, names)),
    )
    edges = [(key_of[a], key_of[b]) for a, b in verified_groups(epo, names)[1]]
    del epo
    torch.cuda.empty_cache()
    # back to the frame of the start poses
    start_poses = {k: to4(entries[k]["pose"]) for k in keys}
    s, G_inv = similarity_between(before, start_poses, keys)
    poses = {k: scale_pose(poses[k], s) @ G_inv for k in keys}
    solved = {
        k: dict(
            entries[k],
            depth=entries[k]["depth"] * factor[k],
            pose=torch.from_numpy(poses[k][:3, :4]).float(),
        )
        for k in keys
    }
    at = {k: i for i, k in enumerate(keys)}
    placed = (
        edge_agreement(
            solved,
            keys,
            [at[a] for a, _ in edges],
            [at[b] for _, b in edges],
            device,
            cam,
        )
        > PLACED
    )
    edges = [e for e, ok in zip(edges, placed, strict=True) if ok]
    return poses, cam, {k: factor[k] for k in keys}, split_groups(keys, edges), edges


@torch.no_grad()
def verified_groups(epo, keys: list) -> list[list]:
    """The images of a solved block in groups whose cameras EPO's pair test holds together, the largest first.

    One pass can place a part of its images as a rigid block away from the rest (Barn, 100 images: a group of 25
    borrowed images 3.6 degrees off, another 11 degrees off), and EPO-LM keeps it there, because no pair across the
    error passes the pair test. The same test tells the parts apart: every pair of the block is tested at the solved
    cameras (the round-trip inliers of ``EPOLM._retest_counts``, as ``lm_helpers.fallback`` does), and the groups are
    the connected parts of the graph of the pairs that pass. Relative poses are trusted inside a group only.
    """
    pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1 :]]
    _, counts = epo._retest_counts(pairs, epo._retest_camera(epo.lm_params))
    edges = [p for p in pairs if float(counts.get(p, 0.0)) >= epo.min_points]
    return split_groups(keys, edges), edges


CUT = 0.1  # a part is split off when fewer than this share of its pairs' ends cross to the rest


def split_groups(keys: list, edges: list, cut: float = CUT) -> list[list]:
    """The groups of a block from the pairs that pass the pair test (``edges``), the largest first.

    Connected parts first; then a part is cut in two wherever few of its passing pairs cross: its images are ordered
    by the Fiedler vector of the pair graph, the cut of lowest conductance along that order is taken (Shi and Malik's
    normalised cut, PAMI 2000), and it is made when the conductance is under ``cut``, again on each side. A few
    passing pairs do not join two blocks: rooms that look alike let pairs pass across a part that sat 87 degrees
    off the rest.
    """
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(keys)
    graph.add_edges_from(edges)
    out, todo = [], [sorted(c) for c in nx.connected_components(graph)]
    while todo:
        part = todo.pop()
        halves = _best_cut(graph.subgraph(part), cut) if len(part) >= 6 else None
        if halves is None:
            out.append(part)
        else:
            todo.extend(halves)
    return sorted(out, key=len, reverse=True)


def _best_cut(g, cut: float):
    nodes = sorted(g.nodes)
    a = np.zeros((len(nodes), len(nodes)))
    pos = {k: i for i, k in enumerate(nodes)}
    for u, v in g.edges:
        a[pos[u], pos[v]] = a[pos[v], pos[u]] = 1.0
    deg = a.sum(1)
    d = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
    _, vec = np.linalg.eigh(np.eye(len(nodes)) - d[:, None] * a * d[None])
    order = np.argsort(d * vec[:, 1])
    a, deg = a[np.ix_(order, order)], deg[order]
    best, where = np.inf, None
    inside = np.cumsum(deg)  # the volume of the first i + 1 images
    crossing = 0.0
    for i in range(len(nodes) - 1):
        crossing += a[i, i + 1 :].sum() - a[i, :i].sum()
        if i + 1 < 3 or len(nodes) - i - 1 < 3:
            continue
        phi = crossing / max(min(inside[i], inside[-1] - inside[i]), 1e-9)
        if phi < best:
            best, where = phi, i + 1
    if where is None or best >= cut:
        return None
    return [
        sorted(nodes[k] for k in order[:where]),
        sorted(nodes[k] for k in order[where:]),
    ]


# ----------------------------------------------------------------------------
# The chunks in one frame: GlueMap's motion averaging
# ----------------------------------------------------------------------------
def merge(
    chunk_poses: list[dict], start: dict | None = None, device: str = "cpu"
) -> tuple[dict, list[float], dict]:
    """The chunks' cameras in one frame: ``({key: T_cw}, [scale of chunk c], log)``.

    ``chunk_poses[c]`` are the poses of chunk ``c`` in its own frame and scale. Every chunk is a star around its first
    image, with the pose of each of its images relative to it; an image held by several chunks is in several stars.
    GlueMap's rotation averaging and similarity averaging (``lm_helpers.motion_averaging``; Pan et al., GlueMap) then
    give every image one rotation and one centre and every chunk one scale, each star edge under a Huber loss.
    They start from the chunks chained along the chunk graph's
    maximum spanning tree (:func:`similarity_between` on the shared images), or from the poses of ``start`` where
    it has them (a map from before). A length of chunk ``c`` is the merged length times ``scale[c]``. The two
    averagings are dense linear algebra and run on ``device`` (minutes on the CPU for about 1900 images).
    """
    import networkx as nx

    n = len(chunk_poses)
    index = {
        k: i for i, k in enumerate(dict.fromkeys(k for c in chunk_poses for k in c))
    }
    # the chunk graph and its chain: where every chunk starts
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for a in range(n):
        for b in range(a + 1, n):
            both = [k for k in chunk_poses[a] if k in chunk_poses[b]]
            if len(both) >= 2:
                graph.add_edge(a, b, weight=len(both))
    if not nx.is_connected(graph):
        raise RuntimeError(
            f"the chunks do not connect: {nx.number_connected_components(graph)} groups share no images"
        )
    tree = nx.maximum_spanning_tree(graph)
    root = max(range(n), key=lambda c: tree.degree(c))
    placed = {
        root: (1.0, np.eye(4))
    }  # chunk -> (s, G_inv): map pose = scale_pose(T, s) @ G_inv
    given = start or {}
    start = {k: given.get(k, T).copy() for k, T in chunk_poses[root].items()}
    if given:
        placed[root] = similarity_between(
            chunk_poses[root], start, list(chunk_poses[root])
        )
    for _a, b in nx.bfs_edges(tree, root):
        both = [k for k in chunk_poses[b] if k in start]
        s, G_inv = similarity_between(chunk_poses[b], start, both)
        placed[b] = (s, G_inv)
        for k, T in chunk_poses[b].items():
            start.setdefault(k, given.get(k, scale_pose(T, s) @ G_inv))
    pd = dict(indexes=[], extrinsics=[], pose_scores=[], median_tri_angle=[])
    for poses in chunk_poses:
        keys = list(poses)
        inv0 = np.linalg.inv(poses[keys[0]])
        pd["indexes"].append([index[k] for k in keys])
        pd["extrinsics"].append(
            torch.from_numpy(np.stack([poses[k] @ inv0 for k in keys]))[None]
        )
        pd["pose_scores"].append(torch.ones(1, len(keys), dtype=torch.float64))
        pd["median_tri_angle"].append(
            torch.full((len(keys) - 1,), 90.0)
        )  # no edge is left out for its baseline
    rot0 = {index[k]: T[:3, :3] for k, T in start.items()}
    gauge = (index[next(iter(chunk_poses[root]))],)
    with torch.device(device):  # (the averagings' tensors are made where this says)
        rotations, r_log = motion_averaging.rotation_averaging(
            pd, {i: torch.from_numpy(R) for i, R in rot0.items()}, fixed=gauge
        )
        centers0 = {index[k]: camera_center(T) for k, T in start.items()}
        scales0 = [np.array([1.0 / placed[c][0]]) for c in range(n)]
        centers, scales, s_log = motion_averaging.similarity_averaging(
            pd, rotations, centers0, scales0, max_num_iterations=200
        )
    out = {}
    for k, i in index.items():
        T = np.eye(4)
        T[:3, :3] = np.asarray(rotations[i])
        T[:3, 3] = -T[:3, :3] @ centers[i]
        out[k] = T
    log = dict(rotation=r_log.get("termination"), similarity=s_log.get("termination"), edges=sum(len(c) - 1 for c in chunk_poses),
               chunk_edges=graph.number_of_edges())  # fmt: skip
    return out, [float(s[0]) for s in scales], log


def stars_of(
    block_poses: list[dict], block_groups: list[list]
) -> tuple[list[dict], list[dict]]:
    """The stars of the averaging: ``(stars, owner)``.

    One star per group of a block with three images or more (its poses, in the block's frame); ``owner[b]`` is
    ``{key: star}`` for the images of block ``b`` that are in one. How the groups of one block sit against each
    other is not used: only what the pair test verified ties the stars.
    """
    stars, owner = [], []
    for poses, groups in zip(block_poses, block_groups, strict=True):
        mine = {}
        for g in groups:
            if len(g) < 3:
                continue
            mine.update({k: len(stars) for k in g})
            stars.append({k: poses[k] for k in g})
        owner.append(mine)
    return stars, owner


def pieces(stars: list[dict], keys: list) -> tuple[list[set], list]:
    """``(parts, loose)``: the sets of images the stars tie together (two stars are tied by two shared images), the
    largest first, and the images no star holds.
    """
    import networkx as nx

    graph = nx.Graph()
    graph.add_nodes_from(range(len(stars)))
    for a in range(len(stars)):
        for b in range(a + 1, len(stars)):
            if sum(k in stars[b] for k in stars[a]) >= 2:
                graph.add_edge(a, b)
    parts = sorted(
        ({k for s in c for k in stars[s]} for c in nx.connected_components(graph)),
        key=len,
        reverse=True,
    )
    held = set().union(*parts) if parts else set()
    return parts, [k for k in keys if k not in held]


def place_rest(
    merged: dict,
    star_scales: list,
    owner: list[dict],
    block_poses: list[dict],
    known: dict | None = None,
):
    """``(poses of every image, scale of every block)`` after the averaging.

    A block's scale is that of its largest star in the averaging. An image the averaging did not place (no star
    holds it, or its star is not tied to the largest part) keeps the pose it had (``known``), or takes the one its
    block gives it: the block, as the pass and EPO-LM left it, is laid on the images already placed. The blocks are
    taken in the order of how many of their images are placed, so a block reached only through another comes after
    it.
    """
    out, scales = dict(merged), [1.0] * len(block_poses)
    todo = list(range(len(block_poses)))
    while todo:
        b = max(todo, key=lambda b: sum(k in out for k in block_poses[b]))
        todo.remove(b)
        poses = block_poses[b]
        placed = [k for k in poses if k in out]
        s_blk, G_inv = (
            similarity_between(poses, out, placed)
            if len(placed) >= 2
            else (1.0, np.eye(4))
        )
        sizes = {}
        for s in owner[b].values():
            if not math.isnan(star_scales[s]):
                sizes[s] = sizes.get(s, 0) + 1
        scales[b] = star_scales[max(sizes, key=sizes.get)] if sizes else 1.0 / s_blk
        for k, T in poses.items():
            if k not in out:
                out[k] = (
                    known[k]
                    if known is not None and k in known
                    else scale_pose(T, s_blk) @ G_inv
                )
    return out, scales


MIN_TIES = 5  # the images a suspect camera must be tied to, where a pass of its own puts it, to be moved there
CLEAN = 0.5  # degrees: a camera of a star further than this from where the map has it is left out of the star


def lay(
    poses: dict, ref: dict, keys: list, tol: float = 1.0
) -> tuple[dict, float, np.ndarray]:
    """``poses`` of ``keys`` laid on ``ref`` by their similarity: ``({key: T_cw}, scale, turn of every key)``.

    The similarity is fitted on the cameras that agree with it (those within ``tol`` degrees, or three times the
    median, of where it puts them), so the cameras that sit elsewhere do not drag the rest.
    """
    fit = list(keys)
    for _ in range(3):
        g, G_inv = similarity_between(poses, ref, fit)
        placed = {k: scale_pose(poses[k], g) @ G_inv for k in keys}
        rot, _ = pose_change(ref, placed, list(keys))
        keep = [
            k
            for k, r in zip(keys, rot, strict=False)
            if r < max(tol, 3 * float(np.median(rot)))
        ]
        if len(keep) < 3 or len(keep) == len(fit):
            break
        fit = keep
    return placed, g, rot


def clean_groups(
    block_poses: list[dict], block_groups: list[list], ref: dict, tol: float = CLEAN
) -> tuple[list[list], int]:
    """The groups without the cameras that do not sit where the map ``ref`` has them: ``(groups, cameras left out)``.

    Every group is laid on the map (:func:`lay`) and keeps the cameras within ``tol`` degrees of their place there.
    A star is rigid: one camera EPO-LM threw inside its block, or a few that came apart from the rest of their
    group, bend every edge of the star they are in, and the averaging's robust loss, which sees one edge at a
    time, cannot tell. A camera left out is not given back, however well its block's place for it passes the
    pair test: such cameras bend their windows' stars (on one scene a tour then lost 9 AUC@1).
    """
    out, dropped = [], 0
    for poses, groups in zip(block_poses, block_groups, strict=True):
        new = []
        for g in groups:
            if len(g) < 3:
                continue
            rot = lay(poses, ref, list(g), tol)[2]
            keep = [k for k, r in zip(g, rot, strict=False) if r < tol]
            dropped += len(g) - len(keep)
            if len(keep) >= 3:
                new.append(keep)
        out.append(new)
    return out, dropped


def average(
    block_poses: list[dict],
    block_groups: list[list],
    start: dict | None = None,
    rounds: int = 3,
    device: str = "cpu",
):
    """The blocks' cameras in one frame and scale: ``(poses, averaged, scales, log)``.

    GlueMap's averaging (:func:`merge`) of the stars of the largest part of the scene (:func:`pieces`), the other
    images placed from their blocks or left where ``start`` has them (:func:`place_rest`); then, up to ``rounds``
    times, the stars are cleaned against the result (:func:`clean_groups`) and averaged again from it, until the
    cleaning leaves out no other number of cameras. With ``start`` (a map: the blocks are windows of it) the stars
    are cleaned against it before the first averaging. ``averaged``: the images a star of the averaging holds;
    ``scales[b]``: ``{key: scale}`` of block ``b``'s images in such a star (a length of the block is the
    averaged length times it) and, under ``None``, the block's own scale for its other images.
    """
    import networkx as nx

    groups, dropped = (
        clean_groups(block_poses, block_groups, start)
        if start is not None
        else (block_groups, None)
    )
    cur = start
    for r in range(rounds + 1):
        stars, owner = stars_of(block_poses, groups)
        if not stars:  # nothing left to average (every group cleaned away)
            return (
                dict(start or {}),
                set(),
                [{None: 1.0} for _ in block_poses],
                dict(left_out=0, cleaned=dropped or 0, averagings=r),
            )
        graph = nx.Graph()
        graph.add_nodes_from(range(len(stars)))
        graph.add_edges_from(
            (a, b)
            for a in range(len(stars))
            for b in range(a + 1, len(stars))
            if sum(k in stars[b] for k in stars[a]) >= 2
        )
        keep = sorted(
            max(
                nx.connected_components(graph),
                key=lambda c: len({k for i in c for k in stars[i]}),
            )
        )
        merged, sc, log = merge([stars[i] for i in keep], start=cur, device=device)
        star_scales = [float("nan")] * len(stars)
        for i, x in zip(keep, sc, strict=True):
            star_scales[i] = x
        cur, block_scales = place_rest(
            merged, star_scales, owner, block_poses, known=start
        )
        again, n = clean_groups(block_poses, block_groups, cur)
        if n == dropped or r == rounds or (start is None and not any(again)):
            break
        groups, dropped = again, n
    scales = [
        {
            None: block_scales[b],
            **{
                k: star_scales[i]
                for k, i in o.items()
                if not math.isnan(star_scales[i])
            },
        }
        for b, o in enumerate(owner)
    ]
    return (
        cur,
        set(merged),
        scales,
        dict(
            log, left_out=len(stars) - len(keep), cleaned=dropped or 0, averagings=r + 1
        ),
    )


# ----------------------------------------------------------------------------
# The pipeline
# ----------------------------------------------------------------------------
class ChunkedSfM:
    """VGGT-Omega + EPO-LM on a scene larger than one pass (see the module's docstring).

    Args:
        chunker: ``(paths, keys) -> ff_data`` of one pass, as ``online.VGGTOmegaChunker``.
        images: The images' root folder (the keys are the names relative to it).
        work: A folder for the blocks' models.
        capacity: The most images of one chunk (one pass and one EPO-LM solve).
        shared: The share of a chunk that is images of other chunks.
        round_capacity: The most images of a window of a tour (EPO-LM alone: more fit than in a chunk).
    """

    STATE = (
        "keys",
        "paths",
        "index",
        "desc",
        "entries",
        "poses",
        "camera",
        "info",
        "plan",
    )

    def __init__(self, chunker, images: str, work: str, device: str = "cuda:0", capacity: int = 100, shared: float = 0.25,
                 seed: int = 42, log=print, round_capacity: int | None = None):  # fmt: skip
        # the images of a window of a tour: no pass of the model runs there, so EPO-LM alone sets how many fit
        self.round_capacity = round_capacity or capacity
        self.epo_chunks = True  # EPO-LM on every chunk before the merge (False: the model alone, a baseline)
        self.chunker, self.images, self.work, self.device = (
            chunker,
            images,
            work,
            device,
        )
        self.capacity, self.shared, self.seed = capacity, shared, seed
        self.log = log
        self.poses, self.entries, self.camera, self.info = {}, {}, None, {}
        self._graph = (
            None  # the map's view graph, kept until the map changes (viewgraph)
        )

    # -- steps 1 to 4 ---------------------------------------------------------
    def _model_res(self) -> int:
        """Square letterbox side used by the chunker's wrapper."""
        wrapper = getattr(self.chunker, "wrapper", None)
        return getattr(wrapper, "vggt_fixed_resolution", None) or VGGT_OMEGA_RESOLUTION

    def run(
        self, paths: list[str], keys: list[str], desc: np.ndarray | None = None
    ) -> dict:
        """Reconstruct ``paths`` by chunks, bridging, and motion averaging."""
        t0 = time.time()
        check_image_shapes(paths, self._model_res())
        self.keys, self.paths, self.index = (
            list(keys),
            list(paths),
            {k: i for i, k in enumerate(keys)},
        )
        self.desc = megaloc_descriptors(paths, self.device) if desc is None else desc
        plan = plan_chunks(self.desc, self.capacity, self.shared, seed=self.seed)
        self.plan = plan
        self._failed_chunks = []
        times = dict(retrieval=round(time.time() - t0, 1))
        self.log(
            f"chunks: {len(plan['chunks'])} of at most {self.capacity} images, {min(plan['shared']):.0%} to {max(plan['shared']):.0%} shared"
        )
        chunk_poses, chunk_groups, chunk_edges, chunk_entries, cameras = (
            [],
            [],
            [],
            [],
            [],
        )
        solved = (chunk_poses, chunk_groups, chunk_edges, chunk_entries, cameras)
        self.spent = dict(model=0.0, epo=0.0)
        home = plan["home"]
        for c, idx in enumerate(plan["chunks"]):
            keep = {keys[i] for i in idx if home[i] == c}
            groups = self.solve(
                [keys[i] for i in idx], f"chunk_{c:03d}", solved, keep=keep
            )
            self.log(
                f"chunk {c + 1}/{len(plan['chunks'])}: {len(idx)} images, groups of {[len(g) for g in groups][:6]}"
            )
        t_model, t_epo = self.spent["model"], self.spent["epo"]
        times["bridges"] = self.bridge(solved) if self.epo_chunks else 0
        times["bridging"] = round(
            self.spent["model"] + self.spent["epo"] - t_model - t_epo, 1
        )
        times.update(model=round(t_model, 1), epo=round(t_epo, 1))
        t = time.time()
        self._save_chunks(solved, plan)
        merged, _, scales, log = average(chunk_poses, chunk_groups, device=self.device)
        times["merge"] = round(time.time() - t, 1)
        self.camera = np.median(np.stack(cameras), axis=0) if cameras else None
        # every image: its home chunk's entry, in the map's units and at its merged pose
        for i, k in enumerate(keys):
            e = chunk_entries[home[i]].pop(k)
            e["depth"].div_(scales[home[i]].get(k, scales[home[i]][None]))
            e["pose"] = torch.from_numpy(merged[k][:3, :4]).float()
            self.entries[k] = e
        chunk_entries.clear()
        self.poses, self._graph = merged, None
        self.info = dict(images=len(keys), chunks=len(plan["chunks"]), capacity=self.capacity, shared=[round(s, 3) for s in plan["shared"]],
                         merge=log, times=times)  # fmt: skip
        if self._failed_chunks:
            self.info["failed_chunks"] = list(self._failed_chunks)
        self.info["register"] = (
            self.register()
        )  # (the model then leaves the GPU: its memory goes to EPO-LM's windows)
        return self.result()

    def _save_chunks(self, solved: tuple, plan: dict) -> None:
        """Write the chunks solved so far to ``work/chunks.pt``."""
        chunk_poses, chunk_groups, chunk_edges, _, _ = solved
        if self.work:
            os.makedirs(self.work, exist_ok=True)
        torch.save(
            dict(
                chunk_poses=chunk_poses,
                chunk_groups=chunk_groups,
                chunk_edges=chunk_edges,
                plan=plan,
                keys=list(self.keys),
            ),
            os.path.join(self.work, "chunks.pt"),
        )

    def result(self) -> dict:
        """Return the current map state dict (poses, camera, entries, info)."""
        return dict(
            poses=self.poses, camera=self.camera, entries=self.entries, info=self.info
        )

    def save(self, path: str) -> None:
        """The map as it stands (after :meth:`run` or a tour), to go on from with :meth:`load`."""
        torch.save({k: getattr(self, k) for k in self.STATE}, path)

    def load(self, path: str) -> None:
        """Restore a map saved by :meth:`save` from ``path``."""
        saved = torch.load(path, weights_only=False)
        for k in self.STATE:
            setattr(self, k, saved[k])
        self._graph = None

    def viewgraph(self, overlap: bool = False) -> np.ndarray:
        """The map's verified view graph (:func:`map_viewgraph`; ``overlap``: its round trip alone), kept until a
        camera of the map moves.
        """
        if self._graph is None:
            self._graph = map_viewgraph(
                self.entries, self.keys, self.device, camera=self.camera, overlap=True
            )
        return self._graph[0 if overlap else 1]

    def _refine_chunk(self, ff: dict, ck: list, name: str):
        """Run EPO-LM on one chunk.

        Returns ``(poses, cam, factor, groups, edges)``, or ``None`` on failure.
        """
        t, failed = time.time(), None
        try:
            return refine(
                {k: ff[k] for k in ck},
                self.images,
                os.path.join(self.work, name),
                self.device,
            )
        except Exception as error:  # noqa: BLE001 - keep start poses
            failed = f"{type(error).__name__}: {error}"
        finally:
            self.spent["epo"] += time.time() - t
        free_failed_solve()
        if hasattr(self, "_failed_chunks"):
            self._failed_chunks.append(name)
        msg = f"{name}: EPO-LM failed ({failed[:200]}); keeping start poses"
        warnings.warn(msg)
        self.log(msg)
        return None

    def solve(
        self, ck: list, name: str, solved: tuple, keep: set | None = None
    ) -> list:
        """One pass of the model on ``ck`` and EPO-LM on it, appended to ``solved``.

        If EPO-LM fails, the chunk keeps the model's start poses as one group,
        emits a warning, saves the chunks solved so far, and continues.
        ``keep`` restricts which entries are retained in ``chunk_entries``
        (``None`` keeps all, ``set()`` keeps none, e.g. for bridge chunks).
        """
        chunk_poses, chunk_groups, chunk_edges, chunk_entries, cameras = solved
        t = time.time()
        ff = self.chunker([self.paths[self.index[k]] for k in ck], ck)
        self.spent["model"] += time.time() - t
        refined = self._refine_chunk(ff, ck, name) if self.epo_chunks else None
        if refined is None:
            poses, groups, edges = {k: to4(ff[k]["pose"]) for k in ck}, [list(ck)], []
            kept = {
                k: dict(ff[k], depth=ff[k]["depth"].clone())
                for k in ck
                if keep is None or k in keep
            }
        else:
            poses, cam, factor, groups, edges = refined
            kept = {
                k: dict(ff[k], depth=ff[k]["depth"] * factor[k])
                for k in ck
                if keep is None or k in keep
            }
            cameras.append(cam)
        chunk_poses.append(poses)
        chunk_groups.append(groups)
        chunk_edges.append(edges)
        chunk_entries.append(kept)
        if (
            self.epo_chunks
            and refined is None
            and getattr(self, "plan", None) is not None
        ):
            self._save_chunks(solved, self.plan)
        return groups

    def bridge(
        self, solved: tuple, most: int = 12, loose: int = 25, tries: int = 3
    ) -> int:
        """Chunks of their own for the parts of the scene that share no image with the largest one, and for the
        images tied to nothing; returns how many were solved.

        The chunks' verified groups can fall into parts that no image ties (the merge
        cannot place such parts against each other). One more
        chunk is solved across, the same way as the first ones (a pass, EPO-LM, the pair test): half of it the
        images of the smaller part around the one most like an image of the largest part, half those of the largest
        part around that one. (Not the images of a part most like any of the other: those can be spread over
        rooms that only look alike, and the chunk then falls apart along the cut.) Its verified groups join the
        stars; a part gets ``tries`` such chunks at most. Then the images no group holds (a door or a bare wall seen
        from close) get chunks among the images nearest to them, ``loose`` of them at a
        time. ``most`` chunks in all. The same idea as EPO-LM's fallback for one run (``lm_helpers.fallback``:
        another pass on the cameras the solve could not place, with anchors from the rest), with the merge's
        averaging as the splice.

        Only where nothing ties: a chunk across a cut that few images cross made the merge worse, as a chunk of
        two halves from different places comes out bent.
        """
        tried, n, half = set(), 0, self.capacity // 2
        while n < most:
            parts, single = pieces(stars_of(solved[0], solved[1])[0], self.keys)
            if not parts:
                return n
            part = next(
                (
                    p
                    for p in parts[1:]
                    if p - tried and len(p & tried) < min(len(p), tries * half)
                ),
                None,
            )
            target = (
                sorted(part - tried)
                if part is not None
                else [k for k in single if k not in tried]
            )
            if not target:
                return n
            theirs, main = (
                [self.index[k] for k in target],
                [self.index[k] for k in sorted(parts[0])],
            )
            sim = self.desc[theirs] @ self.desc[main].T
            if part is not None:
                a, b = np.unravel_index(np.argmax(sim), sim.shape)
                near = np.argsort(-(self.desc[theirs] @ self.desc[theirs[a]]))[:half]
                ours = np.argsort(-(self.desc[main] @ self.desc[main[b]]))[
                    : self.capacity - len(near)
                ]
            else:
                near = np.argsort(-sim.max(1))[:loose]
                score = np.sort(sim[near], 0)[-3:].mean(
                    0
                )  # an image of the rest: its three nearest of those taken
                ours = np.argsort(-score)[: self.capacity - len(near)]
            ck = [self.keys[theirs[j]] for j in near] + [
                self.keys[main[j]] for j in ours
            ]
            groups = self.solve(ck, f"bridge_{n:03d}", solved, keep=set())
            tried.update(ck[: len(near)])
            n += 1
            self.log(
                f"bridge {n}: {len(near)} {'images of a part of ' + str(len(part)) if part is not None else 'single images'} + {len(ours)} of the largest part, groups of {[len(g) for g in groups][:6]}"
            )
        return n

    def suspects(self, top: int = 10, tied: float = 0.6) -> list:
        """The cameras that do not sit where they look: those the map's pair test (:func:`map_viewgraph`) ties to
        ``tied`` or less of the ``top`` images most like them by retrieval.

        A camera placed wrongly can still pass the pair test with the few cameras it lands among, as the test is
        geometric: its depth agrees with whatever surface is there. But the images that look most like it are then
        somewhere else. On one scene, all 8 cameras more than a degree off were tied to 6 or fewer of their 10
        nearest, and none of the others was off.
        """
        graph = self.viewgraph()
        sim = self.desc @ self.desc.T
        np.fill_diagonal(sim, -1.0)
        near = np.argsort(-sim, 1)[:, :top]
        return [
            k
            for i, k in enumerate(self.keys)
            if (graph[i, near[i]] > 0.1).mean() <= tied
        ]

    def register(self, neighbours: int = 40, most: int = 20) -> dict:
        """The suspect cameras (:meth:`suspects`) get a pass of the model of their own, among the images most like
        them, as EPO-LM's fallback does for the cameras of one run (``lm_helpers.fallback``).

        A suspect is passed through the model with the ``neighbours`` other images nearest to it by retrieval (and
        the suspects nearest to those); the pass is laid on the map by the similarity of those images (the ones that
        agree), and the suspect takes its new pose and depth if the map's pair test then ties it to more of them
        than before, ``MIN_TIES`` at least. ``most`` passes at most; none when fewer than 3 cameras are not suspects
        (a pass has nothing to be laid on the map by).
        """
        t = time.time()
        loose = self.suspects()
        sound = np.array(
            [i for i, k in enumerate(self.keys) if k not in set(loose)], dtype=int
        )
        if (
            loose and len(sound) < 3
        ):  # nothing a pass could be laid on the map by (a walk with little overlap)
            self.log(
                f"suspect cameras: {len(loose)} of {len(self.keys)}; fewer than 3 sound ones, so none gets a pass of its own"
            )
            loose = []
        self.chunker.wrapper.model.to(self.device if loose else "cpu")
        if not loose:
            return dict(
                suspects=len(self.keys) - len(sound), placed=0, passes=0, seconds=0.0
            )
        sim = self.desc @ self.desc.T
        todo, placed, passes = list(loose), 0, 0
        while todo and passes < most:
            k0 = todo[0]
            near = sound[np.argsort(-sim[self.index[k0], sound])[:neighbours]]
            floor = np.sort(sim[self.index[k0], near])[len(near) // 2]
            mates = [k for k in todo if sim[self.index[k], near].max() >= floor][
                : self.capacity - len(near)
            ]
            ref = [self.keys[i] for i in near]
            wk = ref + mates
            ff = self.chunker([self.paths[self.index[k]] for k in wk], wk)
            passes += 1
            new = {k: to4(ff[k]["pose"]) for k in wk}
            fit = [
                k
                for k, r in zip(
                    ref, lay(new, self.poses, ref, tol=2.0)[2], strict=False
                )
                if r < 2.0
            ]
            g, G_inv = similarity_between(
                new, self.poses, fit if len(fit) >= 3 else ref
            )
            order = ref + mates
            cand = {
                k: dict(
                    self.entries[k],
                    depth=ff[k]["depth"] * g,
                    pose=torch.from_numpy(
                        (scale_pose(new[k], g) @ G_inv)[:3, :4]
                    ).float(),
                )
                for k in mates
            }
            was = map_viewgraph(
                {k: self.entries[k] for k in order},
                order,
                self.device,
                camera=self.camera,
            )
            now = map_viewgraph(
                {k: cand.get(k, self.entries[k]) for k in order},
                order,
                self.device,
                camera=self.camera,
            )
            n = len(ref)
            for m, k in enumerate(mates):
                if (now[n + m, :n] > 0.1).sum() > max(
                    (was[n + m, :n] > 0.1).sum(), MIN_TIES - 1
                ):
                    self.poses[k], self.entries[k] = to4(cand[k]["pose"]), cand[k]
                    self._graph = None
                    placed += 1
            todo = [k for k in todo if k not in mates]
        self.chunker.wrapper.model.to("cpu")
        torch.cuda.empty_cache()
        rec = dict(
            suspects=len(loose),
            placed=placed,
            passes=passes,
            seconds=round(time.time() - t, 1),
        )
        self.log(
            f"suspect cameras: {len(loose)}; {placed} placed by {passes} passes of their own, {rec['seconds']:.0f} s"
        )
        return rec

    def leave_out(self, tied: float = 0.3) -> list:
        """The cameras the reconstruction is exported without, as cameras that cannot be fixed are better left
        out of the final reconstruction than kept misplaced. They are listed in ``info["left_out"]`` for
        the caller to tell the user: those the verified view graph does not connect to the main part of the scene,
        and those it ties to ``tied`` or less of the ten images most like them (:meth:`suspects`). If that left
        fewer than 3 cameras, none is left out, and the log says so. ``info["not_tied"]`` lists the cameras found
        loose in either case: the same as those left out, or, when none is, what tells a caller that the map is not
        a reconstruction to rely on.
        """
        import networkx as nx

        t = time.time()
        parts = nx.connected_components(nx.from_numpy_array(self.viewgraph() > 0.1))
        main = max(parts, key=len)
        apart = {k for i, k in enumerate(self.keys) if i not in main}
        loose = apart | set(self.suspects(tied=tied))
        self.info["not_tied"] = [k for k in self.keys if k in loose]
        if (
            len(self.keys) - len(loose) < 3
        ):  # no main part to speak of: an export of nothing helps nobody
            self.log(
                f"{len(loose)} of {len(self.keys)} cameras are not tied to a main part: none is left out, the model is the map as it is"
            )
            loose = set()
        self.info["left_out"] = [k for k in self.keys if k in loose]
        self.info["times"]["leave_out"] = round(time.time() - t, 1)
        return self.info["left_out"]

    def summary(self) -> dict:
        """What the run did, for the export: ``{"timings": {step: seconds}, "images", "chunks", "bridge_chunks",
        "suspects", "re_registered", "left_out": [names], "not_tied": [names]}``.
        """
        times, reg = self.info.get("times", {}), self.info.get("register", {})
        steps = {"retrieval": times.get("retrieval", 0.0), "chunks_model": times.get("model", 0.0), "chunks_epo": times.get("epo", 0.0),
                 "bridge_chunks": times.get("bridging", 0.0), "merge": times.get("merge", 0.0), "re_register": reg.get("seconds", 0.0)}  # fmt: skip
        steps["tour"] = self.info.get("tour", {}).get("seconds", 0.0)
        steps["leave_out"] = times.get("leave_out", 0.0)
        left = list(self.info.get("left_out", ()))
        return dict(timings=steps, images=len(self.keys), images_kept=len(self.keys) - len(left), chunks=self.info.get("chunks"),
                    bridge_chunks=times.get("bridges", 0), suspects=reg.get("suspects", 0), re_registered=reg.get("placed", 0),
                    left_out=left, not_tied=list(self.info.get("not_tied", ())))  # fmt: skip

    def export(self, out: str, points: int = 100_000, **to_colmap) -> None:
        """The map as a COLMAP model in ``out`` with its depth maps (``depths.pth``), as an EPO-LM run exports one:
        the cameras as they are (an EPO-LM that holds them and does not run), the scene's one lens (written as one
        camera for images in a camera folder and as one camera per image, all the same, for images right in the root
        folder: EPO-LM's rule for the names, not undone here), ``points`` 3D points in all from the images' edges. The cameras left out (:meth:`leave_out`) are not in it. The run's
        steps and their times are the export's ``timings.txt`` (and ``training_logs.json``'s ``timings``), and
        ``large.json`` holds :meth:`summary`: the times, the counts and the names of the images left out.
        """
        kw = dict(
            device=self.device,
            single_camera_per_folder=True,
            verbose=False,
            camera_model="RADIAL",
            matcher_type="sequential",
        )
        # Preserve the point unprojection and the viewgraph used to select edges.
        kw.update(backend="torch", use_amp=False)
        kw.update(camera_kwargs(self.camera, optim=False))
        out_of = set(self.info.get("left_out", ()))
        held = EPOLM.from_ff(
            {k: self.entries[k] for k in self.keys if k not in out_of}, **kw
        )
        # no solve runs on it: the held k1, k2 are handed to the export as a solve does (it wrote k1 = k2 = 0, and the
        # points as a pinhole sees them)
        held._write_back_lens(held.lm_params)
        # the network's confidence goes into depths.pth; not set at construction,
        # where use_depth_confidence would also mask the edges
        for name, data in held.images.items():
            if self.entries[name].get("confidence") is not None:
                data["confidence"] = self.entries[name]["confidence"]
        summary = self.summary()
        held.timings = dict(
            summary["timings"],
            total_loading=0.0,
            total_optimization=float(sum(summary["timings"].values())),
        )
        shutil.rmtree(out, ignore_errors=True)
        t = time.time()
        held.to_colmap(
            out,
            verbose=False,
            save_points=True,
            max_points_per_image=max(1, points // max(1, len(self.keys) - len(out_of))),
            save_depth=True,
            **to_colmap,
        )
        summary["timings"]["export"] = round(
            time.time() - t, 1
        )  # (not in timings.txt, written by the export itself)
        with open(os.path.join(out, "large.json"), "w") as f:
            json.dump(summary, f, indent=1)
        del held
        torch.cuda.empty_cache()

    def _solve_window(
        self,
        w: int,
        total: int,
        bk: list,
        n_new: int,
        entries: dict,
        tolerant: dict,
    ):
        """Run EPO-LM on one tour window.

        Returns ``(poses, factor, groups)``, or ``None`` if EPO-LM fails.
        """
        failed = None
        try:
            poses, _, factor, groups, _ = refine(
                {k: entries[k] for k in bk},
                self.images,
                os.path.join(self.work, f"window_{w:03d}"),
                self.device,
                epo_kwargs=tolerant,
                camera=self.camera,
            )
        except Exception as error:  # noqa: BLE001 - keep merged poses
            failed = f"{type(error).__name__}: {error}"
        if failed is not None:
            free_failed_solve()
            msg = (
                f"window {w + 1}/{total} ({len(bk)} images): "
                f"EPO-LM failed ({failed[:200]}); keeping merged poses"
            )
            warnings.warn(msg)
            self.log(msg)
            return None
        self.log(
            f"window {w + 1}/{total}: {len(bk)} images ({n_new} new), "
            f"groups of {[len(x) for x in groups][:6]}"
        )
        return poses, factor, groups

    def tour(self, overlap: float = 0.33) -> dict:
        """A tour: the window of EPO-LM rolled once over the whole view graph of the map, so that the local optimum
        has seen all of it. One round is one window, a local EPO-LM run.

        The windows (:func:`plan_windows` on the map's verified view graph; planned on the pairs that merely overlap
        they are fewer and wider, and the tour is worse) are each solved from the map's poses
        and depths, every camera free and the lens held: no pass of the model. They are then averaged as the chunks
        were (:func:`average`): every window is a star, cleaned against the map, and the third of its images it
        shares with the windows before ties it to them. Laying each window back on the map instead kept the map's
        slow drift, as each then sits in the map's local frame; without the cleaning, a window in which EPO-LM let a
        group of cameras come apart bends the result.

        One tour is run: a second moved AUC@1 by about a point either way, at the cost of the first. No tour is
        judged as a whole: the pair test summed over all pairs sees ties gained and lost, not a tenth of a degree.
        """
        t = time.time()
        before, entries = self.poses, self.entries
        graph = self.viewgraph()
        # round_capacity counts 16:9 images (the model takes them at 236 x 416): a window holds as many pixels of any
        # other shape, about 190 images of 4:3 for 250 (250 portrait frames of a phone did not fit in 24 GB)
        h, w = next(iter(entries.values()))["image"].shape[-2:]
        capacity = round(
            self.round_capacity * min(1.0, (236 / 416) * max(h, w) / min(h, w))
        )
        windows = plan_windows(graph, capacity, overlap)
        tolerant = dict(viewgraph_two_way="all", viewgraph_scale_tolerant=True)
        solved, failed_windows = [], 0
        for w, (idx, new) in enumerate(windows):
            bk = [self.keys[i] for i in idx]
            if len(bk) < 8:  # images the map ties to nothing: left as they are
                continue
            one = self._solve_window(w, len(windows), bk, len(new), entries, tolerant)
            if one is None:
                failed_windows += 1
            else:
                solved.append(one)

        def moved_entry(b, k, pose, scale):
            return dict(
                entries[k],
                depth=entries[k]["depth"] * solved[b][1][k] * scale,
                pose=torch.from_numpy(pose[:3, :4]).float(),
            )

        # The windows' groups that share cameras are averaged together, and each such part is laid back on the map as
        # it was (the averaging has no gauge of its own). Not the largest part alone: where the windows of two
        # halves of a scene share no camera, the smaller half would come out of the tour as it went in.
        new_poses, new_entries = dict(before), dict(entries)
        left, turn, log = [list(g) for _, _, g in solved], {}, dict(cleaned=0, parts=0)
        while any(left):
            merged, part, scales, one = average(
                [p for p, _, _ in solved], left, start=before, device=self.device
            )
            part = [k for k in self.keys if k in part and k not in turn]
            if len(part) < 3:
                break
            placed, g, rot = lay(merged, before, part)
            for k, r in zip(part, rot, strict=True):
                b = next(b for b, sc in enumerate(scales) if k in sc)
                new_poses[k], turn[k] = placed[k], float(r)
                new_entries[k] = moved_entry(b, k, placed[k], g / scales[b][k])
            log = dict(
                one, cleaned=log["cleaned"] + one["cleaned"], parts=log["parts"] + 1
            )
            left = [
                [x for x in gs if sum(k in turn for k in x) < 2] for gs in left
            ]  # the groups of the other parts
        self.poses, self.entries = new_poses, new_entries
        averaged = list(turn)
        rot = np.array(
            [turn[k] for k in averaged] or [0.0]
        )  # (nothing averaged: no window of 8 images, or no part of 3)
        self._graph = None
        rec = dict(windows=len(solved), split=sum(len(x) > 1 for _, _, x in solved), averaged=len(averaged), parts=log["parts"],
                   rot_median=float(np.median(rot)), rot_p95=float(np.percentile(rot, 95)), turned=int((rot > 0.1).sum()),
                   seconds=round(time.time() - t, 1), merge=log)  # fmt: skip
        if failed_windows:
            rec["failed"] = failed_windows
        self.info["tour"] = rec
        self.log(
            f"tour: {len(solved)} windows in {log['parts']} parts, {len(averaged)} cameras averaged, {rec['turned']} turned more than 0.1 deg, "
            f"{log['cleaned']} left out of their stars, {rec['seconds']:.0f} s"
        )
        return rec
