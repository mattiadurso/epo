"""EPO online: monocular RGB online reconstruction without intrinsics, VGGT-Omega windows refined by EPO-LM.

One pass over the sequence (``EPOOnline.run``):

1. Keyframes (``select_keyframes``): Lucas-Kanade disparity against the last trigger frame, tracks checked forward-backward;
   the sharpest of the last 3 frames takes the trigger's place when clearly sharper.
2. Windows: VGGT-Omega (416 checkpoint) on 16 keyframes, 4 shared with the previous window; one depth scale and one rigid
   transform from the shared keyframes place the window in the map (``overlap_scale`` / ``overlap_rigid``).
3. Refinement: the first four windows are chained raw, then one EPO-LM solve over the whole map self-calibrates the camera;
   from then on every window triggers a sliding solve over the last four windows, the oldest fixed, the camera held.
   Keyframes whose rotation the edges hardly constrain are left out of the solves and carried rigidly (``WeakKeyframes``).
4. Loops, at most one new loop per window: CLS retrieval against a covisibility reference, else the nearest viewpoint the
   map itself predicts; VGGT-Omega on a small batch around the pair, a cycle-reprojection check, a Sim(3) pose graph.
   Each accepted loop is followed by an EPO-LM solve over a subset of the map (camera free), the other keyframes following
   the interpolated correction. Three loops the pose graph rejected trigger the same solve and are then tried again.

Everything stays in memory. ``epo_online.py`` runs it on a folder of frames.
"""

import contextlib
import gc
import os
import threading
import time
import warnings
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation, Slerp

from epo.epolm import EPOLM
from epo.helpers import load as image_load
from epo.online_loop import (
    CLSHook,
    Edge,
    LoopDetector,
    c2w,
    optimize_sim3,
    relative,
    verify_pair,
)
from epo.wrapper.vggt_omega_wrapper import VGGTOmegaWrapper

# The checkpoint the VGGT-Omega authors ask benchmarks to use (retrained on data re-checked against the evaluation sets,
# 416 x 416 pixel budget). The repo is gated: put the file in the torch-hub cache ($TORCH_HOME/hub/checkpoints/).
VGGT_OMEGA_WEIGHTS = os.environ.get(
    "VGGT_OMEGA_416_WEIGHTS",
    "https://huggingface.co/facebook/VGGT-Omega/resolve/main/vggt_omega_1b_416_reproduce.pt",
)
VGGT_OMEGA_RESOLUTION = 416
VGGT_OMEGA_LOAD_RESOLUTION = 768

# EPO-LM construction. ``canonical_frame`` off: the solver must keep the input frame, solved poses go straight into the map.
# Online reconstruction keeps its single-step edge gate and no opposite-facing block boost (offline SfM defaults live in EPOLM).
EPO_KWARGS = dict(
    detector="canny", max_edges_points=12_288, max_viewgraph_pairs=1024, single_camera_per_folder=True, verbose=False,
    min_points=750, sampling_factor=5, reprojection_error=3, log_granular_time=False, use_amp=True, backend="triton",
    fuse_reduction=True, matcher_type="exhaustive", canonical_frame=False,
    edge_gate={"median_below": 6000, "low_threshold": 0.12, "high_threshold": 0.17},
    edge_boost=None,
)  # fmt: skip
# EPO-LM options of every solve: no depth field, no restart of the last stage, hard mutual check,
# unweighted 0.5 px photometric search, and uniform line-search scaling of the joint depth step
# (avoids compounding depth shrink across chained sliding windows).
EPO_FORWARD = dict(
    depth_field=None,
    restart_last=0,
    mutual_check={"soft": False},
    photometric={"half": 8, "search": 0.5, "step": 0.1, "ncc_min": 0.6, "weight": None},
    split_depth_step=False,
)


# ----------------------------------------------------------------------------
# Poses (numpy, float64, world-to-camera 4x4 matrices)
# ----------------------------------------------------------------------------
def to4(T) -> np.ndarray:
    """``(3, 4)`` or ``(4, 4)`` array / tensor to a float64 ``(4, 4)``."""
    T = np.asarray(T.cpu() if torch.is_tensor(T) else T, dtype=np.float64)
    out = np.eye(4)
    out[:3, :4] = T[:3, :4]
    return out


def scale_pose(T_cw: np.ndarray, s: float) -> np.ndarray:
    """World-to-camera pose of the same camera after the world is scaled by s."""
    out = T_cw.copy()
    out[:3, 3] *= s
    return out


def camera_center(T_cw: np.ndarray) -> np.ndarray:
    """Camera centre in world coordinates, ``-R^T t``."""
    return -T_cw[:3, :3].T @ T_cw[:3, 3]


def rotation_chordal_mean(rotations) -> np.ndarray:
    """L2 chordal mean of rotation matrices (SVD projection of their sum).

    # Chordal L2 rotation averaging as in Hartley et al., "Rotation Averaging", IJCV 2013 (closed form for a single mean).
    """
    U, _, Vt = np.linalg.svd(np.sum(rotations, axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def _angle_deg(R: np.ndarray) -> float:
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def solve_deviation(
    before: dict, after: dict, min_extent: float = 0.0
) -> tuple[float, float]:
    """How far a solve moved a set of keyframes, gauge removed: ``(max rotation deg, RMS centre shift / extent)``.

    ``after`` is Sim(3)-aligned onto ``before``: rotation from the camera rotations (not from the centres: a short handheld
    window has nearly collinear centres, which leave the rotation about that line free), trimmed so one jumped camera does
    not pull the gauge; scale and translation from the centres. The shift is relative to the RMS extent of the centres,
    floored at ``min_extent`` (a rotation-only set has no extent).
    """
    keys = list(before)
    c_bef = np.stack([camera_center(before[k]) for k in keys])
    c_aft = np.stack([camera_center(after[k]) for k in keys])
    dRs = [before[k][:3, :3].T @ after[k][:3, :3] for k in keys]
    keep = list(range(len(keys)))
    for _ in range(3):
        R = rotation_chordal_mean([dRs[i] for i in keep])
        ang = np.array([_angle_deg(R.T @ d) for d in dRs])
        new = [i for i in range(len(keys)) if ang[i] <= max(2.0 * np.median(ang), 1.0)]
        if len(new) < max(3, len(keys) // 2) or new == keep:
            break
        keep = new
    xs, xd = c_aft - c_aft.mean(0), c_bef - c_bef.mean(0)
    s = max(0.0, float((xd * (xs @ R.T)).sum() / max((xs**2).sum(), 1e-12)))
    t = c_bef.mean(0) - s * R @ c_aft.mean(0)
    rot = 0.0
    for k in keys:
        rot = max(rot, _angle_deg(before[k][:3, :3] @ (after[k][:3, :3] @ R.T).T))
    shift = np.sqrt(((c_bef - (s * c_aft @ R.T + t)) ** 2).sum(1).mean())
    extent = np.sqrt(((c_bef - c_bef.mean(0)) ** 2).sum(1).mean())
    return round(float(rot), 3), round(float(shift / max(extent, min_extent, 1e-12)), 4)


# ----------------------------------------------------------------------------
# Keyframes
# ----------------------------------------------------------------------------
@dataclass
class KeyframeGate:
    """Trigger a keyframe when the tracked corners of the reference frame moved far enough, or too few are still tracked.

    A Lucas-Kanade track counts only if it is tracked forward and backward and comes back within ``fb_px``: in forward motion
    the near features leave the view and LK alone still reports them as tracked, with small wrong displacements.
    Thresholds are in pixels of a ``width``-px wide image.

    # Lucas-Kanade disparity keyframe test as in VGGT-SLAM (Maggio et al., arXiv:2505.12549) and the flow "motion filter" of
    # DROID-SLAM (Teed & Deng, NeurIPS 2021); forward-backward error as Kalal et al., ICPR 2010.
    """

    min_disparity: float = 25.0
    min_tracked: float = 0.3
    fb_px: float = 1.0
    width: int = 512
    _ref: np.ndarray | None = None
    _pts: np.ndarray | None = None

    def gray(self, path: str) -> np.ndarray:
        """The frame as a grey image, ``width`` px wide."""
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        h, w = img.shape
        return cv2.resize(img, (self.width, round(h * self.width / w)))

    def reset(self, gray: np.ndarray) -> None:
        """Make ``gray`` the reference frame and pick its corners."""
        self._ref = gray
        self._pts = cv2.goodFeaturesToTrack(gray, 500, 0.01, 8)

    def triggers(self, gray: np.ndarray) -> bool:
        """Whether ``gray`` moved enough from the reference to be a keyframe."""
        if self._ref is None or self._pts is None or len(self._pts) < 10:
            return True
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self._ref, gray, self._pts, None)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._ref, nxt, None)
        fb = np.linalg.norm((back - self._pts).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < self.fb_px)
        if good.mean() < self.min_tracked:
            return True
        return (
            float(
                np.median(
                    np.linalg.norm((nxt - self._pts).reshape(-1, 2)[good], axis=1)
                )
            )
            > self.min_disparity
        )


def select_keyframes(paths: list[str], min_disparity: float = 25.0, last: int = 3, sharper: float = 0.2,
                     threads: int = 8, ahead: int = 64, grays: dict | None = None) -> list[int]:  # fmt: skip
    """Indices of the keyframes of ``paths`` (the first and the last frame always).

    At each trigger of the gate, the sharpest (variance of the Laplacian) of the last ``last`` frames since the previous
    trigger becomes the keyframe if it is more than ``sharper`` (fraction) sharper than the triggering frame; the gate's
    reference stays the triggering frame, so the keyframe spacing does not change. Causal, at most ``last - 1`` frames back.
    Frames are decoded and resized ahead in ``threads`` threads (at most ``ahead`` in flight; OpenCV releases the GIL), the
    test runs on them in frame order. ``grays`` (optional) receives the decoded frames, ``{path: gray}``.
    """
    gate = KeyframeGate(min_disparity=min_disparity)

    def decode(p):
        gray = gate.gray(p)
        if grays is not None:
            grays[p] = gray
        return gray, float(cv2.Laplacian(gray, cv2.CV_64F).var())

    idx, since = (
        [],
        [],
    )  # since: (index, sharpness) of the frames after the last trigger
    with ThreadPoolExecutor(threads) as ex:
        pending = deque(ex.submit(decode, p) for p in paths[:ahead])
        nxt = len(pending)
        for i in range(len(paths)):
            gray, sharp = pending.popleft().result()
            if nxt < len(paths):
                pending.append(ex.submit(decode, paths[nxt]))
                nxt += 1
            since.append((i, sharp))
            if not idx or gate.triggers(gray):
                gate.reset(gray)
                best = max(since[-last:], key=lambda t: t[1])
                if not idx or best[1] <= (1 + sharper) * sharp:
                    best = (i, sharp)
                idx.append(best[0])
                since = []
    if idx[-1] != len(paths) - 1:
        idx.append(len(paths) - 1)
    return idx


# ----------------------------------------------------------------------------
# VGGT-Omega on one batch of images
# ----------------------------------------------------------------------------
@contextlib.contextmanager
def _vggt_cuda_flags(device: torch.device):
    """Isolate CUDA VGGT forward passes from EPO-LM's global cuDNN/TF32 flags.

    Mirrors :func:`epo.chunks.exact` (used around VGGT-Omega in relocalisation):
    forces ``cudnn.benchmark = False`` and ``cuda.matmul.allow_tf32 = False`` on
    CUDA so ``MiscModule.fix_seed``'s process-wide ``set_float32_matmul_precision("high")``
    never leaks TF32 into VGGT's camera/depth heads across windows or scenes,
    restoring both flags on exit. No-op off CUDA.
    """
    if device.type != "cuda":
        yield
        return
    bench = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = False
        was_tf32 = torch.backends.cuda.matmul.allow_tf32
        if not was_tf32:
            yield
        else:
            try:
                agg = torch.get_float32_matmul_precision()
            except RuntimeError:
                agg = None
            if agg == "medium":
                try:
                    torch.set_float32_matmul_precision("highest")
                    yield
                finally:
                    torch.set_float32_matmul_precision("medium")
            else:
                try:
                    torch.backends.cuda.matmul.allow_tf32 = False
                    yield
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = was_tf32
    finally:
        torch.backends.cudnn.benchmark = bench


class VGGTOmegaChunker:
    """Run VGGT-Omega on a list of images and return EPO's ff_data dict, on the network's own frame."""

    def __init__(
        self,
        model_path: str | None = None,
        cuda_id: int = 0,
        resolution: int = VGGT_OMEGA_RESOLUTION,
        image_cache: int = 0,
        default_inference: str = "triton",
    ):
        # Online SLAM runs 16-frame windows (~10k tokens, below the block-sparse
        # threshold), where exact FlashAttention ("triton") avoids INT8 quantization
        # drift on long outdoor trajectories without slowing down SLAM. Large offline
        # chunked runs (100-frame chunks, above the sparse threshold) pass
        # default_inference="triton_fast". VGGT_INFERENCE=torch|triton|triton_fast
        # always takes precedence when set.
        if "VGGT_ATTENTION" in os.environ:
            raise ValueError(
                "VGGT_ATTENTION was replaced by VGGT_INFERENCE (torch, triton or triton_fast)"
            )
        self.inference = os.environ.get("VGGT_INFERENCE", default_inference)
        self.wrapper = VGGTOmegaWrapper(
            model_path or VGGT_OMEGA_WEIGHTS,
            cuda_id=cuda_id,
            inference=self.inference,
        )
        self.wrapper.vggt_fixed_resolution = resolution
        self.load_resolution = VGGT_OMEGA_LOAD_RESOLUTION
        self.cls_hook = CLSHook(self.wrapper.model)
        self.last_cls = {}
        # Optional (0 = off, the code path of before): the loader's own output of the last ``image_cache`` images is kept,
        # so an image is decoded once however many batches it is part of (the windows' overlap, every loop batch), and
        # ``prefetch`` decodes a later batch's images on a thread meanwhile. Same pixels: the loader works image by image,
        # and what is kept is its tensor (as bytes when the tensor is exactly bytes / 255, which a decoded image is).
        self.image_cache = int(image_cache)
        self._images: OrderedDict = (
            OrderedDict()
        )  # path -> (bytes or float image, coords row)
        self._images_lock = threading.Lock()
        self._prefetch_pool = (
            ThreadPoolExecutor(max_workers=1) if self.image_cache else None
        )
        self._prefetching: dict = {}  # path -> the future decoding it

    def _decode(self, paths: list[str]) -> dict:
        """The loader on ``paths``, its per-image output into the cache; returns it too."""
        images, coords = self._load_square(paths)
        done = {}
        with self._images_lock:
            for p, img, c in zip(paths, images, coords, strict=True):
                as_bytes = img.mul(255).round().to(torch.uint8)
                exact = torch.equal(as_bytes.to(torch.float32).div(255), img)
                done[p] = self._images[p] = (
                    as_bytes if exact else img.clone(),
                    c.clone(),
                )
                self._images.move_to_end(p)
            while len(self._images) > self.image_cache:
                self._images.popitem(last=False)
        return done

    def prefetch(self, paths: list[str]) -> None:
        """Decode ``paths`` on a thread, for a later call (no-op without the cache)."""
        if not self.image_cache:
            return
        with self._images_lock:
            todo = [
                p
                for p in dict.fromkeys(paths)
                if p not in self._images and p not in self._prefetching
            ]
            if not todo:
                return
            future = self._prefetch_pool.submit(self._decode, todo)
            self._prefetching.update(dict.fromkeys(todo, future))

    def _load(self, paths: list[str]) -> tuple:
        """What the loader returns for ``paths``, from the cache where it has them."""
        with self._images_lock:
            waiting = {
                self._prefetching.pop(p) for p in paths if p in self._prefetching
            }
        for future in waiting:
            future.result()
        # What the cache has is taken before the rest is decoded: decoding (here, or on the prefetch thread) evicts the
        # oldest images, which may be this batch's own.
        with self._images_lock:
            have = {p: self._images[p] for p in paths if p in self._images}
        missing = [p for p in dict.fromkeys(paths) if p not in have]
        if missing:
            have.update(self._decode(missing))
        with self._images_lock:
            for p in paths:
                if p in self._images:
                    self._images.move_to_end(p)
        rows = [have[p] for p in paths]
        images = torch.stack(
            [
                i.to(torch.float32).div(255) if i.dtype == torch.uint8 else i
                for i, _ in rows
            ]
        )
        return images, torch.stack([c for _, c in rows])

    def _load_square(self, paths: list[str]) -> tuple:
        """Load ``paths`` as square-padded PIL-resized tensors at ``load_resolution`` and their ``(N, 6)`` coords."""
        load_res = getattr(self, "load_resolution", VGGT_OMEGA_LOAD_RESOLUTION)
        return image_load.load_square_pil(list(paths), load_res)

    def _build_letterbox_ff(
        self,
        preds: dict,
        original_coords: np.ndarray,
        keys: list[str],
        paths: list[str],
    ) -> dict:
        """Build EPO ``ff_data`` with centered integer-slice letterbox cropping of the square predictions."""
        res = self.wrapper.vggt_fixed_resolution
        entries = []
        depth_conf = preds.get("depth_conf")
        for i, key in enumerate(keys):
            width, height = original_coords[i, -2:]
            scale = res / max(width, height)
            new_h, new_w = int(height * scale), int(width * scale)
            depth = np.asarray(preds["depth_map"][i]).squeeze()
            top = max((res - new_h) // 2, 0)
            left = max((res - new_w) // 2, 0)
            depth_out = depth[top : top + new_h, left : left + new_w]
            if depth_conf is None:
                conf_out = None
            else:
                conf = np.asarray(depth_conf[i]).squeeze()
                conf_out = conf[top : top + new_h, left : left + new_w]
            intr = preds["intrinsic"][i].copy()
            intr[0, 2] = width * scale / 2.0
            intr[1, 2] = height * scale / 2.0
            entries.append(
                (
                    key,
                    paths[i],
                    (new_h, new_w),
                    depth_out,
                    conf_out,
                    preds["extrinsic"][i][:3, :4],
                    intr,
                    float(scale),
                    np.array([0, 0, width * scale, height * scale, width, height]),
                )
            )

        load_img = self.wrapper._load_ff_image

        def _one(entry):
            key, path, hw, depth_out, conf_out, pose, intr, scale, coords = entry
            item = {
                "image": load_img(path, hw, None),
                "depth": torch.from_numpy(depth_out).float(),
                "pose": torch.from_numpy(pose).float(),
                "intrinsic": torch.from_numpy(intr).float(),
                "scale": scale,
                "coords": torch.from_numpy(coords),
            }
            if conf_out is not None:
                item["confidence"] = torch.from_numpy(conf_out).float()
            return key, item

        max_workers = min(8, os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(_one, entries))
        return dict(sorted(results, key=lambda item: item[0]))

    @torch.no_grad()
    def __call__(self, paths: list[str], keys: list[str]) -> dict:
        """ff_data keyed by ``keys`` (``"<cam>/<name>"``); ``last_cls`` then holds the images' CLS tokens."""
        w = self.wrapper
        # Framed on the CPU, so a cached image and a fresh one are the same pixels.
        if self.image_cache and len(paths) <= self.image_cache:
            images, coords = self._load(list(paths))
        else:
            images, coords = self._load_square(paths)
        res = w.vggt_fixed_resolution
        images_resized = F.interpolate(
            images.to(w.device),
            size=(res, res),
            mode="bilinear",
            align_corners=False,
        )
        try:
            with _vggt_cuda_flags(w.device):
                from epo.wrapper.sparse_attention import frames

                with frames(len(images_resized)):
                    preds = w._run_model(images_resized)
        finally:
            del images_resized
        cls = self.cls_hook.last
        self.last_cls = (
            {k: cls[i] for i, k in enumerate(keys)} if cls is not None else {}
        )
        return self._build_letterbox_ff(preds, coords.cpu().numpy(), keys, paths)


# ----------------------------------------------------------------------------
# Window hand-off
# ----------------------------------------------------------------------------
def overlap_ratios(map_depths: dict, ff_data: dict, keys: list[str], q=0.5) -> dict:
    """Per shared frame, the median ratio of map depth to batch depth over the pixels both are confident about
    (confidence at or above its ``q`` quantile); ``None`` for a frame with 100 such pixels or fewer.
    ``map_depths``: key -> (depth, confidence) arrays.
    """
    ratios = {}
    for k in keys:
        d_map, c_map = map_depths[k]
        d_new = ff_data[k]["depth"].numpy()
        c_new = (
            ff_data[k]["confidence"].numpy()
            if "confidence" in ff_data[k]
            else np.ones_like(d_new)
        )
        valid = (d_map > 0) & (d_new > 0) & np.isfinite(d_map) & np.isfinite(d_new)
        valid &= (c_map >= np.quantile(c_map, q)) & (c_new >= np.quantile(c_new, q))
        ratios[k] = (
            np.median(d_map[valid] / d_new[valid]) if valid.sum() > 100 else None
        )
    return ratios


def overlap_scale(map_depths: dict, ff_data: dict, keys: list[str], q=0.5) -> float:
    """Depth scale taking a new batch's units to the map's: the median over the shared frames of ``overlap_ratios``.

    # Median depth ratio on the shared frames, as the scale hand-off of VGGT-SLAM 2.0 (Maggio et al., RSS 2026) and
    # VGGT-Long (ICRA 2026).
    """
    ratios = [
        r
        for r in overlap_ratios(map_depths, ff_data, keys, q).values()
        if r is not None
    ]
    if not ratios:
        raise RuntimeError("no valid overlap depth for the scale handoff")
    return float(np.median(ratios))


def overlap_rigid(map_poses: dict, chunk_poses: dict, keys: list[str]) -> np.ndarray:
    """``G_inv`` with ``T_map = T_chunk @ G_inv`` averaged over the shared frames (``chunk_poses`` already in map units):
    rotation by chordal mean, translation by arithmetic mean.

    # Pose-based registration of the overlap frames (no point matching), as in TALO (CVPR 2026).
    """
    G = [np.linalg.inv(chunk_poses[k]) @ map_poses[k] for k in keys]
    out = np.eye(4)
    out[:3, :3] = rotation_chordal_mean([g[:3, :3] for g in G])
    out[:3, 3] = np.mean([g[:3, 3] for g in G], axis=0)
    return out


def chunk_starts(n: int, window: int, overlap: int) -> list[int]:
    """Start indices of windows over ``n`` keyframes; the last one ends at n."""
    if n <= window:
        return [0]
    starts = list(range(0, n - window + 1, window - overlap))
    if starts[-1] + window < n:
        starts.append(n - window)
    return starts


# ----------------------------------------------------------------------------
# EPO-LM solves
# ----------------------------------------------------------------------------
def read_poses(epo, names) -> dict:
    """``{name: T_cw (4x4 float64)}`` from an EPO instance."""
    with torch.no_grad():
        R, t = epo.poses.get_image_Rt(list(names))
    R, t = R.reshape(-1, 3, 3), t.reshape(-1, 3)
    out = {}
    for i, n in enumerate(names):
        T = np.eye(4)
        T[:3, :3] = R[i].double().cpu().numpy()
        T[:3, 3] = t[i].double().cpu().numpy()
        out[n] = T
    return out


def read_depth_factor(epo, names) -> dict:
    """Per image, the median of EPO's per-edge depth correction ``1 + a``.

    EPO never rescales depth, but the per-edge corrections are free in the last stage and their common part moves the scale
    with the poses. Baking this factor into the stored depth keeps depth and solved poses in the same units.
    """
    a = epo.sampled_depth.params.detach()[..., 0]
    valid = epo.pad_masks.params.bool()
    out = {}
    for n in names:
        i = epo.image_id_map[n]
        v = a[i][valid[i]]
        out[n] = float(1.0 + v.median()) if v.numel() else 1.0
    return out


def read_camera(epo) -> np.ndarray:
    """``[f, cx, cy, k1, k2]`` of the (single) camera at original resolution, as ``helpers.reconstruction`` exports it."""
    cam_id = next(iter(epo.images.values()))["cam_id"]
    _, params = epo.intrinsics.get_camera_parameters(cam_id)
    params = params.detach().cpu().double().numpy()[:3]
    sx, sy = np.median(
        [d.get("axis_scale", (d["scale"],) * 2) for d in epo.images.values()], 0
    )
    ci = epo.intrinsics.map_names_to_indices([cam_id])[0]
    k1 = float(epo.lm_k1[ci]) if getattr(epo, "lm_k1", None) is not None else 0.0
    k2 = float(epo.lm_k2[ci]) if getattr(epo, "lm_k2", None) is not None else 0.0
    f, cx, cy = params[0] / sx, (params[1] + 0.5) / sx, (params[2] + 0.5) / sy
    return np.array([f, cx, cy, k1, k2])


def camera_kwargs(camera, optim: bool) -> dict:
    """EPOLM intrinsics kwargs starting ``[f, cx, cy, k1, k2]`` at ``camera``, refined (``optim``) or held. ``None`` (no
    estimate yet) leaves EPO-LM's own start: f from VGGT, the image centre, no distortion.
    """
    if camera is None:
        return {}
    return {
        n: {"value": float(v), "optim": optim}
        for n, v in zip(("f", "cx", "cy", "k1", "k2"), camera, strict=True)
    }


@dataclass
class WeakKeyframes:
    """Hold-out of keyframes whose rotation the edges hardly constrain.

    Before each solve the Gauss-Newton matrix is evaluated once at the input poses (robust weights, clamp ``clamp`` px, Huber
    0.5 px, depths held). Each free image not judged before is judged now: its rotation information (smallest eigenvalue of
    its 3x3 rotation block) against the median over the solve's free images. Below ``rel`` x the median it is weak: dropped
    from this solve and every later one, and after each solve carried rigidly with its nearest solved neighbour (``carry``),
    so it keeps VGGT's relative pose and the pose graph still moves it with the map. An image is judged once, so a hold-out
    cannot cascade onto the neighbours that lost their pairs with it; at most ``max_frac`` of a solve's free images.
    """

    rel: float = 0.1
    clamp: float = 3.0
    max_frac: float = 0.25
    keys: set = field(default_factory=set)
    judged: set = field(default_factory=set)
    flags: list = field(
        default_factory=list
    )  # [key, information, information / median, solve index]
    n_solves: int = 0

    @torch.no_grad()
    def probe(self, epo, fixed_images, max_pairs: int) -> list:
        """Judge the solve's new free images; returns the ones to drop from it (now weak)."""
        epo.set_fixed_images(fixed_images, None, True)
        epo.set_depth_mode("pixel")
        epo.set_pairs(max_pairs, "balanced")
        _, H, _, _ = epo._evaluate(
            epo.lm_params, True, self.clamp, 0.5, 512, landmarks=False
        )
        N = epo.num_images
        H = H * epo.num_pairs
        B = H[: 6 * N, : 6 * N].reshape(N, 6, N, 6)[
            torch.arange(N), :, torch.arange(N), :
        ]
        info = torch.linalg.eigvalsh(B[:, :3, :3]).min(1).values.cpu().numpy()
        free = epo.free_mask.cpu().numpy().astype(bool)
        names = list(epo.image_id_map.keys())
        med = float(np.median(info[free])) if free.any() else 0.0
        new = [i for i in range(len(names)) if free[i] and names[i] not in self.judged]
        low = sorted(
            (i for i in new if info[i] < self.rel * med), key=lambda i: info[i]
        )[: int(self.max_frac * free.sum())]
        self.judged.update(names[i] for i in new)
        for i in low:
            self.flags.append(
                [
                    names[i],
                    round(float(info[i]), 1),
                    round(float(info[i] / med), 4),
                    self.n_solves,
                ]
            )
            self.keys.add(names[i])
        self.n_solves += 1
        return [names[i] for i in low]

    def carry(
        self, which: list, entries: dict, kept: list, poses: dict, factor: dict
    ) -> None:
        """Give each key of ``which`` the pose that keeps its input relative pose to its nearest solved neighbour among
        ``kept`` (the previous one first), and that neighbour's depth factor. ``entries`` are the solve's inputs, in order.
        """
        pos = {k: i for i, k in enumerate(entries)}
        for w in which:
            prev = [k for k in kept[::-1] if pos[k] < pos[w]]
            n = prev[0] if prev else next(k for k in kept if pos[k] > pos[w])
            poses[w] = (
                to4(entries[w]["pose"])
                @ np.linalg.inv(to4(entries[n]["pose"]))
                @ poses[n]
            )
            factor[w] = factor[n]


def free_failed_solve() -> None:
    """Free what a solve that ran out of GPU memory held, before its retry. Call it after the ``except`` block that
    caught the failure, not inside: there the solve's frames (``epo_solve``'s EPOLM, the solver's tensors) are alive
    through the exception's traceback, ``torch.cuda.empty_cache()`` frees none of it, and the retry is built beside it.
    """
    gc.collect()
    torch.cuda.empty_cache()


def run_epo(epo, weak: WeakKeyframes, **forward) -> None:
    """One EPO-LM solve with the pipeline's options and the weak-keyframe probe."""
    dropped = weak.probe(
        epo, forward.get("fixed_images"), forward.get("max_pairs", 4096)
    )
    if dropped:
        forward["dropped_images"] = dropped
    epo(**EPO_FORWARD, **forward)


def epo_solve(entries: dict, camera, device: str, pairs: int, weak: WeakKeyframes, fixed: list | None = None,
              tight: bool = False, retry_weak: bool = False) -> tuple[dict, np.ndarray, dict]:  # fmt: skip
    """EPO-LM over the map entries ``entries``: ``({key: T_cw}, camera, {key: depth factor})``.

    Without ``fixed`` every pose and the camera are free (the camera starts at ``camera``, or is self-calibrated from VGGT's
    when ``None``); the first image fixes the gauge. With ``fixed`` those images are frozen and fix the gauge, and the camera
    is held at ``camera`` (EPO-LM holds every intrinsic as soon as one image is fixed; no fine edges either). ``tight``: only
    the tightest clamp stage, for a solve that starts from an already corrected map. The viewgraph is capped at ``pairs``.
    Weak keyframes stay out of the solve and are carried (``WeakKeyframes``).

    ``retry_weak`` (EPOOnline's fix "weak"): a solve without ``fixed`` in which the probe judges a keyframe weak is built
    again without it. As it is, such a keyframe is handed to EPO-LM as a dropped image, EPO-LM counts dropped images as
    fixed, and its fine-edge stage refuses fixed images ("fine_edges re-extracts every image: no fixed images"): the
    solve raises, and the caller keeps the map as it was. The keyframe stays judged weak, so the next solve holds it
    out and runs: only the solve that found it is lost (the first whole-map solve, which sees every keyframe new).
    """
    names = list(entries)
    before = set(weak.keys)
    held_out = [k for k in names if k in before]
    if len(names) - len(held_out) < 3:
        held_out = []
    used = [k for k in names if k not in held_out]
    if held_out and fixed is not None:
        fixed = [k for k in fixed if k not in before]
    kwargs = dict(EPO_KWARGS, max_viewgraph_pairs=int(pairs))
    epo = EPOLM.from_ff({k: entries[k] for k in used}, device=device, camera_model="RADIAL",
                        **camera_kwargs(camera, optim=fixed is None), **kwargs)  # fmt: skip
    forward = dict(max_pairs=int(pairs))
    if fixed is not None:
        forward.update(fixed_images=list(fixed), fine_edges=None)
    if tight:
        forward["clamp_max"] = (3.0,)
    if retry_weak and fixed is None:
        if weak.probe(
            epo, None, forward["max_pairs"]
        ):  # judged weak just now: in weak.keys, held out below
            del epo
            torch.cuda.empty_cache()
            return epo_solve(entries, camera, device, pairs, weak, None, tight)
        epo(**EPO_FORWARD, **forward)
    else:
        run_epo(epo, weak, **forward)
    poses, cam, factor = (
        read_poses(epo, used),
        read_camera(epo),
        read_depth_factor(epo, used),
    )
    del epo
    torch.cuda.empty_cache()
    weak.carry(held_out, entries, used, poses, factor)
    flagged = [
        k for k in names if k in weak.keys and k not in before
    ]  # dropped during this solve: they kept their input pose
    if flagged:
        weak.carry(
            flagged, entries, [k for k in names if k not in weak.keys], poses, factor
        )
    return poses, cam, factor


@torch.no_grad()
def pair_counts(
    poses: dict,
    entries: dict,
    camera,
    src: str,
    dsts: list,
    device: str,
    step=5,
    border=10,
    tol=3.0,
) -> np.ndarray:
    """EPO's pair test (``helpers/reprojection.py``: grid step 5 px, border 10 px, round trip within 3 px) of ``src`` against
    every image of ``dsts`` on the current map (poses, depth, the camera as a pinhole): the number of grid points of ``src``
    that land inside the other image and come back with its depth. ``camera`` is the map's, at the resolution of the
    image files (``read_camera``); the depth maps are VGGT-Omega's, smaller by the entries' ``scale``.
    """
    s = float(entries[src].get("scale", 1.0))
    f, cx, cy = (float(v) * s for v in camera[:3])
    cx, cy = (
        cx - 0.5,
        cy - 0.5,
    )  # the depth maps' pixel centres are at whole numbers (the inverse of read_camera)
    K = torch.tensor(
        [[f, 0, cx], [0, f, cy], [0, 0, 1]], device=device, dtype=torch.float32
    )
    Ki = torch.linalg.inv(K)
    T = torch.as_tensor(
        np.stack([poses[k] for k in [src, *dsts]]), device=device, dtype=torch.float32
    )
    D = torch.stack(
        [
            torch.as_tensor(entries[k]["depth"])
            .to(device, torch.float32)
            .reshape(entries[k]["depth"].shape[-2:])
            for k in [src, *dsts]
        ]
    )
    H, W = D.shape[-2:]
    v, u = torch.meshgrid(
        torch.arange(border, H - border, step, device=device),
        torch.arange(border, W - border, step, device=device),
        indexing="ij",
    )
    uv = torch.stack([u.flatten(), v.flatten()], 1).float()

    def lift(uv, d, Tc):  # pixels + depth of camera(s) Tc -> world
        x = torch.cat([uv, torch.ones_like(uv[..., :1])], -1) @ Ki.T * d[..., None]
        return (x - Tc[..., None, :3, 3]) @ Tc[..., :3, :3]

    def proj(X, Tc):  # world -> pixels, depth
        x = X @ Tc[..., :3, :3].transpose(-1, -2) + Tc[..., None, :3, 3]
        z = x[..., 2]
        return (x @ K.T)[..., :2] / z.clamp(min=1e-9)[..., None], z

    def sample(
        Dm, p
    ):  # nearest-pixel depth of Dm (B, H, W) at p (B, P, 2); nan outside
        ui, vi = p[..., 0].round().long(), p[..., 1].round().long()
        ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        d = Dm[
            torch.arange(len(Dm), device=device)[:, None],
            vi.clamp(0, H - 1),
            ui.clamp(0, W - 1),
        ]
        return torch.where(ok, d, torch.full_like(d, float("nan")))

    d0 = D[0][uv[:, 1].long(), uv[:, 0].long()]
    X = lift(uv, d0, T[0])
    p1, z1 = proj(X[None], T[1:])
    d1 = sample(D[1:], p1)
    p0, z0 = proj(lift(p1, d1, T[1:]), T[0][None])
    inside = (
        (p1[..., 0] > border)
        & (p1[..., 0] < W - border)
        & (p1[..., 1] > border)
        & (p1[..., 1] < H - border)
    )
    ok = (
        inside
        & (z1 > 0)
        & (z0 > 0)
        & (d0 > 0)[None]
        & (d1 > 0)
        & ((p0 - uv[None]).norm(dim=-1) < tol)
    )
    return ok.sum(1).cpu().numpy()


def interpolate_correction(
    G_old: dict, G_new: dict, f_new: dict, order: list, solved: list
) -> tuple[dict, dict]:
    """New camera-to-world poses and depth factors of the keyframes of ``order`` that were not solved.

    ``solved``: sorted positions in ``order`` of the solved keyframes, whose world-frame corrections are ``C = G_new
    G_old^-1``. A keyframe between two solved ones takes their corrections interpolated by its position (rotation slerped,
    the two corrected centres blended, depth factors blended geometrically); outside them, the nearest one's.
    """
    C = {a: G_new[order[a]] @ np.linalg.inv(G_old[order[a]]) for a in solved}
    out, fac = {}, {}
    s = np.asarray(solved)
    for a in range(len(order)):
        if a in C:
            continue
        k = order[a]
        j = np.searchsorted(s, a)
        prev, nxt = (s[j - 1] if j > 0 else None), (s[j] if j < len(s) else None)
        if prev is None or nxt is None:
            b = prev if nxt is None else nxt
            out[k], fac[k] = C[b] @ G_old[k], f_new[order[b]]
            continue
        w = (a - prev) / (nxt - prev)
        Ca, Cb = C[prev], C[nxt]
        c = G_old[k][:3, 3]
        G = np.eye(4)
        G[:3, :3] = (
            Slerp([0, 1], Rotation.from_matrix(np.stack([Ca[:3, :3], Cb[:3, :3]])))(
                [w]
            ).as_matrix()[0]
            @ G_old[k][:3, :3]
        )
        G[:3, 3] = (1 - w) * (Ca[:3, :3] @ c + Ca[:3, 3]) + w * (
            Cb[:3, :3] @ c + Cb[:3, 3]
        )
        out[k] = G
        fac[k] = float(
            np.exp((1 - w) * np.log(f_new[order[prev]]) + w * np.log(f_new[order[nxt]]))
        )
    return out, fac


# ----------------------------------------------------------------------------
# The pipeline
# ----------------------------------------------------------------------------
@dataclass
class EPOOnline:
    """The map and the pipeline of the module docstring.

    After :meth:`run`: ``poses`` (key -> world-to-camera 4x4, map units = the first window's VGGT-Omega units), ``entries``
    (key -> ff_data entry in map units: depth scaled, pose in the map frame), ``camera`` (``[f, cx, cy, k1, k2]``),
    ``windows`` / ``solves`` / ``loops`` (one record per window, EPO-LM solve and loop attempt), ``timings``.
    """

    chunker: VGGTOmegaChunker
    device: str = "cuda:0"
    window: int = 16
    overlap: int = 4
    # False: no EPO-LM solve at all (ablation): VGGT-Omega windows chained, loops closed
    # by the pose graph
    refine: bool = True
    # Optional fixes, off by default (the default pipeline's results are unchanged):
    #   "pending"  a loop solve skipped because the map has no camera yet keeps the pose-graph-rejected candidates pending
    #              (default: they are dropped, although no solve happened that could have changed their verdict)
    #   "oom"      a loop / drift solve that runs out of GPU memory is retried once on a twice coarser subset (default: the
    #              solve is lost; only the whole-map solve has a retry)
    #   "weak"     a whole-map / loop / drift solve in which a keyframe is judged weak is run again without it (default:
    #              the solve raises in EPO-LM and is lost, see epo_solve; on a 424-keyframe video the first whole-map
    #              solve was lost on every run and the camera came from the fallback)
    fixes: frozenset = frozenset()
    # Opt-in speedups that change no number, off by default:
    #   "prefetch"      the next window's images are decoded on a thread while this window is solved (needs the chunker's
    #                   ``image_cache``)
    #   "loop_batches"  a loop candidate the pose graph rejected keeps its VGGT-Omega batch, and its one retry after the
    #                   next loop / drift solve reuses it: the batch is of the same images, so the network's answer is
    #                   the same, and only the pose graph's verdict against the solved map is new
    speedups: frozenset = frozenset()
    # --- sliding-window refinement
    # windows in a sliding solve (the oldest fixed); also the raw windows before the
    # first whole-map solve
    sw_windows: int = 4
    # camera fallback when no whole-map solve was accepted: EPO-LM on the first
    # keyframes
    calib_frames: int = 16
    # viewgraph pairs of a solve per keyframe, within [min_pairs, max_pairs]
    pairs_per_kf: int = 8
    min_pairs: int = 1024
    max_pairs: int = 8192
    # a whole-map solve that runs out of GPU memory is retried once on the most recent
    # keyframes
    oom_retry_kf: int = 300
    # --- gates: a solve that fails one is dropped whole (rotation deg, RMS centre shift / extent, see solve_deviation)
    window_gate: tuple = (3.0, 0.2)  # the window's new keyframes, sliding solve
    block_gate: tuple = (10.0, 0.3)  # every keyframe a sliding solve writes
    map_gate: tuple = (15.0, 0.3)  # every keyframe a whole-map / loop solve writes
    scale_gate: tuple = (0.7, 1.4)  # median depth factor of the written keyframes
    # --- loops
    loop_min_frac: float = 0.4  # cycle check
    # geometry pass: viewing angle (deg) and centre distance (x scene depth) the map
    # predicts
    loop_max_angle: float = 30.0
    loop_max_dist: float = 0.3
    # geometry pass: skip a pair within this many keyframes (both ends) of an accepted
    # loop
    loop_suppress: int = 4
    # loop solve: every n-th keyframe of the map + the loop windows + the loop images'
    # best partners
    loop_stride: int = 2
    loop_partners: int = 10
    # pose-graph rejections since the last loop / drift solve that trigger a drift solve
    drift_rejections: int = 3
    detector: LoopDetector = field(default_factory=LoopDetector)
    weak: WeakKeyframes = field(default_factory=WeakKeyframes)
    # --- state
    camera: np.ndarray | None = None
    poses: dict = field(default_factory=dict)
    entries: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)
    chunk_of: dict = field(
        default_factory=dict
    )  # key -> index of the window that inserted it
    n_chunks: int = 0
    loop_edges: list = field(default_factory=list)
    windows: list = field(default_factory=list)
    solves: list = field(default_factory=list)
    loops: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    # Optional hook that registers the frames between the keyframes (not part of this package).
    every_frame: object = None
    # the first whole-map solve (or a loop / drift solve) has run
    _map_solved: bool = False
    _last_cls_loop: int = -(
        10**9
    )  # dead time of the retrieval test: position of its last accepted query
    _pending: list = field(
        default_factory=list
    )  # (query, partner) rejected by the pose graph since the last loop / drift solve
    _retried: set = field(default_factory=set)
    _retrying: bool = False
    _loop_batches: dict = field(
        default_factory=dict
    )  # (query, partner) pending -> (keys, ff_data, CLS tokens)
    _unregistered: list = field(
        default_factory=list
    )  # every-frame: windows inserted before the camera exists

    # ------------------------------------------------------------------ run
    def run(self, paths: list[str], keys: list[str]) -> dict:
        """Process the keyframes ``paths`` (keyed ``keys``) in order; returns ``self.poses``."""
        t_start = time.perf_counter()
        t_vggt = t_sliding = t_loop = 0.0
        starts = chunk_starts(len(keys), self.window, self.overlap)
        for n, start in enumerate(starts):
            ck, cp = (
                keys[start : start + self.window],
                paths[start : start + self.window],
            )
            if "prefetch" in self.speedups and n + 1 < len(starts):
                self.chunker.prefetch(
                    list(paths[starts[n + 1] : starts[n + 1] + self.window])
                )
            t0 = time.perf_counter()
            ff = self.chunker(list(cp), list(ck))
            torch.cuda.synchronize()
            cls = dict(self.chunker.last_cls)
            t1 = time.perf_counter()
            poses = {k: to4(ff[k]["pose"]) for k in ck}
            s, G_inv = self._handoff(ff, poses, ck)
            self.paths.update(zip(ck, cp, strict=True))
            new = self._insert(ff, poses, ck, s, G_inv)
            rec = dict(keys=list(ck), scale=s, refined=False, error="")
            self.windows.append(rec)
            t2 = time.perf_counter()
            if new and self.refine:
                self._sliding_step(new, rec)
            self._register_frames(list(ck))
            t3 = time.perf_counter()
            if new and cls:
                self.detector.add(new, [cls[k] for k in new])
                self._loop_step(new)
            t_vggt, t_sliding, t_loop = (
                t_vggt + t1 - t0,
                t_sliding + t3 - t2,
                t_loop + time.perf_counter() - t3,
            )
        if (
            self.refine and not self._map_solved
        ):  # the sequence ended before the first whole-map solve
            self._map_solve("loop0")
            self._map_solved = True
        self._register_frames(None)
        if self.every_frame is not None:
            self.every_frame.join()
        self.timings.update(
            vggt=t_vggt,
            sliding=t_sliding,
            loop=t_loop,
            total=time.perf_counter() - t_start,
        )
        return self.poses

    def _register_frames(self, keys: list | None) -> None:
        """Every-frame poses: hand the window ``keys`` to the registration once the camera exists (``None``: flush)."""
        if self.every_frame is None:
            return
        if keys is not None:
            self._unregistered.append(keys)
        if self.camera is None:
            return
        for win in self._unregistered:
            self.every_frame.register_window(self, win)
        self._unregistered.clear()

    # ------------------------------------------------------------------ hand-off
    def _handoff(self, ff, poses, keys) -> tuple[float, np.ndarray]:
        """Scale and rigid transform placing a VGGT-Omega window into the map from its shared keyframes."""
        shared = [k for k in keys if k in self.poses]
        if not shared:
            return 1.0, np.eye(4)
        maps = {k: self._depth_conf(k) for k in shared}
        s = overlap_scale(maps, ff, shared)
        scaled = {k: scale_pose(poses[k], s) for k in shared}
        return s, overlap_rigid(self.poses, scaled, shared)

    def _depth_conf(self, key) -> tuple:
        d = self.entries[key]["depth"].numpy()
        c = (
            self.entries[key]["confidence"].numpy()
            if "confidence" in self.entries[key]
            else np.ones_like(d)
        )
        return d, c

    def _insert(self, ff, poses, keys, s, G_inv) -> list:
        """Add the window's new keyframes to the map; returns their keys."""
        new = []
        for k in keys:
            if k in self.poses:
                continue
            T = scale_pose(poses[k], s) @ G_inv
            entry = dict(ff[k])
            entry["depth"] = ff[k]["depth"] * s
            self.entries[k] = entry
            self._set_pose(k, T)
            self.chunk_of[k] = self.n_chunks
            new.append(k)
        self.n_chunks += 1
        return new

    def _set_pose(self, key, T) -> None:
        self.poses[key] = T
        self.entries[key]["pose"] = torch.from_numpy(T[:3, :4]).float()

    def _write(self, key, T, factor: float) -> None:
        """A solved keyframe: its pose, and its depth correction baked into the stored depth."""
        self._set_pose(key, T)
        self.entries[key]["depth"] = self.entries[key]["depth"] * factor

    # ------------------------------------------------------------------ solves
    def _pairs(self, n: int) -> int:
        return int(min(max(self.pairs_per_kf * n, self.min_pairs), self.max_pairs))

    def _newest_depth(self, fallback: list) -> float:
        """Median depth of the newest window's keyframes: the scale of the gates' extent floor."""
        newest = [
            k for k in self.poses if self.chunk_of[k] == self.n_chunks - 1
        ] or fallback
        with warnings.catch_warnings():  # every map NaN: NaN, which the hand-off tells
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(
                np.nanmedian(
                    [
                        float(torch.as_tensor(self.entries[k]["depth"]).nanmedian())
                        for k in newest
                    ]
                )
            )

    def _gates(self, rec: dict, limits: dict) -> bool:
        """Apply the gates ``{name: (record field, limit)}`` to a solve record; a failed solve gets ``rejected`` / ``why``."""
        why = []
        for name, (key, limit) in limits.items():
            dev = rec[key]
            if not (
                np.isfinite(dev[0])
                and np.isfinite(dev[1])
                and dev[0] <= limit[0]
                and dev[1] <= limit[1]
            ):
                why.append(f"{name} {dev}")
        lo, hi = self.scale_gate
        f_min, f_med, f_max = rec["depth"]
        if not (
            np.isfinite(f_min)
            and np.isfinite(f_med)
            and np.isfinite(f_max)
            and f_min > 0
            and lo <= f_med <= hi
        ):
            why.append(f"scale {rec['depth']}")
        if why:
            rec.update(rejected=True, why="; ".join(why))
        return not why

    @staticmethod
    def _depth_stats(factors) -> list:
        f = np.asarray(list(factors))
        return [round(float(v), 4) for v in (f.min(), np.median(f), f.max())]

    def _solve_logged(self, rec: dict, keys: list, **kwargs):
        rec["pairs"] = self._pairs(len(keys))
        if "weak" in self.fixes:
            kwargs["retry_weak"] = True
        torch.cuda.reset_peak_memory_stats()
        out = epo_solve(
            {k: self.entries[k] for k in keys},
            self.camera,
            self.device,
            rec["pairs"],
            self.weak,
            **kwargs,
        )
        rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        return out

    def _sliding_step(self, new: list, win: dict) -> None:
        """After a window's hand-off: nothing while the first ``sw_windows`` windows are chained raw; then, once, the
        whole-map solve; then the sliding solve of the last ``sw_windows`` windows with the oldest fixed and the camera
        held. Every free keyframe is written back, so a keyframe is refined in each of the solves it belongs to.
        """
        cur = self.n_chunks - 1
        if cur < self.sw_windows:
            self.solves.append(
                dict(when=f"w{self.n_chunks}", n=len(self.poses), deferred=True, t=0.0)
            )
            return
        if not self._map_solved:
            self._map_solve("loop0")
            self._map_solved = True
        first = cur - (self.sw_windows - 1)
        block = [k for k in self.poses if self.chunk_of[k] >= first]
        oldest = [k for k in block if self.chunk_of[k] == first]
        write = [k for k in block if k not in oldest]
        rec = dict(
            when=f"w{self.n_chunks}",
            n=len(self.poses),
            n_used=len(block),
            n_fixed=len(oldest),
        )
        t0 = time.perf_counter()
        try:
            if self.camera is None:
                # no accepted whole-map solve set a camera: the first keyframes alone
                first_keys = list(self.poses)[: self.calib_frames]
                self.camera = self._calibrate(first_keys)
                rec["camera_fallback"] = True
            out, _, factor = self._solve_logged(rec, block, fixed=oldest)
            floor = 0.25 * float(
                np.median(
                    [
                        float(torch.as_tensor(self.entries[k]["depth"]).median())
                        for k in new
                    ]
                )
            )
            rec["dev"] = solve_deviation(
                {k: self.poses[k] for k in new},
                {k: out[k] for k in new},
                min_extent=floor,
            )
            rec["dev_block"] = solve_deviation(
                {k: self.poses[k] for k in block},
                {k: out[k] for k in block},
                min_extent=floor,
            )
            rec["depth"] = self._depth_stats(factor[k] for k in write)
            if self._gates(
                rec,
                {
                    "window": ("dev", self.window_gate),
                    "block": ("dev_block", self.block_gate),
                },
            ):
                for k in write:
                    self._write(k, out[k], float(factor[k]))
                win["refined"] = True
            else:
                win["error"] = "sliding solve rejected: " + rec["why"]
        except Exception as exc:  # noqa: BLE001 - keep the map as it was
            win["error"] = rec["error"] = f"sliding solve {type(exc).__name__}: {exc}"[
                :200
            ]
            torch.cuda.empty_cache()
        rec["t"] = round(time.perf_counter() - t0, 3)
        self.solves.append(rec)

    def _calibrate(self, keys: list) -> np.ndarray:
        """One camera from VGGT-Omega + a full self-calibrating EPO-LM solve on ``keys`` alone."""
        ff = self.chunker([self.paths[k] for k in keys], keys)
        epo = EPOLM.from_ff(ff, device=self.device, camera_model="RADIAL", **EPO_KWARGS)
        run_epo(epo, self.weak)
        camera = read_camera(epo)
        del epo
        torch.cuda.empty_cache()
        return camera

    def _map_solve(self, when: str) -> None:
        """EPO-LM over every keyframe, every pose and the camera free, everything written back; the stored loop edges are
        then rebased to the solved map. A rejected solve (map / scale gate) changes nothing.
        """
        keys = list(self.poses)
        rec = dict(when=when, n=len(keys))
        t0 = time.perf_counter()
        try:
            use = keys
            try:
                out, cam, factor = self._solve_logged(rec, use)
            except RuntimeError as exc:
                if (
                    "out of memory" not in str(exc).lower()
                    or len(use) <= self.oom_retry_kf
                ):
                    raise
                use = keys[-self.oom_retry_kf :]
                rec["retry"] = "oom"
            if rec.get("retry") == "oom":
                free_failed_solve()
                out, cam, factor = self._solve_logged(rec, use)
            rec["n_used"] = len(use)
            rec["dev_map"] = solve_deviation({k: self.poses[k] for k in use}, {k: out[k] for k in use},
                                             min_extent=0.25 * self._newest_depth(keys))  # fmt: skip
            rec["depth"] = self._depth_stats(factor[k] for k in use)
            if self._gates(rec, {"map": ("dev_map", self.map_gate)}):
                for k in use:
                    self._write(k, out[k], float(factor[k]))
                self.camera = cam
                rec["camera"] = np.round(cam, 4).tolist()
                self._rebase_loop_edges()
        except Exception as exc:  # noqa: BLE001 - keep the map as it was
            rec["error"] = f"map solve {type(exc).__name__}: {exc}"[:200]
            torch.cuda.empty_cache()
        rec["t"] = round(time.perf_counter() - t0, 3)
        self.solves.append(rec)

    def _rebase_loop_edges(self) -> None:
        """Rewrite every stored loop edge as the solved map's own relative pose between its two keyframes (log-scale 0: the
        solved map is scale-consistent). A loop edge is measured once, by VGGT on the loop batch; a solve that moves every
        pose and rescales every depth would otherwise leave the edges in the pre-solve geometry, and the next pose graph
        (whose sequential edges come from the solved map) would pull the map back at every stored loop.
        """
        order = self.detector.order
        for e in self.loop_edges:
            e.R, e.t = relative(
                *c2w(self.poses[order[e.i]]), *c2w(self.poses[order[e.j]])
            )
            e.log_s = 0.0

    def _loop_solve(self, when: str, seeds: list) -> None:
        """The EPO-LM solve after an accepted loop (``seeds`` = its two keyframes) or on drift (``seeds`` = the keyframes of
        the rejected candidates): every ``loop_stride``-th keyframe of the map, the seeds' windows and each seed's
        ``loop_partners`` best partners by EPO's pair test; poses and camera free, tightest clamp stage only (it starts from
        the pose graph's map). The other keyframes follow the interpolated correction. Before the map has a camera, and when
        the subset would be the whole map, it is the whole-map solve.
        """
        order = self.detector.order
        pos = self.detector.index
        seeds = [s for s in seeds if s in pos]
        if self.camera is None or not seeds:
            return self._map_solve(when)
        t0 = time.perf_counter()
        uniq = list(dict.fromkeys(seeds))
        wins = {self.chunk_of[s] for s in uniq}
        sub = {pos[k] for k in order if self.chunk_of[k] in wins}
        for s in uniq:
            cand = [k for k in order if k not in uniq and k not in self.weak.keys]
            count = pair_counts(
                self.poses, self.entries, self.camera, s, cand, self.device
            )
            sub |= {
                pos[cand[t]]
                for t in np.argsort(-count, kind="stable")[: self.loop_partners]
                if count[t] > 0
            }
        partners = sub

        def subset(stride):
            uniform = list(range(0, len(order), stride)) + [len(order) - 1]
            return sorted(
                partners | {a for a in uniform if order[a] not in self.weak.keys}
            )

        stride = self.loop_stride
        sub = subset(stride)
        if len(sub) >= len(order) or len(sub) < 2:
            return self._map_solve(when)
        keys = [order[a] for a in sub]
        rec = dict(when=when, n=len(order), n_used=len(sub), subset=True, seeds=[pos[k] for k in seeds],
                   t_select=round(time.perf_counter() - t0, 3))  # fmt: skip
        try:
            try:
                out, cam, factor = self._solve_logged(rec, keys, tight=True)
            except RuntimeError as exc:
                coarse = subset(2 * stride)
                if (
                    "oom" not in self.fixes
                    or "out of memory" not in str(exc).lower()
                    or len(coarse) < 2
                ):
                    raise
                sub, keys = coarse, [order[a] for a in coarse]
                rec.update(retry="oom", n_used=len(sub))
            if rec.get("retry") == "oom":
                free_failed_solve()
                out, cam, factor = self._solve_logged(rec, keys, tight=True)
            rec["dev_map"] = solve_deviation(
                {k: self.poses[k] for k in keys},
                out,
                min_extent=0.25 * self._newest_depth(keys),
            )
            rec["depth"] = self._depth_stats(factor[k] for k in keys)
            if self._gates(rec, {"map": ("dev_map", self.map_gate)}):
                G_old = {k: np.linalg.inv(to4(self.poses[k])) for k in order}
                G_new = {k: np.linalg.inv(to4(out[k])) for k in keys}
                moved, fac = interpolate_correction(
                    G_old, G_new, {k: float(factor[k]) for k in keys}, order, sub
                )
                for k, G in moved.items():
                    self._write(k, np.linalg.inv(G), fac[k])
                for k in keys:
                    self._write(k, out[k], float(factor[k]))
                self.camera = cam
                rec["camera"] = np.round(cam, 4).tolist()
                self._rebase_loop_edges()
        except Exception as exc:  # noqa: BLE001 - keep the pose-graph map
            rec["error"] = f"loop solve {type(exc).__name__}: {exc}"[:200]
            torch.cuda.empty_cache()
        rec["t"] = round(time.perf_counter() - t0, 3)
        self.solves.append(rec)

    # ------------------------------------------------------------------ loops
    def _loop_step(self, new: list) -> None:
        """Loop closure for a window's new keyframes: at most one new loop (retrieval first, else the geometry pass), then
        the drift trigger.
        """
        if not self._retrieval_loop(new):
            self._geometry_loop(new)
        if not self._retrying and len(self._pending) >= self.drift_rejections:
            self._loop_solve(
                f"drift{len(self._pending)}",
                [k for pair in self._pending for k in pair],
            )
            self._map_solved = True
            self._retry_pending()

    def _covisible(self, q: str) -> list:
        """Keyframes reconstructed together with ``q``: its window's new keyframes and the shared ones before them."""
        order, ci = self.detector.order, self.chunk_of[q]
        a = b = self.detector.index[q]
        while a > 0 and self.chunk_of[order[a - 1]] == ci:
            a -= 1
        while b + 1 < len(order) and self.chunk_of[order[b + 1]] == ci:
            b += 1
        return [
            order[i] for i in range(max(0, a - self.overlap), b + 1) if order[i] != q
        ]

    def _retrieval_loop(self, new: list) -> bool:
        """One attempt per window: among the new keyframes that pass the retrieval test, the one whose best old keyframe
        beats its covisibility reference by the largest margin. True when its loop was accepted.
        """
        best = None
        for q in new:
            c = self.detector.candidate(q, self._covisible(q), self._last_cls_loop)
            if c is not None and (
                best is None or c[1] - c[2] > best[1][1] - best[1][2]
            ):
                best = (q, c)
        if best is None:
            return False
        q, (j, sim, ref) = best
        rec = self._try_loop(
            dict(q=q, j=j, sim=round(sim, 4), ref=round(ref, 4), by="cls")
        )
        if rec["accepted"]:
            self._last_cls_loop = self.detector.index[q]
        return rec["accepted"]

    def _geometry_loop(self, new: list) -> bool:
        """Each new keyframe against the map's own prediction, until one loop is accepted: partner = the smallest predicted
        viewing angle among the keyframes at least ``min_gap`` back that the map places within ``loop_max_angle`` and
        ``loop_max_dist`` x the scene depth, with CLS similarity at least ``min_sim``.
        """
        det, pos = self.detector, self.detector.index
        meds = []
        for k in det.order:
            d = self.entries[k]["depth"][::8, ::8]
            d = d[d > 0]
            if d.numel():
                meds.append(float(torch.median(d)))
        scene_depth = float(np.median(meds)) if meds else 0.0
        for q in new:
            n_old = pos[q] - det.min_gap
            if n_old <= 0:
                continue
            old = det.order[:n_old]
            sims = det.similarities(q, n_old).float().cpu().numpy()
            Rq, cq = c2w(self.poses[q])
            Rc = [c2w(self.poses[k]) for k in old]
            ang = np.degrees(
                Rotation.from_matrix(
                    np.einsum("ki,nkj->nij", Rq, np.stack([r for r, _ in Rc]))
                ).magnitude()
            )
            dist = np.linalg.norm(np.stack([c for _, c in Rc]) - cq, axis=1)
            ok = np.where(
                (ang < self.loop_max_angle)
                & (dist < self.loop_max_dist * scene_depth)
                & (sims >= det.min_sim)
            )[0]
            if not len(ok):
                continue
            j = int(ok[np.argmin(ang[ok])])
            accepted = [
                (pos[r["q"]], pos[r["j"]]) for r in self.loops if r.get("accepted")
            ]
            if any(
                abs(pos[q] - a) <= self.loop_suppress
                and abs(j - b) <= self.loop_suppress
                for a, b in accepted
            ):
                continue
            rec = dict(
                q=q,
                j=old[j],
                sim=round(float(sims[j]), 4),
                by="geometry",
                ang=round(float(ang[j]), 2),
                dist=round(float(dist[j]), 4),
            )
            if self._try_loop(rec)["accepted"]:
                return True
        return False

    def _try_loop(self, rec: dict) -> dict:
        """Verify and close the loop candidate ``rec`` (``q``, ``j``); the completed record is appended to ``loops``."""
        t0 = time.perf_counter()
        try:
            rec.update(self._loop_close(rec["q"], rec["j"]))
        except Exception as exc:  # noqa: BLE001 - a failed loop is skipped
            rec.update(accepted=False, error=f"{type(exc).__name__}: {exc}"[:200])
        rec["t"] = time.perf_counter() - t0
        self.loops.append(rec)
        return rec

    def _loop_close(self, q: str, j: str) -> dict:
        """VGGT-Omega on the loop batch, the cycle check, then the pose graph.

        Check: each direction is split into overlap (pixels landing inside the other image) and consistency (consistent /
        inside). A loop is verified when the better-covered direction has ``loop_min_frac`` of its pixels consistent and,
        where the two views see each other, the geometry agrees both ways (consistency >= ``loop_min_frac``). When the
        weaker direction's consistent fraction m is below ``loop_min_frac`` (a partial-overlap revisit) the edge's
        pose-graph sigmas grow by sqrt(loop_min_frac / m): information in proportion to its consistent pixels.
        """
        order, pos = self.detector.order, self.detector.index
        qi, ji = pos[q], pos[j]
        keys = order[max(ji - 1, 0) : ji + 2]  # j and q with their neighbours
        keys = keys + [k for k in order[max(qi - 2, 0) : qi + 1] if k not in keys]
        kept = self._loop_batches.pop(
            (q, j), None
        )  # its batch from before the solve ("loop_batches")
        if kept is not None and kept[0] == keys:
            ff, self.chunker.last_cls = kept[1], kept[2]
        else:
            ff = self.chunker([self.paths[k] for k in keys], keys)
        fwd, bwd = verify_pair(ff, j, q)
        rec = dict(fwd=round(fwd["frac"], 3), bwd=round(bwd["frac"], 3), accepted=False, o_f=round(fwd["o"], 3),
                   o_b=round(bwd["o"], 3), c_f=round(fwd["c"], 3), c_b=round(bwd["c"], 3))  # fmt: skip
        tau = self.loop_min_frac
        if max(fwd["frac"], bwd["frac"]) < tau or min(fwd["c"], bwd["c"]) < tau:
            return rec
        d = {k: self._depth_conf(k) for k in (j, q)}
        kj, kq = overlap_scale(d, ff, [j]), overlap_scale(d, ff, [q])
        R, t = relative(*c2w(to4(ff[j]["pose"])), *c2w(to4(ff[q]["pose"])))
        weakest = min(fwd["frac"], bwd["frac"])
        mult = float(np.sqrt(tau / max(weakest, 1e-6))) if weakest < tau else 1.0
        w = self._pose_graph(Edge(ji, qi, R, t * kj, np.log(kj / kq), True, mult))
        rec.update(accepted=bool(w > 0.5), w=round(float(w), 3))
        if not self.refine:
            return rec
        if rec["accepted"]:
            # No loop solve before the map has a camera: the first camera comes from the first whole-map solve (or the
            # fallback), not from a solve around an early loop. The edge stays in the pose graph.
            if self.camera is None:
                self.solves.append(
                    dict(
                        when=f"loop{len(self.loop_edges)}",
                        n=len(self.poses),
                        skipped="loop_before_camera",
                        t=0.0,
                    )
                )
                if "pending" not in self.fixes:
                    self._retry_pending(solved=False)
            else:
                self._loop_solve(f"loop{len(self.loop_edges)}", [j, q])
                self._map_solved = True
                self._retry_pending()
        elif (q, j) not in self._retried:
            # retrieval and the loop batch say revisit, the chain disagrees: drift
            self._pending.append((q, j))
            if "loop_batches" in self.speedups:
                self._loop_batches[(q, j)] = (
                    list(keys),
                    ff,
                    dict(self.chunker.last_cls),
                )
        return rec

    def _pose_graph(self, edge: Edge) -> float:
        """Sim(3) pose graph over every keyframe with the stored loop edges and ``edge``; returns the new edge's robust
        weight. Above 0.5 the correction is applied (poses, and each keyframe's depth by its node scale) and the stored
        loop edges are rebased to the new node units; otherwise the edge is dropped and nothing changes.

        Sequential edges are the current map's own relative poses.
        """
        order = self.detector.order
        poses = [self.poses[k] for k in order]
        seq, steps = [], []
        for a in range(len(order) - 1):
            R, t = relative(*c2w(poses[a]), *c2w(poses[a + 1]))
            seq.append(Edge(a, a + 1, R, t, 0.0))
            steps.append(np.linalg.norm(t))
        sig_t = max(0.02 * float(np.median(steps)), 1e-6) if steps else 1e-6
        sig = (0.005, sig_t, 0.01)
        out, w = optimize_sim3(poses, seq + self.loop_edges + [edge], sig)
        if not (np.isfinite(w[-1]) and w[-1] > 0.5):
            return float(w[-1])
        if not all(np.isfinite(T).all() and np.isfinite(s) and s > 0 for T, s in out):
            return 0.0
        self.loop_edges.append(edge)
        ls = np.log([s for _, s in out])
        for e in self.loop_edges:
            e.t = e.t * np.exp(ls[e.i])
            e.log_s = e.log_s - (ls[e.j] - ls[e.i])
        for k, (T, s) in zip(order, out, strict=True):
            self._write(k, T, s)
        return w[-1]

    def _retry_pending(self, solved: bool = True) -> None:
        """After a loop / drift solve: the candidates the pose graph rejected since the last one are consumed and, if the
        solve was accepted, each is tried once more against the solved map (as a fresh candidate; a loop it closes triggers
        the usual loop solve).
        """
        pending, self._pending = self._pending, []
        last = self.solves[-1]
        if (
            not pending
            or self._retrying
            or not solved
            or last.get("rejected")
            or "error" in last
        ):
            # consumed without a retry: their batches go too (a retry under way keeps its own)
            if not self._retrying:
                self._loop_batches.clear()
            return
        self._retrying = True
        try:
            for q, j in pending:
                self._retried.add((q, j))
                self._try_loop(dict(q=q, j=j, retry=True, after=last["when"]))
        finally:
            self._retrying = False
            self._loop_batches.clear()
