"""One query solved against its local map, the map images at their known poses.

The network's cameras and depth are carried into the map's frame by the
gauge (:mod:`epo.reloc.gauge`). The map images then take their known poses
and intrinsics and EPO-LM fits their depth. The query, started from its
coarse pose re-anchored on its nearest map cameras, is refined alone against
this fixed map.
"""

from dataclasses import dataclass

import numpy as np
import torch

from epo.epolm import _LOCALIZATION_SOLVER, EPOLM, ORIENTED
from epo.lm_helpers import rotmat_to_quat
from epo.reloc.gauge import ransac_gauge, to_world

# Fused kernels and mixed precision, as in every benchmark run. Each image is
# its own pinhole camera with a known focal: nothing camera-side is estimated.
BUILD = dict(
    detector="canny", backend="triton", fuse_reduction=True, use_amp=True,
    verbose=False, log_granular_time=False, camera_model="SIMPLE_PINHOLE",
    single_camera_per_folder=False, warm_start_steps=0, canonical_frame=False,
    f={"value": None, "optim": False}, cx={"value": None, "optim": False},
    cy={"value": None, "optim": False},
)  # fmt: skip
# The map's depth fit: its cameras held, at most 4 LM iterations a stage.
MAP_STAGE = dict(
    clamp_max=(10.0, 3.0), huber_delta=0.5, max_num_iterations=4,
    max_pairs=None, photometric=False, restart_last=0,
)  # fmt: skip
# The query's solve: pose, then pose and depth in the 3 px stage, on oriented
# fields after the mutual check, as offline.
QUERY_STAGE = dict(
    query_depth=True, schedule="depth_last", clamp_max=(10.0, 3.0),
    huber_delta=0.5, max_pairs=None, photometric=False, restart_last=0,
    oriented=dict(ORIENTED), mutual_check=True,
)  # fmt: skip
# The featuremetric stage in one pass, cut at the median residual.
FEATURE_STAGE = {"scale_q": 0.5}
# The wider pair test of a query no map image pairs with: the angle between
# the optical axes and the baseline over the map's median depth.
RELAXED_PAIRS = {"max_view_angle": 90.0, "max_baseline_ratio": 3.0}


@dataclass
class Solve:
    """A query's pose in the map's frame and how it was reached."""

    pose: np.ndarray  # world-to-camera (3, 4)
    inliers: np.ndarray  # (K,) map images the gauge kept
    pairs: int  # map images paired with the query
    refined: bool  # False: ``pose`` is the network's, carried by the gauge


class _Frames:
    """The feature stage's images, already in memory."""

    def __init__(self, frames):
        self.frames = frames

    def result(self):
        """The images, as a finished prefetch returns them."""
        return self.frames


class _QueryEPOLM(EPOLM):
    """EPO-LM whose feature stage reads the frames it was built from.

    An in-memory build has no image file for the stage to read again.
    """

    frames = None

    def _feature_stage(self, params, cfg, *args):
        self._fprefetch = _Frames(self.frames)
        return super()._feature_stage(params, cfg, *args)


def _entries(names, frames, poses, focal, scale, principal):
    """EPO's in-memory input, the depth scaled into the map's units."""
    h, w = frames["image"].shape[-2:]
    out = {}
    for j, name in enumerate(names):
        cx, cy = (w / 2.0, h / 2.0) if principal is None else principal[j]
        K = torch.tensor(
            [[focal[j], 0.0, cx], [0.0, focal[j], cy], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        out[name] = {
            "image": frames["image"][j],
            "depth": frames["depth"][j].float() * scale,
            "confidence": frames["confidence"][j].float(),
            "pose": torch.as_tensor(poses[j], dtype=torch.float32),
            "intrinsic": K,
        }
    return out


def _calibration(entries, principal):
    """The known principal points as EPO-LM's calibration, or nothing."""
    if principal is None:
        return {}
    cx = {n: float(e["intrinsic"][0, 2]) for n, e in entries.items()}
    cy = {n: float(e["intrinsic"][1, 2]) for n, e in entries.items()}
    return {
        "cx": {"value": cx, "optim": False},
        "cy": {"value": cy, "optim": False},
    }


def _write_poses(epo, names, w2c):
    """Set the poses of ``names`` to ``w2c`` ``(N, 3, 4)``."""
    idx = [epo.image_id_map[n] for n in names]
    rows = torch.as_tensor(w2c, dtype=torch.float64).to(epo.lm_params["t"])
    q = rotmat_to_quat(rows[:, :, :3])
    epo.lm_params["q"][idx] = q.to(epo.lm_params["q"].dtype)
    epo.lm_params["t"][idx] = rows[:, :, 3]
    epo._write_back(epo.lm_params)


def _read_pose(epo, name):
    """The world-to-camera ``(3, 4)`` of ``name``, float64."""
    with torch.no_grad():
        R, t = epo.poses.get_image_Rt([name])
    return torch.cat([R.reshape(3, 3), t.reshape(3, 1)], -1).double().cpu().numpy()


def _pair(epo, map_names, query, raw):
    """Fit the map's depth, re-anchor the query and pair it with the map."""
    known_pairs = [p for p in epo.viewgraph if query not in p]
    if known_pairs:
        epo(
            fixed_poses=True, schedule="joint", dropped_images=[query],
            **{**_LOCALIZATION_SOLVER, **MAP_STAGE},
        )  # fmt: skip
    raw = torch.as_tensor(raw).to(epo.lm_params["t"])
    start = {"q": rotmat_to_quat(raw[:, :, :3]), "t": raw[:, :, 3]}
    epo.reanchor_queries([query], start, k=3)
    return int(epo.add_queries([query])[query])


def _verified(epo, map_names, query):
    """Whether a map image still pairs with the query at the solved cameras."""
    epo._write_back(epo.lm_params)
    pairs = [tuple(sorted((name, query))) for name in map_names]
    kept, _ = epo._retest_counts(pairs, epo._retest_camera(epo.lm_params))
    return len(kept) > 0


def _build(frames, world, kept, focal, principal, scale, device):
    """EPO-LM on the frames ``kept``: the map images, then the query."""
    frames = {key: value[kept] for key, value in frames.items()}
    focal = [float(focal[j]) for j in kept]
    if principal is not None:
        principal = [principal[j] for j in kept]
    # One camera per frame, named in frame order.
    names = [f"0/{j:03d}" for j in kept]
    entries = _entries(names, frames, world[kept], focal, scale, principal)
    epo = _QueryEPOLM.from_ff(
        entries, device=device, images_size=max(frames["image"].shape[-2:]),
        **{**BUILD, **_calibration(entries, principal)},
    )  # fmt: skip
    epo.frames = list(frames["image"])
    return epo, names[:-1], names[-1]


def solve_query(
    frames, predicted, known, focal, principal=None, min_inliers=0, min_pairs=1,
    rescue=False, device="cuda", floor=0.50,
):  # fmt: skip
    """Refine one query against its local map.

    Args:
        frames: ``{"image": (K + 1, 3, H, W) in [0, 1], "depth": (K + 1, H, W),
            "confidence": (K + 1, H, W)}``, the map images first, the query last.
        predicted: the network's world-to-camera ``(K + 1, 3, 4)``, same order.
        known: the map images' known world-to-camera ``(K, 4, 4)``.
        focal: the known focals ``(K + 1,)`` in pixels of the frames.
        principal: the known principal points ``(K + 1, 2)`` (COLMAP pixels),
            or None for the frame centre.
        min_inliers: with fewer map images kept by the gauge, return unrefined.
        min_pairs: with fewer map images paired with the query, return unrefined.
        rescue: pair a query no map image pairs with once more, under
            ``RELAXED_PAIRS``; its solve is kept only if a map image still
            pairs with it at the solved cameras.
        device: where EPO-LM runs.
        floor: the gauge's smallest bound on a map camera's centre, in the
            map's units (:func:`~epo.reloc.gauge.ransac_gauge`).

    Returns:
        A :class:`Solve`. Raises :class:`~epo.reloc.gauge.DegenerateGauge`.
    """
    predicted = np.asarray(predicted, dtype=np.float64)
    k = len(known)
    sim, inl = ransac_gauge(predicted[:k], known, floor_m=floor)
    world = to_world(predicted, sim)
    if inl.sum() < min_inliers:
        return Solve(world[k], inl, 0, False)
    kept = [j for j in range(k + 1) if j == k or inl[j]]
    built = _build(frames, world, kept, focal, principal, sim[0], device)
    epo, map_names, query = built
    _write_poses(epo, map_names, np.asarray(known)[inl][:, :3])
    pairs = _pair(epo, map_names, query, predicted[kept])
    relaxed = rescue and pairs == 0
    if relaxed:
        pairs = int(epo.add_queries([query], **RELAXED_PAIRS)[query])
    if pairs < max(min_pairs, 1):
        return Solve(world[k], inl, pairs, False)
    epo(
        fixed_images=map_names, feature_stage=FEATURE_STAGE,
        **{**_LOCALIZATION_SOLVER, **QUERY_STAGE},
    )  # fmt: skip
    if relaxed and not _verified(epo, map_names, query):
        return Solve(world[k], inl, pairs, False)
    return Solve(_read_pose(epo, query), inl, pairs, True)
