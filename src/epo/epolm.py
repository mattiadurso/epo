"""Levenberg-Marquardt variant of EPO.

:class:`EPOLM` keeps EPO's setup (loading, edges, distance fields,
viewgraph, COLMAP export) and replaces the Adam loop of ``EPO.forward`` with a
short warm start of that loop followed by a full-batch Levenberg-Marquardt
(LM) solver. The LM unknowns are one unit quaternion + translation per image
(no MLP); per camera the focal scale ``alpha``, two radial distortion terms
``k1``, ``k2`` and the principal point ``(cx, cy)``, each given or not and
optimised or not (:class:`EPOLM`); and one depth scale per edge pixel
(``z' = z(1+a_k)``).
The camera is EPO's: ``f_x = f (1 + alpha)``, ``f_y = f_x aspect``, with
``aspect`` the fixed anisotropy of the image resize (``CameraModule.aspect``).

How :meth:`EPOLM.forward` runs:

1. Warm start (first call only): EPO's own Adam + MLP loop for
   ``warm_start_steps``; its poses and focal scales become LM's start.
2. Coarse stages (clamp 25 px, then 10 px), cameras only, with the first
   stage's pose steps automatically restricted to a smooth field over the
   trajectory (``lm_helpers/smooth.py``) when ``schedule == "depth_last"``
   and more than 4 cameras are free. The 25 px stage moves the poses alone,
   the intrinsics join from the 10 px stage on.
3. Last stage (clamp 3 px), on oriented distance fields from here on (one
   per edge-orientation bin, ``oriented``): drop the edges failing the mutual
   nearest-edge check (``mutual_check``), then cameras only until the cost
   stalls, then cameras and per-edge depth together. The cross-lens pairs
   the magnification limit dropped come back as rows against a coarser
   pyramid level of the magnified image (``magnified_attach``).
4. The last stage once more on finer edges (``fine_edges``) at a higher
   working resolution (``fine_size``).
5. Two more stages with the clamp and the Huber threshold halved each time
   (``anneal``).

One LM iteration (:meth:`EPOLM._lm_step`):

a. solve the damped normal equations for a direction
   (:meth:`EPOLM._direction`; a Schur complement while the depth moves);
b. search the step length along it with cost-only passes
   (:meth:`EPOLM._line_search`);
c. if the cost fell, accept the step, rebuild ``H`` and ``g`` at the new
   point (the iteration's one Jacobian pass) and divide the damping by 10;
   otherwise multiply the damping by 10 and solve again from the same point.

Where the math lives:

* residual ``r = DT_target(project(lift(edge, z')))`` and its analytic
  16-column Jacobian: ``lm_helpers/residuals.py`` (``_reproject_rows``,
  ``_local_jacobian``); the same chain fused into Triton kernels:
  ``triton_dev/lm_helpers/system/``;
* EPO's Huber + clamp as IRLS weights ``w = rho'(r) / r``:
  ``lm_helpers/residuals.py`` (``_residual_terms``);
* normal equations ``H = sum w J^T J``, ``g = sum w J^T r``, never forming
  the global Jacobian: ``lm_helpers/system.py``;
* damped solve and the Schur complement that eliminates the per-edge depth
  scales, as bundle adjustment eliminates landmarks: ``lm_helpers/solve.py``;
* pose update ``R <- exp(dw) R``, ``t <- exp(dw) t + dt``:
  :meth:`EPOLM._retract`;
* damping, line search and clamp stages: :meth:`EPOLM._lm_step`,
  :meth:`EPOLM._line_search`, :meth:`EPOLM._run_stage`;
* the coarse stages and the smooth subspace of the first stage:
  :meth:`EPOLM._run_coarse`, ``lm_helpers/smooth.py``;
* the warm start, a short run of EPO's Adam + MLP loop before LM:
  :meth:`EPOLM._gd_warm_start`;
* the mutual nearest-edge check and the fine-edge re-extraction of the
  last stage: ``lm_helpers/mutual.py``, ``lm_helpers/edges.py``.
"""

import logging
import math
import os
import time
from collections.abc import Mapping
from contextlib import contextmanager
from functools import wraps
from itertools import combinations
from types import MappingProxyType
from typing import Any

import torch
import torch.nn.functional as F

from epo.epo import EPO
from epo.extractors.canny import CannyEdgeDetector
from epo.helpers.cuda_graph_ops import release_captured_graph
from epo.helpers.load import load_and_preprocess_images
from epo.helpers.reprojection import (
    component_sizes,
    components,
    filter_pairs_by_forward_projection,
    filter_viewgraph_by_reprojection_batched,
    limit_cross_camera_magnification,
    pair_magnification,
    pair_weights,
)
from epo.lm_helpers.config import (
    FINE_EDGES as FINE_EDGES,
)
from epo.lm_helpers.config import (
    FINE_SIZE,
    PHOTOMETRIC,
    SolverConfig,
    resolve_config,
)
from epo.lm_helpers.config import (
    ORIENTED as ORIENTED,
)
from epo.lm_helpers.config import (
    TANGENT as TANGENT,
)
from epo.lm_helpers.dense_features import (
    _PinnedStager,
    dense_feature_maps,
    downsample_feature_maps,
    fit_feature_projection,
    normalized,
    project_feature_images,
    sample_bicubic,
)
from epo.lm_helpers.depth import make_depth_module
from epo.lm_helpers.edges import (
    InputPrefetch,
    make_fine_grey,
    reextract_edges,
    reload_inputs,
)
from epo.lm_helpers.feature_corners import (
    FEATURE_CORNERS_DEFAULTS,
    parse_feature_corners,
    restore_feature_corners,
    swap_feature_corners,
)
from epo.lm_helpers.graph import ReplayGraph, address_key
from epo.lm_helpers.layout import N_INTR
from epo.lm_helpers.mutual import mutual_drop, mutual_weights
from epo.lm_helpers.oriented import (
    association_diag,
    oriented_fields,
    oriented_level_fields,
    transported_bins,
)
from epo.lm_helpers.photo import (
    grey_canvas,
    photo_shifts,
    source_profiles,
)
from epo.lm_helpers.photo import weight_form as photo_weight_form
from epo.lm_helpers.prior import camera_prior, camera_reference, principal_point_prior
from epo.lm_helpers.residuals import _undistort
from epo.lm_helpers.rotations import (
    quat_mul,
    quat_to_rotmat,
    rotmat_to_quat,
    rotvec_to_quat,
)
from epo.lm_helpers.rows import build_rows, landmark_groups
from epo.lm_helpers.scatter import scatter_add, scatter_plan
from epo.lm_helpers.smooth import smooth_basis, subspace_map
from epo.lm_helpers.solve import (
    check_ok,
    solve_damped,
    solve_damped_try,
    solve_schur,
    solve_schur_try,
)
from epo.lm_helpers.system import (
    dt_tgt_eligible,
    edge_lists,
    lm_feat_norms,
    lm_system,
    precompute_source_rays,
)
from epo.lm_helpers.tangent import (
    edge_normals,
    read_front_end_image,
    site_maps,
    source_shift,
)
from epo.lm_helpers.view_references import redrawn_references
from epo.lm_helpers.visibility import (
    _affine_bounds,
    _depth_basis,
    _fit_depth_affine,
    visible_edges,
)
from epo.losses.dt_loss import compute_distance_field
from epo.modules.base_module import BaseModule
from epo.triton_dev.dispatch import dispatch, kernel, on_triton

retract_triton = kernel("epo.triton_dev.epo_lm", "retract_triton")

logger = logging.getLogger(__name__)

# Minimum informative edges for per-image affine depth transfer.
_MIN_AFFINE = 50
# The error of a good depth map (log scale): corrections no larger than this
# are hardly carried into the fine stage.
_CARRY_SHRINK = 0.01
# Per-camera intrinsics, in the order of their blocks in the dense system
# (``lm_helpers.layout``); ``f`` is optimised as the focal scale ``alpha``.
_INTRINSICS = ("f", "k1", "k2", "cx", "cy")

# Fixed LM solver parameters.
_LAMBDA_INIT = 1e-1
_LAMBDA_MIN = 1e-7
_LAMBDA_MAX = 1e5
_RTOL = 1e-4
_FIX_FIRST_POSE = True
_CHUNK_ROWS = 512
_INTRINSICS_FROM = 1


def _parse_intrinsic(name, spec):
    """``(value, optim)`` of one intrinsic's ``{"value": ..., "optim": ...}``."""
    if spec is None:
        return None, True
    if not isinstance(spec, dict) or set(spec) - {"value", "optim"}:
        raise ValueError(
            f"{name}: expected {{'value': ..., 'optim': bool}}, got {spec!r}"
        )
    return spec.get("value"), bool(spec.get("optim", True))


# COLMAP's models and the radial terms each lacks (held at 0).
CAMERA_MODELS = {"SIMPLE_PINHOLE": ("k1", "k2"), "SIMPLE_RADIAL": ("k2",), "RADIAL": ()}


def _camera_model_specs(camera_model, specs):
    """``specs`` with the radial terms ``camera_model`` lacks held at 0."""
    if camera_model not in CAMERA_MODELS:
        raise ValueError(
            f"camera_model must be one of {tuple(CAMERA_MODELS)}, got {camera_model!r}"
        )
    specs = dict(specs)
    for name in CAMERA_MODELS[camera_model]:
        if specs[name] is not None:
            raise ValueError(
                f"{camera_model} has no {name}; drop {name}= or use RADIAL"
            )
        specs[name] = {"value": None, "optim": False}
    return specs


# Base config for polish_map / localize: no warm start, distortion, principal
# point, iteration caps, or last-stage extras.
_LOC_BASE = SolverConfig(
    clamp_max=(10.0, 3.0),
    huber_delta=0.5,
    max_pairs=None,
    warm_start=False,
    distortion=False,
    principal_point=False,
    max_coarse_iterations=None,
    max_total_iterations=None,
    fine_edges=None,
    fine_size=None,
    oriented=None,
    mutual_check=None,
    anneal=0,
    tangent=None,
)

# EPOLM's pair gate (EPO's constructor keeps them off for the Adam loop).
_GATE_DEFAULTS = {
    "viewgraph_two_way": "cross",
    "viewgraph_scale_tolerant": True,
    "viewgraph_trees": 10,
    "viewgraph_cheirality": True,
    "viewgraph_max_magnification": 2.0,
}

# The default edge_gate (EPO._apply_edge_gate): a scene whose median image has
# under 6000 valid Canny edges at the construction size is extracted again along
# the threshold ladder ("steps") while the median stays under the cut-off. With
# ``"fine_step": True``, a scene still short after the last step extracts at
# half those thresholds in the fine stage. Read-only.
EDGE_GATE = MappingProxyType(
    {
        "median_below": 6000,
        "low_threshold": 0.10,
        "high_threshold": 0.15,
        "steps": ((0.10, 0.15), (0.05, 0.10), (0.025, 0.05)),
    }
)

# EPOLM's default images_size (px): VGGT-Omega's native 512 (EPO-GD keeps
# 518). From a feed-forward dict (``from_ff``) the size of its images.
IMAGES_SIZE = 512

# Edge samples (rows x edges per image) one pass over the fine edges takes at
# most: past 4096 rows of 12288 edges, every image keeps fewer edges.
_FINE_SAMPLES = 4096 * 12288
_FINE_GREY_DEVICE_BUDGET = 1024**3
_FINE_GREY_HOST_BUDGET = 1024**3

# forward(feature_stage=...) settings (off by default; True = these): a last
# stage measured by dense features on the edges, after Pixel-Perfect SfM's
# featuremetric bundle adjustment (Lindenberger et al., ICCV 2021): VGG16
# conv1_2 maps at most 3200 px on the longest side, never above the images'
# own size and less when the scene's maps would exceed map_gb GiB, projected
# on 8 directions (lm_helpers.dense_features), Tukey biweight, pose + depth
# together with the calibration held, line search up to 4x the Gauss-Newton
# step. The robust cut shrinks over three passes, each at a quantile of its
# own start's residuals (75 %, 50 %, 50 %; graduated non-convexity: Blake &
# Zisserman, Visual Reconstruction, 1987; Yang et al., RA-L 2020), swapping the
# weakest rank-1 Canny edges for spatially balanced 2D feature-structure-tensor
# corners (lm_helpers.feature_corners) during the stage.
_PAIR_CUTOFF_DEFAULTS = MappingProxyType(
    {
        "alpha": 0.8,
        "gmin": 0.5,
        "gmax": 1.5,
        "n0": 200.0,
        "final_global": True,
    }
)
FEATURE_STAGE = MappingProxyType(
    {
        "max_edge": 3200,
        "channels": 8,
        "scale_q": (0.75, 0.5, 0.5),
        "chunk_rows": 32,
        "map_gb": 6,
        "s_max": 4.0,
        "max_iters": None,
        "keep": None,
        "intrinsics": False,
        "limit": None,
        "handoff": "fp16",
        "compact_gamma": 1.25,
        "pca_center": False,
        "pca_whiten": 0.0,
        "coarse_pass0": None,
        "levels": (),
        "pair_cutoff": None,
        "corners": FEATURE_CORNERS_DEFAULTS,
    }  # fmt: skip
)
# EPOLM._block_boost: boost the edge-poor cut camera of opposite-facing blocks.
BLOCK_BOOST = {"block": True}


# Process-wide Triton specialization warm-up caches: Triton compiles once per
# (device, constexpr flag tuple) in a process, not per EPOLM instance.
_TRITON_PRIMED: set = set()
_TANGENT_NORMALS_PRIMED: set = set()


def _exact_quantile(x, qs, bins=4096):
    """Exact deterministic linear-interpolated quantiles of 1-D tensor ``x``.

    Avoids ``torch.quantile``'s 2^24-element limit and ``torch.sort``'s large
    int64 index buffer by using a 2-pass exact int64 ``bincount`` histogram
    followed by exact per-bin selection (with recursive zoom if a bin still
    exceeds 2^20 elements). Computes the exact order statistics at the two
    surrounding ranks and linearly interpolates in float64, matching
    ``torch.quantile(..., interpolation="linear")`` to floating-point precision
    without RNG subsampling.
    """
    scalar = isinstance(qs, int | float)
    qs_list = [float(qs)] if scalar else [float(q) for q in qs]
    for q in qs_list:
        if not (0.0 <= q <= 1.0):
            raise ValueError(f"quantile must be in [0, 1], got {q}")
    x = x.reshape(-1)
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    n = x.numel()
    if n == 0:
        return float("nan") if scalar else [float("nan") for _ in qs_list]
    if n <= (1 << 20):
        qt = torch.tensor(qs_list, device=x.device, dtype=x.dtype)
        vals = torch.quantile(x, qt).tolist()
        return vals[0] if scalar else vals

    def _lerp(v0, v1, frac):
        if frac == 0.0 or v0 == v1:
            return v0
        if math.isinf(v0) and math.isinf(v1):
            return float("nan")
        if math.isinf(v0):
            return v0
        if math.isinf(v1):
            return v1
        return v0 + frac * (v1 - v0)

    def _select_rank(arr, k, depth=0):
        m = arr.numel()
        if m <= 65536:
            return float(torch.sort(arr).values[k].item())
        if m <= (1 << 20) or depth >= 4:
            if m <= (1 << 24):
                return float(torch.kthvalue(arr, k + 1).values.item())
            return float(torch.sort(arr).values[k].item())
        lo_t, hi_t = arr.aminmax()
        lo, hi = float(lo_t.item()), float(hi_t.item())
        span = hi - lo
        if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(span)):
            return float(torch.sort(arr).values[k].item())
        if span <= 0.0:
            return lo
        scale = (bins - 1) / span
        if not math.isfinite(scale) or scale <= 0.0 or scale > 1e30:
            return float(torch.sort(arr).values[k].item())
        b = ((arr - lo) * scale).clamp_(0.0, float(bins - 1)).to(torch.int32)
        counts = torch.bincount(b, minlength=bins)
        cdf = counts.cumsum(0).cpu()
        bi = min(int(torch.searchsorted(cdf, k, right=True).item()), bins - 1)
        prev = int(cdf[bi - 1].item()) if bi > 0 else 0
        sub = arr[b == bi]
        del b, counts
        return _select_rank(sub, k - prev, depth + 1)

    def _ranks_finite(arr, ranks):
        """Return ``{rank: float_value}`` for exact ranks in finite ``arr``."""
        m = arr.numel()
        if m == 0:
            return {}
        if m <= (1 << 20):
            xs = torch.sort(arr).values
            return {k: float(xs[k].item()) for k in ranks}
        lo_t, hi_t = arr.aminmax()
        lo, hi = float(lo_t.item()), float(hi_t.item())
        span = hi - lo
        if span <= 0.0:
            return dict.fromkeys(ranks, lo)
        scale = (bins - 1) / span if math.isfinite(span) else float("inf")
        if not math.isfinite(scale) or scale <= 0.0 or scale > 1e30:
            xs = torch.sort(arr).values
            return {k: float(xs[k].item()) for k in ranks}
        b = ((arr - lo) * scale).clamp_(0.0, float(bins - 1)).to(torch.int32)
        counts = torch.bincount(b, minlength=bins)
        cdf = counts.cumsum(0).cpu()
        by_bin = {}
        for k in ranks:
            bi = min(int(torch.searchsorted(cdf, k, right=True).item()), bins - 1)
            by_bin.setdefault(bi, []).append(k)
        res = {}
        for bi, ks in by_bin.items():
            prev = int(cdf[bi - 1].item()) if bi > 0 else 0
            sub = arr[b == bi]
            if sub.numel() <= 65536:
                xs = torch.sort(sub).values
                for k in ks:
                    res[k] = float(xs[k - prev].item())
                del xs
            else:
                for k in ks:
                    res[k] = _select_rank(sub, k - prev, 1)
            del sub
        return res

    lo_t, hi_t = x.aminmax()
    lo, hi = float(lo_t.item()), float(hi_t.item())
    if math.isnan(lo) or math.isnan(hi):
        return float("nan") if scalar else [float("nan") for _ in qs_list]

    needed = set()
    specs = []
    for q in qs_list:
        pos = q * (n - 1)
        k0 = int(pos)
        k1 = min(k0 + 1, n - 1)
        frac = pos - k0
        specs.append((k0, k1, frac))
        needed.add(k0)
        if k1 != k0 and frac != 0.0:
            needed.add(k1)

    if math.isinf(lo) or math.isinf(hi):
        n_neg = int((x == float("-inf")).sum().item()) if lo == float("-inf") else 0
        n_pos = int((x == float("inf")).sum().item()) if hi == float("inf") else 0
        fin_end = n - n_pos
        cache = {}
        fin_ranks = []
        for k in needed:
            if k < n_neg:
                cache[k] = float("-inf")
            elif k >= fin_end:
                cache[k] = float("inf")
            else:
                fin_ranks.append(k - n_neg)
        if fin_ranks:
            x_fin = x[torch.isfinite(x)]
            fin_vals = _ranks_finite(x_fin, fin_ranks)
            del x_fin
            for fk, fv in fin_vals.items():
                cache[fk + n_neg] = fv
    else:
        cache = _ranks_finite(x, needed)

    out = [
        cache[k0] if (k1 == k0 or frac == 0.0) else _lerp(cache[k0], cache[k1], frac)
        for k0, k1, frac in specs
    ]
    return out[0] if scalar else out


def _normalize_scale_q(raw):
    """Normalise ``feature_stage["scale_q"]`` to a non-empty list of quantiles
    in ``[0, 1]`` (supports scalar floats/ints as well as sequences).
    """
    if isinstance(raw, bool):
        raise ValueError(f"feature_stage['scale_q'] cannot be bool, got {raw!r}")
    if isinstance(raw, int | float):
        qs = [float(raw)]
    else:
        qs = [float(q) for q in raw]
    if not qs:
        raise ValueError("feature_stage['scale_q'] must be non-empty")
    for q in qs:
        if not (math.isfinite(q) and 0.0 <= q <= 1.0):
            raise ValueError(
                f"feature_stage['scale_q'] entries must be in [0, 1], got {q!r}"
            )
    return qs


def _parse_feature_levels(raw):
    """Validate ``feature_stage["levels"]``: increasing shares in ``(0, 1)``."""
    if raw is None or raw is False:
        return ()
    if isinstance(raw, bool):
        raise ValueError(f"feature_stage['levels'] cannot be bool, got {raw!r}")
    vals = tuple(float(v) for v in ((raw,) if isinstance(raw, int | float) else raw))
    if any(not 0 < v < 1 for v in vals) or sorted(set(vals)) != list(vals):
        raise ValueError(f"levels must increase in (0, 1), got {raw!r}")
    return vals


def _parse_pair_cutoff(raw):
    """Validate and normalise ``feature_stage["pair_cutoff"]``."""
    if raw is None or raw is False:
        return None
    if raw is True:
        cfg = dict(_PAIR_CUTOFF_DEFAULTS)
    elif isinstance(raw, Mapping):
        unknown = set(raw) - set(_PAIR_CUTOFF_DEFAULTS)
        if unknown:
            raise ValueError(
                f"unknown feature_stage['pair_cutoff'] keys: {sorted(unknown)}"
            )
        cfg = {**_PAIR_CUTOFF_DEFAULTS, **raw}
    else:
        raise ValueError(
            f"feature_stage['pair_cutoff'] must be None, bool, or mapping, got {raw!r}"
        )
    alpha = float(cfg["alpha"])
    gmin = float(cfg["gmin"])
    gmax = float(cfg["gmax"])
    n0 = float(cfg["n0"])
    final_global = bool(cfg["final_global"])
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"pair_cutoff['alpha'] must be in [0, 1], got {alpha!r}")
    if not (math.isfinite(gmin) and gmin > 0.0):
        raise ValueError(f"pair_cutoff['gmin'] must be positive finite, got {gmin!r}")
    if not (math.isfinite(gmax) and gmax >= gmin):
        raise ValueError(
            f"pair_cutoff['gmax'] must be finite and >= gmin ({gmin}), got {gmax!r}"
        )
    if not (math.isfinite(n0) and n0 >= 0.0):
        raise ValueError(f"pair_cutoff['n0'] must be finite and >= 0, got {n0!r}")
    if alpha == 0.0 or (gmin == 1.0 and gmax == 1.0):
        return None
    return {
        "alpha": alpha,
        "gmin": gmin,
        "gmax": gmax,
        "n0": n0,
        "final_global": final_global,
    }


def _row_quantiles(full_chunks, q, sub_chunk=256):
    """Exact per-row linear-interpolated ``q``-quantile and valid count across
    chunked ``(norms, valid)`` pairs, processed in bounded sub-chunks.
    """
    qs, ns = [], []
    qf = float(q)
    for nf_c, vf_c in full_chunks:
        M_c, P = nf_c.shape
        if M_c == 0:
            qs.append(torch.empty(0, device=nf_c.device, dtype=torch.float32))
            ns.append(torch.empty(0, device=nf_c.device, dtype=torch.int64))
            continue
        if P == 0:
            qs.append(
                torch.full(
                    (M_c,), float("nan"), device=nf_c.device, dtype=torch.float32
                )
            )
            ns.append(torch.zeros(M_c, device=nf_c.device, dtype=torch.int64))
            continue
        for s in range(0, M_c, sub_chunk):
            e = min(s + sub_chunk, M_c)
            n_s = nf_c[s:e].float()
            v_s = vf_c[s:e] & torch.isfinite(n_s)
            m_s = e - s
            cnt = v_s.sum(dim=1)
            s_vals = torch.where(v_s, n_s, float("inf")).sort(dim=1).values
            pos = (cnt.float() - 1.0).clamp(min=0.0) * qf
            lo = pos.floor().long().clamp(max=P - 1)
            hi = pos.ceil().long().clamp(max=P - 1)
            frac = pos - lo.float()
            ri = torch.arange(m_s, device=n_s.device)
            v_lo = s_vals[ri, lo]
            v_hi = s_vals[ri, hi]
            q_s = torch.where(cnt > 0, v_lo + frac * (v_hi - v_lo), float("nan"))
            qs.append(q_s)
            ns.append(cnt)
    if not qs:
        return torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.int64)
    return torch.cat(qs, dim=0), torch.cat(ns, dim=0)


def _feature_images(epo, size):
    """The feature stage's images (``(3, H, W)`` uint8, CPU, in image
    order) with longest side ``size`` (:meth:`EPOLM._feature_max_edge`,
    computed by the caller: this runs on the prefetch thread, which must not
    touch CUDA). A CPU loader.
    """
    names = sorted(epo.image_id_map, key=epo.image_id_map.get)
    loaded = load_and_preprocess_images(
        epo.image_path_list, epo.images_path, target_size=size,
        # at most one decoder per two logical CPUs, as the fine prefetch
        # (lm_helpers.edges): the optimisation's dispatch thread runs meanwhile
        max_workers=max(1, min(epo.max_workers, (os.cpu_count() or 2) // 2)),
        load_with_pad=epo.load_with_pad, dtype=torch.uint8, device="cpu",
    )  # fmt: skip
    return [loaded[n]["image"] for n in names]


def _pyr_stager(groups, dev):
    """Two-slot pinned staging buffer for the largest CPU batch in ``groups``."""
    if dev.type != "cuda":
        return None
    cpu = [(s, d, ix) for (s, d, sd, _), ix in groups.items() if sd.type == "cpu"]
    if not cpu:
        return None
    dt = cpu[0][1]
    el = max(
        min(len(ix), max(1, (256 << 20) // max(4 * math.prod(s), 1))) * math.prod(s)
        for s, d, ix in cpu
        if d == dt
    )
    return _PinnedStager(el, dt)


def _feature_pyramid(images, levels, device):
    """Build coarse ``images`` top-down in equal-shape batches on ``device``."""
    dev, ref_hw = torch.device(device), [im.shape[-2:] for im in images]
    src_devs = [im.device for im in images]
    kw = {"mode": "bicubic", "align_corners": False, "antialias": True}
    cur, out_map = images, {1.0: images}
    for li, f in enumerate(reversed(levels)):
        out, groups = [None] * len(images), {}
        for i, (im, (h, w)) in enumerate(zip(cur, ref_hw, strict=True)):
            hw = (max(8, round(h * f)), max(8, round(w * f)))
            groups.setdefault((im.shape, im.dtype, src_devs[i], hw), []).append(i)
        stager = _pyr_stager(groups, dev) if li == 0 else None
        for (shape, dtype, _, hw), idxs in groups.items():
            step = max(1, (256 << 20) // max(4 * math.prod(shape), 1))
            for j in range(0, len(idxs), step):
                sub = idxs[j : j + step]
                batch = [cur[i] for i in sub]
                if stager is not None:
                    x_dev = stager.stack_to_device(batch, dev)
                else:
                    x_dev = torch.stack(batch).to(dev)
                y = F.interpolate(x_dev.float(), hw, **kw)
                del x_dev
                y = y.clamp(0, 255).round() if dtype == torch.uint8 else y.clamp(0, 1)
                y = y.to(device=dev, dtype=dtype)
                for k, i in enumerate(sub):
                    out[i] = y[k]
        cur = out_map[f] = out
    return out_map


def _balanced_draw(pairs, n_images, k, gen, weights=None, protect=None):
    """Indices of ``k`` of ``pairs`` (``(M, 2)`` image indices), in their order.

    Pairs are dropped one at a time, always one whose two images have the
    most pairs left (largest smaller degree, then larger degree), then the
    lowest ``weights`` (``(M,)``, the pairs' cost weights: a down-weighted
    pair goes before a full one), ties broken by a seeded random order. A
    pair touching an image with few pairs is only dropped once every richer
    image is down to that count, so poorly covered images, and a lens with
    few images, keep their pairs. Equal weights draw as no weights. Pairs
    marked by ``protect`` (``(M,)`` bool) are kept over unprotected ones
    (still counted in the degrees) and are only trimmed if more than ``k``
    pairs are protected.

    Run in epochs: the top degree class ``(a, b)`` (the pair's smaller and
    larger degree) only falls, and no pair joins it while it holds (an image
    of degree ``b > a`` has no live pair to one above ``a``, or the class
    would be higher), so an epoch drops the class's pairs in ``(weight,
    tie)`` order, skipping those with an image that already lost a pair in
    it (that image left the class): the one-at-a-time drops, ~10x faster.
    """
    m = pairs.shape[0]
    tie = torch.randperm(m, generator=gen)
    order = torch.argsort(tie)
    if weights is not None:
        order = order[torch.sort(weights[order], stable=True).indices]
    i, j = pairs[order, 0], pairs[order, 1]  # (weight, tie) order from here
    il, jl = i.tolist(), j.tolist()
    prot = None if protect is None else protect[order].bool()
    unprot = m - int(prot.sum()) if prot is not None else m
    deg = torch.bincount(i, minlength=n_images) + torch.bincount(j, minlength=n_images)
    base = int(deg.max()) + 1 if m else 1
    alive, n = torch.ones(m, dtype=torch.bool), m
    while n > k:
        di, dj = deg[i], deg[j]
        cls = torch.minimum(di, dj) * base + torch.maximum(di, dj)
        cls[~alive] = -1
        if prot is not None and unprot > 0:
            cls[prot] = -1
        used, gone = set(), []
        for q in (cls == cls.max()).nonzero().squeeze(1).tolist():
            if il[q] in used or jl[q] in used:
                continue
            used.update((il[q], jl[q]))
            gone.append(q)
            n -= 1
            if n == k:
                break
        if prot is not None and unprot > 0:
            unprot -= len(gone)
        gone = torch.tensor(gone, dtype=torch.long)
        alive[gone] = False
        deg -= torch.bincount(i[gone], minlength=n_images)
        deg -= torch.bincount(j[gone], minlength=n_images)
    return torch.sort(order[alive]).values


def _set_pair_weights(W, entries):
    """``W[a, b] = W[b, a] = w`` for each ``((a, b), w)`` of ``entries``, the
    later entries winning, as one write: one per element is a blocking
    host-to-device copy each.
    """
    cells = {}
    for (a, b), w in entries:
        cells[a, b] = cells[b, a] = w
    if cells:
        ab = torch.tensor(list(cells), device=W.device)
        W[ab[:, 0], ab[:, 1]] = torch.tensor(
            list(cells.values()), device=W.device, dtype=W.dtype
        )


def _drop_small_components(before, new, thin):
    """``new`` and ``thin`` without the pairs that end in a connected component
    of fewer than 3 images of ``before + new + thin`` (EPO drops such
    components at construction: two images alone fix nothing).
    """
    size = component_sizes([*before, *new, *thin])
    return [p for p in new if size[p[0]] >= 3], [p for p in thin if size[p[0]] >= 3]


def _top_neighbors(pairs, counts, k):
    """Keep, per query, the ``k`` map pairs with the most projected edges."""
    by_query = {}
    for pair in pairs:
        by_query.setdefault(pair[1], []).append(pair)
    ranked = (sorted(p, key=counts.get, reverse=True) for p in by_query.values())
    return [pair for q_pairs in ranked for pair in q_pairs[:k]]


def _warn_orphans(per_query, counts, map_names, gates):
    """Warn about the queries :meth:`EPOLM.add_queries` left without a pair.

    ``counts`` is the raw projected-edge count: the geometry gates can reject
    every pair of a query whose best count is far above ``min_points``, so
    the warning lists the gates instead of blaming the count.
    """
    empty = [q for q, n in per_query.items() if n == 0]
    if not empty:
        return
    best = max([counts[(m, q)] for m in map_names for q in empty], default=0)
    gate_str = ", ".join(f"{k}={v}" for k, v in gates.items())
    logger.warning(
        f"{len(empty)}/{len(per_query)} queries have no map pair "
        f"(best projected-edge count {best}; gates: {gate_str}): {empty[:5]}"
    )


def _retract_torch(params, d_cam, d_depth, scale, n_img, n_cam, d_own=None):
    """``EPOLM._retract`` in plain torch (the arguments of ``retract_triton``)."""
    dc = (scale * d_cam).to(d_depth.dtype)
    dpose = dc[: 6 * n_img].reshape(n_img, 6)
    dq = rotvec_to_quat(dpose[:, :3])
    q = quat_mul(dq, params["q"])
    q = q / q.norm(dim=-1, keepdim=True)
    Rd = quat_to_rotmat(dq)
    t = (Rd @ params["t"][..., None])[..., 0] + dpose[:, 3:]
    # A frozen image gets an exactly zero step; keep its pose bit-identical
    # instead of letting the re-normalisation drift it.
    moved = dpose.abs().amax(dim=1, keepdim=True) > 0
    q = torch.where(moved, q, params["q"])
    t = torch.where(moved, t, params["t"])
    C, o = n_cam, 6 * n_img
    new = {"q": q, "t": t, "alpha": params["alpha"] + dc[o : o + C]}
    if "k1" in params:
        new["k1"] = params["k1"] + dc[o + C : o + 2 * C]
    if "k2" in params:
        new["k2"] = params["k2"] + dc[o + 2 * C : o + 3 * C]
    if "c" in params:
        new["c"] = params["c"] + torch.stack(
            [dc[o + 3 * C : o + 4 * C], dc[o + 4 * C : o + 5 * C]], 1
        )
    step = scale * d_depth
    if d_own is not None:
        if torch.is_tensor(scale):
            step = torch.where(scale > 1.0, step + (1.0 - scale) * d_own, step)
        elif scale > 1.0:
            step = step + (1.0 - scale) * d_own
    new["a"] = params["a"] + step
    return new


def _join_prefetch_on_exit(forward):
    """Join input workers that the fine or feature stage did not consume."""

    @wraps(forward)
    def run(self, *args, **kwargs):
        try:
            return forward(self, *args, **kwargs)
        finally:
            workers = (
                getattr(self, "_prefetch", None),
                getattr(self, "_fprefetch", None),
            )
            self._prefetch = self._fprefetch = None
            self._vis = self._vis_pw = self._last_h = self._feature_swapped = None
            for worker in workers:
                if isinstance(worker, InputPrefetch):
                    worker.join()

    return run


def _default_use_amp(device):
    """Whether EPO's selected device supports BF16 autocast."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    # EPO.fix_seed selects cuda:0 when the requested device has no index.
    with torch.cuda.device(device.index or 0):
        return torch.cuda.is_bf16_supported()


class EPOLM(EPO):
    """EPO with a Levenberg-Marquardt solver instead of Adam.

    Same constructor as :class:`EPO`, but with the pair gate EPO-LM was tuned
    with on by default (``viewgraph_two_way="cross"``,
    ``viewgraph_scale_tolerant=True``, ``viewgraph_trees=10``,
    ``viewgraph_cheirality=True``, ``viewgraph_max_magnification=2.0``;
    EPO's defaults keep them off), plus
    ``warm_start_steps``: the first
    :meth:`forward` runs that many steps of EPO's own Adam + MLP loop before
    LM (0 disables it; see :meth:`_gd_warm_start`). The trainable set of that
    loop is EPO's default, whatever the ``grad_*`` / MLP arguments say, but
    pinhole (LM self-calibrates its own ``k1``), and its schedules span
    ``warm_start_steps``, not ``max_num_iterations``.
    After construction the MLP runs only during the warm start.

    EPOLM defaults to ``backend="triton"`` and ``fuse_reduction=True``,
    matching the scripts. Kernel dispatch uses torch for non-CUDA tensors,
    without Triton, or with ``EPO_KERNELS=torch``. The fused loss reduction
    applies on the Triton path. When ``use_amp`` is omitted, the pose MLP
    defaults to BF16 autocast on CUDA devices that support it and FP32
    elsewhere.

    ``canonical_frame`` (default True) moves the input poses rigidly so that
    the reference view (``anchor_image``, the input pose closest to identity)
    sits at exactly ``[I|0]`` before anything runs: the GD warm start's MLP
    reads absolute poses, so otherwise the result depends on the 3DFM's
    arbitrary world frame at rounding level (ETH3D lounge: 42-84 AUC@1 over
    rigid re-framings of one input). The export re-centres on the same view,
    so input and output share a frame.

    The intrinsics ``f``, ``cx``, ``cy``, ``k1``, ``k2`` are set one by one,
    each as ``{"value": v, "optim": bool}`` (``None``: both defaults):

    * ``value``: the start value, in COLMAP's convention at the original
      image resolution (``f``, ``cx``, ``cy`` in px, pixel centres at
      ``+0.5``; ``k1``, ``k2`` on normalised coordinates, as COLMAP's
      ``RADIAL``). A number applies to every camera, a ``{camera: number}``
      dict to the cameras it names (EPO's camera ids, e.g. the image folder
      with ``single_camera_per_folder``). ``None`` (default) starts ``f``
      from the 3DFM, ``cx``, ``cy`` from the image centre and ``k1``, ``k2``
      from 0.
    * ``optim``: ``True`` (default) refines it from that value, ``False``
      holds it fixed (a fixed ``f`` also stays fixed in the warm start).

    The defaults learn all five, the principal point under
    :class:`SolverConfig`'s ``principal_point_sigma`` prior (the benchmarks
    assume no calibration). Giving a value is for real cameras with a known
    calibration.

    ``camera_model`` is COLMAP's model refined and exported: ``"RADIAL"``
    (default; ``f, cx, cy, k1, k2``), ``"SIMPLE_RADIAL"`` (``k2`` held at 0)
    or ``"SIMPLE_PINHOLE"`` (``k1``, ``k2`` held at 0); a term the model
    lacks cannot be given. A calibrated camera is ``f={"value": 1432.0,
    "optim": False}`` and so on. Depth is corrected per edge pixel. Call the
    instance to optimize (optionally with a :class:`SolverConfig`), then use
    the inherited ``to_colmap`` / ``compute_auc`` as usual.

    ``magnified_attach="rows"`` (default; ``None`` disables it): when
    verified cross-camera pairs exceed ``viewgraph_max_magnification``
    (up to 32x, in ``>= 3``-image connected components), they are kept from
    the coarse stage on as bidirectional scale-matched rows — coarse to
    pooled magnified target at a resolution-safe pyramid level ``k``
    (:meth:`_build_level_dts`, with exact ``2^-k`` target principal-point
    Jacobians) and magnified to coarse target at level ``0`` — plus
    matched-scale feature maps in :meth:`_feature_stage`. Single-camera and
    scale-compatible scenes (no pairs exceeding the limit) run unchanged.

    ``edge_gate`` (default :data:`EDGE_GATE`; ``None`` disables it): the
    scene-level edge-starvation gate of :meth:`EPO._apply_edge_gate`, Canny
    only. Edge-poor scenes (few valid edges per image) gain from lower Canny
    thresholds, edge-rich ones lose a little; the scene's median count picks
    the thresholds once, for both stages and the fallback's second run. With
    ``"fine_step": True``, if the triggered gate still leaves the median under
    ``median_below``, the fine stage takes one more step at half the last
    step's thresholds (unless ``fine_edges`` sets thresholds itself), recorded
    in ``edge_gate_info``.

    ``viewgraph_trees`` (default 10): the fewer pairs link two images, the
    fewer inliers their pair needs (:func:`helpers.reprojection.pair_weights`):
    a pair of the ``m``-th best of this many spanning trees counts fully from
    ``min_points * m / viewgraph_trees`` round-trip inliers on, a pair that no
    tree takes from ``min_points`` on. The warm start takes the pairs that
    count fully, the solver all of them by weight, counted again at the refined
    cameras on mapping runs (:meth:`retest_pairs`).
    """

    # The construction's decode also resizes every image to forward()'s
    # default fine_size: the fine stage's prefetch reuses those pixels
    # (lm_helpers.edges.prefetch_inputs) instead of decoding every file again.
    _decode_also = (FINE_SIZE,)

    def __init__(
        self,
        *args,
        warm_start_steps=100,
        camera_model="RADIAL",
        f=None,
        cx=None,
        cy=None,
        k1=None,
        k2=None,
        magnified_attach="rows",
        canonical_frame=True,
        edge_boost=BLOCK_BOOST,
        _fine_thresholds=None,
        **kwargs,
    ):
        if magnified_attach not in (None, "rows"):
            raise ValueError(
                f"magnified_attach: None or 'rows', got {magnified_attach!r}"
            )
        # The constructor arguments minus the inputs: lm_helpers.fallback
        # builds the second run's instance from them.
        ctor = dict(
            kwargs, warm_start_steps=warm_start_steps, camera_model=camera_model,
            f=f, cx=cx, cy=cy, k1=k1, k2=k2, magnified_attach=magnified_attach,
            canonical_frame=canonical_frame, edge_boost=edge_boost,
        )  # fmt: skip
        # Read by EPO._extract_edges / _compute_viewgraph during EPO.__init__
        # (no nn.Module state yet).
        object.__setattr__(self, "edge_boost", dict(edge_boost) if edge_boost else None)
        object.__setattr__(self, "_magnified_attach", magnified_attach)
        for key in (
            "reconstruction_path",
            "images_path",
            "depths_path",
            "_ff_data",
            "_preloaded",
        ):
            ctor.pop(key, None)
        warm = warm_start_steps > 0
        # The warm start trains what EPO trains by default; LM needs no grads.
        kwargs.update(use_mlp_pose_refinement=warm, grad_R=False, grad_t=False)
        kwargs.update(grad_t_offset=warm, grad_k=warm, grad_z=warm)
        # LM self-calibrates its own radial terms (``lm_params``) in its own
        # ``camera_model``: the camera module, and so the warm start, stay
        # pinhole.
        kwargs.update(camera_model="SIMPLE_PINHOLE")
        if warm:
            kwargs["max_num_iterations"] = warm_start_steps
        for key, value in _GATE_DEFAULTS.items():
            kwargs.setdefault(key, value)
        kwargs.setdefault("backend", "triton")
        kwargs.setdefault("fuse_reduction", True)
        if "use_amp" not in kwargs:
            kwargs["use_amp"] = _default_use_amp(kwargs.get("device", "cuda"))
        kwargs.setdefault("edge_gate", dict(EDGE_GATE))
        ff = kwargs.get("_ff_data")
        size = max(next(iter(ff.values()))["image"].shape[-2:]) if ff else IMAGES_SIZE
        kwargs.setdefault("images_size", int(size))
        super().__init__(*args, **kwargs)
        if edge_boost and "block" in edge_boost:
            self._block_boost(edge_boost)
        self._fine_thresholds = (
            None if _fine_thresholds is None else tuple(_fine_thresholds)
        )
        if self.edge_gate_info is not None:
            # The scene's decision holds for lm_helpers.fallback's rebuild too.
            ctor["edge_gate"] = None
            if self.edge_gate_info["triggered"]:
                low = {
                    k: self.detector_params[k]
                    for k in ("low_threshold", "high_threshold")
                }
                ctor["detector_params"] = {**(ctor.get("detector_params") or {}), **low}
        fine_th = self._fine_gate_thresholds()
        if fine_th is not None:
            ctor["_fine_thresholds"] = fine_th
        self._ctor = ctor
        if canonical_frame:
            self._canonical_frame()
        self._depth_field = None  # forward's depth_field (read by _run_stage)
        # Before anything moves the cameras: the trigger sees the poses and
        # intrinsics the magnification limit saw.
        self._mag = (
            self._magnified_lenses(magnified_attach) if magnified_attach else None
        )
        self._lvl_dt, self._keep_rows, self._frozen_pp_cams = None, False, ()
        # The construction lists pairs of weight 1 only.
        self._pair_w = None
        # Their inliers; the pairs of a ``viewgraph_path`` file count as strong.
        counts = getattr(self, "valid_points_per_pair", None)
        counts = counts or dict.fromkeys(self.viewgraph, self.min_points)
        self._pair_counts = {tuple(sorted(p)): c for p, c in counts.items()}
        self._warm_pending = warm
        self.poses.use_mlp = False  # on only inside _gd_warm_start
        self.poses.update_all_matrices()
        self._init_lm_state()
        specs = {"f": f, "cx": cx, "cy": cy, "k1": k1, "k2": k2}
        self.lm_camera_model = camera_model
        self._set_intrinsics(_camera_model_specs(camera_model, specs))
        self._park_inputs()

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    def _init_lm_state(self):
        """Read the initial parameters and build the row/global index maps."""
        N = self.num_images
        C = self.intrinsics.k_params.shape[0]
        P = self.poses.get_all_matrices().detach()
        n_edges = self.sampled_depth.depth.shape[1]
        self.lm_params = {
            "q": rotmat_to_quat(P[:, :3, :3]),
            "t": P[:, :3, 3].clone(),
            "alpha": self.intrinsics.params.detach().reshape(-1).clone(),
            "k1": torch.zeros(C, device=self.device, dtype=self.dtype),
            "c": self.intrinsics.k_params[:, 1:3].clone(),
            "a": torch.zeros(N, n_edges, device=self.device, dtype=self.dtype),
        }
        self._n_pose = 6 * N
        self._n_cam = C
        # poses | alpha | k1 | k2 | cx | cy (one block of C each)
        self.n_cam_params = 6 * N + N_INTR * C
        self.n_params = self.n_cam_params
        if not self.sampled_depth.per_pixel:
            self.sampled_depth = make_depth_module(self, True, grad=False)
        self.lm_distortion = False
        self.intr_optim = dict.fromkeys(_INTRINSICS, True)
        self._intr_act = dict.fromkeys(_INTRINSICS, False)
        self._hold_intr = False  # the intrinsics are held (_coarse_start)
        self._scaled_floor, self._floor_scale = False, None  # _set_floor_scale
        self._fixed_poses = False  # forward's fixed_poses
        self._lm_ext = False  # extended row layout (k2 / principal point move)
        self._smooth_Q = None  # basis of the smooth pose step, when one is on
        self._prior_on, self._prior_ref, self._prior_sigma = False, None, None
        self.lm_log = []
        self.last_stage_info = {}  # forward's fine_edges / mutual_check record
        self._lm_warm = False
        self._on_primed = False  # _oriented_setup's kernel warm-up ran
        self._jac_graphs, self._solve_graph = {}, {}  # _jacobian, _solve
        self.set_fixed_images(None)
        self.set_pairs(None)

    def _set_intrinsics(self, specs):
        """Start values and ``optim`` flags of the intrinsics (class docstring).

        The principal point starts from the image centre, ``((W - 1) / 2,
        (H - 1) / 2)`` in EPO's pixels, unless given.
        """
        given = {}
        for name in _INTRINSICS:
            value, self.intr_optim[name] = _parse_intrinsic(name, specs[name])
            given[name] = self._per_camera(name, value)
        K = self.intrinsics.k_params
        sx, sy, w, h = self._camera_geometry()
        for c, v in given["f"].items():
            K[c, 0] = v * sx[c]
            self.intrinsics.params.data[c, 0] = 0.0
        crop = self._camera_crop_geometry()
        if crop is None:
            K[:, 1], K[:, 2] = (w - 1) / 2, (h - 1) / 2
            for c, v in given["cx"].items():
                K[c, 1] = v * sx[c] - 0.5  # COLMAP -> EPO pixel centres
            for c, v in given["cy"].items():
                K[c, 2] = v * sy[c] - 0.5
        else:
            ox, oy, new_w, new_h = crop
            K[:, 1], K[:, 2] = (new_w - 1) / 2 - ox, (new_h - 1) / 2 - oy
            for c, v in given["cx"].items():
                K[c, 1] = v * sx[c] - ox[c] - 0.5
            for c, v in given["cy"].items():
                K[c, 2] = v * sy[c] - oy[c] - 0.5
        self.intrinsics.update_all_matrices()
        p = self.lm_params
        p["alpha"] = self.intrinsics.params.detach().reshape(-1).clone()
        p["c"] = K[:, 1:3].clone()
        # Without k1/k2 the kernels compile the pinhole / one-term path (no
        # "k1"/"k2" key), keeping SIMPLE_PINHOLE bit-identical to upstream.
        p.pop("k1", None)
        p.pop("k2", None)
        has_k2 = self.intr_optim["k2"] or any(v != 0 for v in given["k2"].values())
        has_k1 = (
            has_k2 or self.intr_optim["k1"] or any(v != 0 for v in given["k1"].values())
        )
        if has_k1:
            p["k1"] = torch.zeros_like(p["alpha"])
            for c, v in given["k1"].items():
                p["k1"][c] = v
        if has_k2:
            p["k2"] = torch.zeros_like(p["alpha"])
            for c, v in given["k2"].items():
                p["k2"][c] = v
        if not self.intr_optim["f"]:
            self.grad_k = False  # the warm start keeps the given focal too

    def _per_camera(self, name, value):
        """``{camera index: value}`` from a number, a ``{camera: number}`` or ``None``."""
        if value is None:
            return {}
        if not isinstance(value, dict):
            return dict.fromkeys(range(self._n_cam), float(value))
        idx = self.intrinsics.image_to_tensor_idx
        unknown = set(value) - set(idx)
        if unknown:
            raise ValueError(
                f"{name}: unknown cameras {sorted(unknown)}; known: {sorted(idx)}"
            )
        return {idx[k]: float(v) for k, v in value.items() if v is not None}

    def _camera_geometry(self):
        """Per camera ``(sx, sy, W, H)``: EPO px per original px and EPO's
        image size (medians over the camera's images, as the export).
        """
        cam = dict(self.images_cams_ids.tolist())
        hw = self.images_hw.params.tolist()
        acc = {}
        for name, i in self.image_id_map.items():
            d = self.images[name]
            s = float(d.get("scale", 1.0))
            ax = d.get("axis_scale", (s, s))
            acc.setdefault(cam[i], []).append(
                (float(ax[0]), float(ax[1]), hw[i][1], hw[i][0])
            )
        out = torch.zeros(self._n_cam, 4, dtype=torch.float64)
        for c, v in acc.items():
            # quantile, not median: np.median's mean of the two middle values
            out[c] = torch.tensor(v, dtype=torch.float64).quantile(0.5, dim=0)
        return out.to(self.intrinsics.k_params.dtype).unbind(1)

    def _camera_crop_geometry(self):
        """Per camera ``(ox, oy, new_w, new_h)`` for cropped ``from_ff`` inputs.

        Returns ``None`` when no image was cropped after resize (so uncropped
        paths keep the exact existing arithmetic).
        """
        cropped = any(
            "crop_offset" in d
            or ("resize_hw" in d and tuple(d["resize_hw"]) != tuple(d["hw"]))
            for d in self.images.values()
        )
        if not cropped:
            return None
        cam = dict(self.images_cams_ids.tolist())
        hw = self.images_hw.params.tolist()
        acc = {}
        for name, i in self.image_id_map.items():
            d = self.images[name]
            ox, oy = d.get("crop_offset", (0, 0))
            new_h, new_w = d.get("resize_hw", (hw[i][0], hw[i][1]))
            acc.setdefault(cam[i], []).append(
                (float(ox), float(oy), float(new_w), float(new_h))
            )
        out = torch.zeros(self._n_cam, 4, dtype=torch.float64)
        for c, v in acc.items():
            out[c] = torch.tensor(v, dtype=torch.float64).quantile(0.5, dim=0)
        return out.to(self.intrinsics.k_params.dtype).unbind(1)

    def set_fixed_images(self, images, dropped=None, query_depth=True):
        """Assign the map / query roles used by a localization run.

        Localization setting: the reconstruction holds a map that must not
        move plus one or more query images whose pose is a coarse
        feed-forward prediction. Freezing the map means (i) its poses and
        depth corrections leave the system, (ii) a camera's focal scale is
        frozen as soon as any fixed image uses it, since the map's geometry
        would otherwise change under it, (iii) map-to-map viewgraph pairs
        are dropped, as they cannot constrain anything, and (iv) the gauge
        needs no extra constraint, because the map already fixes it.

        Args:
            images: image names, image indices, or an ``(N,)`` bool mask of
                the map images; ``None`` frees all of them (the usual
                joint-refinement mode).
            dropped: images removed from the viewgraph entirely, as if they
                were not part of the scene. They are frozen as well. Used to
                build a map from a subset of the images while holding the
                rest out.
            query_depth: whether the free images may act as the source of a
                residual. ``False`` models a query that carries only a
                coarse pose and an RGB image: every residual is then a map
                edge reprojected into the query, sampled in the query's own
                distance field, and the query's depth is never read.
        """
        fixed = self._image_mask(images)
        self.dropped_mask = self._image_mask(dropped)
        fixed = fixed | self.dropped_mask
        if bool(fixed.all()):
            raise ValueError("every image is fixed: nothing left to optimize")
        self.fixed_mask = fixed
        self.free_mask = ~fixed
        self.query_depth = query_depth

    def _image_mask(self, images) -> torch.Tensor:
        """``(N,)`` bool mask from names, indices, a mask or ``None``.

        Every public method takes images in any of these forms; this is the
        one place that turns them into tensor indices.
        """
        mask = torch.zeros(self.num_images, dtype=torch.bool, device=self.device)
        if images is None:
            return mask
        if torch.is_tensor(images) and images.dtype == torch.bool:
            return images.to(self.device)
        idx = [self.image_id_map[i] if isinstance(i, str) else int(i) for i in images]
        if idx:
            mask[torch.tensor(idx, device=self.device)] = True
        return mask

    @torch.no_grad()
    def add_queries(
        self,
        images,
        min_points=None,
        min_frac=0.2,
        max_view_angle=45.0,
        max_baseline_ratio=0.8,
        max_neighbors=None,
        border=10,
        dt_max=None,
    ):
        """Pair query images with the map without reading the queries' depth.

        Why: EPO's viewgraph filter checks reprojection both ways, so it reads
        *both* images' depth and cannot admit a query that has only a coarse
        pose and an RGB frame. Here the map's edges are lifted with the map's
        depth and projected into the query, as the localization residual
        does, and a pair is kept when enough of them land inside the query
        and the two cameras pass the geometric gates. The edge count alone
        separates good pairs poorly (0.20-0.62 precision against the two-way
        filter); with the angle and baseline gates it reaches ~0.8.

        Every image that is not a query counts as map. Existing pairs that
        touch a query are replaced, so a second call gives the same result.
        This only rewrites the viewgraph; :meth:`set_fixed_images` (or
        ``forward(fixed_images=...)``) freezes the map.

        Args:
            images: query image names, indices or an ``(N,)`` bool mask.
            min_points: projected map edges needed to keep a pair (default:
                the constructor's ``min_points``).
            min_frac: the same test as a fraction of the map image's edges,
                which transfers across scenes where a count does not.
            max_view_angle: maximum angle between the two optical axes, deg.
            max_baseline_ratio: maximum distance between the two camera
                centres, in units of the map image's median depth.
            max_neighbors: keep only the map images most of whose edges land
                in the query. ``None`` keeps all: capping at 20 cost 0.8
                AUC@5, as the top counts are near-duplicate views.
            border: margin of the query frame a point must stay inside of.
            dt_max: if set, a projected map edge only counts within
                ``dt_max`` px of a query edge (uses the query's distance
                field, which needs no depth).

        Returns:
            ``{query_name: number of map pairs}``.

        Raises:
            ValueError: If no query is given, or every image is a query.
        """
        qmask = self._image_mask(images)
        if not bool(qmask.any()):
            raise ValueError("add_queries needs at least one query image")
        if bool(qmask.all()):
            raise ValueError("every image is a query: no map to pair against")

        names = list(self.image_id_map.keys())
        queries = [n for n in names if qmask[self.image_id_map[n]]]
        map_names = [n for n in names if not qmask[self.image_id_map[n]]]

        gates = {
            "min_points": self.min_points if min_points is None else min_points,
            "min_frac": min_frac, "max_view_angle": max_view_angle,
            "max_baseline_ratio": max_baseline_ratio,
        }  # fmt: skip
        # Map edges are the source: they own the depth the lift needs.
        candidates = [(m, q) for m in map_names for q in queries]
        kept, counts = filter_pairs_by_forward_projection(
            candidates, images=self.images, intrinsics=self.intrinsics,
            poses=self.poses, points_xy=self.edges_padded.params,
            points_mask=self.pad_masks.params, border=border,
            dt_fields=self.dt_fields.params if dt_max is not None else None,
            dt_max=dt_max, device=self.device, verbose=self.verbose, **gates,
        )  # fmt: skip
        if max_neighbors is not None:
            kept = _top_neighbors(kept, counts, max_neighbors)

        query_set = set(queries)
        viewgraph = [p for p in self.viewgraph if not query_set & set(p)]
        if getattr(self, "bridge_pairs", None):
            self.bridge_pairs = {p for p in self.bridge_pairs if not query_set & set(p)}
        self._set_viewgraph(viewgraph + kept)
        # The new pairs count fully, whatever a re-test found for the old ones.
        self._pair_counts = {
            p: c for p, c in self._pair_counts.items() if not query_set & set(p)
        } | {tuple(sorted(p)): self.min_points for p in kept}
        if self._pair_w is not None:
            self._pair_w[qmask] = self._pair_w[:, qmask] = 1

        per_query = {q: sum(1 for _, t in kept if t == q) for q in queries}
        _warn_orphans(per_query, counts, map_names, gates)
        logger.info(
            f"add_queries: {len(kept):,} pairs over {len(queries)} queries "
            f"({len(candidates):,} candidates)"
        )
        return per_query

    @torch.no_grad()
    def reanchor_queries(self, images, raw, k=3, max_view_angle=60.0):
        """Move the queries' coarse poses into the frame of the refined map.

        A query's coarse pose comes from the same feed-forward run as the raw
        map, so its pose *relative to nearby map cameras* is locally accurate,
        but refining the map moves those cameras: nothing pins EPO's gauge
        (0.5-10 deg and 0.93-1.46x scale on ETH3D). Each query keeps its raw
        pose relative to its ``k`` nearest map cameras (camera-centre
        distance, among those viewing within ``max_view_angle`` of it) and
        is chained onto their current poses; the ``k`` predictions are
        averaged. Relative translations follow the map's raw-to-current scale.

        Args:
            images: query image names, indices or an ``(N,)`` bool mask.
            raw: ``{"q": (N, 4), "t": (N, 3)}`` poses of every image from the
                same feed-forward run (map and queries).
            k: map cameras each query is chained onto.
            max_view_angle: maximum angle between the optical axes of a query
                and a neighbour, degrees (nearer cameras otherwise).
        """
        qmask = self._image_mask(images)
        R0, t0 = quat_to_rotmat(raw["q"]), raw["t"]
        R1, t1 = quat_to_rotmat(self.lm_params["q"]), self.lm_params["t"]
        C0 = -(R0.transpose(1, 2) @ t0[..., None])[..., 0]
        C1 = -(R1.transpose(1, 2) @ t1[..., None])[..., 0]
        qi, m = qmask.nonzero()[:, 0], (~qmask).nonzero()[:, 0]
        s = (C1[m] - C1[m].mean(0)).norm() / (C0[m] - C0[m].mean(0)).norm()
        # Nearest map cameras, those looking too far away ranked last.
        d = torch.cdist(C0[qi], C0[m])
        far = R0[qi, 2] @ R0[m, 2].T < math.cos(math.radians(max_view_angle))
        nb = m[torch.argsort(d + far * 2 * d.max(), dim=1)[:, :k]]  # (Q, k)
        # One prediction per neighbour: raw relative pose, neighbour's pose now.
        Rq = R0[qi, None] @ R0[nb].transpose(-1, -2) @ R1[nb]
        offset = R0[nb] @ (C0[qi, None] - C0[nb])[..., None]  # in each neighbour
        Cq = C1[nb] + s * (R1[nb].transpose(-1, -2) @ offset)[..., 0]
        q = rotmat_to_quat(Rq)
        q = q * torch.sign((q * q[:, :1]).sum(-1, keepdim=True))  # one hemisphere
        q = q.mean(1) / q.mean(1).norm(dim=-1, keepdim=True)
        self.lm_params["q"][qi] = q.to(self.lm_params["q"].dtype)
        t = -(quat_to_rotmat(q) @ Cq.mean(1)[..., None])[..., 0]
        self.lm_params["t"][qi] = t.to(self.lm_params["t"].dtype)
        self._write_back(self.lm_params)

    def polish_map(
        self,
        held_out=None,
        clamp_max=(3.0,),
        huber_delta=0.5,
        schedule="pose",
        config=None,
        **forward_kw,
    ):
        """Tighten a converged map with one LM pass before localizing against it.

        Why: EPO's Adam loop stops with the map in the right basin but short
        of the last pixel. One tight stage (3 px clamp, 0.5 px Huber) over the
        map images and all their pairs closes part of it: +0.2 AUC@5 for the
        queries over 440 held-out splits, no dataset worse. Only the cameras
        move by default; moving the depth too (``schedule="pose_then_depth"``)
        gains 0.8 on average but costs ScanNet++ 0.5. Run it once per map.

        Args:
            held_out: images that are not part of the map (e.g. queries
                already loaded into this object); they are dropped.
            clamp_max: residual clamp stages in px.
            huber_delta: Huber threshold in px.
            schedule: ``"pose"`` (cameras only) or ``"pose_then_depth"``.
            config: optional :class:`SolverConfig`, mapping override, or TOML path.
            **forward_kw: runtime keyword arguments of :meth:`forward`.

        Returns:
            The final cost.
        """
        base = _LOC_BASE.replace(
            clamp_max=clamp_max, huber_delta=huber_delta, schedule=schedule
        )
        if config is None:
            cfg = base
        elif isinstance(config, Mapping) and "preset" not in config:
            cfg = base.replace(**config)
        else:
            cfg = resolve_config(config)
        return self(cfg, dropped_images=held_out, **forward_kw)

    def _block_boost(self, boost):
        """``edge_boost={"block": True}`` (the default, ``BLOCK_BOOST``): in a
        scene with groups of images that only pairs of opposite viewing
        directions link (optical axes more than 90 degrees apart at the
        start), the camera with the fewest construction edges among those of
        these pairs gets its edges again at Canny thresholds x ``factor``
        without hysteresis by default
        (``EPO._boost_edges``, keeping disconnected weak NMS pixels above
        ``low_threshold * factor``, binarised to ``{0, 1}``); every other image
        is re-extracted as it was (``reextract_edges``, so the result is the
        construction's with that one image boosted).

        Why (ETH3D lounge): the few pairs between opposite-facing groups fit a
        wrong placement; adding the faint structural edges of the edge-poor
        camera on the cut (window frames, benches) gives those pairs the
        evidence that holds the true one. The decision is in
        ``edge_boost_info`` (``None`` without pairs).
        """
        cfg = {"factor": 2 / 3, **boost}
        self.edge_boost_info = None
        if not self.viewgraph:
            return
        ids = self.image_id_map
        axes = self.poses.get_rotation_matrix(None).detach()[:, 2]  # cam_from_world
        pairs = torch.tensor([(ids[a], ids[b]) for a, b in self.viewgraph])
        pairs = pairs.to(axes.device)
        opp = (axes[pairs[:, 0]] * axes[pairs[:, 1]]).sum(1) < 0
        opp = dict(zip(self.viewgraph, opp.tolist(), strict=True))
        group = components(p for p, o in opp.items() if not o)
        cut = [
            p for p, o in opp.items()
            if o and group.get(p[0], p[0]) != group.get(p[1], p[1])
        ]  # fmt: skip
        self.edge_boost_info = {"cut_pairs": len(cut), "boosted": bool(cut)}
        if not cut:
            return
        counts = self.pad_masks.params.sum(1)
        name = min({n for p in cut for n in p}, key=lambda n: (counts[ids[n]], ids[n]))
        rel = float(counts[ids[name]] / counts.median())
        self.edge_boost_info.update(pick=name, rel_edges=rel)
        self._boost_names = [name]
        self.edge_boost["factor"] = cfg["factor"]
        self._reextract_at_construction()

    def _park_inputs(self):
        """Park RGB and edge masks after stacking the distance fields."""
        for d in self.images.values():
            d.pop("dt_field", None)  # all later reads use self.dt_fields
        for d in self.images.values():
            if torch.is_tensor(d.get("image")):
                d["image"] = d["image"].cpu()
            if torch.is_tensor(d.get("edges_map")):
                d["edges_map"] = (d["edges_map"] > 0).cpu()

    def _reextract_at_construction(self):
        """Extract every image's edges again from the construction's seed
        (:func:`reextract_edges`'s recipe, at construction).
        """
        from epo.modules.depth import DepthModule

        self.max_edges = self.max_edges_points
        self.rng.manual_seed(self.seed)
        self._extract_edges()
        self._compute_distance_fields()
        names = sorted(self.image_id_map, key=self.image_id_map.get)
        ids, dev = self.image_id_map, self.device

        def stack(key):
            return torch.stack([self.images[n][key] for n in names]).to(dev)

        self.edges_padded = BaseModule(ids, stack("edges_padded").to(self.dtype), dev)
        self.pad_masks = BaseModule(ids, stack("pad_mask").bool(), dev)
        self.dt_fields = BaseModule(ids, stack("dt_field").to(self.dtype)[:, None], dev)
        self.sampled_depth = DepthModule(
            image_id_map=ids, depth=stack("sampled_depth").to(self.dtype), device=dev,
            lr=self.z_lr, grad=self.grad_z, max_num_iterations=self.max_num_iterations,
            warmup_steps=self.warmup_steps, dtype=self.dtype,
        )  # fmt: skip
        release_captured_graph(getattr(self, "_geometry_graph", None))
        self._geometry_graph = None

    def localize(self, queries, raw, k=3, pair_kw=None, config=None, **forward_kw):
        """Relocalize depth-less queries against the current map, held fixed.

        Call :meth:`polish_map` once on a freshly built map first.

        The query stage measured best on ETH3D: re-anchor
        the queries' coarse poses on their ``k`` nearest map cameras
        (:meth:`reanchor_queries`), pair them with the map from map edges
        (:meth:`add_queries`), then solve them pose-only, never reading their
        depth, with a 10 px clamp stage followed by a 3 px one and a 0.5 px
        Huber: the coarse stage finds the basin, the tight one the last px.

        Args:
            queries: query image names, indices or an ``(N,)`` bool mask.
                Every other image is map and stays fixed.
            raw: ``{"q": (N, 4), "t": (N, 3)}`` poses of every image from the
                feed-forward run the queries' coarse poses come from.
            k: map cameras each query is re-anchored on.
            pair_kw: keyword arguments of :meth:`add_queries`.
            config: optional :class:`SolverConfig`, mapping override, or TOML path.
            **forward_kw: runtime keyword arguments of :meth:`forward` (e.g.
                ``feature_stage``, ``query_depth``).

        Returns:
            The final cost; the queries' poses are in ``lm_params`` and the
            pose modules, as after :meth:`forward`.
        """
        names = list(self.image_id_map.keys())
        qmask = self._image_mask(queries)
        q_names = [n for n in names if qmask[self.image_id_map[n]]]
        self.reanchor_queries(q_names, raw, k=k)
        self.add_queries(q_names, **(pair_kw or {}))
        if config is None:
            cfg = _LOC_BASE
        elif isinstance(config, Mapping) and "preset" not in config:
            cfg = _LOC_BASE.replace(**config)
        else:
            cfg = resolve_config(config)
        map_names = [n for n in names if not qmask[self.image_id_map[n]]]
        kw = {"fixed_images": map_names, "query_depth": False, **forward_kw}
        return self(cfg, **kw)

    def _set_viewgraph(self, viewgraph):
        """Replace the viewgraph and the tensors derived from it.

        :meth:`add_queries` rewrites the pair list; EPO's index tensors and
        adjacency are derived from it and must follow, or :meth:`set_pairs`
        and the export would still see the old pairs.
        """
        self.viewgraph = sorted({tuple(sorted(p)) for p in viewgraph})
        if getattr(self, "bridge_pairs", None):
            self.bridge_pairs = {tuple(sorted(p)) for p in self.bridge_pairs} & set(
                self.viewgraph
            )
        self.len_viewgraph = len(self.viewgraph)
        cam_idx = self.intrinsics.image_to_tensor_idx
        self.viewgraph_ids = (
            torch.tensor(
                [
                    (
                        self.image_id_map[i],
                        self.image_id_map[j],
                        cam_idx[self.images[i]["cam_id"]],
                        cam_idx[self.images[j]["cam_id"]],
                    )
                    for i, j in self.viewgraph
                ]
            )
            .long()
            .view(-1, 4)
            .to(self.device)
        )
        adj = {}
        for i, j in self.viewgraph:
            adj.setdefault(i, []).append(j)
            adj.setdefault(j, []).append(i)
        self.adj_list = adj
        self.images_not_in_viewgraph = set(self.images.keys()) - set(adj.keys())

    def _bridge_mask(self, pairs):
        """``(M,)`` bool mask of ``pairs`` (image indices) that are bridges."""
        bridges = getattr(self, "bridge_pairs", None)
        if not bridges:
            return None
        idx = self.image_id_map
        ids = {
            (min(idx[a], idx[b]), max(idx[a], idx[b]))
            for a, b in bridges
            if a in idx and b in idx
        }
        if not ids:
            return None
        mask = torch.tensor(
            [(a, b) in ids if a < b else (b, a) in ids for a, b in pairs.tolist()],
            dtype=torch.bool,
        )
        return mask if bool(mask.any()) else None

    def set_pairs(self, max_pairs):
        """Use the whole viewgraph or a fixed, seeded balanced subset of pairs.

        ``None`` or any non-positive count (e.g. ``-1``) keeps every pair. The
        subset is drawn from a generator seeded with ``self.seed`` on every
        call, so repeated runs on one object see the same pairs.

        Drops the pairs of the best-connected images first
        (:func:`_balanced_draw`), so images with few pairs, and a lens with
        few images, keep theirs; bridge pairs that join components
        (``self.bridge_pairs``) are protected from being dropped.

        A pair that touches a dropped image, or that has no free endpoint,
        carries no free parameter and is removed before the subset is drawn.
        """
        vg = self.viewgraph_ids
        if bool(self.dropped_mask.any()):
            out = self.dropped_mask
            vg = vg[~(out[vg[:, 0]] | out[vg[:, 1]])]
        if bool(self.fixed_mask.any()):
            free = self.free_mask
            vg = vg[free[vg[:, 0]] | free[vg[:, 1]]]
            if vg.shape[0] == 0:
                raise ValueError(
                    "no viewgraph pair connects a free image; the query images "
                    "do not overlap the map"
                )
        keep_att = getattr(self, "_keep_rows", False)
        extra = self._attach_rows() if keep_att else None
        vg_cap = max_pairs if (max_pairs is not None and max_pairs > 0) else None
        if vg_cap is not None:
            if extra is not None and extra.shape[0] > 0:
                bm = self._bridge_mask(vg[:, :2].cpu()) if vg.shape[0] > 0 else None
                n_bridge = 0 if bm is None else int(bm.sum())
                min_ord = min(int(vg.shape[0]), max(n_bridge, max(1, int(vg_cap) // 2)))
                extra_pair_cap = max(0, int(vg_cap) - min_ord)
                # Sample undirected attachment pairs together so both
                # directions stay paired and total unique pairs <= max_pairs.
                pair_rows = {}
                for ri, (w_i, t_i) in enumerate(extra[:, :2].tolist()):
                    key = (w_i, t_i) if w_i < t_i else (t_i, w_i)
                    pair_rows.setdefault(key, []).append(ri)
                pair_groups = list(pair_rows.values())
                if extra_pair_cap < len(pair_groups):
                    if extra_pair_cap == 0:
                        extra = extra[:0]
                        n_extra_pairs = 0
                    else:
                        gen_e = torch.Generator().manual_seed(self.seed)
                        pick_g = (
                            torch.randperm(len(pair_groups), generator=gen_e)[
                                :extra_pair_cap
                            ]
                            .sort()
                            .values.tolist()
                        )
                        pick_rows = sorted(r for gi in pick_g for r in pair_groups[gi])
                        extra = extra[
                            torch.tensor(
                                pick_rows, dtype=torch.long, device=extra.device
                            )
                        ]
                        n_extra_pairs = len(pick_g)
                else:
                    n_extra_pairs = len(pair_groups)
                vg_cap = max(0, int(vg_cap) - n_extra_pairs)
        if vg_cap is not None and 0 <= vg_cap < vg.shape[0]:
            if vg_cap == 0:
                vg = vg[:0]
            else:
                gen = torch.Generator().manual_seed(self.seed)
                W = self._pair_w
                w = None if W is None else W[vg[:, 0], vg[:, 1]].cpu()
                pairs = vg[:, :2].cpu()
                keep = _balanced_draw(
                    pairs, self.num_images, vg_cap, gen, w,
                    protect=self._bridge_mask(pairs),
                )  # fmt: skip
                vg = vg[keep.to(vg.device)]
        drawn = vg[:, :2]
        if extra is not None and extra.shape[0] > 0:
            att_unique = sorted(
                {
                    (w_i, t_i) if w_i < t_i else (t_i, w_i)
                    for w_i, t_i in extra[:, :2].tolist()
                }
            )
            att_t = torch.tensor(att_unique, dtype=vg.dtype, device=vg.device).view(
                -1, 2
            )
            drawn = torch.cat([drawn, att_t], dim=0)
        self.pairs_drawn = int(drawn.shape[0])  # the pairs that get rows
        self._drawn_pairs = drawn  # exported as pairs.json
        self._build_pair_rows(vg, extra=extra)

    def _build_pair_rows(self, vg, extra=None):
        """Rows, depth flag and cost normaliser for the pairs ``vg`` (plus
        ``magnified_attach``'s level rows once they are on).
        """
        src_ok = None if self.query_depth else self.fixed_mask
        keep = getattr(self, "_keep_rows", False)
        if extra is None and keep:
            extra = self._attach_rows()
        self._rows = build_rows(
            vg, self.num_images, self._n_cam, self.device,
            free_depth=self.free_mask, src_ok=src_ok, ext=self._lm_ext, extra=extra,
        )  # fmt: skip
        self._rows["land_buf"] = {}  # one V for all passes (_new_landmarks)
        # No free image is the source of a row: nothing depth-related can move.
        self._depth_free = any(d > 0 for d in self._rows["D"])
        self.num_pairs = vg.shape[0]
        if self._pair_w is not None:  # a re-test's weights (_retest_apply)
            r = self._rows
            w = self._pair_w[r["src"], r["tgt"]]
            if "row_tag" in r:  # level rows weigh 1
                w = torch.where(r["row_tag"] >= 0, torch.ones_like(w), w)
            r["w"] = w
            self.num_pairs = float(self._pair_w[vg[:, 0], vg[:, 1]].sum())
        if keep and "row_tag" in self._rows:
            self._level_row_attrs(self._rows)
            att_idx = (self._rows["row_tag"] >= 0).nonzero().squeeze(1)
            if att_idx.numel() > 0:
                s_att = self._rows["src"][att_idx].tolist()
                t_att = self._rows["tgt"][att_idx].tolist()
                self.num_pairs += len(
                    {
                        (a, b) if a < b else (b, a)
                        for a, b in zip(s_att, t_att, strict=True)
                    }
                )

    def _active_mask(self) -> torch.Tensor:
        """Boolean mask of the dense-system camera parameters the solver may move.

        A frozen map fixes the gauge on its own. Images that are merely held out
        (dropped) do not fix it, so the pin then goes to the first image that is
        actually in the system. A camera's focal scale is frozen as soon as one
        fixed image uses it: with a shared camera, moving it would move the map.
        """
        active = torch.ones(self.n_params, dtype=torch.bool, device=self.device)
        fixed = self.fixed_mask
        if bool(fixed.any()):
            active[: self._n_pose].view(-1, 6)[fixed] = False
            cams = self.images_cams_ids[:, 1]
            cam_free = torch.zeros(self._n_cam, dtype=torch.bool, device=self.device)
            cam_free[cams[self.free_mask]] = True
            cam_free[cams[fixed & ~self.dropped_mask]] = False
            active[self._n_pose : self.n_cam_params] = cam_free.repeat(N_INTR)
        if _FIX_FIRST_POSE and not bool((fixed & ~self.dropped_mask).any()):
            first = int(self.free_mask.nonzero()[0])
            active[6 * first : 6 * first + 6] = False
        if self._fixed_poses:
            active[: self._n_pose] = False
        C = self._n_cam
        for j, name in enumerate(_INTRINSICS):
            if not self._intr_act[name]:
                active[self._n_pose + j * C : self._n_pose + (j + 1) * C] = False
        if getattr(self, "_hold_intr", False):  # _coarse_start
            active[self._n_pose : self.n_cam_params] = False
        for c in getattr(self, "_frozen_pp_cams", ()):
            for j, name in enumerate(_INTRINSICS):
                if name in ("cx", "cy"):
                    active[self._n_pose + j * C + c] = False
        return active

    # ------------------------------------------------------------------
    # Cost / normal equations / step
    # ------------------------------------------------------------------
    def _evaluate(
        self,
        params,
        need_jac,
        clamp_max,
        huber_delta,
        chunk_rows,
        landmarks=True,
        row_cost=None,
        depth_only=False,
        scale_only=False,
    ):  # noqa: D417
        """Full-batch cost and, optionally, the normal equations.

        The single entry point to :func:`lm_system`: every Jacobian pass and
        every line-search probe reads the same geometry from here.
        """
        pose_only = bool(
            getattr(self, "_hold_intr", False)
            and getattr(self, "_fstage", None) is not None
        )
        img_lens = getattr(self, "_img_lens", None)
        scale_lens = (
            (img_lens, self._n_lens) if scale_only and img_lens is not None else None
        )
        cost, H, g, land = lm_system(
            params,
            self._geo(),
            self._rows,
            self.n_params,
            self.num_pairs,
            need_jac=need_jac,
            clamp_max=clamp_max,
            huber_delta=huber_delta,
            min_depth=self.sampled_depth.min_depth,
            chunk_rows=chunk_rows,
            landmarks=landmarks,
            backend="triton",
            row_cost=row_cost,
            depth_only=depth_only,
            pose_only=pose_only,
            scale_only=scale_only,
            scale_lens=scale_lens,
        )
        cam_jac = need_jac and not depth_only
        if getattr(self, "_prior_on", False):
            cp, Hp, gp = camera_prior(
                params, self._prior_ref, self._prior_sigma, self.n_params, cam_jac
            )
            cost = cost + cp
            if cam_jac:
                H = H + torch.diag(Hp)
                g = g + gp
        if getattr(self, "_pp_prior", None) is not None:
            ref, weight, axes = self._pp_prior
            off = self._n_pose + 3 * self._n_cam  # cx block (layout: alpha k1 k2 cx cy)
            cp, Hp, gp = principal_point_prior(
                params, ref, weight, axes, self.n_params, off, cam_jac
            )
            cost = cost + cp
            if cam_jac:
                H = H + torch.diag(Hp)
                g = g + gp
        return cost, H, g, land

    def _geo(self):
        """The fixed per-image inputs of :func:`lm_system`.

        ``aspect`` is the camera module's ``f_y / f_x`` (the resize's
        anisotropy), so LM refines the camera the warm start and the
        export use.
        """
        dt = self.dt_fields.params
        lvl_dt = getattr(self, "_lvl_dt", None)
        if lvl_dt is not None and lvl_dt.shape[-2:] == dt.shape[-2:]:
            # magnified_attach: the magnified images' level-k fields after
            # the images' own (rows["dt_idx"] index into both).
            key = (id(dt), id(lvl_dt))
            if getattr(self, "_geo_cache", None) is None or self._geo_cache[0] != key:
                self._geo_cache = (key, torch.cat([dt, lvl_dt]))
            dt = self._geo_cache[1]
        geo = {
            "k_params": self.intrinsics.k_params,
            "aspect": self.intrinsics.aspect,
            "edges": self.edges_padded.params,
            "depth": self.sampled_depth.depth,
            "pad": self.pad_masks.params,
            "hw": self.images_hw.params,
            "dt_fields": dt,
            "live": self._live_bound(),
        }
        on = getattr(self, "_on", None)
        if on is not None:  # oriented fields of the precise stages
            geo.update(dt_fields=on["fields"], dt_bins=on["bins"], dt_k=on["k"])
        site = getattr(self, "_site", None)
        if site is not None:  # sub-pixel point-to-tangent residual
            geo["site"] = site
        fs = getattr(self, "_fstage", None)
        ew = getattr(self, "_edge_w", None)
        if ew is not None and fs is None:  # the soft mutual check's weights
            geo["ew"] = ew
        ph = getattr(self, "_ph", None)
        if ph is not None and site is not None and fs is None:  # photometric shifts
            geo["ph"] = ph
            pw = getattr(self, "_pw", None)
            if pw is not None:  # and the lanes' cost weights
                geo["pw"] = pw
        if getattr(self, "_vis_pw", None) is not None and fs is None:
            geo["pw"] = self._vis_pw  # per-lane visibility weights (visible_only)
        if fs is not None:  # the featuremetric stage: features alone, no field
            geo["pad"] = fs["pad"]  # empty; one tensor, so the graphs' key holds
            geo["feat"] = fs
        return geo

    def _photo_stage(self, params, clamp_max, chunk_rows):
        """The photometric shifts of the stage starting at ``params`` (forward's
        ``photometric``; :mod:`lm_helpers.photo`), into ``self._ph`` (one
        buffer, filled in place: the graphs read its address). Only in the
        stages with sub-pixel sites and without the feature stage.
        """
        cfg = getattr(self, "_ph_cfg", None)
        site = getattr(self, "_site", None)
        if cfg is None or site is None or getattr(self, "_fstage", None) is not None:
            return
        self._sync()
        t0 = time.perf_counter()
        xy, pad = self.edges_padded.params, self.pad_masks.params
        key = (id(site), xy.data_ptr(), xy._version, pad._version)
        ctx = getattr(self, "_ph_ctx", None)
        if ctx is None or ctx["key"] != key:
            grey = None if ctx is None else ctx["grey"]
            self._ph_ctx = ctx = None
            if grey is None:
                grey = grey_canvas(self, site.shape[1:3])
            self._fine_grey = None
            prof, pok = source_profiles(grey, site, xy, pad, cfg["half"])
            self._ph_ctx = {
                "key": key,
                "grey": grey,
                "prof": prof,
                "pok": pok,
                "cfg": cfg,
            }
        shape = (self._rows["src"].shape[0], xy.shape[1])
        if getattr(self, "_ph", None) is None or tuple(self._ph.shape) != shape:
            self._ph = torch.empty(shape, device=self.device, dtype=torch.float32)
        pw = None
        if cfg["weight"] is not None:  # the lanes' cost weights too
            pw = getattr(self, "_pw", None)
            if pw is None or tuple(pw.shape) != shape:
                pw = torch.ones(shape, device=self.device, dtype=torch.float32)
        ph, self._ph, self._pw = self._ph, None, None
        photo_shifts(
            params, self._geo(), self._rows, self._ph_ctx, clamp_max,
            self.sampled_depth.min_depth, chunk_rows, ph,
            "triton" if self._triton_rows() else "torch", pw,
        )  # fmt: skip
        self._ph, self._pw = ph, pw
        self._sync()
        self.rx_info["t_photo"] = (
            self.rx_info.get("t_photo", 0.0) + time.perf_counter() - t0
        )

    def _live_bound(self):
        """Per image, one past its last valid edge: ``geo["live"]`` (int32).

        The row kernels skip the edge blocks past it (EPO's padding and
        :meth:`_compact_edges` put the valid edges first). Recomputed only
        when ``pad`` is replaced or edited in place (the mutual check), so the
        probe graph keeps reading the same tensor.
        """
        pad = self.pad_masks.params
        c = getattr(self, "_live", None)
        if c is None or c[0] is not pad or c[1] != pad._version:
            pos = torch.arange(1, pad.shape[1] + 1, device=pad.device)
            live = (pad * pos.to(torch.int32)).amax(1)
            self._live = (pad, pad._version, live)
        return self._live[2]

    def _set_floor_scale(self, params):
        """Factor of the damping floor per camera parameter, for this stage.

        The floor (:func:`solve_damped`) is relative to the largest diagonal
        entry, a rotation's or a focal's, about ``f^2`` times that of ``cx`` /
        ``cy``: in px these sit under it and never move. ``1 / f^2`` gives them
        the floor of the angle they amount to.
        """
        if not getattr(self, "_scaled_floor", False) or not (
            self._intr_act["cx"] or self._intr_act["cy"]
        ):
            self._floor_scale = None
            return
        f = self.intrinsics.k_params[:, 0].double() * (1 + params["alpha"].double())
        scale = torch.ones(self.n_params, dtype=torch.float64, device=f.device)
        o = self._n_pose + 3 * self._n_cam  # cx block, cy after it
        scale[o : o + 2 * self._n_cam] = (1 / f**2).repeat(2)
        if getattr(self, "_floor_scale", None) is None:
            self._floor_scale = scale
        else:  # in place: the solve graphs read this tensor
            self._floor_scale.copy_(scale)

    def _principal_point_prior(self, sigma):
        """``(ref, weight, axes)`` of the principal-point prior, or ``None``."""
        axes = [a for a, n in enumerate(("cx", "cy")) if self._intr_act[n]]
        if sigma is None or not axes:
            return None
        cams = self.images_cams_ids[:, 1]
        share = torch.bincount(cams, minlength=self._n_cam).double() / len(cams)
        ref = self.lm_params["c"].detach().double().clone()
        return ref, share / sigma**2, axes

    def _prior_reference(self, params=None):
        """Reference of the camera prior: the poses of ``params`` (default
        the current ones), each image's focal in px and its median valid
        edge depth.
        """
        f_img = self.intrinsics.k_params[self.images_cams_ids[:, 1], 0]
        depth = self.sampled_depth.depth
        valid = self.pad_masks.params & torch.isfinite(depth) & (depth > 0)
        zbar = torch.nanmedian(torch.where(valid, depth, torch.nan), dim=1).values
        params = self.lm_params if params is None else params
        return camera_reference(params, f_img, zbar)

    def _direction(self, state, active, depth_active):
        """LM step ``(delta_cameras, delta_depth)`` for the current state.

        Uses the Schur complement when the depth moves, and a camera-only
        solve while it is frozen. With a smooth basis on (the first coarse
        stage), the frozen-depth pose step is solved in that subspace
        (:mod:`lm_helpers.smooth`).
        """
        if self._smooth_Q is not None and not depth_active:
            # Solve for the smooth field's coefficients: the system projected
            # by M (full step = M @ coefficients), then mapped back.
            Hs, gs, act, keep = state["H"], state["g"], active, None
            if not self._lm_ext:
                # No row touches k2 / cx / cy: project over the base layout's
                # 6N + 2C unknowns, so the GEMMs keep their shape (and their
                # summation order).
                keep = torch.ones_like(active)
                o = self._n_pose + 2 * self._n_cam
                keep[o : o + 3 * self._n_cam] = False
                Hs, gs, act = Hs[keep][:, keep], gs[keep], active[keep]
            M = subspace_map(self._smooth_Q, act, self.num_images)
            ones = torch.ones(M.shape[1], dtype=torch.bool, device=M.device)
            H, g = M.T @ Hs @ M, M.T @ gs
            dr = solve_damped(H, g, state["lam"], ones)
            delta = M @ dr
            if keep is not None:
                delta = torch.zeros_like(state["g"]).index_put_(
                    (keep.nonzero().squeeze(1),), delta
                )
            return delta, torch.zeros_like(state["params"]["a"])
        idx = state["active_idx"]  # active's indices, one per phase (no sync)
        if depth_active:
            return self._solve(state, idx, schur=True)
        if self._scale_active(depth_active):
            return self._scale_direction(state, active)
        dc = self._solve(state, idx, schur=False)
        return dc, torch.zeros_like(state["params"]["a"])

    def _scale_active(self, depth_active):
        """Whether this frozen-depth solve also moves one depth scale per camera."""
        on = getattr(self, "_cam_scale", False)
        return on and not depth_active and self._smooth_Q is None

    def _lens_groups(self, ratio=1.1):
        """Lens of each camera: cameras whose 3DFM focal is within ``ratio`` of
        the smallest one of their group share a lens.

        Why: a 3DFM's depth scale differs per lens (TerraSky3D's tele lenses
        are 5-19 % off against the wide one), not per calibration of the same
        lens (ETH3D's per-folder cameras, focals within 2.3 %), where a
        separate scale is only freedom to drift.
        """
        f = self.intrinsics.k_params[:, 0].tolist()
        group, first, n = [0] * len(f), None, -1
        for c in sorted(range(len(f)), key=lambda c: f[c]):
            if first is None or f[c] > ratio * first:
                first, n = f[c], n + 1  # a new lens starts at this focal
            group[c] = n
        return torch.tensor(group, device=self.device)

    # ------------------------------------------------------------------
    # Magnified cross-scale pairs: matched-scale rows (``magnified_attach``)
    # ------------------------------------------------------------------
    @staticmethod
    def _safe_pyramid_level(h, w, ratio, min_side=32):
        """Largest pyramid level ``k >= 0`` nearest ``log2(ratio)`` whose pooled
        image keeps ``min(h, w) // 2^k >= min_side`` (prevents Canny padding
        failures on small targets or extreme scale ratios).
        """
        k_req = max(1, int(round(math.log2(max(float(ratio), 1.0)))))
        km = 0
        while min(int(h), int(w)) // (1 << (km + 1)) >= min_side:
            km += 1
        return min(k_req, km)

    def _pre_limit_keep_nodes(self, pre):
        """Image names in connected components of size >= 3 in ``pre``."""
        pre_adj = {}
        for i, j in pre:
            pre_adj.setdefault(i, []).append(j)
            pre_adj.setdefault(j, []).append(i)
        seen, keep_nodes = set(), set()
        for name in self.images:
            if name in seen:
                continue
            stack, comp = [name], []
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                comp.append(node)
                stack.extend(pre_adj.get(node, ()))
            if len(comp) >= 3:
                keep_nodes.update(comp)
        return keep_nodes

    def _eligible_mag_pairs(self, pairs, camera=None):
        """Partition ``pairs`` by cross-camera magnification eligibility (<= 32x).

        Measures magnification in the reverse direction as a fallback whenever
        the forward direction has insufficient co-visible samples (returns 1.0)
        so filename ordering cannot bypass the magnification or 32x limits.

        Returns ``(eligible, mag_info, too_high)`` where ``too_high`` is the
        set of cross-camera pairs with ratio ``> 32.0``, ``eligible`` retains
        all other pairs, and ``mag_info`` maps each cross-camera pair with
        ``viewgraph_max_magnification < r <= 32.0`` to ``(r, m)``.
        """
        ratio_max = self.viewgraph_max_magnification
        cam_of = {n: self.images[n]["cam_id"] for n in self.images}
        cross = [p for p in pairs if cam_of[p[0]] != cam_of[p[1]]]
        if not cross:
            return list(pairs), {}, set()
        kw = {"device": self.device}
        if camera is not None:
            kw["camera"] = camera
        both = pair_magnification(
            cross, self.images, self.intrinsics, self.poses, return_both=True, **kw
        )
        if isinstance(both, tuple):
            r, m = both
        else:
            r = both
            m = pair_magnification(
                cross, self.images, self.intrinsics, self.poses, signed=True, **kw
            )
        r_list = r.tolist()
        m_list = m.tolist()
        unmeas = [
            idx_u
            for idx_u, (ri, mi) in enumerate(zip(r_list, m_list, strict=True))
            if ri == 1.0 and mi == 1.0
        ]
        if unmeas:
            rev_cross = [(cross[u][1], cross[u][0]) for u in unmeas]
            rev_both = pair_magnification(
                rev_cross,
                self.images,
                self.intrinsics,
                self.poses,
                return_both=True,
                **kw,
            )
            if isinstance(rev_both, tuple):
                r_rev, m_rev = rev_both
            else:
                r_rev = rev_both
                m_rev = pair_magnification(
                    rev_cross,
                    self.images,
                    self.intrinsics,
                    self.poses,
                    signed=True,
                    **kw,
                )
            for u, rr, mr in zip(unmeas, r_rev.tolist(), m_rev.tolist(), strict=True):
                if rr > 1.0 and mr > 0.0:
                    r_list[u] = rr
                    m_list[u] = 1.0 / mr
        too_high = set()
        mag_info = {}
        for p, ri, mi in zip(cross, r_list, m_list, strict=True):
            if ri > 32.0:
                too_high.add(p)
            elif ratio_max and ri > ratio_max:
                mag_info[p] = (ri, mi)
        eligible = [p for p in pairs if p not in too_high]
        return eligible, mag_info, too_high

    def _compute_viewgraph(self, *args, **kwargs):
        """Build the ordinary viewgraph without dropping small camera groups
        solely because their cross-camera links exceeded the magnification
        limit (those verified links are restored as scale-matched rows).
        """
        super()._compute_viewgraph(*args, **kwargs)
        pre = getattr(self, "viewgraph_pre_limit", None)
        if (
            not getattr(self, "_magnified_attach", None)
            or not pre
            or not self.viewgraph_max_magnification
            or self.viewgraph_path is not None
        ):
            return
        cam_of = {n: self.images[n]["cam_id"] for n in self.images}
        if not any(cam_of[i] != cam_of[j] for i, j in pre):
            return
        # Connected components over the eligible (<= 32x) pre-limit graph: keep
        # every ordinary (<= ratio_max) pair in a >= 3 eligible group.
        eligible, mag_info, _ = self._eligible_mag_pairs(pre)
        keep_nodes = self._pre_limit_keep_nodes(eligible)
        ord_pairs = [
            p
            for p in eligible
            if p[0] in keep_nodes and p[1] in keep_nodes and p not in mag_info
        ]
        ord_pairs.sort(key=lambda x: (x[0], x[1]))
        if ord_pairs == self.viewgraph:
            return
        self.viewgraph = ord_pairs
        adj = {}
        for i, j in self.viewgraph:
            adj.setdefault(i, []).append(j)
            adj.setdefault(j, []).append(i)
        self.adj_list = adj
        self.len_viewgraph = len(self.viewgraph)
        self.images_not_in_viewgraph = set(self.images.keys()) - set(adj.keys())
        if self.bridge_pairs:
            self.bridge_pairs &= {tuple(sorted(p)) for p in self.viewgraph}

    def _magnified_lenses(self, mode):
        """Verified cross-camera pairs dropped by the magnification limit.

        Domain-agnostic: every verified cross-camera pair in
        ``viewgraph_pre_limit`` whose scale ratio ``r`` exceeds
        ``viewgraph_max_magnification`` (up to 32x) becomes two scale-matched
        directed rows:
          - coarse -> pooled magnified target at level ``k = safe_k(t, r)``,
          - magnified -> coarse target at level ``0`` (already at coarse scale,
            directly constraining the magnified view's depth).

        Returns ``None`` when no cross-camera pair exceeds the limit (leaving
        all single-camera and scale-compatible scenes completely untouched).
        """
        pre = getattr(self, "viewgraph_pre_limit", None)
        ratio_max = self.viewgraph_max_magnification
        if (
            not pre
            or not ratio_max
            or getattr(self, "viewgraph_path", None) is not None
        ):
            return None
        cam_of = {n: self.images[n]["cam_id"] for n in self.images}
        if not any(cam_of[p[0]] != cam_of[p[1]] for p in pre):
            return None
        eligible, mag_info, _ = self._eligible_mag_pairs(pre)
        keep_nodes = self._pre_limit_keep_nodes(eligible)
        idx = self.image_id_map
        tele = torch.zeros(self.num_images, dtype=torch.bool, device=self.device)
        pairs, kept = [], []
        seen_dir = set()
        for (i, j), (ri, mi) in mag_info.items():
            if i not in keep_nodes or j not in keep_nodes:
                continue
            w_name, t_name = (i, j) if mi > 1.0 else (j, i)
            wi, ti = idx[w_name], idx[t_name]
            k = max(1, int(round(math.log2(max(float(ri), 1.0)))))
            tele[ti] = True
            if (wi, ti) not in seen_dir:
                pairs.append((wi, ti, k))
                kept.append(False)
                seen_dir.add((wi, ti))
            if (ti, wi) not in seen_dir:
                pairs.append((ti, wi, 0))
                kept.append(False)
                seen_dir.add((ti, wi))
        lens = self._lens_groups().tolist()
        cam_idx = self.intrinsics.image_to_tensor_idx
        lens_of = {n: lens[cam_idx[c]] for n, c in cam_of.items()}
        lenses = sorted({lens_of[n] for n in self.images if bool(tele[idx[n]])})
        self.magnified_info = {
            "magnified_lenses": lenses,
            "magnified_images": int(tele.sum()),
            "attach_pairs": len(pairs),
            "attach_pairs_dropped": len(pairs),
        }
        if not pairs:
            return None
        return {
            "tele": tele,
            "pairs": pairs,
            "kept": kept,
            "lenses": lenses,
            "mode": mode,
        }

    def _build_level_dts(self):
        """Distance fields of the magnified images at the attach rows' levels.

        Level ``k``: the image ``k`` times 2x2 average-pooled, edges of the
        current detector, exact EDT, replicate-padded to the canvas of
        ``dt_fields`` (appended after it in :meth:`_geo`). Pyramid levels are
        clamped to keep ``min(h, w) // 2^k >= 32`` at the active working
        resolution so Canny never runs on degenerate dimensions.
        """
        names = sorted(self.image_id_map, key=self.image_id_map.get)
        Hc, Wc = self.dt_fields.params.shape[-2:]
        eff_ks = []
        for _, t, k in self._mag["pairs"]:
            if k > 0:
                h, ww = self.images[names[t]]["image"].shape[-2:]
                km = 0
                while min(h, ww) // (1 << (km + 1)) >= 32:
                    km += 1
                k = min(k, km)
            eff_ks.append(k)
        self._lvl_pair_k = eff_ks
        # Matched-scale rows (the wide view against the level of the magnified
        # view's scale space nearest the resolution ratio) are inspired by
        # Dufournaud, Schmid, Horaud, "Matching images with different
        # resolutions", CVPR 2000.
        need = sorted(
            {
                (t, ek)
                for (_, t, _), ek in zip(self._mag["pairs"], eff_ks, strict=True)
                if ek > 0
            }
        )
        fields, hws, self._lvl_slot, self._lvl_src = [], [], {}, []
        for t, k in need:
            im = self.images[names[t]]["image"].to(self.device).float()[None]
            for _ in range(k):
                im = F.avg_pool2d(im, 2)
            # Each level is a new image size, which cuDNN's autotuner
            # (cudnn.benchmark, EPO's inference mode) would time afresh and
            # could answer with a different convolution per process: the
            # same edges every run need the deterministic algorithm here.
            with torch.backends.cudnn.flags(
                enabled=True, benchmark=False, deterministic=True
            ):
                e = self.edge_extractor(im).squeeze(1).to(self.device, self.dtype)
            d = compute_distance_field(e, device=self.device)[0]
            h, w = d.shape
            fields.append(F.pad(d[None], (0, Wc - w, 0, Hc - h), mode="replicate")[0])
            hws.append((h, w))
            self._lvl_slot[(t, k)] = len(fields) - 1
            self._lvl_src.append((im, e[0]))
        hw0 = self.images_hw.params
        if fields:
            self._lvl_dt = torch.stack(fields)[:, None].to(self.dt_fields.params.dtype)
            self._lvl_hw = torch.tensor(hws, device=hw0.device, dtype=hw0.dtype)
        else:
            self._lvl_dt = self.dt_fields.params[:0]
            self._lvl_hw = hw0[:0]
        self._geo_cache = None

    def _level_row_attrs(self, rows):
        """``lvl``, ``dt_idx``, ``hw_t`` of every row (attach rows by ``row_tag``)."""
        tgt, tag = rows["tgt"], rows["row_tag"]
        n = self.num_images
        lvl = torch.zeros_like(tgt)
        dt_idx = tgt.clone()
        hw_t = self.images_hw.params[tgt].clone()
        eff_ks = getattr(self, "_lvl_pair_k", None)
        for r in (tag >= 0).nonzero().squeeze(1).tolist():
            q = int(tag[r])
            _, t, k_req = self._mag["pairs"][q]
            k = eff_ks[q] if eff_ks is not None and q < len(eff_ks) else k_req
            if k > 0 and (t, k) in self._lvl_slot:
                slot = self._lvl_slot[(t, k)]
                lvl[r], dt_idx[r], hw_t[r] = k, n + slot, self._lvl_hw[slot]
        rows.update(lvl=lvl, dt_idx=dt_idx, hw_t=hw_t)

    def _attach_rows(self):
        """``(m, 5)`` extra rows of the pairs the magnification limit dropped
        that are not in the current viewgraph, excluding dropped images and
        fixed-fixed pairs, tagged by pair.
        """
        cams = self.images_cams_ids[:, 1].tolist()
        listed = {(min(i, j), max(i, j)) for i, j in self.viewgraph_ids[:, :2].tolist()}
        dropped = getattr(self, "dropped_mask", None)
        drop_set = (
            set(dropped.nonzero().squeeze(1).tolist())
            if dropped is not None and bool(dropped.any())
            else set()
        )
        fixed = getattr(self, "fixed_mask", None)
        fix_set = (
            set(fixed.nonzero().squeeze(1).tolist())
            if fixed is not None and bool(fixed.any())
            else set()
        )
        out = [
            (w, t, cams[w], cams[t], q)
            for q, ((w, t, _), kept) in enumerate(
                zip(self._mag["pairs"], self._mag["kept"], strict=True)
            )
            if not kept
            and (min(w, t), max(w, t)) not in listed
            and w not in drop_set
            and t not in drop_set
            and not (w in fix_set and t in fix_set)
        ]  # fmt: skip
        return torch.tensor(out, dtype=torch.long, device=self.device).view(-1, 5)

    def _scale_direction(self, state, active):
        """Frozen-depth step with one depth scale per lens.

        Every edge of a lens's images takes the same step ``s_l`` on its
        correction ``a`` (``z' = z (1 + a)``), so a lens whose 3DFM depth is
        off in scale against the others moves as a whole instead of bending
        its focal and the poses. Tying the edges sums their Schur terms:
        ``H_ss = sum h``, ``g_s = sum g``, ``H_cs = sum_p V``. The gauge
        image's lens keeps its scale: with one lens ``s`` would be the
        global scale, which the poses already fix. Lenses:
        :meth:`_lens_groups`.
        """
        land, H, g = state["land"], state["H"], state["g"]
        C, n_c = self._n_lens, H.shape[0]
        cams = getattr(self, "_img_lens", None)
        if cams is None:
            cams = self._lens[self.images_cams_ids[:, 1]]
        cached = state.get("_scale_cache")
        if cached is None:
            if "Hcs" in land:
                h_s, g_s, Hcs = land["h_s"], land["g_s"], land["Hcs"]
            else:
                onehot = torch.nn.functional.one_hot(cams, C).double()
                h_s = land["h"].sum(1).double() @ onehot
                g_s = land["g"].sum(1).double() @ onehot
                plans, key = land["plans"], ("lens_scale", C)
                if key not in plans:
                    row_img = torch.cat(
                        [idx.repeat_interleave(w) for idx, w, _ in land["buckets"]]
                    )
                    plans[key] = scatter_plan(land["gidx"] * C + cams[row_img])
                V = land["V"]
                Hcs = torch.zeros((n_c + 1) * C, device=V.device, dtype=V.dtype)
                scatter_add(Hcs, plans[key], V.sum(1) * land["v_scale"])
                Hcs = Hcs.view(n_c + 1, C)[:n_c].double()
            Ha = torch.cat(
                [torch.cat([H, Hcs], 1), torch.cat([Hcs.T, torch.diag(h_s)], 1)], 0
            )
            ga = torch.cat([g, g_s])
            cached = (Ha, ga)
            state["_scale_cache"] = cached
        Ha, ga = cached
        s_act = torch.ones(C, dtype=torch.bool, device=H.device)
        s_act[self._scale_gauge_cam] = False
        act = torch.cat([active, s_act])
        fsc = getattr(self, "_floor_scale", None)
        if fsc is not None:
            fsc = torch.cat([fsc, fsc.new_ones(C)])
        delta = solve_damped(Ha, ga, state["lam"], act, floor_scale=fsc)
        da = delta[n_c:][cams][:, None] * self.pad_masks.params
        return delta[:n_c], da.to(state["params"]["a"].dtype)

    def _retract(self, params, delta, scale=1.0):
        """Apply ``scale`` times the tangent step ``(delta_cameras, delta_depth)``.

        Left perturbation, the one the Jacobian is taken in: with ``(w, dt)``
        the pose rows of the step, ``R <- exp(w) R`` and
        ``t <- exp(w) t + dt``. Composing quaternions keeps the rotation on
        SO(3) without EPO's Gram-Schmidt step. When ``delta`` carries a third
        tensor ``dl_own`` (from a joint Schur solve), its scaling is capped at
        1 so ``scale > 1`` extrapolates the camera step and its depth coupling
        without overshooting each edge's own residual.
        """
        # Float32 per-pixel depth: the kernels give the same values in four
        # launches instead of ~70 (triton_dev.epo_lm).
        fused = self.dtype == torch.float32
        d_own = delta[2].to(self.dtype) if len(delta) > 2 else None
        return dispatch(
            retract_triton, _retract_torch, params, delta[0],
            delta[1].to(self.dtype), scale, self.num_images, self._n_cam,
            d_own=d_own, on=params["q"], when=fused,
        )  # fmt: skip

    # ------------------------------------------------------------------
    # Write-back into the EPO modules (export / AUC / MRE reuse them)
    # ------------------------------------------------------------------
    def _canonical_frame(self):
        """Move the input poses rigidly so ``anchor_image`` is exactly ``[I|0]``.

        ``T_cw <- T_cw A^-1`` with ``A`` the anchor's input pose: relative
        poses, depths and pairs are unchanged (the viewgraph is already
        built). Written into the pose module like :meth:`_write_back`, with
        its translation normalisation.
        """
        poses = self.poses
        P = poses.get_all_matrices().detach().double()  # the products in float64
        i = poses.image_to_tensor_idx[self.anchor_image]
        Ra, ta = P[i, :3, :3], P[i, :3, 3]
        R = P[:, :3, :3] @ Ra.T
        t = P[:, :3, 3] - (R @ ta[:, None])[..., 0]
        R[i] = torch.eye(3, device=R.device, dtype=R.dtype)  # exactly
        t[i] = 0.0
        # The pose module normalises its translations (t_mean, t_scale; its
        # MLP reads and writes them so) as it found them, in the input's
        # frame: after a move they are taken again, in this one. An anchor
        # within 1 % of [I|0] keeps them, and so the numbers it had: a
        # network's own output, whose first camera is the world frame to
        # about 3e-4.
        eye = torch.eye(3, device=R.device, dtype=R.dtype)
        if max((Ra - eye).abs().max(), ta.abs().max() / poses.t_scale) > 1e-2:
            mean = t.mean(0, keepdim=True)
            poses.t_mean.copy_(mean)
            poses.t_scale.copy_((t - mean).norm(dim=1).mean().clamp(min=1e-10))
        R, t = R.to(poses.R_param.dtype), t.to(poses.t_param.dtype)
        poses.R_param.data.copy_(R)
        if poses._R_orth is not None:
            poses._R_orth = R.clone()
        poses.t_param.data.copy_((t - poses.t_mean) / poses.t_scale)
        poses.t_offset.data.zero_()
        poses.update_all_matrices()

    def _project_depth_field(self, a, h=None):
        """Replace each image's per-edge depth correction by its affine fit,
        in place: ``log(1 + a) ~ c0 + c1 x + c2 y`` over the image's
        informative kept edges (normalised coordinates), Huber IRLS.

        Why: the per-edge ``a`` is nearly unobservable from same-direction
        pairs, so it absorbs a camera's misplacement edge by edge and holds
        it there, while the 3DFM's depth error it should fix is smooth (ETH3D
        lounge, GT depth points: a scale and a tilt per image, 2-5 %). Three
        numbers per image are well determined even from a few cross-group
        edges and force the poses to move instead. Once, after the first
        anneal stage (``forward(depth_field="affine")``): the later anneal
        stages re-converge from the projected depth with their smaller
        clamps. Projecting after every DT stage instead cost +20 % time (the
        projection before the feature stage doubled its iterations) and
        3 AUC@1 on terrains for the same lounge gain; a scale alone cannot
        express the tilt; a quadratic has enough freedom to absorb a
        misplaced camera again. Lounge: 12/12 rigid re-framings at 77-87
        AUC@1 (was 42-84); ETH3D 25 scenes: see the branch's commit.

        ``h`` is the per-edge depth diagonal ``land["h"]`` from the stage's
        last landmark Jacobian pass (``None``: all valid edges). Edges with
        ``h == 0`` are excluded when at least 50 informative edges remain (a
        binary indicator avoids the ``1 / (z^2 (1+a)^4)`` and ``1 / n_valid``
        biases of continuous ``h`` weights), Huber IRLS bounds outlier
        leverage, and predictions on excluded edges are clamped to the
        fitted range over the observed support so corner clusters cannot
        extrapolate wildly.
        """
        if a.numel() == 0:
            return
        ok = self.pad_masks.params & torch.isfinite(a)
        if hasattr(self, "free_mask"):
            ok = ok & self.free_mask[:, None]
        use = ok
        if h is not None and h.shape == a.shape:
            h_dev = h.to(ok.device)
            inf = ok & torch.isfinite(h_dev) & (h_dev > 0)
            use = torch.where((inf.sum(1) >= _MIN_AFFINE)[:, None], inf, ok)
        A, coef = _fit_depth_affine(self, a, ok, use)
        pred, lo, hi = _affine_bounds(A, coef, use)
        if use is not ok:
            has = use.any(dim=1, keepdim=True)
            pred = torch.where(use | ~has, pred, pred.clamp(min=lo, max=hi))
        fit = torch.expm1(pred).to(a.dtype)
        a.copy_(torch.where(ok, fit, a))

    def _stage_weights(self, params, clamp_max, chunk_rows):
        """Set photometric and visibility per-lane weights for one stage."""
        self._vis_pw = None
        self._photo_stage(params, clamp_max, chunk_rows)
        vis = getattr(self, "_vis", None)
        if vis is not None and not getattr(self, "_fstage", None):
            vw = visible_edges(self, params, vis)
            pw = getattr(self, "_pw", None)
            if pw is not None and self._site is not None:
                pw.mul_(vw)
            else:
                self._vis_pw = vw

    def _refit_depth(self, params, clamp_max, huber_delta, chunk_rows, iters=5):
        """Gauss-Newton on the per-edge depth alone (cameras frozen).

        Each edge's correction is its own one-unknown problem, so the step
        is the Schur back-substitution with a zero camera step,
        ``dl = -g_l / (h_ll (1 + lam) + floor)`` (:func:`lm_helpers.solve.
        solve_schur`), damped like LM and accepted when the cost drops.

        Why: after :meth:`_project_depth_field`, the edges whose residual
        exceeds the following stages' clamp are saturated (zero weight), so
        their depth is never re-fitted and they stay outliers into the
        feature stage (ETH3D door: the per-edge spread recovers to 0.014 of
        0.018, the feature stage gains +0.2 instead of +2.0). Re-fitting at
        4x the last clamp with the cameras frozen reaches them without
        moving a camera back (lounge keeps its gain): door 92.4 -> 94.7,
        the other scenes within 0.3; 2x the clamp does nothing, 8-16x and
        15 steps no more.
        """
        kw = {
            "clamp_max": clamp_max,
            "huber_delta": huber_delta,
            "chunk_rows": chunk_rows,
        }
        zero = torch.zeros(self.n_cam_params, dtype=torch.float64, device=self.device)
        lam = 1e-3
        self._stage_weights(params, clamp_max, chunk_rows)
        prev_rc = {}
        cost, _, _, land = self._evaluate(
            params, True, landmarks=True, row_cost=prev_rc, depth_only=True, **kw
        )
        for it in range(iters):
            base_active = self._active_rows(prev_rc)
            floor = 1e-5 * land["h"].max().clamp(min=1e-30)
            dl = -land["g"] / (land["h"] * (1 + lam) + floor)
            cand = self._retract(params, (zero, dl))
            row_cost = {}
            c_new = self._evaluate(cand, False, row_cost=row_cost, **kw)[0]
            c_new = self._guard_candidate(
                cand, c_new, row_cost, base_active, kw, check_depth=True
            )
            c_val = float(c_new)
            if math.isfinite(c_val) and c_val < float(cost):
                params, lam, prev_rc = cand, max(lam / 10, 1e-6), row_cost
                if it + 1 < iters:
                    # The depth-only pass reuses the trial point's row costs,
                    # as the LM loop's _refresh does.
                    cost, _, _, land = self._evaluate(
                        params,
                        True,
                        landmarks=True,
                        row_cost=row_cost,
                        depth_only=True,
                        **kw,
                    )
            else:
                lam *= 10
        self._vis_pw = None
        return params

    def _write_back(self, params):
        """Copy the LM state into the pose, camera and depth modules.

        Export, AUC and reprojection error are EPO's own and read those
        modules, not ``lm_params``.
        """
        R = quat_to_rotmat(params["q"])
        poses = self.poses
        poses.R_param.data.copy_(R)
        if poses._R_orth is not None:
            poses._R_orth = R.clone()
        poses.t_param.data.copy_((params["t"] - poses.t_mean) / poses.t_scale)
        poses.t_offset.data.zero_()
        poses.update_all_matrices()
        self.intrinsics.params.data.copy_(params["alpha"][:, None])
        self.intrinsics.k_params[:, 1:3] = params["c"]
        self.intrinsics.update_all_matrices()
        self._write_back_lens(params)
        self.sampled_depth.params.data[..., 0] = params["a"]
        self.sampled_depth.params.data[..., 1] = 0.0

    def _write_back_lens(self, params):
        """The radial terms, where the export reads them (``lm_k1``, ``lm_k2``)
        and the flag that has the exported points undistorted (``_k1_on``).

        Alone, for an instance that holds a known lens and is exported without
        a solve: nothing else has written them then.
        """
        self.lm_k1 = (
            params["k1"].detach().clone()
            if "k1" in params
            else torch.zeros_like(params["alpha"])
        )
        self.lm_k2 = params["k2"].detach().clone() if "k2" in params else None
        self._k1_on = bool((self.lm_k1 != 0).any()) or (
            self.lm_k2 is not None and bool((self.lm_k2 != 0).any())
        )

    def compute_edges_3D(self, batch_size=None):
        """EPO's edge unprojection, on undistorted pixels when ``k1`` or ``k2 != 0``.

        EPO's unprojection is pinhole; with a self-calibrated radial term the
        edge pixels are first moved to where a pinhole camera would see them,
        so the exported points match the exported ``SIMPLE_RADIAL`` cameras.
        """
        # A flag, not a read of k1: the warm start's EPO loop captures this
        # call in a CUDA graph, where a device-to-host read is illegal.
        if not getattr(self, "_k1_on", False):
            return super().compute_edges_3D(batch_size)
        k1 = self.lm_params.get("k1")
        if k1 is None:
            k1 = torch.zeros_like(self.lm_params["alpha"])
        edges = self.edges_padded.params
        cams = self.images_cams_ids[:, 1]
        k = self.intrinsics.k_params[cams]
        f = (k[:, 0] * (1 + self.lm_params["alpha"][cams]))[:, None]
        fy = f * self.intrinsics.aspect[cams][:, None]
        k2 = self.lm_params.get("k2")
        xu, yu = _undistort(
            (edges[..., 0] - k[:, 1:2]) / f, (edges[..., 1] - k[:, 2:3]) / fy,
            k1[cams][:, None], k2=None if k2 is None else k2[cams][:, None],
        )  # fmt: skip
        undistorted = torch.stack([k[:, 1:2] + f * xu, k[:, 2:3] + fy * yu], -1)
        self.edges_padded.params = undistorted.to(edges.dtype)
        try:
            return super().compute_edges_3D(batch_size)
        finally:
            self.edges_padded.params = edges

    def _track_auc(self, params, gt_path, opt, step):
        """Export + AUC at ``step``; returns the wall time spent (excluded)."""
        t0 = time.perf_counter()
        self._write_back(params)
        self.to_colmap(opt, save_points=False, verbose=False)
        self.compute_auc(opt, gt_path, step)
        return time.perf_counter() - t0

    # ------------------------------------------------------------------
    # LM loop
    # ------------------------------------------------------------------
    def _active_rows(self, row_cost):
        """Boolean mask of positive-weight rows with at least one valid edge."""
        if not row_cost or "cnt" not in row_cost:
            return None
        active = row_cost["cnt"] > 0
        rows = getattr(self, "_rows", None)
        w = rows.get("w") if isinstance(rows, dict) else None
        if w is not None:
            active = active & (w > 0)
        return active

    def _empty_row_penalty(self, dropped, cost_kw):
        """Saturation ceiling added for previously active rows emptied by a step.

        A directed row with ``cnt == 0`` scores ``0.0`` in ``lm_system`` (from
        ``0 / clamp(0, min=1)``). Penalizing only rows that dropped from
        ``cnt > 0`` to ``cnt == 0`` at the stage's saturation ceiling
        (``huber(clamp_max, huber_delta)`` in DT stages, ``cutoff**2 / 6`` in
        the feature stage) blocks camera-disconnection escapes without inflating
        ``cost`` for pre-existing empty viewgraph rows or hard-vetoing a single
        fringe row.
        """
        if dropped is None or dropped.numel() == 0:
            return 0.0
        rows = getattr(self, "_rows", None)
        w = rows.get("w") if isinstance(rows, dict) else None
        fs = getattr(self, "_fstage", None)
        if fs is not None:
            cut = fs["cutoff_buf"] if "cutoff_buf" in fs else fs.get("cutoff")
            if cut is None:
                return 0.0
            if torch.is_tensor(cut):
                c64 = cut.double()
                ceil = torch.where(
                    torch.isfinite(c64), c64 * c64 * ((1.0 + 1e-5) / 6.0), 0.0
                )
            else:
                cf = float(cut)
                if not math.isfinite(cf):
                    return 0.0
                ceil = cf * cf * ((1.0 + 1e-5) / 6.0)
        else:
            c_max = float(cost_kw.get("clamp_max", 0.0))
            delta = float(cost_kw.get("huber_delta", 0.0))
            h_max = (
                0.5 * c_max * c_max if c_max <= delta else delta * (c_max - 0.5 * delta)
            )
            ceil = h_max * (1.0 + 1e-5)
        term = (
            torch.where(dropped, ceil, 0.0)
            if torch.is_tensor(ceil)
            else dropped.to(torch.float64) * ceil
        )
        if w is not None:
            term = term * w.double()
        return term.sum() / self.num_pairs

    def _infeasible(self, cand, row_cost=None, base_active=None, check_depth=False):
        """Device scalar bool: ``cand`` violates focal, depth, or support bounds."""
        bad = None
        if "alpha" in cand:
            a = cand["alpha"]
            bad = ~(a.isfinite() & (1.0 + a > 0.0)).all()
        if check_depth and getattr(self, "pad_masks", None) is not None and "a" in cand:
            pad = self.pad_masks.params
            if getattr(self, "free_mask", None) is not None:
                pad = pad & self.free_mask[:, None]
            z = self.sampled_depth.depth
            live_z = pad & torch.isfinite(z) & (z > 0.0)
            zp = z * (1.0 + cand["a"])
            n_live = live_z.sum(1)
            n_nonpos = (live_z & (zp <= 0.0)).sum(1)
            bad_d = (live_z & ~torch.isfinite(zp)).any() | (
                (n_live > 0) & (2 * n_nonpos >= n_live)
            ).any()
            bad = bad_d if bad is None else (bad | bad_d)
        if base_active is not None and row_cost and "cnt" in row_cost:
            cand_active = self._active_rows(row_cost)
            if cand_active is not None:
                collapsed = base_active.any() & ~cand_active.any()
                bad = collapsed if bad is None else (bad | collapsed)
        return bad

    def _guard_candidate(
        self, cand, cost, row_cost, base_active, cost_kw, check_depth=False
    ):
        """Apply dropped-row ceiling penalty and feasibility guards to ``cost``."""
        if base_active is not None and row_cost and "cnt" in row_cost:
            dropped = base_active & (row_cost["cnt"] == 0)
            cost = cost + self._empty_row_penalty(dropped, cost_kw)
        bad = self._infeasible(cand, row_cost, base_active, check_depth=check_depth)
        if bad is not None:
            cost = torch.where(bad, cost.new_full((), float("inf")), cost)
        return cost

    def _line_search(
        self,
        params,
        delta,
        cost,
        scale,
        cost_kw,
        check=None,
        reads=None,
        s_max=64.0,
        base_active=None,
        check_depth=False,
    ):
        """Geometric search of the step length along ``delta``.

        The DT residual is piecewise linear, so the IRLS Gauss-Newton model
        overestimates curvature and its unit step is typically 4-16x too
        short (the cost keeps falling linearly along the direction). Starting
        from the previous iteration's scale, the step is doubled while the
        cost keeps improving, or halved until it does. Each probe is a
        cost-only pass (~1/4 of a Jacobian pass).

        Returns ``(candidate params, its cost, scale, its row costs, (its
        cost, the input cost) as floats)`` (the row costs as ``lm_system``'s
        ``row_cost``); the candidate's cost is not lower than the input when
        no probe improved (rejection). Every comparison is on costs read
        back to the host (float64, as the device would compare them). With a
        solve's ``check`` (:meth:`_solve`), it is read with the first probe;
        ``None`` is returned if it fails. ``reads``: :meth:`_reads_key`, if
        the caller has it.
        """
        # One graph lookup per line search: its key walks every row and
        # per-image tensor, and nothing it covers changes between probes.
        fs = getattr(self, "_fstage", None)
        ps = None if fs is None else fs.get("_cur_probe_stats")
        lst = None if fs is None else fs.get("list")
        ho_list_ok = (lst is None) or ("csr_p" in lst)
        ho = None if (fs is None or not ho_list_ok) else fs.get("handoff")
        graph = None
        graph_h = None
        if self._triton_rows():
            keys_p = sorted(params)
            if ho is not None:
                graph_h = self._probe_graph(
                    keys_p, params, delta, cost_kw, reads, write_handoff=True
                )
            else:
                graph = self._probe_graph(keys_p, params, delta, cost_kw, reads)
        s_min = 1 / 64
        if fs is not None:
            # A smooth (featuremetric) residual: its Gauss-Newton step is not
            # the DT residual's 4-16x underestimate (unit steps, as Ceres' LM,
            # unless the stage's "s_max" lets the search lengthen them).
            s_max = fs.get("s_max", 1.0)
            s_min = 1 / 8

        def evaluate(sc, write_h=False):
            nonlocal graph
            probe_kw = (
                {"base_active": base_active, "check_depth": check_depth}
                if (base_active is not None or check_depth)
                else {}
            )
            if write_h and ho is not None:
                res = self._probe(params, delta, sc, cost_kw, graph_h, **probe_kw)
                gen = ho["next_gen"]
                ho["next_gen"] = gen + 1
                ho["buf_gen"] = gen
                ho["buf_pass"] = ho["pass_id"]
                return res, gen
            if ho is not None and graph is None and self._triton_rows():
                graph = self._probe_graph(sorted(params), params, delta, cost_kw, reads)
            return self._probe(params, delta, sc, cost_kw, graph, **probe_kw), -1

        best_s = scale
        while best_s > s_max and best_s > s_min:
            best_s /= 2
        (best_p, best_c, best_r), best_gen = evaluate(best_s, write_h=ho is not None)
        if ps is not None:
            ps["N_initial"] += 1
        read = torch.stack([best_c, cost])
        if check is not None:
            *check, bc, c0 = torch.cat([check, read]).tolist()
            if not check_ok(check):
                if ps is not None:
                    ps["N_discard"] += 1
                if ho is not None:
                    ho["buf_gen"] = -1
                    ho["acc_gen"] = -1
                    ho.pop("_cand_gen", None)
                return None
        else:
            bc, c0 = read.tolist()
        if math.isfinite(bc) and bc < c0:
            # The last length still helps: double while the cost keeps
            # falling (the probe that stops it is discarded). In feature_stage,
            # pause speculative super-unit expansion (scale >= 1) after 5
            # consecutive failed attempts in the current pass. Speculative
            # expand probes run with write_h=False so failed expansions leave
            # the initial candidate's handoff buffer intact; a successful
            # expansion sets best_gen=-1 so _jacobian falls back cleanly.
            if fs is not None:
                expanded = False
                if (
                    best_s * 2 <= s_max
                    and best_s >= 1.0
                    and fs.get("_exp_fails", 0) >= 5
                ):
                    if ps is not None:
                        ps["N_paused"] += 1
                while best_s * 2 <= s_max and (
                    best_s < 1.0 or fs.get("_exp_fails", 0) < 5
                ):
                    (p2, c2, r2), g2 = evaluate(best_s * 2, write_h=False)
                    if ps is not None:
                        ps["N_expand"] += 1
                    c2f = c2.item()
                    if not math.isfinite(c2f) or not c2f < bc:
                        if not expanded and best_s >= 1.0:
                            fs["_exp_fails"] = fs.get("_exp_fails", 0) + 1
                        break
                    expanded = True
                    fs["_exp_fails"] = 0
                    best_s, best_p, best_c, best_r, bc = best_s * 2, p2, c2, r2, c2f
                    best_gen = g2
            else:
                while best_s * 2 <= s_max:
                    (p2, c2, r2), _ = evaluate(best_s * 2, write_h=False)
                    c2f = c2.item()
                    if not math.isfinite(c2f) or not c2f < bc:
                        break
                    best_s, best_p, best_c, best_r, bc = best_s * 2, p2, c2, r2, c2f
        else:
            if fs is not None:
                fs["_exp_fails"] = 0
            # Too long: halve until the cost falls, down to s_min. If none
            # helps, the caller rejects the step and raises the damping.
            while best_s > s_min:
                best_s /= 2
                (best_p, best_c, best_r), best_gen = evaluate(
                    best_s, write_h=ho is not None
                )
                if ps is not None:
                    ps["N_shrink"] += 1
                bc = best_c.item()
                if math.isfinite(bc) and bc < c0:
                    break
        if ho is not None:
            ho["_cand_gen"] = best_gen
        return best_p, best_c, best_s, best_r, (bc, c0)

    def _probe(
        self,
        params,
        delta,
        scale,
        cost_kw,
        graph=None,
        base_active=None,
        check_depth=False,
    ):
        """The candidate ``scale`` along ``delta``: ``(params, cost, row
        costs)`` (the last as ``lm_system``'s ``row_cost``).

        On the Triton path it is replayed from a CUDA graph captured once
        per clamp stage (:mod:`lm_helpers.graph`), with the same result;
        ``graph`` is that graph when the caller already looked it up.
        """
        if not self._triton_rows():
            cand, row_cost = self._retract(params, delta, scale), {}
            cost = self._evaluate(cand, False, row_cost=row_cost, **cost_kw)[0]
        else:
            keys = sorted(params)
            if graph is None:
                graph = self._probe_graph(keys, params, delta, cost_kw)
            out = graph(*(params[k] for k in keys), *delta, self._scale_t[scale])
            cost, c, cnt = out[len(keys) :]
            row_cost = {"c": c, "cnt": cnt}
            cand = dict(zip(keys, out, strict=False))
        cost = self._guard_candidate(
            cand, cost, row_cost, base_active, cost_kw, check_depth=check_depth
        )
        return cand, cost, row_cost

    def _new_probe_graph(self):
        """No probe graph yet, and the line search's step scales (powers of
        two) as the device scalars the graph takes (see :meth:`_probe`).
        """
        scales = [2.0**k for k in range(-6, 7)]
        self._scale_t = dict(
            zip(scales, torch.tensor(scales, device=self.device), strict=False)
        )
        self._drop_graphs()

    def _probe_graph(
        self, keys, params, delta, cost_kw, reads=None, write_handoff=False
    ):
        """The probe's graph for the current stage, captured on first use.

        Captured again whenever anything it bakes in changes
        (:func:`lm_helpers.graph.address_key`): the shapes, the clamp /
        Huber threshold, the rows and their weights, levels and bins, the
        per-image inputs (the fine stage replaces them; the mutual check
        edits ``pad`` in place, which a replay sees), the cost
        normaliser or the priors. With ``write_handoff``, captures into a
        separate slot whose kernel populates the persistent featuremetric
        handoff side buffer in place (never returned in graph outputs).
        """
        tensors = (*(params[k] for k in keys), *delta)
        key = self._pass_key(keys, tensors, cost_kw, reads)
        g_attr, k_attr = (
            ("_graph_h", "_graph_h_key") if write_handoff else ("_graph", "_graph_key")
        )
        if getattr(self, k_attr, None) != key:
            setattr(self, g_attr, None)  # free the old graph's memory first
            n = len(keys)

            def fn(*xs):
                cand = self._retract(
                    dict(zip(keys, xs, strict=False)), xs[n:-1], xs[-1]
                )
                row_cost = {}
                cost = self._evaluate(cand, False, row_cost=row_cost, **cost_kw)[0]
                return (*(cand[k] for k in keys), cost, row_cost["c"], row_cost["cnt"])

            inputs = [*(params[k] for k in keys), *delta, self._scale_t[1.0]]
            fs = getattr(self, "_fstage", None)
            prev_hw = None if fs is None else fs.get("handoff_write")
            if write_handoff and fs is not None and fs.get("handoff") is not None:
                fs["handoff_write"] = fs["handoff"]["buf"]
            try:
                setattr(self, g_attr, ReplayGraph(fn, inputs, warmup=1))
            finally:
                if fs is not None:
                    fs["handoff_write"] = prev_hw
            setattr(self, k_attr, key)
        return getattr(self, g_attr)

    def _pass_key(self, keys, tensors, cost_kw, reads=None):
        """What a graph of a pass over the rows bakes in (see
        :meth:`_probe_graph`): the shapes of its inputs ``tensors``, the
        clamp / Huber threshold and :meth:`_reads_key` (``reads``, when the
        caller already has it: an LM iteration computes it once for its
        probe and Jacobian graphs).
        """
        shapes = [(x.shape, x.dtype) for x in tensors]
        key = (tuple(keys), tuple(shapes), tuple(sorted(cost_kw.items())))
        return key + (self._reads_key() if reads is None else reads)

    def _reads_key(self):
        """What every pass over the rows reads: the rows, the per-image inputs
        and the priors (by address, :func:`lm_helpers.graph.address_key`),
        the cost normaliser and the prior settings. Walks ~200 entries:
        valid only until the next change of the rows or inputs.
        """
        prior = (
            getattr(self, "_prior_ref", None),
            self._pp_prior,
            getattr(self, "_img_lens", None),
        )
        geo = self._geo()
        fs = geo.get("feat")
        feat_reads = None
        if fs is not None:
            lst = fs.get("list")
            list_reads = (
                None
                if lst is None
                else (
                    lst.get("idx"),
                    lst.get("csr_p"),
                    lst.get("csr_off"),
                    lst["nidx"],
                    lst["n_off"],
                    lst.get("mask"),
                    lst.get("live"),
                    fs.get("list_generation", 0),
                )
            )
            ho = fs.get("handoff")
            feat_reads = (
                fs["maps"],
                fs["mask"],
                fs["src"],
                fs["scale"],
                fs["pad"],
                fs.get("cutoff_buf"),
                None if "cutoff_buf" in fs else fs.get("cutoff"),
                fs.get("ray_x"),
                fs.get("ray_y"),
                fs.get("ray_valid"),
                fs.get("slot_map"),
                None if ho is None else ho["buf"],
                list_reads,
            )
        reads = (self._rows, geo, feat_reads, *prior)
        scalars = (self.num_pairs, self.n_params, self.sampled_depth.min_depth)
        scalars += (
            getattr(self, "_prior_on", False),
            getattr(self, "_prior_sigma", 0),
            bool(
                getattr(self, "_hold_intr", False)
                and getattr(self, "_fstage", None) is not None
            ),
            int(getattr(self, "_n_lens", 0)),
            bool(fs is not None and fs.get("row_src", False)),
            bool(
                fs is None
                and dt_tgt_eligible(
                    geo["dt_fields"], geo.get("dt_k", 1), geo.get("site")
                )
            ),
        )
        return address_key(reads), scalars

    def _drop_graphs(self, keep_land=False):
        """Free the probe, Jacobian and solve graphs, then their shared V
        (unless ``keep_land``).
        """
        self._graph = self._graph_key = None
        self._graph_h = self._graph_h_key = None
        self._jac_graphs, self._solve_graph = {}, {}
        self._last_h = None
        rows = getattr(self, "_rows", None)
        if rows is not None and "land_buf" in rows:
            if keep_land:
                rows["land_buf"].pop("list_gen", None)
            else:
                rows["land_buf"].clear()

    def _graphs_small(self):
        """Whether Jacobian passes and camera solves replay from CUDA graphs:
        on the Triton path, while the camera-depth coupling ``V`` takes at
        most 1 GiB.

        Why: on small systems a pass is ~100 small kernels behind ~1 ms of
        host dispatch, which a replay removes. A graph keeps its buffers
        (``V`` and the solve's temporaries) for the whole stage, and on large
        systems the GPU work hides the dispatch anyway.
        """
        if not self._triton_rows():
            return False
        n_v = self._rows["land_gidx"].shape[0] * self.edges_padded.params.shape[1]
        return n_v * 4 <= 2**30

    def _jacobian(
        self, params, landmarks, row_cost, cost_kw, reads=None, scale_only=False
    ):
        """``_evaluate(params, True, landmarks, row_cost)``: ``(cost, H, g,
        land)``, the same values, replayed from a CUDA graph on small systems
        (:meth:`_graphs_small`).

        A graph is captured on the second pass with the same key
        (:meth:`_pass_key`), the first running eagerly (it fills the caches
        a capture must find: scatter plans, row segments). Without
        ``row_cost`` the rows are scored first by a cost pass, as the
        Jacobian pass would (the same values, see :func:`lm_system`). A
        replay's outputs are the graph's own buffers, which its next replay
        overwrites: LM reads a pass's system only until the next pass.
        ``reads``: :meth:`_reads_key`, if the caller has it.
        """
        can_scale = (
            bool(scale_only)
            and not landmarks
            and self._triton_rows()
            and getattr(self, "_fstage", None) is None
            and getattr(self, "_img_lens", None) is not None
        )
        if scale_only and not can_scale:
            landmarks = True
        scale_only = can_scale

        fs = getattr(self, "_fstage", None)
        lst = None if fs is None else fs.get("list")
        ho_list_ok = (lst is None) or ("csr_p" in lst)
        ho = None if (fs is None or not ho_list_ok) else fs.get("handoff")
        read_ho = bool(
            ho is not None
            and getattr(self, "_hold_intr", False)
            and self._triton_rows()
            and not scale_only
            and row_cost is not None
            and "c" in row_cost
            and ho["acc_gen"] >= 0
            and ho["acc_gen"] == ho["buf_gen"]
            and ho["buf_pass"] == ho["pass_id"]
        )
        if ho is not None:
            # Consume handoff at most once; any mismatch falls back cleanly.
            ho["acc_gen"] = -1
            ps = fs.get("_cur_probe_stats")
            if ps is not None and row_cost is not None and "c" in row_cost:
                ps["N_handoff_hit" if read_ho else "N_handoff_miss"] += 1

        def eager():
            return self._evaluate(
                params,
                True,
                landmarks=landmarks,
                row_cost=row_cost,
                scale_only=scale_only,
                **cost_kw,
            )

        prev_hr = None if fs is None else fs.get("handoff_read")
        if read_ho:
            fs["handoff_read"] = ho["buf"]
        try:
            if landmarks and "land_buf" in self._rows:
                buf = self._rows["land_buf"]
                pose_only = bool(
                    getattr(self, "_hold_intr", False)
                    and getattr(self, "_fstage", None) is not None
                )
                if not pose_only:
                    buf["intr_zero"] = False
                elif not buf.get("intr_zero") and "V" in buf:
                    intr_rows = self._rows.get("land_intr")
                    if intr_rows is None:
                        lg = self._rows["land_gidx"]
                        intr_rows = self._rows["land_intr"] = torch.nonzero(
                            lg >= self._n_pose, as_tuple=False
                        ).squeeze(1)
                    if intr_rows.numel():
                        buf["V"].index_fill_(0, intr_rows, 0.0)
                    buf["intr_zero"] = True
            if not self._graphs_small():
                return eager()
            if not row_cost or "c" not in row_cost:
                row_cost = {} if row_cost is None else row_cost
                self._evaluate(params, False, row_cost=row_cost, **cost_kw)
            keys = sorted(params)
            inputs = [*(params[k] for k in keys), row_cost["c"], row_cost["cnt"]]
            key = self._pass_key(keys, inputs, cost_kw, reads)
            gmode = (
                (bool(landmarks), bool(scale_only), True)
                if read_ho
                else (bool(landmarks), bool(scale_only))
            )
            ent = self._jac_graphs.get(gmode)
            if ent is None or ent[0] != key:
                if (
                    ent is not None
                    and ent[1] is not None
                    and isinstance(self._solve_graph, dict)
                ):
                    self._solve_graph.pop(id(ent[1]), None)
                self._jac_graphs[gmode] = [key, None]  # seen once
                return eager()
            if ent[1] is None:
                n, hold = len(keys), {}

                def fn(*xs):
                    rc = {"c": xs[n], "cnt": xs[n + 1]}
                    p = dict(zip(keys, xs[:n], strict=True))
                    out = self._evaluate(
                        p,
                        True,
                        landmarks=landmarks,
                        row_cost=rc,
                        scale_only=scale_only,
                        **cost_kw,
                    )
                    hold["out"] = out  # the capture's: the graph's buffers
                    land = out[3] or {}
                    return (*out[:3], *(v for v in land.values() if torch.is_tensor(v)))

                ent[1] = ReplayGraph(fn, inputs, warmup=0, clone=False)
                ent[1].result = hold["out"]
            ent[1](*inputs)
            return ent[1].result
        finally:
            if fs is not None:
                fs["handoff_read"] = prev_hr

    def _solve(self, state, idx, schur):
        """The damped camera step (:func:`solve_damped`, or :func:`solve_schur`
        with the per-pixel depths), replayed from a CUDA graph when the system
        is a Jacobian graph's (:meth:`_jacobian`).

        The graph runs the solve's first, float32 attempt with its
        back-substitution, and the host reads the attempt's check as the
        eager solve does; if it fails, the eager solve runs from the start,
        so the step is the eager one either way. Captured on the second solve
        of the same system graph and active set. With ``state["defer"]`` the
        check is left unread in ``state["check"]`` (the line search reads it
        with its first probe, :meth:`_lm_step`); ``state["eager"]`` asks for
        the eager solve.
        """
        H, g, land, lam = state["H"], state["g"], state["land"], state["lam"]
        split = getattr(self, "_split_depth_step", True) and schur and idx.numel() > 0
        key = (schur, split)
        fsc = getattr(self, "_floor_scale", None)

        def eager():
            if schur:
                return solve_schur(H, g, land, lam, idx, split=split, floor_scale=fsc)
            return solve_damped(H, g, lam, idx, floor_scale=fsc)

        if state.pop("eager", False) or idx.numel() == 0:
            return eager()

        owner = next(
            (e[1] for e in self._jac_graphs.values() if e[1] is not None
             and e[1].result[1] is H),
            None,
        )  # fmt: skip
        if owner is None:
            return eager()
        if not isinstance(self._solve_graph, dict):
            self._solve_graph = {}
        oid = id(owner)
        ent = self._solve_graph.get(oid)
        if ent is None or ent[0] is not owner or ent[1] is not idx or ent[2] != key:
            self._solve_graph[oid] = [owner, idx, key, None]  # seen once
            return eager()
        lam_t = torch.full((), lam, dtype=torch.float64, device=H.device)
        if ent[3] is None:

            def fn(lam_t):
                if schur:
                    return solve_schur_try(
                        H, g, land, lam_t, idx, split=split, floor_scale=fsc
                    )
                return solve_damped_try(H, g, lam_t, idx, floor_scale=fsc)

            ent[3] = ReplayGraph(fn, [lam_t], warmup=0)
        *step, check = ent[3](lam_t)
        if state.get("defer"):
            state["check"] = check
        elif not check_ok(check):
            return eager()
        return tuple(step) if schur else step[0]

    def _lm_step(self, state, active, depth_active, cost_kw):
        """One LM iteration on ``state`` (dict); returns ``(accepted, rel)``.

        ``state`` carries ``params, cost, H, g, land, lam, scale, probe`` and
        is updated in place. An accepted step moves ``params``, takes the
        probe's cost and row costs (``probe``) and drops ``H``, ``g``,
        ``land``: the caller rebuilds them (:meth:`_refresh`) only if another
        iteration follows.
        """
        # The line search reads a graphed solve's check with its first probe
        # (one host read for both, the probe queued behind the solve); if
        # the check fails, the probe is dropped and the eager solve runs, as
        # it would have without the deferral.
        state["defer"] = True
        delta = self._direction(state, active, depth_active)
        fs = getattr(self, "_fstage", None)
        ps = None if fs is None else fs.get("_cur_probe_stats")
        prev_scale = state["scale"]
        base_active = self._active_rows(state.get("probe"))
        # The rows and inputs do not change within an iteration: one
        # walk of them keys this iteration's probe and Jacobian graphs.
        reads = state["reads"] = self._reads_key()
        args = (state["params"], delta, state["cost"], state["scale"], cost_kw)
        found = self._line_search(
            *args,
            state.pop("check", None),
            reads,
            base_active=base_active,
            check_depth=depth_active,
        )
        if found is None:
            if ps is not None:
                ps["N_resolve"] += 1
            state["eager"] = True
            delta = self._direction(state, active, depth_active)
            found = self._line_search(
                *args[:1],
                delta,
                *args[2:],
                reads=reads,
                base_active=base_active,
                check_depth=depth_active,
            )
        cand, cost_new, state["scale"], probe, (c_new, c_old) = found
        accepted = math.isfinite(c_new) and c_new < c_old
        if ps is not None:
            ps["N_accepted" if accepted else "N_rejected"] += 1
        ho = None if fs is None else fs.get("handoff")
        if ho is not None:
            cand_gen = ho.pop("_cand_gen", -1)
            if accepted:
                ho["acc_gen"] = cand_gen
            else:
                ho["acc_gen"] = -1
                ho["buf_gen"] = -1
        rel = (c_old - c_new) / c_old if accepted else 0.0
        if accepted:
            # The next direction needs H and g at the new point: the one
            # Jacobian pass of an iteration, which the caller runs once it
            # knows that one follows. A rejected step skips it and re-solves
            # the old system with more damping.
            state["params"], state["cost"], state["probe"] = cand, cost_new, probe
            state["H"] = state["g"] = state["land"] = None
            state.pop("_scale_cache", None)
            # Marquardt: trust the Gauss-Newton model more after a success,
            # less after a failure.
            state["lam"] = max(state["lam"] / 10.0, _LAMBDA_MIN)
        else:
            state["lam"] *= 10.0
        if not accepted and fs is not None:
            # Do not carry the collapsed shrink floor into the next higher-
            # damping iteration (M1); restart from min(1.0, prev_scale).
            state["scale"] = min(1.0, prev_scale)
        return accepted, rel

    def _phase_land_mode(self, phase, keep_h=False):
        """Return ``(landmarks, scale_only)`` for ``phase``."""
        if phase == 1:
            return True, False
        if self._scale_active(False):
            return (True, False) if keep_h else (False, True)
        return False, False

    def _run_stage(self, params, clamp_max, stage, step0, max_iters, auc, **o):
        """LM iterations for one clamp value; returns ``(params, step, auc_time)``.

        Runs the phase schedule (pose, then pose + depth) with the damping and
        line-search scale restarted. A phase ends after two consecutive
        accepted steps below ``_RTOL`` relative decrease (or when the damping
        exceeds ``_LAMBDA_MAX``); the stage ends with the last phase or at
        ``step0 + max_iters``. ``auc`` is ``(gt_path, opt, auc_every)``.
        """
        self._last_h = None
        self._set_floor_scale(params)
        keep_h = o.pop("keep_h", False)
        chunk_rows = o.get("chunk_rows", _CHUNK_ROWS)
        cost_kw = {
            "clamp_max": clamp_max,
            "huber_delta": o["huber_delta"],
            "chunk_rows": chunk_rows,
        }
        # Phase 0 moves the cameras only (the depth is frozen and its terms
        # are not even built); phase 1 also moves the per-edge depth.
        phase = 1 if o["schedule"] == "joint" and self._depth_free else 0
        active = self._active_mask()
        land_on, scale_on = self._phase_land_mode(phase, keep_h=keep_h)
        self._stage_weights(params, clamp_max, chunk_rows)
        probe0 = {}
        cost, H, g, land = self._jacobian(
            params, land_on, probe0, cost_kw, scale_only=scale_on
        )
        st = {"params": params, "cost": cost, "H": H, "g": g, "land": land}
        st.update(probe=probe0, active_idx=active.nonzero().squeeze(1))
        st.update(lam=_LAMBDA_INIT, scale=1.0, n_small=0)
        self.loss_list.append(float(cost))
        auc_time, step = 0.0, step0
        # The logged costs stay on the device until the stage ends (a copy,
        # as a later pass may reuse the tensor): reading each one back would
        # stall the host behind the Jacobian pass every iteration.
        n0, costs = len(self.lm_log), []
        last_h = land["h"] if keep_h and land is not None and "h" in land else None
        for step in range(step0 + 1, step0 + max_iters + 1):
            if keep_h and st["land"] is not None and "h" in st["land"]:
                last_h = st["land"]["h"]
            accepted, rel = self._lm_step(st, active, phase == 1, cost_kw)
            phase_done, switch = self._phase_end(
                st, accepted, rel, phase, o["schedule"]
            )
            more = step < step0 + max_iters  # another iteration may follow
            if accepted:
                # The system is built only when another iteration follows, as
                # in NVIDIA's cuNLS minimizer (github.com/nvidia-isaac/cuNLS,
                # cunls/minimizer/minimizer.cu).
                build = more and (switch or not phase_done)
                self._refresh(st, phase, build, switch, cost_kw, keep_h=keep_h)
            costs.append(st["cost"].detach().reshape(1).clone())
            log = (step, stage, phase, accepted, None, st["lam"], st["scale"])
            self.lm_log.append(log)
            if auc[0] is not None and accepted and step % auc[2] == 0:
                auc_time += self._track_auc(st["params"], auc[0], auc[1], step)
            if phase_done:
                logger.info(
                    "stage %d phase %d done at step %d (cost %.5f)",
                    stage, phase, step, float(st["cost"]),
                )  # fmt: skip
                if not switch:
                    break
                phase = 1
                active = self._depth_phase(st, more, cost_kw)
        if keep_h:
            if st["land"] is not None and "h" in st["land"]:
                last_h = st["land"]["h"]
            # Clone out of any ReplayGraph private CUDA pool before the next stage.
            self._last_h = None if last_h is None else last_h.clone()
        values = torch.cat(costs).tolist() if costs else []
        self.loss_list += values
        for i, c in enumerate(values, n0):
            self.lm_log[i] = (*self.lm_log[i][:4], c, *self.lm_log[i][5:])
        self._vis_pw = None
        return st["params"], step, auc_time

    def _phase_end(self, st, accepted, rel, phase, schedule):
        """Whether the phase ends after this step, and whether the depth
        phase follows it; counts the small steps in ``st["n_small"]``.

        Converged: two accepted steps in a row, each lowering the cost by
        less than ``_RTOL`` (relative), or the damping blew up (stuck).
        """
        st["n_small"] = st["n_small"] + 1 if accepted and rel < _RTOL else 0
        stuck = st["lam"] > _LAMBDA_MAX
        done = st["n_small"] >= 2 or (not accepted and stuck)
        switch = done and phase == 0 and self._depth_free
        return done, switch and schedule != "pose"

    def _refresh(self, st, phase, build, switch, cost_kw, keep_h=False):
        """After an accepted step: the cost at the new point, and the system
        there when ``build`` (another iteration follows).

        The system is built only when another iteration follows, as in
        NVIDIA's cuNLS minimizer (github.com/nvidia-isaac/cuNLS,
        cunls/minimizer/minimizer.cu). ``st["cost"]`` stays what the phase's
        Jacobian pass reports (see :meth:`_pass_cost`), bit for bit. At a
        phase ``switch`` the pass is built with the full depth terms.
        """
        cur = self._phase_land_mode(phase, keep_h=keep_h)
        dst = (True, False) if switch else cur
        # Off Triton, scale_only falls back to full landmarks, so a switch keeps
        # the same pass semantics without re-evaluating _pass_cost.
        eff_cur = (
            (True, False) if (cur == (False, True) and not self._triton_rows()) else cur
        )
        if build:
            # The Jacobian pass reuses the trial point's residual evaluation,
            # as Caspar does (Martens et al., arXiv 2605.30583).
            cost, st["H"], st["g"], st["land"] = self._jacobian(
                st["params"],
                dst[0],
                st["probe"],
                cost_kw,
                st.pop("reads", None),
                scale_only=dst[1],
            )
            st.pop("_scale_cache", None)
            if dst == eff_cur:  # this phase's own pass
                st["cost"] = cost
                return
        st["cost"] = self._pass_cost(st, cur[0], cost_kw, scale_only=cur[1])

    def _pass_cost(self, st, land_on, cost_kw, scale_only=False):
        """The cost a Jacobian pass at ``st["params"]`` reports, without one.

        On the Triton path every pass scores all rows in one batch
        (:func:`lm_helpers.system.lm_system`), so the probe's cost (in
        ``st``) is a pass's cost bit for bit, with or without the depth
        terms. The torch path computes the cost inside its Jacobian chain,
        so it runs the pass.
        """
        if not self._triton_rows():
            return self._evaluate(
                st["params"], True, landmarks=land_on, scale_only=scale_only, **cost_kw
            )[0]
        return st["cost"]

    def _triton_rows(self):
        """Whether :func:`lm_system` runs the Triton row kernels (as it decides)."""
        fused = True
        fs = getattr(self, "_fstage", None)
        if fs is not None and "maps" in fs:
            c = int(fs["maps"].shape[-1])
            fused = c > 0 and (c & (c - 1) == 0)
        return on_triton(self.edges_padded.params, when=fused)

    def _depth_phase(self, st, more, cost_kw):
        """Pose phase done: free the depth, restart damping and step length,
        and give ``st`` the system with the depth terms; returns the new
        active mask.

        The system already has them when the last pose step was accepted
        (:meth:`_refresh`), or when full landmarks were already built;
        otherwise (including after a ``scale_only`` pose phase) it is rebuilt,
        unless no iteration follows.
        """
        st["lam"], st["scale"], st["n_small"] = _LAMBDA_INIT, 1.0, 0
        if more and (st["land"] is None or "V" not in st["land"]):
            _, st["H"], st["g"], st["land"] = self._jacobian(
                st["params"], True, None, cost_kw
            )
            st.pop("_scale_cache", None)
        active = self._active_mask()
        st["active_idx"] = active.nonzero().squeeze(1)
        return active

    def _run_coarse(self, params, clamps, smooth, caps, auc, opts):
        """Run the coarse clamp stages (all but the last).

        ``smooth`` restricts the first stage's pose steps to a smooth field of
        the camera centres (:mod:`lm_helpers.smooth`). Runs within
        ``caps = (per_stage, coarse, total)`` iterations. Returns
        ``(params, step, auc_time)``.
        """
        if len(clamps) < 2:
            return params, 0, 0.0
        o = dict(opts, schedule="pose") if opts["schedule"] == "depth_last" else opts
        return self._coarse_start(params, clamps[:-1], smooth, 0, caps, auc, o)

    def _coarse_start(self, params, clamps, smooth, step, caps, auc, opts):
        """Run the coarse stages; returns ``(params, step, auc_time)``."""
        per_stage, coarse, total = caps
        end, auc_time = min(step + coarse, total), 0.0
        for stage, clamp in enumerate(clamps):
            iters = min(per_stage, end - step)
            if iters <= 0:
                break
            # The smooth start constrains its first stage only, with a basis
            # built from the poses that stage starts from.
            if smooth and stage == 0:
                self._smooth_Q = smooth_basis(quat_to_rotmat(params["q"]), params["t"])
            self._hold_intr = stage < _INTRINSICS_FROM
            params, step, dt = self._run_stage(
                params, clamp, stage, step, iters, auc, **opts
            )
            self._hold_intr = False
            self._smooth_Q = None
            auc_time += dt
        return params, step, auc_time

    def _check_last_stage_options(self, fine_edges, mutual, oriented=None):
        """Reject bad last-stage options before any work (see :meth:`forward`)."""
        canny = isinstance(self.edge_extractor, CannyEdgeDetector)
        if oriented is not None and not canny:
            raise ValueError("oriented: Canny edges only")
        if fine_edges is not None and bool(self.fixed_mask.any()):
            raise ValueError("fine_edges re-extracts every image: no fixed images")
        if fine_edges is not None and not canny:
            raise ValueError("fine_edges re-runs Canny: build with detector='canny'")
        if not (
            mutual is None
            or mutual is True
            or (isinstance(mutual, Mapping) and set(mutual) <= {"tau0", "kpar", "soft"})
        ):
            raise ValueError(
                f"mutual_check: None, True or tau0 / kpar / soft, got {mutual!r}"
            )

    def _last_stage(self, params, step, iters, auc, opts, last, prefix=""):
        """The last clamp stage: mutual check, then LM.

        ``last`` is ``(clamp, stage, mutual_check)`` (see :meth:`forward`).
        Returns ``(params, step, auc_time)`` like :meth:`_run_stage`; the
        fraction of edges the check drops goes to
        ``last_stage_info[prefix + "mutual_drop_frac"]``.
        """
        clamp, stage, mutual = last
        self._oriented_setup(params, clamp, opts, prefix)
        if mutual is not None:
            frac = self._mutual_check(params, {} if mutual is True else mutual)
            self.last_stage_info[prefix + "mutual_drop_frac"] = frac
            params = self._compact_edges(params)
        self._tangent_setup(params, clamp, opts, prefix)
        return self._run_stage(params, clamp, stage, step, iters, auc, **opts)

    def _check_tangent(self, cfg, fine_edges):
        """Validated ``tangent`` of :meth:`forward` (``None`` passes through)."""
        if cfg is None:
            return None
        cfg = dict(cfg)
        if cfg.get("stages", "anneal") not in ("last", "fine", "anneal"):
            raise ValueError("tangent stages must be 'last', 'fine' or 'anneal'")
        if cfg.get("stages") == "fine" and fine_edges is None:
            raise ValueError("tangent stages='fine' needs fine_edges")
        if not isinstance(self.edge_extractor, CannyEdgeDetector):
            raise ValueError(
                "tangent reads the Canny front end: build with detector='canny'"
            )
        return cfg

    def _tangent_setup(self, params, clamp, opts, prefix):
        """Build the point-to-tangent maps of the current edges (``tangent``)
        for the stage ``prefix`` starts, if the option covers it.

        ``prefix`` is ``""`` (last stage), ``"fine_"`` (``fine_edges`` stage)
        or ``"anneal_"`` (before the first anneal stage). The maps are per
        image (:func:`lm_helpers.tangent.site_maps`), so the edge compaction
        does not touch them; they are built after it so the kernel warm-up
        (untimed, as the oriented one) sees the final edge count. The build
        is timed as optimisation into ``rx_info[prefix + "t_tangent"]``.
        """
        cfg = getattr(self, "_tangent_cfg", None)
        if cfg is None:
            return
        first = {"last": "", "fine": "fine_", "anneal": "anneal_"}
        first = first[cfg.get("stages", "anneal")]
        if prefix == "anneal_":
            if self._site is not None:  # built at the last / fine stage, same edges
                return
        elif prefix == "fine_":
            if first == "anneal_":
                return
        elif first != "":
            return
        self._sync()
        t0 = time.perf_counter()
        canny = self.edge_extractor.canny
        self._ph_ctx = None  # keyed by the site maps' identity: built anew
        self._site = site_maps(
            self, canny.sigma[0], canny.kernel_size[0],
            self.dt_fields.params.shape[-2:], cfg.get("subpixel", True),
        )  # fmt: skip
        if getattr(self, "_ph_cfg", None) is None:
            self._fine_grey = None
        if cfg.get("source", False):
            # Sub-pixel source edges: edges_padded holds the integer pixels
            # here (re-extracted or compacted from them; oriented_fields and
            # the depth read them as integers before this point).
            xy, pad = self.edges_padded.params, self.pad_masks.params
            xy += source_shift(self._site, xy, pad)
        self._sync()
        self.rx_info[prefix + "t_tangent"] = time.perf_counter() - t0
        ph_cfg = getattr(self, "_ph_cfg", None)
        vis_on = getattr(self, "_vis", None) is not None and (
            ph_cfg is None or ph_cfg.get("weight") is None
        )
        pkey = self._triton_prime_key(params, vis_pw=vis_on)
        if pkey is None or pkey not in _TRITON_PRIMED:
            t1 = time.perf_counter()
            kw = {
                "clamp_max": clamp,
                "huber_delta": opts["huber_delta"],
                "chunk_rows": opts.get("chunk_rows", _CHUNK_ROWS),
            }
            self._prime_kernels(params, kw, vis_on)
            if pkey is not None:
                _TRITON_PRIMED.add(pkey)
            self._sync()
            self._on_untimed += time.perf_counter() - t1

    def _build_oriented_fields(self, cfg, prefix=""):
        """Build the binned oriented fields and source edge normals for ``cfg``."""
        canny = self.edge_extractor.canny
        K, pol, tol = cfg["bins"], cfg.get("polarity", True), cfg.get("tol", 2.0)
        hw = self.dt_fields.params.shape[-2:]
        fields, normals = oriented_fields(
            self, K, pol, tol, canny.sigma[0], canny.kernel_size[0], hw
        )
        if prefix == "fine_" and not getattr(self, "_fine_grey_for_tangent", False):
            self._fine_grey = None
        if getattr(self, "_lvl_dt", None) is not None and self._lvl_src:
            # magnified_attach's level slots get their own K oriented fields
            # (same rule as an image), after the images' N K: a level row's
            # field is (N + slot) K + bin, as its isotropic one is N + slot.
            lvl = oriented_level_fields(
                self._lvl_src, K, pol, tol, canny.sigma[0], canny.kernel_size[0], hw
            )
            fields = torch.cat([fields, lvl])
        return fields, normals

    @contextmanager
    def _prime_vis_pw(self, enable):
        """Temporarily set a dummy ``uint8`` visibility-weight mask for priming."""
        need = enable and getattr(self, "_vis_pw", None) is None
        if need:
            edges = self.edges_padded.params
            shape = (int(self._rows["src"].shape[0]), int(edges.shape[1]))
            self._vis_pw = torch.ones(shape, dtype=torch.uint8, device=edges.device)
        try:
            yield
        finally:
            if need:
                self._vis_pw = None

    def _prime_kernels(self, params, kw, vis_on, depth_only=False):
        """Run the active solver passes once under optional visibility priming."""
        with self._prime_vis_pw(vis_on):
            land = self._depth_free if depth_only else True
            self._evaluate(params, True, landmarks=land, **kw)
            self._evaluate(params, False, **kw)
            if not depth_only or self._depth_free:
                self._evaluate(params, True, landmarks=False, **kw)
                if depth_only and self._triton_rows():
                    self._evaluate(params, True, landmarks=True, depth_only=True, **kw)
                if (
                    self._triton_rows()
                    and getattr(self, "_cam_scale", False)
                    and getattr(self, "_fstage", None) is None
                    and getattr(self, "_img_lens", None) is not None
                ):
                    self._evaluate(params, True, landmarks=False, scale_only=True, **kw)

    def _triton_prime_key(self, params, vis_pw=False):
        """Process-wide Triton kernel specialization key, or ``None`` off Triton."""
        if not self._triton_rows():
            return None
        on = getattr(self, "_on", None)
        fs = getattr(self, "_fstage", None)
        dev_idx = self.edges_padded.params.device.index
        dt = on["fields"] if on is not None else self.dt_fields.params
        dt_k = 1 if on is None else int(on["k"])
        site = getattr(self, "_site", None)
        has_site = site is not None
        has_ph = has_site and getattr(self, "_ph", None) is not None and fs is None
        vis = getattr(self, "_vis_pw", None) if fs is None else None
        if vis is not None:
            pw_dtype = vis.dtype
        elif vis_pw and fs is None:
            pw_dtype = torch.uint8
        elif has_ph and getattr(self, "_pw", None) is not None:
            pw_dtype = self._pw.dtype
        else:
            pw_dtype = None
        dt_tgt = (fs is None) and dt_tgt_eligible(dt, dt_k, site)
        groups = self._rows["groups"]
        uniform_free = all(g[3] for g in groups) or not any(g[3] for g in groups)
        has_ppt = bool(self._rows["ext"] and "lvl" in self._rows)
        feat_c = fs["maps"].shape[-1] if fs is not None and "maps" in fs else 0
        return (
            dev_idx,
            dt.dtype,
            "k1" in params,
            "k2" in params,
            bool(self._rows["ext"]),
            on is not None,
            dt_k,
            has_site,
            has_ph,
            pw_dtype,
            getattr(self, "_edge_w", None) is not None and fs is None,
            fs is not None,
            feat_c,
            fs is not None and fs.get("list") is not None,
            fs is not None and fs.get("ray_x") is not None,
            fs is not None and bool(fs.get("row_src", False)),
            bool(getattr(self, "_depth_free", False)),
            uniform_free,
            dt_tgt,
            has_ppt,
            bool(getattr(self, "_hold_intr", False)),
            bool(getattr(self, "_cam_scale", False)),
        )

    def _prime_oriented(self, params, kw):
        """Warm up the oriented row kernels once per specialization, outside timing."""
        vis_on = getattr(self, "_vis", None) is not None
        pkey = self._triton_prime_key(params, vis_pw=vis_on)
        if getattr(self, "_on_primed", False):
            prev_key = getattr(self, "_on_primed_key", None)
            if prev_key is None or prev_key == pkey:
                return
        if pkey is not None and pkey in _TRITON_PRIMED:
            self._on_primed = True
            self._on_primed_key = pkey
            return
        self._sync()
        t0 = time.perf_counter()
        # Prime the active kernel specialization (direct blocks below the
        # per-target byte gate, target-major DT adjoint at or above it) once
        # per process so transitions like 512 px -> 1024 px fine stay untimed.
        self._prime_kernels(params, kw, vis_on)
        if pkey is not None:
            _TRITON_PRIMED.add(pkey)
        self._on_primed = True
        self._on_primed_key = pkey
        self._sync()
        self._on_untimed = getattr(self, "_on_untimed", 0.0) + time.perf_counter() - t0

    def _oriented_setup(self, params, clamp, opts, prefix):
        """Switch the precise stages to oriented fields (``oriented``).

        Builds the binned fields of the current edges and the per-row bins at
        ``params`` (:mod:`lm_helpers.oriented`), timed as optimisation into
        ``rx_info[prefix + "t_oriented"]``; the kernel warm-up for the new
        specialisation and the association diagnostic are left out of the
        timing (``_on_untimed``).
        """
        cfg = getattr(self, "_on_cfg", None)
        if cfg is None or (cfg.get("from") == "fine" and prefix == ""):
            return
        K, pol = cfg["bins"], cfg.get("polarity", True)
        self._sync()
        t0 = time.perf_counter()
        self._on = None
        base, zmin = self._geo(), self.sampled_depth.min_depth
        fields, normals = self._build_oriented_fields(cfg, prefix)
        bins = transported_bins(params, base, self._rows, normals, K, pol, zmin)
        self._sync()
        self.rx_info[prefix + "t_oriented"] = time.perf_counter() - t0
        if "on_moved_frac" not in self.rx_info:
            t1 = time.perf_counter()
            diag = association_diag(
                params, base, self._rows, bins, fields, K, clamp, zmin
            )
            self.rx_info.update(diag)
            self._sync()
            self._on_untimed += time.perf_counter() - t1
        self._on = {
            "fields": fields, "normals": normals, "bins": bins, "k": K, "pol": pol,
        }  # fmt: skip
        kw = {
            "clamp_max": clamp,
            "huber_delta": opts["huber_delta"],
            "chunk_rows": opts.get("chunk_rows", _CHUNK_ROWS),
        }
        self._prime_oriented(params, kw)

    def _oriented_rebin(self, params):
        """Recompute the per-row bins at ``params`` (fields unchanged)."""
        if getattr(self, "_on", None) is None:
            return
        self._sync()
        t0 = time.perf_counter()
        on, self._on = self._on, None
        on["bins"] = transported_bins(
            params, self._geo(), self._rows, on["normals"], on["k"], on["pol"],
            self.sampled_depth.min_depth,
        )  # fmt: skip
        self._on = on
        self._sync()
        key = "t_oriented_rebin"
        self.rx_info[key] = self.rx_info.get(key, 0.0) + time.perf_counter() - t0

    def _mutual_mask(self, params, opts, soft=False):
        """The edges failing the mutual nearest-edge check at ``params``, or
        with ``soft`` the soft check's per-edge weights.

        See :mod:`lm_helpers.mutual`; ``opts`` are its ``tau0`` / ``kpar``
        (``soft`` is ignored).
        """
        opts = {k: v for k, v in opts.items() if k != "soft"}
        names = sorted(self.image_id_map, key=self.image_id_map.get)
        maps = [self.images[n]["depth"] for n in names]
        rows, geo = self._rows, self._geo()
        if "row_tag" in rows:  # magnified_attach: the pairs' rows only
            m = rows["row_tag"] < 0
            keys = ("src", "tgt", "cam_s", "cam_t", "w")
            rows = {k: rows[k][m] for k in keys if k in rows}
            if "dt_bins" in geo:  # oriented: the same rows' bins
                geo = {**geo, "dt_bins": geo["dt_bins"][m]}
        zmin = self.sampled_depth.min_depth
        check = mutual_weights if soft else mutual_drop
        return check(params, geo, rows, maps, zmin, **opts)

    def _mutual_check(self, params, opts):
        """Drop the edges failing the mutual nearest-edge check, for good.

        See :meth:`_mutual_mask`. Returns the dropped fraction of the valid
        edges. With ``opts["soft"]`` (the default) the edges of weight 0 are
        dropped and the others weighted (``_edge_w``,
        :func:`lm_helpers.mutual.mutual_weights`).
        """
        pad = self.pad_masks.params
        if opts.get("soft", True):
            self._edge_w = self._mutual_mask(params, opts, soft=True)
            drop = pad & (self._edge_w == 0)
        else:
            drop = self._mutual_mask(params, opts)
        frac = int(drop.sum()) / max(int(pad.sum()), 1)
        pad &= ~drop  # in place: _geo(), the export and the MRE read it
        return frac

    def _compact_edges(self, params):
        """Move the edges the mutual check dropped behind each image's kept
        ones, and cut the edge count to the largest kept count.

        The check drops a quarter to a third of the edges; their slots would
        stay in every per-edge tensor, walked by the row kernels and the
        Schur products. Each image keeps its edges' order; the count is
        padded to a multiple of 16 (64-byte aligned rows), and the row
        kernels skip the blocks past an image's last kept edge
        (``geo["live"]``). Every per-edge tensor moves alike, so the cost is
        the same sum in another order. Returns ``params`` with ``a`` moved.
        """
        pad = self.pad_masks.params
        n = int(pad.sum(1).max())  # one host read per stage
        order = torch.argsort((~pad).to(torch.uint8), dim=1, stable=True)
        order = order[:, : n + (-n % 16)]

        def take(x):  # (N, P, ...) -> (N, len(order), ...): lanes in order
            idx = order.view(*order.shape, *(1,) * (x.dim() - 2))
            return torch.gather(x, 1, idx.expand(-1, -1, *x.shape[2:]))

        ids, dev = self.image_id_map, self.device
        self.edges_padded = BaseModule(ids, take(self.edges_padded.params), dev)
        self.pad_masks = BaseModule(ids, take(pad), dev)
        depth = take(self.sampled_depth.depth)
        self.sampled_depth = make_depth_module(self, True, grad=False, depth=depth)
        a = take(params["a"])
        same = self.lm_params["a"] is params["a"]
        self.lm_params["a"] = a if same else take(self.lm_params["a"])
        if getattr(self, "_edge_w", None) is not None:
            self._edge_w = take(self._edge_w)
        if getattr(self, "_on", None) is not None:  # oriented: normals, bins
            on = self._on
            bins = torch.empty_like(on["bins"][:, : order.shape[1]])
            src = self._rows["src"]
            for r in range(0, bins.shape[0], 512):  # (rows, P) int64 at once: GBs
                idx = order[src[r : r + 512]]
                bins[r : r + 512] = torch.gather(on["bins"][r : r + 512], 1, idx)
            self._on = {**on, "normals": take(on["normals"]), "bins": bins}
        self._compact_image_dicts()
        self.max_edges = order.shape[1]
        release_captured_graph(getattr(self, "_geometry_graph", None))
        self._geometry_graph = None  # the warm start's graph read the old edges
        self._drop_graphs()  # they read the old edges
        return {**params, "a": a}

    def _compact_image_dicts(self):
        """Per-image copies of the stacked edges, pad mask and edge depth."""
        names = sorted(self.image_id_map, key=self.image_id_map.get)
        stacked = {
            "edges_padded": self.edges_padded.params,
            "pad_mask": self.pad_masks.params,
            "sampled_depth": self.sampled_depth.depth,
        }
        for key, x in stacked.items():
            x = x.to(self.images[names[0]][key])  # their device and dtype
            for i, n in enumerate(names):
                self.images[n][key] = x[i]

    def retest_pairs(self, params=None, magnification=True):
        """Count the pairs again at the current cameras and update the pair
        list and its weights in place; callable at any moment.

        Inside :meth:`forward` it runs after any warm start and after the last
        coarse/base stage on mapping runs; it can also be called between calls.
        ``params`` defaults to the current LM state. The viewgraph, the pair
        weights, the LM rows (drawn with the current or last ``forward``'s
        ``max_pairs``) and the per-row oriented bins are rebuilt, so the next
        stage or call continues on the new list. With ``magnification=False``
        the cross-camera magnification limit is not applied to the new pairs
        (:meth:`forward`'s post-last point without ``magnified_attach``: their
        rows only meet the fine stage's resolution, where the magnification no
        longer limits the match). Returns the counts, plus the pairs in the
        list (``pairs``), those drawn into rows (``drawn``), their weight
        (``num_pairs``) and the time.
        """
        params = self.lm_params if params is None else params
        max_pairs = getattr(self, "_max_pairs", 4096)
        t0 = time.perf_counter()
        info = self._regate_add(params, max_pairs, magnification)
        self._sync()
        info.update(
            pairs=len(self.viewgraph), drawn=self.pairs_drawn,
            num_pairs=float(self.num_pairs), secs=time.perf_counter() - t0,
        )  # fmt: skip
        return info

    def _regate_add(self, params, max_pairs, magnification=True):
        """Count the pairs again at the refined cameras and weigh them anew.

        The construction counts every pair with the 3DFM's cameras, so an
        image the 3DFM placed a few degrees off keeps only the pairs that
        survive that error. Once the cameras are refined, the same round-trip
        test (:func:`filter_viewgraph_by_reprojection_batched`, the
        constructor's ``min_points`` / ``reprojection_error`` / grid, with
        :meth:`_retest_camera`'s distortion and depth scale) runs again on
        every pair but the listed ones that count fully, and
        :func:`helpers.reprojection.pair_weights` gives all of them their weight
        from the latest counts.
        Cross-camera additions pass the magnification limit (at the same
        cameras, when ``magnification``; with ``magnified_attach`` a pair beyond
        it that counts fully gets matched-scale rows instead), additions in a
        component of fewer than 3 images are dropped, listed pairs leave only
        at weight 0, and the rows are redrawn with ``max_pairs``.
        Inspired by the two-step reliable-first bundle adjustment of Liu et
        al., arXiv 2609.04026 (there per line track; here per pair,
        re-verified by EPO's own pair test). Returns the counts.
        """
        before = {tuple(sorted(p)) for p in self.viewgraph}
        cand = self._retest_candidates(before)
        info = {"candidates": len(cand)}
        if not cand:
            return info
        self._write_back(params)
        camera = self._retest_camera(params)
        _, counts = self._retest_counts(cand, camera)
        self._pair_counts.update(counts)
        full = self.min_points
        weights = pair_weights(self._pair_counts, full, self.viewgraph_trees)
        before = {p for p in before
                  if p in weights or self._pair_counts.get(p, full) >= full}  # fmt: skip
        new = sorted(p for p, w in weights.items() if w == 1 and p not in before)
        thin = sorted(weights.keys() - before - set(new))
        mag_added = 0
        dropped_mag = []
        mag_info = {}
        if self.viewgraph_max_magnification and magnification:
            new_before = list(new)
            new, thin = (
                limit_cross_camera_magnification(
                    ps, self.images, self.intrinsics, self.poses,
                    self.viewgraph_max_magnification, device=self.device,
                    camera=camera,
                ) if ps else [] for ps in (new, thin)
            )  # fmt: skip
            if getattr(self, "_magnified_attach", None) and (new_before or thin):
                _, mi_all, too_high = self._eligible_mag_pairs(
                    new_before + thin, camera=camera
                )
                bad = too_high | set(mi_all)
                if bad:
                    new = [p for p in new if p not in bad]
                    thin = [p for p in thin if p not in bad]
                mag_info = {p: mi_all[p] for p in new_before if p in mi_all}
                dropped_mag = list(mag_info.keys())
            else:
                new_set = set(new)
                dropped_mag = [p for p in new_before if p not in new_set]
        attach_eligible = (
            bool(getattr(self, "_magnified_attach", None))
            and not bool(
                getattr(self, "fixed_mask", torch.zeros(1, dtype=torch.bool)).any()
            )
            and not bool(
                getattr(self, "dropped_mask", torch.zeros(1, dtype=torch.bool)).any()
            )
        )
        mag_active = (
            getattr(self, "_mag", None) is not None
            and getattr(self, "_attached", False)
            and getattr(self, "_keep_rows", False)
        )
        if mag_active or (
            attach_eligible
            and (getattr(self, "_mag", None) is not None or bool(dropped_mag))
        ):
            if dropped_mag and not mag_info:
                _, mag_info, _ = self._eligible_mag_pairs(dropped_mag, camera=camera)
            elig_mag = [p for p in dropped_mag if p in mag_info]
            existing_mag = []
            if getattr(self, "_mag", None) is not None:
                id_to_name = {v: k for k, v in self.image_id_map.items()}
                existing_mag = [
                    (id_to_name[w], id_to_name[t])
                    for (w, t, _), kept in zip(
                        self._mag["pairs"], self._mag["kept"], strict=True
                    )
                    if not kept
                ]
            keep_nodes = self._pre_limit_keep_nodes(
                list(before) + existing_mag + new + thin + elig_mag
            )
            new = [p for p in new if p[0] in keep_nodes and p[1] in keep_nodes]
            thin = [p for p in thin if p[0] in keep_nodes and p[1] in keep_nodes]
            elig_mag = [
                p for p in elig_mag if p[0] in keep_nodes and p[1] in keep_nodes
            ]
            if elig_mag:
                if getattr(self, "_mag", None) is None:
                    self._mag = {
                        "tele": torch.zeros(
                            self.num_images, dtype=torch.bool, device=self.device
                        ),
                        "pairs": [],
                        "kept": [],
                        "lenses": [],
                        "mode": self._magnified_attach,
                    }
                    self._keep_rows = True
                    self._attached = True
                    self._frozen_pp_cams = []
                    self._lvl_slot = {}
                    self._lvl_pair_k = []
                    self.magnified_info = {
                        "magnified_lenses": [],
                        "magnified_images": 0,
                        "attach_pairs": 0,
                        "attach_pairs_dropped": 0,
                    }
                mag_added = self._attach_retested_magnified(elig_mag, camera, mag_info)
        else:
            new, thin = _drop_small_components(before, new, thin)
        info["added"] = len(new)
        if mag_added:
            info["added_magnified"] = mag_added
        if self._retest_apply(before, new, thin, weights, info) or mag_added:
            self.set_pairs(max_pairs)
            # From the fine stage on the oriented fields keep per-row bins:
            # rebuild them for the new rows (stale bins read out of bounds).
            self._oriented_rebin(params)
        return info

    def _attach_retested_magnified(self, dropped_mag, camera, mag_info=None):
        """Route newly verified high-magnification cross-camera pairs into the
        matched-scale attach pool instead of discarding them or reverting them
        to mismatched full-resolution rows.
        """
        if mag_info is None:
            _, mag_info, _ = self._eligible_mag_pairs(dropped_mag, camera=camera)
        idx = self.image_id_map
        existing = {(s, t) for s, t, _ in self._mag["pairs"]}
        need_rebuild, added = False, 0
        for p in dropped_mag:
            if p not in mag_info:
                continue
            i, j = p
            ri, mi = mag_info[p]
            w_name, t_name = (i, j) if mi > 1.0 else (j, i)
            wi, ti = idx[w_name], idx[t_name]
            im_t = self.images[t_name].get("image")
            if im_t is not None:
                h, ww = im_t.shape[-2:]
            else:
                h, ww = (int(x) for x in self.images_hw.params[ti].tolist())
            k_req = max(1, int(round(math.log2(max(float(ri), 1.0)))))
            k_eff = self._safe_pyramid_level(h, ww, ri)
            self._mag["tele"][ti] = True
            if (wi, ti) not in existing:
                self._mag["pairs"].append((wi, ti, k_req))
                self._mag["kept"].append(False)
                if getattr(self, "_lvl_pair_k", None) is not None:
                    self._lvl_pair_k.append(k_eff)
                existing.add((wi, ti))
                added += 1
                if k_eff > 0 and (ti, k_eff) not in getattr(self, "_lvl_slot", {}):
                    need_rebuild = True
            if (ti, wi) not in existing:
                self._mag["pairs"].append((ti, wi, 0))
                self._mag["kept"].append(False)
                if getattr(self, "_lvl_pair_k", None) is not None:
                    self._lvl_pair_k.append(0)
                existing.add((ti, wi))
                added += 1
        if need_rebuild and getattr(self, "_attached", False):
            self._build_level_dts()
            self._drop_graphs()
            if (
                getattr(self, "_on", None) is not None
                and getattr(self, "_on_cfg", None) is not None
            ):
                fields, normals = self._build_oriented_fields(self._on_cfg)
                self._on["fields"] = fields
                self._on["normals"] = normals
        if added:
            lens = self._lens_groups().tolist()
            cam_idx = self.intrinsics.image_to_tensor_idx
            cam_of = {n: self.images[n]["cam_id"] for n in self.images}
            lenses = sorted(
                {
                    lens[cam_idx[cam_of[n]]]
                    for n in self.images
                    if bool(self._mag["tele"][idx[n]])
                }
            )
            self._mag["lenses"] = lenses
            self.magnified_info = {
                "magnified_lenses": lenses,
                "magnified_images": int(self._mag["tele"].sum()),
                "attach_pairs": len(self._mag["pairs"]),
                "attach_pairs_dropped": len(self._mag["pairs"])
                - sum(self._mag["kept"]),
            }
        return added

    def _retest_candidates(self, before):
        """The pairs to count again: all but the listed ones (``before``) that
        count fully.
        """
        full = before
        if self._pair_w is not None:
            W, idx = self._pair_w.tolist(), self.image_id_map
            full = {(i, j) for i, j in before if W[idx[i]][idx[j]] == 1}
        return [p for p in combinations(sorted(self.images), 2) if p not in full]

    def _retest_counts(self, pairs, camera):
        """The round-trip inliers of ``pairs`` with ``camera``
        (:meth:`_retest_camera`), and the pairs with ``min_points`` of them
        (the construction's pair test).
        """
        # After the fine_size reload the pair test keeps its construction-size
        # geometry: grid step, border and tolerance scale with the working
        # resolution, so the inlier counts stay comparable.
        s = self.images_size / getattr(self, "_regate_base", self.images_size)
        sf = max(1, round(self.sampling_factor * s))
        new, counts = filter_viewgraph_by_reprojection_batched(
            viewgraph=pairs, images=self.images, intrinsics=self.intrinsics,
            poses=self.poses, min_points=self.min_points, sampling_factor=sf,
            reprojection_error=self.reprojection_error * s, border=round(10 * s),
            two_way=self.viewgraph_two_way,
            scale_tolerant=self.viewgraph_scale_tolerant,
            cheirality=self.viewgraph_cheirality, device=self.device,
            camera=camera,
        )  # fmt: skip
        # A grid step rounded off s * sampling_factor (777 / 518 = 1.5: 8,
        # not 7.5) changes the number of grid points: count per base grid.
        cn = (sf / (self.sampling_factor * s)) ** 2
        if cn != 1:
            counts = {p: c * cn for p, c in counts.items()}
            new = [p for p, c in counts.items() if c >= self.min_points]
        return new, counts

    def _retest_apply(self, before, new, thin, weights, info):
        """Make the listed pairs that still count (``before``), ``new`` and
        ``thin`` the viewgraph and set the ``weights`` of those below
        ``min_points`` inliers. Returns whether the rows have to be drawn again.
        """
        if thin:
            info["added_thin"] = len(thin)
            info["thin_weight_sum"] = sum(weights[p] for p in thin)
        full, pairs = self.min_points, {*before, *new, *thin}
        if not pairs:  # the solve goes on with the pairs it has
            return False
        weak = [p for p in pairs if self._pair_counts.get(p, full) < full]
        links = {p for p in weak if weights[p] == 1}
        moved = pairs != {tuple(sorted(p)) for p in self.viewgraph}
        changed = moved or links != self.bridge_pairs
        self.bridge_pairs = links
        if weak or self._pair_w is not None:
            N, idx, old = self.num_images, self.image_id_map, self._pair_w
            W = torch.ones(N, N, device=self.device, dtype=self.dtype)
            _set_pair_weights(W, [((idx[i], idx[j]), weights[i, j]) for i, j in weak])
            changed = changed or old is None or not torch.equal(old, W)
            self._pair_w = W
        if moved:
            self._set_viewgraph(pairs)
        return changed

    def _retest_camera(self, params):
        """The pair test's per-image camera at ``params``
        (:func:`filter_viewgraph_by_reprojection_batched`'s ``camera``).

        The construction tests with pinhole cameras and the raw 3DFM depth;
        once LM has fitted ``k1`` / ``k2`` or moved the depth scale (the
        per-pixel ``1 + a``, whose per-image median carries the per-lens
        scale), the re-test uses them too, so a pair is not judged by a
        camera the cost no longer has. ``None`` (the construction's test)
        while neither has moved.
        """
        cams = self.images_cams_ids[:, 1]
        k1 = params.get("k1")
        k2 = params.get("k2")
        pad = self.pad_masks.params
        a = torch.where(pad, params["a"], torch.nan).nanmedian(dim=1).values
        scale = 1 + a.nan_to_num(0.0)
        moved = bool((scale != 1).any())
        moved |= k1 is not None and bool((k1 != 0).any())
        moved |= k2 is not None and bool((k2 != 0).any())
        if not moved:
            return None
        zero = torch.zeros_like(scale)
        return {
            "k1": zero if k1 is None else k1[cams].to(scale),
            "k2": None if k2 is None else k2[cams].to(scale),
            "depth_scale": scale,
        }

    def _fine_gate_thresholds(self, detector_params=None):
        """Extra halved Canny thresholds for the fine stage, or ``None``."""
        if not isinstance(getattr(self, "edge_extractor", None), CannyEdgeDetector):
            return None
        if detector_params and (
            "low_threshold" in detector_params or "high_threshold" in detector_params
        ):
            return None
        if getattr(self, "_fine_thresholds", None) is not None:
            return self._fine_thresholds
        gate = getattr(self, "edge_gate", None)
        info = getattr(self, "edge_gate_info", None)
        if (
            gate
            and info
            and info["triggered"]
            and info["steps"] > 0
            and info["median_after"] < gate["median_below"]
            and gate.get("fine_step", False)
        ):
            p = self.detector_params
            return (p["low_threshold"] / 2, p["high_threshold"] / 2)
        return None

    def _reextract_fine_edges(self, detector_params):
        """Keep optional fine greyscale only for disk-backed or hybrid CUDA solves."""
        cache = None
        if (
            (
                getattr(self, "image_path_list", None) is not None
                or getattr(self, "_fine_loader", None) is not None
            )
            and torch.device(self.device).type == "cuda"
            and (
                getattr(self, "_on_cfg", None) is not None
                or getattr(self, "_fine_grey_for_tangent", False)
            )
        ):
            cache = make_fine_grey(
                self, _FINE_GREY_DEVICE_BUDGET, _FINE_GREY_HOST_BUDGET
            )
        fine_th = self._fine_gate_thresholds(detector_params)
        if fine_th is not None:
            detector_params = {
                "low_threshold": fine_th[0],
                "high_threshold": fine_th[1],
                **detector_params,
            }
        on_batch = None if cache is None else cache.copy_batch
        cap = max(1, _FINE_SAMPLES // max(1, len(self._rows["src"])))
        reextract_edges(self, detector_params, on_batch=on_batch, max_edges=cap)
        self._fine_grey = cache if cache is not None and cache.images else None
        info = getattr(self, "edge_gate_info", None)
        if fine_th is not None:
            if info is None:
                info = self.edge_gate_info = {}
            info.update(fine_thresholds=fine_th, fine_median=self._median_edges())
        elif info:
            info.pop("fine_thresholds", None)
            info.pop("fine_median", None)

    def _prepare_fine_stage(self, params, detector_params, size):
        """Reload the fine inputs, rebuild all edge tensors and park the inputs."""
        # The oriented fields are rebuilt on the fine edges.
        self._on = None
        self._on_primed, self._on_primed_key = False, None
        self._site = None  # the tangent maps too (_tangent_setup)
        self._ph_ctx = None  # and the photometric profiles built on them
        self._fine_grey = None
        self._edge_w = None  # the soft check's weights too (_last_stage)
        # The graphs and coupling buffer belong to the old edges.
        self._drop_graphs()
        if size is not None:
            pre = getattr(self, "_prefetch", None)
            ratio = reload_inputs(self, size, None if pre is None else pre.result())
            self._prefetch = None
            params = {**params, "c": (params["c"] + 0.5) * ratio - 0.5}
            if self._pp_prior is not None:
                ref, weight, axes = self._pp_prior
                ref = (ref + 0.5) * ratio.double() - 0.5
                self._pp_prior = (ref, weight, axes)
        self._reextract_fine_edges(detector_params)
        if (
            getattr(self, "_lvl_dt", None) is not None
            or getattr(self, "_attached", False)
            or (
                getattr(self, "_keep_rows", False)
                and getattr(self, "_mag", None) is not None
            )
        ):
            if getattr(self, "_keep_rows", False) and "row_tag" in self._rows:
                self._build_level_dts()  # the attach rows' fields, on the new edges
                # Their sizes (and, after a fine_size reload, every row's target
                # size) follow the re-extracted images.
                self._level_row_attrs(self._rows)
            else:
                # Clear stale level DTs from an earlier attached call so a
                # subsequent fine_size reload never leaves mismatched canvases.
                self._lvl_dt = None
                self._lvl_hw = None
                self._lvl_slot = {}
                self._lvl_src = []
                self._lvl_pair_k = None
                self._attached = False
                self._geo_cache = None
        self._park_inputs()
        return params

    def _fit_fine_depth(self, params, h):
        """Fit per-image affine ``log(1 + a)`` to transfer depth into the fine stage."""
        a = params.get("a")
        if a is None or a.numel() == 0 or h is None or h.shape != a.shape:
            return None
        ok = self.pad_masks.params & torch.isfinite(a)
        h = h.to(ok.device)
        use = ok & torch.isfinite(h) & (h > 0)
        enough = (use.sum(dim=1) >= _MIN_AFFINE)[:, None]
        A, coef = _fit_depth_affine(self, a, ok, use)
        pred, lo, hi = _affine_bounds(A, coef, use)
        m2 = torch.where(use, pred * pred, 0.0).sum(1) / use.sum(1).clamp(min=1)
        w = (m2 / (m2 + _CARRY_SHRINK**2))[:, None]
        return coef * w, lo * w, hi * w, enough

    def _init_fine_depth(self, params, fit):
        """Set the fine stage's per-edge depth correction (zeros or affine transfer)."""
        if "a" not in params:
            return params
        a = torch.zeros_like(self.sampled_depth.depth)
        if fit is not None and a.numel() > 0:
            coef, lo, hi, enough = fit
            A = _depth_basis(self.edges_padded.params, self.images_hw.params)
            pred = (A @ coef[..., None])[..., 0].clamp(min=lo, max=hi)
            val = torch.expm1(pred).clamp(min=-0.9).to(a.dtype)
            a = torch.where(self.pad_masks.params & enough, val, a)
        # Stored at once, so that a later call never meets the old edge count.
        self.lm_params["a"] = a
        return {**params, "a": a}  # params may be lm_params

    def _transfer_swapped_depth(self, params):
        """Carry the feature stage's per-image scale and tilt onto swapped edges."""
        sw, self._feature_swapped = self._feature_swapped, None
        pre = getattr(self, "_pre_feature", None)
        if sw is None or pre is None or "a" not in params or "a" not in pre:
            return params
        if not bool(sw.any()):
            return params
        a_end, a_pre = params["a"], pre["a"].to(params["a"].device)
        ok = self.pad_masks.params.bool() & a_end.isfinite() & a_pre.isfinite()
        sw = sw.to(ok.device)
        use = ok & ~sw
        enough = (use.sum(dim=1) >= _MIN_AFFINE)[:, None]
        p1 = (1.0 + a_pre.double()).clamp(min=0.1)
        rel = (1.0 + a_end.double()).clamp(min=0.1) / p1 - 1.0
        A, coef = _fit_depth_affine(self, rel, ok, use)
        pred, lo, hi = _affine_bounds(A, coef, use)
        upd = (p1 * torch.exp(pred.clamp(min=lo, max=hi)) - 1.0).clamp(min=-0.9)
        return {
            **params,
            "a": torch.where(ok & sw & enough, upd.to(a_end.dtype), a_end),
        }

    def _fine_stage(
        self, params, detector_params, step, iters, auc, opts, last, size=None, h=None
    ):
        """Run the last stage on the rebuilt fine edges and reset or transfer depth.

        Returns ``(params, step, untimed)``. Untimed work includes AUC tracking,
        re-extraction (booked as loading) and the new edge count's warm-up.
        """
        self._sync()
        t0 = time.perf_counter()
        fit = self._fit_fine_depth(params, h)
        params = self._prepare_fine_stage(params, detector_params, size)
        params = self._init_fine_depth(params, fit)
        self._sync()
        t_extract = time.perf_counter() - t0
        self.timings["fine_edges"] = t_extract
        self.timings["total_loading"] += t_extract
        t_compile = self.timings["lm_compile"]  # _warm_up overwrites it
        # The warm-up's three isotropic passes only matter when the stages
        # that follow run isotropic kernels; with ``oriented`` on, every one
        # of them is oriented (primed in _oriented_setup), so the passes are
        # skipped and only the map front end's lazy init is warmed.
        if getattr(self, "_on_cfg", None) is None:
            self._lm_warm = False
        self._warm_up(params, last[0], opts["huber_delta"], opts["chunk_rows"])
        self.timings["lm_compile"] += t_compile
        t1, step0 = time.perf_counter(), step
        last = (last[0], last[1] + 1, last[2])  # logged as one more stage
        params, step, auc_time = self._last_stage(
            params, step, iters, auc, opts, last, prefix="fine_"
        )
        self._sync()
        info = self.last_stage_info
        info["fine_iterations"] = step - step0
        info["fine_time"] = time.perf_counter() - t1 - auc_time
        return params, step, auc_time + t1 - t0

    def _take_feature_images(self, cfg):
        """Free edge-stage buffers and fetch decoded feature images."""
        # The anneal's oriented fields, tangent maps and photometric buffers
        # are not read again (forward clears them after the last stage
        # anyway): free them first.
        self._on, self._site = None, None
        self._ph, self._pw, self._ph_ctx = None, None, None
        self._drop_graphs()
        torch.cuda.empty_cache()
        # The images at the maps' resolution: decoded on a CPU thread during
        # the anneal stages (forward), or here.
        pre = getattr(self, "_fprefetch", None)
        imgs = None if pre is None else pre.result()
        self._fprefetch = None
        if imgs is None:
            imgs = _feature_images(self, self._feature_max_edge(cfg))
        return imgs

    def _feature_stage(self, params, cfg, clamp, stage, step, iters, auc, opts):
        """Run optional coarse view-redrawn levels, then the full feature stage.

        Returns ``(params, step, auc_time)``.
        """
        levels = _parse_feature_levels(cfg.get("levels", ()))
        if not levels:
            return self._feature_stage_single(
                params, cfg, clamp, stage, step, iters, auc, opts
            )
        self._sync()
        t0, step0, auc_time = time.perf_counter(), step, 0.0
        pyram = _feature_pyramid(self._take_feature_images(cfg), levels, self.device)
        coarse_cfg = dict(cfg, levels=(), scale_q=0.5, coarse_pass0=None)
        try:
            for f in (*levels, 1.0):
                lvl = (pyram.pop(f), f < 1.0)
                c_use = coarse_cfg if f < 1.0 else cfg
                params, step, at = self._feature_stage_single(
                    params, c_use, clamp, stage, step, iters, auc, opts, lvl
                )
                auc_time += at
        finally:
            self._drop_graphs()
        self._sync()
        self.last_stage_info["feature_iterations"] = step - step0
        self.last_stage_info["feature_time"] = time.perf_counter() - t0 - auc_time
        return params, step, auc_time

    def _feature_stage_single(
        self, params, cfg, clamp, stage, step, iters, auc, opts, lvl=None
    ):
        """One more stage, measured by dense features on the current edges.

        Pixel-Perfect SfM's featuremetric bundle adjustment (Lindenberger et
        al., ICCV 2021) on EPO's edges: the images are read again with their
        longest side at ``cfg["max_edge"]``, their dense feature maps computed
        (:func:`lm_helpers.dense_features.dense_feature_maps`), and each
        edge's reference fixed to its source map sampled at the edge pixel.
        The stage then moves poses and depth together, unit line-search
        steps, with the featuremetric residual alone
        (:func:`lm_helpers.residuals._feature_terms`; Tukey's biweight, one
        pass per ``cfg["scale_q"]`` quantile, each cut at that quantile of
        its own start's residual norms),
        on the row kernels where the edge stages use them (the term is fused
        into them: ``triton_dev.lm_helpers.system.common._sample_feat``) and
        on the torch row chain otherwise. Feature extraction is timed as
        optimisation.

        When ``lvl`` is given as ``(images, redraw)``, the stage uses those
        ``images`` instead of fetching from disk, and ``redraw`` redraws each
        edge's reference per target view
        (:func:`lm_helpers.view_references.redrawn_references`) and keeps the
        solver's landmark buffers for the next level.
        Returns ``(params, step, auc_time)``.
        """
        self._sync()
        t0 = time.perf_counter()
        imgs, redraw = (None, False) if lvl is None else lvl
        if lvl is None:
            imgs = self._take_feature_images(cfg)
        qs = _normalize_scale_q(cfg["scale_q"])
        raw_coarse = cfg.get("coarse_pass0", None)
        if raw_coarse in (None, False):
            coarse_scale = None
        else:
            if isinstance(raw_coarse, bool):
                raise ValueError(
                    "feature_stage['coarse_pass0'] must be None, False, or a "
                    f"float in (0, 1), got {raw_coarse!r}"
                )
            coarse_scale = float(raw_coarse)
            if not (math.isfinite(coarse_scale) and 0.0 < coarse_scale < 1.0):
                raise ValueError(
                    "feature_stage['coarse_pass0'] must be in (0, 1), got "
                    f"{coarse_scale!r}"
                )
        pair_cfg = _parse_pair_cutoff(cfg.get("pair_cutoff", None))
        corners_cfg = parse_feature_corners(cfg.get("corners", None))
        c_gamma = cfg.get("compact_gamma", 1.25)
        if c_gamma not in (None, False):
            c_gamma = float(c_gamma)
            if not (math.isfinite(c_gamma) and c_gamma > 0.0):
                raise ValueError(
                    "feature_stage['compact_gamma'] must be None, False, or a "
                    f"positive finite float, got {c_gamma!r}"
                )
        else:
            c_gamma = None
        pca_center = bool(cfg.get("pca_center", False))
        pca_whiten = float(cfg.get("pca_whiten", 0.0))
        rows = self._rows
        n_base = int(self.num_images)
        need_lvl_feat = (
            bool(imgs)
            and "dt_idx" in rows
            and bool(getattr(self, "_lvl_slot", None))
            and bool((rows["dt_idx"] >= n_base).any())
        )
        full_slot_map = None
        if need_lvl_feat:
            # Build matched-scale feature maps for active level-DT targets
            # using the shared PCA projection fitted strictly on imgs[:N],
            # writing base and level maps into one preallocated canvas (no
            # torch.cat copy) and replicate-padding level maps to avoid
            # Catmull-Rom zero-pad border spikes.
            slot_to_tk = {s: tk for tk, s in self._lvl_slot.items()}
            lvl_ids = rows["dt_idx"][rows["dt_idx"] >= n_base] - n_base
            uniq_s, cnt_s = lvl_ids.unique(return_counts=True)
            cand_slots = [
                (int(c), int(s))
                for s, c in zip(uniq_s.tolist(), cnt_s.tolist(), strict=True)
                if int(s) in slot_to_tk
            ]
            # Deterministic priority: most-referenced level targets first.
            cand_slots.sort(key=lambda x: (-x[0], x[1]))
            Hc = max(int(im.shape[-2]) for im in imgs)
            Wc = max(int(im.shape[-1]) for im in imgs)
            C = int(cfg["channels"])
            slot_bytes = Hc * Wc * C * 2  # float16
            base_bytes = n_base * slot_bytes
            max_extra = len(cand_slots)
            if torch.device(self.device).type == "cuda" and slot_bytes > 0:
                total_bytes = torch.cuda.get_device_properties(self.device).total_memory
                extra_budget = min(int(0.15 * total_bytes), int(0.35 * base_bytes))
                max_extra = min(max_extra, extra_budget // slot_bytes)
            pooled_imgs, valid_slots = [], []
            for _, s_id in cand_slots:
                if len(valid_slots) >= max_extra:
                    break
                t_idx, k_lvl = slot_to_tk[s_id]
                im = imgs[t_idx]
                h_im, w_im = int(im.shape[-2]), int(im.shape[-1])
                if min(h_im, w_im) // (1 << k_lvl) < 8:
                    continue
                im_f = im.float()[None]
                if im.dtype == torch.uint8:
                    im_f = im_f / 255.0
                for _ in range(k_lvl):
                    im_f = F.avg_pool2d(im_f, 2)
                pooled_imgs.append(im_f[0])
                valid_slots.append(s_id)
            U_cast, proj_bias = fit_feature_projection(
                imgs,
                channels=C,
                device=self.device,
                pca_center=pca_center,
                pca_whiten=pca_whiten,
            )
            full_maps = torch.zeros(
                n_base + len(pooled_imgs),
                Hc,
                Wc,
                C,
                dtype=torch.float16,
                device=self.device,
            )
            _, hw = project_feature_images(
                imgs,
                U_cast,
                proj_bias=proj_bias,
                device=self.device,
                out=full_maps[:n_base],
            )
            if pooled_imgs:
                project_feature_images(
                    pooled_imgs,
                    U_cast,
                    proj_bias=proj_bias,
                    device=self.device,
                    replicate_pad=True,
                    out=full_maps[n_base:],
                )
                n_total_slots = n_base + len(self._lvl_slot)
                full_slot_map = torch.full(
                    (n_total_slots,), -1, device=self.device, dtype=torch.int32
                )
                full_slot_map[:n_base] = torch.arange(
                    n_base, device=self.device, dtype=torch.int32
                )
                for pos, s_id in enumerate(valid_slots):
                    full_slot_map[n_base + s_id] = n_base + pos
            projection = (U_cast, proj_bias) if redraw else None
            del pooled_imgs, U_cast, proj_bias
        else:
            df_out = dense_feature_maps(
                imgs,
                channels=int(cfg["channels"]),
                device=self.device,
                pca_center=pca_center,
                pca_whiten=pca_whiten,
                return_projection=redraw,
            )
            full_maps, hw, projection = df_out if redraw else (*df_out, None)
        if not redraw:
            del imgs
        hw_w = self.images_hw.params.to(full_maps.device).double()
        scale = (hw[:, [1, 0]].double() / hw_w[:, [1, 0]]).to(self.dtype)
        saved_groups = rows["groups"]
        prev_hold_intr = getattr(self, "_hold_intr", False)
        prior = (getattr(self, "_prior_on", False), self._prior_ref, self._prior_sigma)
        # Pose and depth together: a pose-only phase slides along the flat
        # directions of the feature cost (ETH3D: 3 scenes down by 2-4 AUC@1).
        o = dict(opts, schedule="joint")
        keep = cfg.get("keep")
        lim = cfg.get("limit")
        if cfg.get("max_iters"):  # None: the stage's own convergence test only
            iters = min(iters, int(cfg["max_iters"]))
        probe_by_pass = []
        coarse_maps = None
        corner_restore = None
        rule = None
        limited = False
        maps_ch = int(full_maps.shape[-1])
        maps_hw = tuple(full_maps.shape[1:3])
        t_feat = 0.0
        step0, auc_time = step, 0.0
        try:
            # Corner swap and source reference sampling operate strictly on the
            # N original base images (maps[:N]).
            base_view = full_maps[:n_base]
            params, corner_restore = swap_feature_corners(
                self, params, base_view, hw, scale, corners_cfg
            )
            xy = self.edges_padded.params
            idx = torch.arange(n_base, device=full_maps.device)
            ref = sample_bicubic(
                base_view, idx, (xy[..., 0] + 0.5) * scale[:, 0:1] - 0.5,
                (xy[..., 1] + 0.5) * scale[:, 1:2] - 0.5, grad=False,
            )  # fmt: skip
            full_scale, full_src = scale, normalized(ref)
            del ref
            if redraw:
                full_src = redrawn_references(
                    self, params, full_src, imgs, full_scale, projection
                )
                del imgs, projection
            levels = [1.0] * len(qs)
            if coarse_scale is not None and len(qs) >= 2:
                hw_l = hw.to(device=full_maps.device, dtype=torch.int64)
                hw_c_est = (hw_l.float() * coarse_scale).floor().long().clamp(min=1)
                hw_c_est = torch.minimum(hw_c_est, hw_l.clamp(min=1))
                if not torch.equal(hw_c_est, hw_l):
                    coarse_bytes = (
                        n_base
                        * int(hw_c_est[:, 0].max().item())
                        * int(hw_c_est[:, 1].max().item())
                        * int(full_maps.shape[-1])
                        * full_maps.element_size()
                    )
                    allow_coarse = True
                    if full_maps.is_cuda:
                        total_bytes = torch.cuda.get_device_properties(
                            self.device
                        ).total_memory
                        if coarse_bytes * 8 > total_bytes:
                            allow_coarse = False
                            logger.info(
                                "feature stage: skipping coarse_pass0=%.2f "
                                "(%.2f GiB exceeds deterministic 1/8 VRAM budget)",
                                coarse_scale,
                                coarse_bytes / 2**30,
                            )
                    if allow_coarse:
                        levels[0] = coarse_scale
            self._fstage = {
                "maps": full_maps,
                "mask": self.pad_masks.params,
                "src": full_src,
                "scale": full_scale,
                "pad": torch.zeros_like(self.pad_masks.params),
                "s_max": float(cfg["s_max"]),
                "rule_q": None if lim is None else float(lim["q"]),
                "probe_stats_by_pass": probe_by_pass,
            }
            if full_slot_map is not None:
                self._fstage["slot_map"] = full_slot_map
            if redraw:
                # Per-row (M, P, C) redrawn references instead of per-image (N, P, C).
                self._fstage["row_src"] = True
            if not self._triton_rows():
                # The landmark groups at chunk_rows too: a 512-row group's feature
                # Jacobians alone take ~3 GB on the torch chain.
                rows["groups"] = landmark_groups(
                    rows["starts"], rows["free_depth"], int(cfg["chunk_rows"])
                )
                o["chunk_rows"] = int(cfg["chunk_rows"])
            # cfg["intrinsics"] False: the cameras keep the edge stages' calibration.
            self._hold_intr = not cfg.get("intrinsics", True)
            self._fstage["cutoff_buf"] = torch.empty(
                rows["src"].shape[0], device=self.device, dtype=torch.float32
            )
            if self._hold_intr and self._triton_rows() and self.dtype == torch.float32:
                ray_x, ray_y, ray_v = precompute_source_rays(
                    params,
                    self._geo(),
                    self.images_cams_ids[:, 1],
                    mask=self._fstage["mask"],
                )
                self._fstage["ray_x"] = ray_x
                self._fstage["ray_y"] = ray_y
                self._fstage["ray_valid"] = ray_v
                # Persistent SoA (5, M, P) probe-to-Jacobian handoff buffer (M2),
                # enabled deterministically from config, problem size, and static
                # device memory (never transient free VRAM) so runs are reproducible.
                ho_mode = cfg.get("handoff", "fp16")
                if ho_mode not in (False, None, "fp16", "fp32"):
                    raise ValueError(
                        "feature_stage['handoff'] must be False, None, 'fp16', or "
                        f"'fp32', got {ho_mode!r}"
                    )
                if ho_mode:
                    ho_dtype = torch.float32 if ho_mode == "fp32" else torch.float16
                    M_rows, P_edges = rows["src"].shape[0], xy.shape[1]
                    buf_bytes = 5 * M_rows * P_edges * ho_dtype.itemsize
                    cap_bytes = int((2.5 if ho_mode == "fp32" else 1.25) * 2**30)
                    total_bytes = torch.cuda.get_device_properties(
                        self.device
                    ).total_memory
                    if buf_bytes <= cap_bytes and buf_bytes * 12 <= total_bytes:
                        self._fstage["handoff"] = {
                            "buf": torch.zeros(
                                (5, M_rows, P_edges),
                                device=self.device,
                                dtype=ho_dtype,
                            ),
                            "mode": ho_mode,
                            "next_gen": 1,
                            "buf_gen": -1,
                            "acc_gen": -1,
                            "pass_id": 0,
                            "buf_pass": -1,
                        }
            cur_level = 1.0
            for k, (q, lvl) in enumerate(zip(qs, levels, strict=True)):
                level_changed = lvl != cur_level
                if level_changed:
                    self._drop_graphs()
                    self._fstage["list"] = None
                    if lvl < 1.0:
                        coarse_maps, hw_c = downsample_feature_maps(
                            base_view, hw, factor=lvl
                        )
                        sc_c = (hw_c[:, [1, 0]].double() / hw_w[:, [1, 0]]).to(
                            self.dtype
                        )
                        ref_c = sample_bicubic(
                            coarse_maps,
                            idx,
                            (xy[..., 0] + 0.5) * sc_c[:, 0:1] - 0.5,
                            (xy[..., 1] + 0.5) * sc_c[:, 1:2] - 0.5,
                            grad=False,
                        )
                        self._fstage["maps"] = coarse_maps
                        self._fstage["scale"] = sc_c
                        self._fstage["src"] = normalized(ref_c)
                        self._fstage["row_src"] = False
                        self._fstage.pop("slot_map", None)
                        del ref_c
                    else:
                        self._fstage["maps"] = full_maps
                        self._fstage["scale"] = full_scale
                        self._fstage["src"] = full_src
                        self._fstage["row_src"] = redraw
                        if full_slot_map is not None:
                            self._fstage["slot_map"] = full_slot_map
                        coarse_maps = None
                        if full_maps.is_cuda:
                            torch.cuda.empty_cache()
                    cur_level = lvl
                pass_keep = (
                    keep if (k == 0 or (keep is not None and level_changed)) else None
                )
                pass_gamma = c_gamma if (k > 0 and keep is None) else None
                use_pair_cut = pair_cfg is not None and (
                    not pair_cfg["final_global"] or k < len(qs) - 1
                )
                self._feature_cutoff(
                    params,
                    clamp,
                    o,
                    cfg,
                    q,
                    pass_keep,
                    compact_gamma=pass_gamma,
                    pair_cutoff=pair_cfg if use_pair_cut else None,
                )
                if k == 0:
                    # cfg["limit"]: features that already agree at the edge
                    # solution (a low residual quantile) have little to correct;
                    # the stage then moves the cameras only against the camera
                    # prior toward its start.
                    rule = self._fstage.get("rule")
                    limited = (
                        lim is not None
                        and rule is not None
                        and rule < float(lim["below"])
                    )
                    if limited:
                        self._prior_ref = self._prior_reference(params)
                        self._prior_sigma = float(lim["sigma_px"])
                        self._prior_on = True
                    self._sync()
                    t_feat = time.perf_counter() - t0
                pstats = {
                    "N_initial": 0,
                    "N_expand": 0,
                    "N_paused": 0,
                    "N_shrink": 0,
                    "N_discard": 0,
                    "N_resolve": 0,
                    "N_accepted": 0,
                    "N_rejected": 0,
                    "N_handoff_hit": 0,
                    "N_handoff_miss": 0,
                }
                probe_by_pass.append(pstats)
                self._fstage["_cur_probe_stats"] = pstats
                self._fstage["_exp_fails"] = 0
                params, step, at = self._run_stage(
                    params, clamp, stage, step, iters, auc, **o
                )
                auc_time += at
        finally:
            try:
                self._feature_swapped = (
                    None if corner_restore is None else corner_restore["swapped"]
                )
                params = restore_feature_corners(self, params, corner_restore)
            finally:
                rows["groups"] = saved_groups
                self._hold_intr = prev_hold_intr
                self._prior_on, self._prior_ref, self._prior_sigma = prior
                fs = getattr(self, "_fstage", None)
                self._fstage_scale = None if fs is None else fs.get("cutoff")
                ho_used = None if fs is None else fs.get("handoff")
                ho_mode_used = None if ho_used is None else ho_used.get("mode")
                self._fstage = None
                coarse_maps = None
                full_maps = None
                self._drop_graphs(keep_land=redraw)  # captured over the maps' addresses
        self._sync()
        info = self.last_stage_info
        info["feature_extract_time"] = t_feat
        info["feature_iterations"] = step - step0
        info["feature_time"] = time.perf_counter() - t0 - auc_time
        info["feature_scale"] = self._fstage_scale
        info["feature_handoff"] = ho_mode_used
        info["feature_corners_swapped"] = (
            0.0 if corner_restore is None else float(corner_restore["frac"])
        )
        info["probe_stats_by_pass"] = probe_by_pass
        info["probe_stats"] = (
            {k: sum(p[k] for p in probe_by_pass) for k in probe_by_pass[0]}
            if probe_by_pass
            else {}
        )
        if lim is not None:
            info["feature_rule"], info["feature_limited"] = rule, limited
        logger.info(
            "feature stage: %d channels, maps %s, extraction %.2f s, %d passes, "
            "%d iterations",
            maps_ch, maps_hw, t_feat, len(qs), step - step0,
        )  # fmt: skip
        return params, step, auc_time

    def _feature_cutoff(
        self,
        params,
        clamp,
        o,
        cfg,
        quantile,
        keep,
        compact_gamma=None,
        pair_cutoff=None,
    ):
        """The feature stage's Tukey cutoff from the current state: that
        ``quantile`` of the valid edges' residual norms (fused Triton value-only
        pass when eligible, else one torch cost pass). With ``pair_cutoff``
        set, shrinks each row's quantile toward the global cutoff via empirical
        Bayes (clamped to ``[gmin, gmax] * c_glob``) and writes the per-row
        cutoffs into ``cutoff_buf``. With ``keep`` or ``compact_gamma`` set,
        also builds compact per-row edge lists from the full valid population.
        """
        rows = self._rows
        cbuf = self._fstage.get("cutoff_buf")
        ho = self._fstage.get("handoff")
        prev_ho = None if ho is None else (ho["pass_id"], ho["buf_gen"], ho["acc_gen"])
        if ho is not None:
            ho["pass_id"] += 1
            ho["buf_gen"] = -1
            ho["acc_gen"] = -1
        # Clear any active edge list before measuring norms so Pass 2/3 cutoffs
        # are always computed over the full valid-edge population (M3).
        prev_list = self._fstage.get("list")
        has_prev_cutoff = "cutoff" in self._fstage
        prev_cutoff = self._fstage.get("cutoff")
        has_prev_rule = "rule" in self._fstage
        prev_rule = self._fstage.get("rule")
        prev_cbuf = cbuf.clone() if cbuf is not None else None
        self._fstage["list"] = None
        need_list = (keep is not None) or (compact_gamma is not None)
        need_row_stats = pair_cutoff is not None
        need_full = need_list or need_row_stats
        res = None
        ok = False
        try:
            if self._triton_rows() and self.dtype == torch.float32:
                res = lm_feat_norms(
                    params,
                    self._geo(),
                    rows,
                    min_depth=self.sampled_depth.min_depth,
                    chunk_rows=2048,
                    return_full=need_full,
                )
            if res is not None:
                n, full = res
                del res
                n = n.float()
            else:
                self._fstage["cutoff"] = 1.0
                if cbuf is not None:
                    cbuf.fill_(1.0)
                self._fstage["record"] = []
                if need_full:
                    self._fstage["record_full"] = []
                self._evaluate(
                    params, False, clamp, o["huber_delta"], int(cfg["chunk_rows"])
                )
                n = torch.cat(self._fstage.pop("record")).float()
                full = self._fstage.pop("record_full", None)
            set_rule = (
                self._fstage.get("rule_q") is not None and "rule" not in self._fstage
            )
            n_fin = n[torch.isfinite(n)]
            r_val = None
            if set_rule:
                c_val, r_val = _exact_quantile(
                    n_fin, (float(quantile), float(self._fstage["rule_q"]))
                )
            else:
                c_val = float(_exact_quantile(n_fin, float(quantile)))
            c_vec = None
            if (
                need_row_stats
                and full
                and cbuf is not None
                and math.isfinite(c_val)
                and c_val > 0.0
            ):
                q_row, cnt_row = _row_quantiles(full, float(quantile))
                assert q_row.shape[0] == rows["src"].shape[0], (
                    q_row.shape,
                    rows["src"].shape,
                )
                n0 = float(pair_cutoff["n0"])
                alpha = float(pair_cutoff["alpha"])
                gmin = float(pair_cutoff["gmin"])
                gmax = float(pair_cutoff["gmax"])
                cnt_f = cnt_row.float()
                wt = (
                    cnt_f / (cnt_f + n0)
                    if n0 > 0.0
                    else (cnt_row > 0).to(torch.float32)
                )
                q_clamped = torch.where(
                    torch.isfinite(q_row) & (cnt_row > 0),
                    q_row.clamp(gmin * c_val, gmax * c_val),
                    torch.full_like(q_row, c_val),
                )
                c_vec = ((1.0 - alpha * wt) * c_val + (alpha * wt) * q_clamped).clamp(
                    min=1e-6
                )
            new_list = None
            if need_list and full:
                # Build compact per-row edge lists from chunked (norms, valid)
                # without concatenating the full float32 norms tensor.
                thresh_vec = None
                if keep is not None:
                    thresh = float(_exact_quantile(n_fin, float(keep)))
                elif c_vec is not None:
                    thresh_vec = float(compact_gamma) * c_vec
                    thresh = None
                else:
                    thresh = float(compact_gamma) * c_val
                listed_parts = []
                n_off_parts = []
                off_r = 0
                for nf_c, vf_c in full:
                    mc = nf_c.shape[0]
                    fin_c = vf_c & torch.isfinite(nf_c)
                    if thresh_vec is not None:
                        lc = fin_c & (nf_c <= thresh_vec[off_r : off_r + mc, None])
                    else:
                        lc = fin_c & (nf_c <= thresh)
                    listed_parts.append(lc)
                    n_off_parts.append((vf_c & ~lc).sum(1, dtype=torch.int32))
                    off_r += mc
                del full
                listed = (
                    torch.cat(listed_parts, dim=0)
                    if len(listed_parts) > 1
                    else listed_parts[0]
                )
                n_off = (
                    torch.cat(n_off_parts, dim=0)
                    if len(n_off_parts) > 1
                    else n_off_parts[0]
                )
                del listed_parts, n_off_parts
                assert listed.shape[0] == rows["src"].shape[0], (
                    listed.shape,
                    rows["src"].shape,
                )
                csr_only = bool(
                    getattr(self, "_hold_intr", False)
                    and self._triton_rows()
                    and self.dtype == torch.float32
                )
                new_list = edge_lists(
                    listed, None, rows, csr_only=csr_only, n_off=n_off
                )
                del listed, n_off
            else:
                full = None
            self._fstage["cutoff"] = c_val
            if set_rule:
                self._fstage["rule"] = r_val
            if cbuf is not None:
                if c_vec is not None:
                    cbuf.copy_(c_vec)
                else:
                    cbuf.fill_(c_val)
            if new_list is not None:
                self._fstage["list"] = new_list
                self._fstage["list_generation"] = (
                    self._fstage.get("list_generation", 0) + 1
                )
            elif need_list:
                # Empty valid population cleared self._fstage["list"] = None above.
                self._fstage["list_generation"] = (
                    self._fstage.get("list_generation", 0) + 1
                )
            ok = True
        finally:
            self._fstage.pop("record", None)
            self._fstage.pop("record_full", None)
            if not ok:
                if has_prev_cutoff:
                    self._fstage["cutoff"] = prev_cutoff
                else:
                    self._fstage.pop("cutoff", None)
                if has_prev_rule:
                    self._fstage["rule"] = prev_rule
                else:
                    self._fstage.pop("rule", None)
                if prev_cbuf is not None:
                    cbuf.copy_(prev_cbuf)
                if prev_ho is not None:
                    ho["pass_id"], ho["buf_gen"], ho["acc_gen"] = prev_ho
            if (not ok or not need_list) and prev_list is not None:
                self._fstage["list"] = prev_list

    def _feature_max_edge(self, cfg):
        """Longest side of the feature maps: ``cfg["max_edge"]``, lowered
        until the scene's half-precision maps (one padded canvas per image)
        fit in ``cfg["map_gb"]`` GiB, and never above the largest image's
        own longest side (no upscaling: Pixel-Perfect SfM's "at most").
        """
        hw = self.images_hw.params.double()
        side = hw.max(1, keepdim=True).values
        canvas = float((hw / side).max(0).values.prod())  # canvas / side^2
        per_px = self.num_images * int(cfg["channels"]) * 2
        fit = (cfg["map_gb"] * 2**30 / per_px / canvas) ** 0.5
        # The files' sizes (the loader's coords; feed-forward inputs may lack them).
        native = [
            max(int(v["coords"][4]), int(v["coords"][5]))
            for v in self.images.values()
            if "coords" in v
        ]
        cap = max(native) if native else int(cfg["max_edge"])
        return min(int(cfg["max_edge"]), int(fit), cap)

    def _gd_warm_start(self):
        """EPO's Adam + MLP loop; its cameras become LM's start.

        LM alone stalls where a cluster of consecutive shots starts far off:
        EPO's MLP, one network for all poses, moves such a cluster together
        with its neighbours, a path LM's per-camera steps do not take. A
        short run of it, then LM, beats LM alone (17 -> 7 scenes below GD
        - 3 AUC@5 over 187, vggt / vggt_omega / pi3x). Only the
        poses and focal scales carry over (the loop is pinhole); the radial
        terms and principal point keep their start values and the depth
        corrections start from zero. Returns the loop's optimisation time.
        """
        self.poses.use_mlp = True
        self.poses.update_all_matrices()
        self.completed_iterations = 0
        try:
            with torch.enable_grad():  # forward() itself runs under no_grad
                EPO.forward(self, early_stop="pose", compute_mre=False)
        finally:
            self._drop_warm_start_graphs()
        # Bake: read the MLP-refined poses (t_offset included), then switch
        # the MLP off so the modules hold plain R, t again for export.
        self.poses.update_all_matrices()
        P = self.poses.get_all_matrices().detach()
        self.poses.use_mlp = False
        self.poses.update_all_matrices()
        self.lm_params["q"] = rotmat_to_quat(P[:, :3, :3])
        self.lm_params["t"] = P[:, :3, 3].clone()
        alpha = self.intrinsics.params.detach().reshape(-1).clone()
        self.lm_params["alpha"] = alpha
        self._warm_pending = False
        return self.timings["total_optimization"]

    def _drop_warm_start_graphs(self):
        """Release the Adam graphs before LM starts, without ``gc.collect()``."""
        release_captured_graph(getattr(self, "_geometry_graph", None))
        release_captured_graph(getattr(self.poses, "_graphed_mlp", None))
        self._geometry_graph = self.poses._graphed_mlp = None

    def _warm_up(self, params, clamp_max, huber_delta, chunk_rows):
        """Load the row kernels once, outside the timed loop.

        The Triton kernels only need priming once per specialization. The time
        goes to ``timings["lm_compile"]``.
        """
        self._sync()
        t0 = time.perf_counter()
        vis_on = (
            getattr(self, "_vis", None) is not None
            and getattr(self, "_fstage", None) is None
        )
        pkey = self._triton_prime_key(params, vis_pw=vis_on)
        kw = {
            "clamp_max": clamp_max,
            "huber_delta": huber_delta,
            "chunk_rows": chunk_rows,
        }
        if not self._lm_warm and (pkey is None or pkey not in _TRITON_PRIMED):
            self._prime_kernels(params, kw, vis_on, depth_only=True)
            if pkey is not None:
                _TRITON_PRIMED.add(pkey)
        self._lm_warm = True
        if getattr(self, "_tangent_cfg", None) is not None:
            # The map front end's lazy kernel / library initialisation (first
            # blur, Sobel, gathers of a process, at this image size) would
            # otherwise land in the timed stage that builds the maps.
            canny = self.edge_extractor.canny
            tkey = (
                self.edges_padded.params.device.index,
                float(canny.sigma[0]),
                int(canny.kernel_size[0]),
                self.images_size,
            )
            if not self._triton_rows() or tkey not in _TANGENT_NORMALS_PRIMED:
                n0 = min(self.image_id_map, key=self.image_id_map.get)
                im = read_front_end_image(self, n0)[None]
                em = self.images[n0]["edges_map"].to(self.device)[None] > 0
                edge_normals(im, em, canny.sigma[0], canny.kernel_size[0])
                if self._triton_rows():
                    _TANGENT_NORMALS_PRIMED.add(tkey)
        self._sync()
        self.timings["lm_compile"] = time.perf_counter() - t0

    @torch.no_grad()
    @_join_prefetch_on_exit
    def forward(
        self,
        config: SolverConfig | Mapping[str, Any] | str | os.PathLike | None = None,
        *,
        feature_stage=None,
        fixed_images=None,
        fixed_poses=False,
        dropped_images=None,
        query_depth=True,
        gt_path=None,
        opt="optimized_reconstruction/_current_test_lm",
        auc_every=5,
    ):
        """Run Levenberg-Marquardt until the relative cost decrease stalls.

        One LM stage per ``config.clamp_max`` value, from wide to tight: the
        wide stage finds the basin on weak initialisations, the tight one the
        precision. Each stage runs ``config.schedule``; within a phase, each
        iteration solves the damped normal equations, line-searches the step
        and adapts the damping. With ``schedule="depth_last"`` and more than 4
        free cameras, the first coarse stage automatically restricts pose steps
        to a smooth affine field of the camera centres
        (:mod:`lm_helpers.smooth`). With multiple lenses and free depth on
        mapping runs, frozen-depth phases also move one depth scale per lens.

        Args:
            config: Stage and pipeline configuration as a :class:`SolverConfig`,
                a mapping passed to :meth:`SolverConfig.from_dict`, a path to a
                TOML file passed to :meth:`SolverConfig.from_toml`, or ``None``
                for ``SolverConfig()`` defaults.
            feature_stage: ``None`` (default), ``True`` (:data:`FEATURE_STAGE`)
                or a dict over it: one optional featuremetric bundle-adjustment
                stage after the anneal stages (:meth:`_feature_stage`).
            fixed_images: Images to hold fixed (names, indices or a bool
                mask); the rest are optimized. ``None`` optimizes everything.
                See :meth:`set_fixed_images`.
            fixed_poses: Hold every camera pose fixed and move the depth only.
                Needs ``config.schedule == "joint"``; skips the warm start.
            dropped_images: Images held out of the viewgraph entirely (and
                frozen), as if they were not part of the scene.
            query_depth: ``False`` optimizes the free images from map edges
                only, never reading their depth (a query with a pose and an
                RGB image). Their depth then has nothing to solve, so the
                run is pose-only.
            gt_path: GT COLMAP model; enables AUC tracking (excluded from
                the timing).
            opt: Scratch export folder used for the AUC evaluations.
            auc_every: Iterations between two AUC evaluations.
        """
        cfg = resolve_config(config)
        if isinstance(feature_stage, Mapping):
            _parse_feature_levels(feature_stage.get("levels", ()))
        if (
            feature_stage is not None
            and getattr(self, "image_path_list", None) is None
            and type(self)._feature_stage is EPOLM._feature_stage
        ):
            # Said before the solve, not after it. (A subclass that hands the
            # stage its frames overrides it: reloc.solve._QueryEPOLM.)
            raise ValueError(
                "feature_stage reads the images from disk again: not for an "
                "instance built in memory (from_ff)"
            )
        self.lm_distortion = cfg.distortion
        act = {
            n: o and (cfg.distortion or n not in ("k1", "k2"))
            and (cfg.principal_point or n not in ("cx", "cy"))
            for n, o in self.intr_optim.items()
        }  # fmt: skip
        act["k2"] = act["k2"] and "k2" in self.lm_params
        self._intr_act = act
        self._lm_ext = act["k2"] or act["cx"] or act["cy"]
        self.set_fixed_images(fixed_images, dropped_images, query_depth)
        if fixed_poses and cfg.schedule != "joint":
            raise ValueError("fixed_poses: schedule='joint' (only the depth moves)")
        self._fixed_poses = bool(fixed_poses)
        fine_edges = cfg.fine_edges
        fine_size = cfg.fine_size
        mutual_check = cfg.mutual_check
        self._check_last_stage_options(fine_edges, mutual_check, cfg.oriented)
        # Re-test pairs after the warm start and after the last stage on mapping runs.
        mapping = fixed_images is None and dropped_images is None
        self._refit_state = self._feature_swapped = None
        on_disk = (
            getattr(self, "image_path_list", None) is not None
            or getattr(self, "_fine_loader", None) is not None
        )
        if fine_edges is not None and fine_size is not None and not on_disk:
            # Built in memory (from_ff): no images on disk to reload.
            logger.warning(
                f"fine_size={fine_size} needs the images on disk: the fine-edge "
                f"stage keeps {self.images_size} px"
            )
            fine_size = None
        self._max_pairs = cfg.max_pairs
        self.set_pairs(cfg.max_pairs)
        if cfg.depth_field not in (None, "affine"):
            raise ValueError(f"depth_field: None or 'affine', got {cfg.depth_field!r}")
        self._depth_field = cfg.depth_field
        # 1. Warm start: once per object, never with a fixed map (Adam would
        #    move it).
        t_warm = 0.0
        fixed = bool(self.fixed_mask.any()) or self._fixed_poses
        mag = getattr(self, "_mag", None)
        if (
            cfg.warm_start
            and self._warm_pending
            and not fixed
            and getattr(self, "len_viewgraph", 0) > 0
        ):
            t_warm = self._gd_warm_start()
        else:
            # Pose construction can capture the MLP even on a fixed window.
            self._drop_warm_start_graphs()
        self.timings["warm_start"] = t_warm
        self.regate_info = {}
        if not hasattr(self, "_regate_base"):  # the construction's size
            self._regate_base = self.images_size
        if mapping:
            self.regate_info["warm"] = self.retest_pairs(self.lm_params)
            t_warm += self.regate_info["warm"]["secs"]  # timed as optimisation
            mag = getattr(self, "_mag", None)
        self.timings["fine_edges"] = 0.0
        params = self.lm_params
        if self.num_pairs == 0 and mag is None:
            raise ValueError("the viewgraph has no pair: nothing to optimize")
        # 1b. magnified_attach="rows": activate matched-scale cross-camera rows
        #     before warm-up and coarse LM so separate camera groups stay
        #     geometrically coupled through every stage. Target PP derivatives
        #     are scaled by 2^-k in Torch and Triton, so no global PP freeze is
        #     needed.
        attach = mag is not None and fixed_images is None and dropped_images is None
        if not attach and getattr(self, "_keep_rows", False):
            self._keep_rows = False
            self.set_pairs(cfg.max_pairs)
        elif attach and not getattr(self, "_attached", False):
            self._build_level_dts()
            self._keep_rows = True
            self._frozen_pp_cams = []
            self._attached = True
            self.set_pairs(cfg.max_pairs)
        elif attach and not getattr(self, "_keep_rows", False):
            self._keep_rows = True
            self.set_pairs(cfg.max_pairs)
        if self.num_pairs == 0:
            raise ValueError("the viewgraph has no pair: nothing to optimize")
        self._lens = self._lens_groups()
        self._n_lens = int(self._lens.max()) + 1
        self._cam_scale = (
            self._n_lens > 1 and self._depth_free and not bool(self.fixed_mask.any())
        )
        if self._cam_scale:
            first = int(self.free_mask.nonzero()[0])
            self._scale_gauge_cam = int(self._lens[self.images_cams_ids[first, 1]])
            self._img_lens = self._lens[self.images_cams_ids[:, 1]]
        else:
            self._img_lens = None
        clamps = cfg.clamp_max
        huber_delta = cfg.huber_delta
        self._pp_prior = self._principal_point_prior(cfg.principal_point_sigma)
        self._scaled_floor = bool(cfg.scaled_floor)
        self._split_depth_step = bool(cfg.split_depth_step)
        self._on_cfg, self._on, self._on_untimed = cfg.oriented, None, 0.0
        self._on_primed, self._on_primed_key = False, None
        self._tangent_cfg, self._site = (
            self._check_tangent(cfg.tangent, fine_edges),
            None,
        )
        self._ph, self._pw, self._ph_ctx = None, None, None
        # visible_only: per-stage hidden fractions (_vis) and per-row uint8
        # visibility weights (_vis_pw) read by _geo() when _pw is absent.
        self._vis, self._vis_pw = ([] if cfg.visible_only else None), None
        self._fine_grey_for_tangent = self._tangent_cfg is not None and (
            self._tangent_cfg.get("stages", "anneal") != "anneal" or cfg.anneal > 0
        )
        self._ph_cfg = None
        if cfg.photometric:
            extra = {} if cfg.photometric is True else dict(cfg.photometric)
            self._ph_cfg = {**PHOTOMETRIC, **extra}
            if self._ph_cfg["weight"] is not None:
                photo_weight_form(self._ph_cfg["weight"])  # raises on a bad form
        self.rx_info = {}
        self._new_probe_graph()
        if self._triton_rows():
            self._lm_warm = False
        self._warm_up(params, clamps[0], huber_delta, _CHUNK_ROWS)  # not timed
        t_start = time.perf_counter()
        auc_time = 0.0 if gt_path is None else self._track_auc(params, gt_path, opt, 0)
        self.loss_list, self.lm_log, step = [], [], 0
        opts = {
            "huber_delta": huber_delta,
            "schedule": cfg.schedule,
            "chunk_rows": _CHUNK_ROWS,
        }
        self._prior_on, self._prior_ref, self._prior_sigma = False, None, None
        total = (
            math.inf if cfg.max_total_iterations is None else cfg.max_total_iterations
        )
        caps = (
            cfg.max_num_iterations,
            cfg.max_coarse_iterations or math.inf,
            total,
        )
        n_free = 0 if self._fixed_poses else int(self.free_mask.sum())
        smooth = cfg.schedule == "depth_last" and n_free > 4
        auc = (gt_path, opt, auc_every)
        # 1b. The fine stage's inputs (images and depth maps at fine_size) are
        #     decoded and resized on a CPU thread meanwhile; the fine stage
        #     only moves them to the device (lm_helpers.edges.InputPrefetch).
        self._prefetch = None
        if fine_edges is not None and fine_size is not None:
            fine_fn = getattr(self, "_fine_loader", None)
            if fine_fn is not None:
                self._prefetch = InputPrefetch(self, fine_size, fn=fine_fn)
            elif getattr(self, "image_path_list", None) is not None:
                self._prefetch = InputPrefetch(self, fine_size)
        # 2. Coarse stages (smooth first stage for depth_last with >4 free cameras).
        params, step, dt = self._run_coarse(params, clamps, smooth, caps, auc, opts)
        auc_time += dt
        # 3. Last stage, with whatever the caps left of the iteration budget.
        if cfg.schedule == "depth_last":
            opts["schedule"] = "pose_then_depth"
        iters = min(cfg.max_num_iterations, total - step)
        self.last_stage_info = {}
        self._edge_w = None
        if getattr(self, "_attached", False) and self._mag is not None:
            self.last_stage_info.update(self.magnified_info)
        last = (clamps[-1], len(clamps) - 1, mutual_check)
        # Keep per-edge depth curvatures from the last stage for carry_depth.
        carry = bool(cfg.carry_depth) and fine_edges is not None and "a" in params
        if iters > 0:
            o_last = {**opts, "keep_h": True} if carry else opts
            params, step, dt = self._last_stage(params, step, iters, auc, o_last, last)
            auc_time += dt
        last_h = getattr(self, "_last_h", None) if carry else None
        self._last_h = None
        if mapping:
            self.regate_info["last"] = self.retest_pairs(
                params, bool(getattr(self, "_magnified_attach", None))
            )
        # 4. The last stage once more on finer edges, with its own budget.
        untimed = 0.0  # its AUC tracking, re-extraction (loading) and warm-up
        clamp_last = clamps[-1]
        if fine_edges is not None and fine_size is not None:
            # px thresholds follow the working resolution from here on.
            s = fine_size / self.images_size
            clamp_last, huber_delta = clamp_last * s, huber_delta * s
            opts["huber_delta"] = huber_delta
            if mutual_check is not None:
                mutual_check = {**({} if mutual_check is True else mutual_check)}
                mutual_check["tau0"] = mutual_check.get("tau0", 1.0) * s
            last = (clamp_last, last[1], mutual_check)
        try:
            if fine_edges is not None:
                iters = min(cfg.max_num_iterations, total)
                params, step, untimed = self._fine_stage(
                    params, fine_edges, step, iters, auc, opts, last, fine_size, last_h
                )
            # 5. Anneal: halve the clamp and the Huber threshold, stage by stage.
            stage = last[1] + (fine_edges is not None)
            if cfg.anneal > 0:
                o = dict(opts, huber_delta=huber_delta / 2)
                self._tangent_setup(params, clamp_last / 2, o, "anneal_")
            # 5b. The feature stage's images (at the maps' resolution) decode on
            #     a CPU thread meanwhile (as the fine stage's, 1b).
            self._fprefetch = None
            if feature_stage is not None:
                fcfg = {
                    **FEATURE_STAGE,
                    **({} if feature_stage is True else feature_stage),
                }
                if getattr(self, "image_path_list", None) is not None:
                    size = self._feature_max_edge(fcfg)  # a device read: main thread
                    self._fprefetch = InputPrefetch(self, size, fn=_feature_images)
            for k in range(1, cfg.anneal + 1):
                o = dict(opts, huber_delta=huber_delta / 2**k)
                depth_on = self._depth_free and o["schedule"] != "pose"
                need_proj = (
                    k == 1 and bool(self._depth_field) and "a" in params and depth_on
                )
                if need_proj:
                    o["keep_h"] = True
                iters = min(cfg.max_num_iterations, total)
                self._oriented_rebin(params)
                params, step, dt = self._run_stage(
                    params, clamp_last / 2**k, stage + k, step, iters, auc, **o
                )
                auc_time += dt
                if need_proj:
                    h, self._last_h = getattr(self, "_last_h", None), None
                    if h is None:
                        kw = {
                            "clamp_max": clamp_last / 2**k,
                            "huber_delta": o["huber_delta"],
                            "chunk_rows": o["chunk_rows"],
                        }
                        h = self._jacobian(params, True, None, kw)[3]["h"]
                    self._project_depth_field(params["a"], h)  # once (depth_field)
                if (
                    k == cfg.anneal > 1
                    and self._depth_field
                    and "a" in params
                    and depth_on
                ):
                    params = self._refit_depth(
                        params,
                        4 * clamp_last / 2**k,
                        4 * o["huber_delta"],
                        o["chunk_rows"],
                    )
            # 5c. The last stage once more from its own end (restart_last).
            if cfg.restart_last > 0:
                o = dict(opts, huber_delta=huber_delta / 2**cfg.anneal)
                params, step, dt = self._run_stage(
                    params, clamp_last / 2**cfg.anneal, stage + cfg.anneal + 1, step,
                    cfg.restart_last, auc, **o,
                )  # fmt: skip
                auc_time += dt
        finally:
            self._ph_ctx = None
            self._fine_grey = None
            if self._vis is not None:
                self.last_stage_info["hidden"] = self._vis
                self._vis = self._vis_pw = None
        # 6. Optional featuremetric stage on the same edges (_feature_stage).
        # The edge stages' result is kept for lm_helpers.fallback, which
        # decides on it, not on the featuremetric one (ETH3D bridge: deciding
        # after the stage found another block and re-ran, -6.5 AUC@1).
        self._pre_feature = None
        if feature_stage is not None:
            self._pre_feature = {k: v.clone() for k, v in params.items()}
            o = dict(opts, huber_delta=huber_delta / 2**cfg.anneal)
            iters = min(cfg.max_num_iterations, total)
            params, step, dt = self._feature_stage(
                params, fcfg, clamp_last / 2**cfg.anneal, stage + cfg.anneal + 1, step,
                iters, auc, o,
            )  # fmt: skip
            auc_time += dt
            params = self._transfer_swapped_depth(params)
        if mapping:
            self._refit_state = bool(cfg.visible_only)
        self.completed_iterations = step
        self._sync()
        lm_time = time.perf_counter() - t_start - auc_time - untimed - self._on_untimed
        # The export, the MRE and later calls read EPO's isotropic fields.
        self._on = None
        self._site = None
        self._ph, self._pw, self._ph_ctx = None, None, None
        self.timings["total_optimization"] = t_warm + lm_time
        self.lm_params = params
        self._drop_graphs()
        # Graph replay uses the row caches' addresses. Drop them after the graphs.
        self._rows.pop("plans", None)
        self._rows.pop("segments", None)
        self._geo_cache = None
        self._scale_t = self._prior_ref = None
        self._write_back(params)
        if gt_path is not None:
            self.to_colmap(opt, save_points=False, verbose=False)
            self.compute_auc(opt, gt_path, step)
        if getattr(self, "len_viewgraph", 0) > 0:
            self.compute_mre()
        return self.loss_list[-1]
