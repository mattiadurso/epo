"""Pose benchmarking: relative-pose errors and AUC of a reconstruction.

:func:`eval_colmap_model` scores one COLMAP model against a ground-truth one:
every image pair's relative rotation and translation error, then the AUC of
the larger of the two at the requested thresholds. The pair errors are
computed in one vectorised pass over all pairs.
"""

from __future__ import annotations

import argparse
import functools
import logging
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pycolmap
from joblib import Parallel, delayed
from tqdm.auto import tqdm

# Same-directory imports work both as a package (``benchmark.benchmark_pose``)
# and as a top-level script (``python benchmark/benchmark_pose.py``).
try:
    from .utils_benchmark_pose import compute_AUC
except ImportError:  # script / sys.path execution
    from utils_benchmark_pose import compute_AUC

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Reconstruction loading + pose-dict cache                                     #
# --------------------------------------------------------------------------- #
def _extract_pose_dict(rec_or_dict):
    """Coerce a ``pycolmap.Reconstruction`` (or pose dict) to a pose dict.

    Returns ``{image_name: (R, t)}`` with ``R`` shape ``(3, 3)`` and ``t``
    shape ``(3,)``, both ``float64``. Idempotent on dicts so callers can
    accept either type uniformly. Arrays are copied out of pycolmap's C++
    storage so the dict is picklable and outlives the Reconstruction.
    """
    if isinstance(rec_or_dict, dict):
        return rec_or_dict
    return {
        img.name: (
            np.asarray(img.cam_from_world().rotation.matrix(), dtype=np.float64),
            np.asarray(img.cam_from_world().translation, dtype=np.float64),
        )
        for img in rec_or_dict.images.values()
    }


@functools.lru_cache(maxsize=64)
def _load_pose_dict_keyed(abs_path, _stat_key):
    """Inner cached parse keyed on (path, content-mtime).

    The extra ``_stat_key`` arg is part of the cache key — pass the
    composite mtime computed by :func:`_recon_stat_key` so a rewrite on
    disk invalidates automatically. Callers should not use this directly;
    use :func:`_load_pose_dict_cached`.
    """
    rec = pycolmap.Reconstruction(abs_path)
    return _extract_pose_dict(rec)


def _recon_stat_key(abs_path):
    """Composite mtime across the COLMAP files inside ``abs_path``.

    A directory's own mtime only changes on add/remove, not on in-place
    rewrites of files inside it. EPO writes to the same ``opt`` folder
    each ``auc_saving_freq`` step, so we key the cache on the max mtime
    of the underlying ``cameras|images|points3D.{bin,txt}`` files. Any
    rewrite bumps the key → cache miss → fresh parse.
    """
    candidates = (
        "cameras.bin",
        "images.bin",
        "points3D.bin",
        "cameras.txt",
        "images.txt",
        "points3D.txt",
    )
    mt = 0.0
    for name in candidates:
        p = os.path.join(abs_path, name)
        try:
            mt = max(mt, os.path.getmtime(p))
        except OSError:
            continue
    return mt


def _load_pose_dict_cached(abs_path):
    """Parse a reconstruction at ``abs_path`` once and cache its pose dict.

    The cache is process-local (``functools.lru_cache`` lives in whichever
    process calls this) and keyed on ``(abs_path, mtime_of_contents)`` —
    so an in-place rewrite of the underlying COLMAP files (e.g. EPO
    writing intermediate poses to the same folder every
    ``auc_saving_freq`` steps) invalidates the cache automatically.

    For multi-call workflows — e.g. evaluating the same target reconstruction
    against many input models — :func:`eval_colmap_model_all_scenes` pre-parses
    all unique
    paths in the parent process (populating this cache) and ships the
    resulting pose dicts to joblib workers via the closure, so workers
    never call ``pycolmap.Reconstruction`` themselves. Cached entries are
    small (~30 KB per 150-image scene); ``maxsize=64`` covers typical
    sweeps.

    Use :func:`clear_reconstruction_cache` to evict.
    """
    return _load_pose_dict_keyed(abs_path, _recon_stat_key(abs_path))


def clear_reconstruction_cache():
    """Drop all cached pose dicts (e.g. after a long-running notebook)."""
    _load_pose_dict_keyed.cache_clear()


# --------------------------------------------------------------------------- #
# Vectorised implementation                                                   #
# --------------------------------------------------------------------------- #
def _stack_poses(rec, names):
    """Pull (R, t) for ``names`` out of a Reconstruction or pose dict.

    Returns ``(R, t, present_mask)`` where ``R`` has shape ``(N, 3, 3)``,
    ``t`` has shape ``(N, 3)``, and ``present_mask`` marks names absent
    from the reconstruction (those slots in ``R``/``t`` are identity / zero
    placeholders and must be filtered out by callers).

    Accepts either a ``pycolmap.Reconstruction`` or a pre-extracted pose
    dict (see :func:`_extract_pose_dict`).
    """
    pose_dict = _extract_pose_dict(rec)
    n = len(names)
    R = np.empty((n, 3, 3), dtype=np.float64)
    t = np.empty((n, 3), dtype=np.float64)
    present = np.zeros(n, dtype=bool)
    for i, name in enumerate(names):
        entry = pose_dict.get(name)
        if entry is None:
            R[i] = np.eye(3)
            t[i] = 0.0
            continue
        R[i], t[i] = entry
        present[i] = True
    return R, t, present


def _relative_R_err_batched(R_pred, R_target, deg=True):
    """Relative rotation error, fully vectorised, numerically stable everywhere.

    Computes the geodesic angle of ``R_rel = R_pred @ R_target.T`` using
    ``theta = atan2(||skew(R_rel)||, (tr(R_rel) - 1) / 2)``, with no per-pair
    4x4 ``eigh`` as a quaternion-based error would need. The trace-only
    form ``arccos((tr-1)/2)`` is faster but loses precision near
    ``theta = 0`` due to ``1 - cos(theta) = theta^2/2`` cancellation.

    Args:
        R_pred: ``(N, 3, 3)`` array of predicted rotation matrices.
        R_target: ``(N, 3, 3)`` array of target rotation matrices.
        deg: return degrees if True, else radians.
    """
    # R_rel = R_pred @ R_target.T  (we never materialise the full N,3,3).
    # trace(R_rel) = sum_ij R_pred_ij * R_target_ij  (Frobenius inner product).
    trace = np.einsum("nij,nij->n", R_pred, R_target)
    cos_term = (trace - 1.0) * 0.5  # = cos(theta), exact in exact arithmetic.

    # Off-diagonal antisymmetric part of R_rel encodes sin(theta) * axis.
    # (R_rel - R_rel.T)_{ij} for ij in {(2,1),(0,2),(1,0)} give 2*sin*axis.
    # R_rel = R_pred @ R_target.T  ⇒  R_rel_{ij} = sum_k R_pred_{ik} R_target_{jk}.
    # We need (R_rel - R_rel.T)_{ij} = sum_k (R_pred_{ik} R_target_{jk}
    #                                       - R_pred_{jk} R_target_{ik}).
    a21 = np.einsum("nk,nk->n", R_pred[:, 2], R_target[:, 1]) - np.einsum(
        "nk,nk->n", R_pred[:, 1], R_target[:, 2]
    )
    a02 = np.einsum("nk,nk->n", R_pred[:, 0], R_target[:, 2]) - np.einsum(
        "nk,nk->n", R_pred[:, 2], R_target[:, 0]
    )
    a10 = np.einsum("nk,nk->n", R_pred[:, 1], R_target[:, 0]) - np.einsum(
        "nk,nk->n", R_pred[:, 0], R_target[:, 1]
    )
    # ||(R_rel - R_rel.T)/2|| = sin(theta).
    sin_term = 0.5 * np.sqrt(a21 * a21 + a02 * a02 + a10 * a10)

    err = np.arctan2(sin_term, cos_term)
    if deg:
        err = np.rad2deg(err)
    return err


def _relative_t_err_batched(t_pred, t_target, deg=True):
    """Translation-direction error, fully vectorised.

    ``arccos(sqrt(1 - max(eps, 1 - <u, v>^2)))`` where ``u``, ``v`` are the
    unit-normalised translations. Magnitude is intentionally discarded.
    """
    eps = 1e-15
    n_pred = np.linalg.norm(t_pred, axis=-1, keepdims=True)
    n_tgt = np.linalg.norm(t_target, axis=-1, keepdims=True)
    u = t_pred / (n_pred + eps)
    v = t_target / (n_tgt + eps)
    inner = np.sum(u * v, axis=-1)
    loss_t = np.maximum(eps, 1.0 - inner**2)
    err = np.arccos(np.sqrt(1.0 - loss_t))
    if deg:
        err = np.rad2deg(err)
    return err


def evaluate_scene(target_rec, input_rec, deg=True, verbose=False, cut=10):
    """Vectorised per-pair pose-error computation.

    ``cut``: a pair's error from this many degrees on is inf (the callers that
    take an AUC pass their largest threshold when it is above 10).

    Each image's (R, t) is fetched once, all N*(N-1)/2 relative poses come
    from two ``einsum`` calls, and the rotation error uses the trace formula.

    The "if either image is missing, error = inf" semantics are preserved.
    Accepts either ``pycolmap.Reconstruction`` objects or pre-extracted
    pose dicts (see :func:`_extract_pose_dict`); this lets
    :func:`eval_colmap_model_all_scenes` parse each unique path once in
    the parent process and ship picklable dicts to joblib workers.
    """
    target_pd = _extract_pose_dict(target_rec)
    input_pd = _extract_pose_dict(input_rec)
    target_images = np.array(sorted(target_pd.keys()))
    input_images_set = set(input_pd.keys())
    # Names are matched exactly; a naming mismatch (e.g. "IMG.jpg" vs
    # "1/IMG.jpg") can make every pair missing and the AUC 0.
    missing_names = target_pd.keys() - input_images_set
    if missing_names:
        n_common = len(target_images) - len(missing_names)
        warnings.warn(
            f"AUC eval: only {n_common}/{len(target_images)} GT image names are "
            "present in the evaluated model "
            f"(e.g. missing GT image {min(missing_names)!r}). "
            "Unmatched pairs count as errors."
        )

    # All unordered pairs (i, j) with i < j.
    idx_i, idx_j = np.triu_indices(len(target_images), k=1)
    name_i = target_images[idx_i]
    name_j = target_images[idx_j]

    # Fetch per-image poses once. Missing names get placeholder identity / zero
    # which we mask off afterwards.
    Rt, tt, present_t = _stack_poses(target_pd, target_images)  # GT always present.
    Ri, ti, present_i = _stack_poses(input_pd, target_images)  # may have gaps.

    R1_t, t1_t = Rt[idx_i], tt[idx_i]
    R2_t, t2_t = Rt[idx_j], tt[idx_j]
    R1_p, t1_p = Ri[idx_i], ti[idx_i]
    R2_p, t2_p = Ri[idx_j], ti[idx_j]

    # Relative pose: R_rel = R2 @ R1.T, t_rel = t2 - R_rel @ t1.
    R_target = np.einsum("nij,nkj->nik", R2_t, R1_t)
    t_target = t2_t - np.einsum("nij,nj->ni", R_target, t1_t)
    R_pred = np.einsum("nij,nkj->nik", R2_p, R1_p)
    t_pred = t2_p - np.einsum("nij,nj->ni", R_pred, t1_p)

    q_err = _relative_R_err_batched(R_pred, R_target, deg=deg)
    t_err = _relative_t_err_batched(t_pred, t_target, deg=deg)

    # Mask out pairs where either image is missing from the input reconstruction.
    missing = ~(present_i[idx_i] & present_i[idx_j])
    q_err[missing] = np.inf
    t_err[missing] = np.inf

    if verbose and missing.any():
        for idx in np.flatnonzero(missing):
            logger.info(f"Image {name_i[idx]} or {name_j[idx]} not in input model.")

    max_err = np.maximum(q_err, t_err)
    max_err = np.where(max_err < cut, max_err, np.inf)

    df = pd.DataFrame(
        {
            "image1": name_i,
            "image2": name_j,
            "q_error": q_err,
            "t_error": t_err,
            "max_error": max_err,
        }
    )
    return df, (len(input_images_set), len(target_images))


# --------------------------------------------------------------------------- #
# Public scene-level entry points                                             #
# --------------------------------------------------------------------------- #
def _read_eval_model(path, role):
    """Load a scene-level model and log the role and path on read failure."""
    try:
        return _load_pose_dict_cached(os.path.abspath(path))
    except Exception as e:
        logger.warning(f"Failed to read {role} model from {path}: {e}")
        return None


def _subset_target_poses(target_poses, subset_poses):
    """Keep the GT poses whose names are in the starting reconstruction."""
    names = target_poses.keys() & subset_poses.keys()
    if len(names) == len(target_poses):
        return target_poses
    warnings.warn(
        f"AUC eval: {len(names)} of {len(target_poses)} GT images in the "
        "starting model. AUC uses only those images."
    )
    return {name: target_poses[name] for name in names}


def eval_colmap_model(
    model_path,
    target_path,
    thrs=None,
    return_df=False,
    AUC_col="max_error",
    verbose=False,
    *,
    target_subset_path=None,
):
    """Evaluate one reconstruction against a target.

    Reconstructions parsed here are cached by absolute path (see
    :func:`_load_pose_dict_cached`), so repeated calls against the same
    target are essentially free after the first parse.

    ``target_subset_path`` limits the target to image names in a starting
    reconstruction, so all models can use the same GT subset.
    """
    if thrs is None:
        thrs = [1, 3, 5]

    rec_input = _read_eval_model(model_path, "input")
    if rec_input is None:
        return np.array([np.nan] * len(thrs)), (np.nan, np.nan), None
    rec_target = _read_eval_model(target_path, "target")
    if rec_target is None:
        return np.array([np.nan] * len(thrs)), (np.nan, np.nan), None
    if target_subset_path is not None:
        subset_poses = _read_eval_model(target_subset_path, "subset")
        if subset_poses is None:
            return np.array([np.nan] * len(thrs)), (np.nan, np.nan), None
        rec_target = _subset_target_poses(rec_target, subset_poses)

    df, num_images = evaluate_scene(
        rec_target, rec_input, verbose=verbose, cut=max(10, *thrs)
    )
    AUC_score_max = np.array(compute_AUC(df[AUC_col], thrs))

    if return_df:
        return AUC_score_max, num_images, df

    return AUC_score_max, num_images, None


def _eval_from_pose_dicts(input_pd, target_pd, thrs, return_df, AUC_col, verbose):
    """Worker entry point: operate on pre-parsed pose dicts, no pycolmap I/O.

    ``input_pd`` / ``target_pd`` may be ``None`` if the corresponding path
    failed to parse in the parent; in that case we return NaN AUCs to
    preserve the previous "skip with NaN" semantics.
    """
    if input_pd is None or target_pd is None:
        return np.array([np.nan] * len(thrs)), (np.nan, np.nan), None
    cut = max(10, *thrs)  # no pair under a threshold asked for is cut
    df, num_images = evaluate_scene(target_pd, input_pd, verbose=verbose, cut=cut)
    AUC_score_max = np.array(compute_AUC(df[AUC_col], thrs))
    if return_df:
        return AUC_score_max, num_images, df
    return AUC_score_max, num_images, None


def eval_colmap_model_all_scenes(
    input_path,
    target_path,
    input_folder="colmap/sparse/0",
    target_folder="sparse",
    thrs=None,
    AUC_col="max_error",
    return_df=False,
    n_jobs=-1,
    round_to=2,
    verbose=True,
) -> pd.DataFrame:
    """Evaluate the model on all the scenes in the data_path using parallel processing.

    These must be in COLMAP format. The model is evaluated at the specified thresholds.

    All unique reconstruction paths are parsed **once in the parent process**
    via :func:`_load_pose_dict_cached`, then the resulting pose dicts are
    shipped to joblib workers through the call closure. Workers never call
    ``pycolmap.Reconstruction`` themselves. For multi-call flows — e.g.
    evaluating many models against the same target — target paths are cache
    hits on the
    second model onwards, cutting per-dataset wall time roughly in half.
    """
    if thrs is None:
        thrs = [0.5, 1, 3, 5, 10]
    # Get scene names from both directories
    input_scene_names = set(os.listdir(input_path))
    target_scene_names = set(os.listdir(target_path))

    # Keep only common scenes
    common_scenes = sorted(input_scene_names & target_scene_names)

    logger.info(f"Found {len(common_scenes)} common scenes.")

    if len(common_scenes) == 0 and verbose:
        logger.warning("No common scenes found!")
        return pd.DataFrame()

    # Build paths for common scenes only
    input_paths = [
        os.path.join(input_path, scene, input_folder) for scene in common_scenes
    ]
    target_paths = [
        os.path.join(target_path, scene, target_folder) for scene in common_scenes
    ]

    # Verify paths exist
    valid_pairs = []
    valid_scenes = []
    for inp, tgt, scene in zip(input_paths, target_paths, common_scenes, strict=False):
        if os.path.exists(inp) and os.path.exists(tgt):
            valid_pairs.append((inp, tgt))
            valid_scenes.append(scene)
        else:
            logger.warning(f"Skipping {scene}: paths don't exist at {inp} and {tgt}")

    logger.info(f"Evaluating {len(valid_pairs)} valid scenes.")

    # ---- Parent-side pre-parse ---------------------------------------------
    # Resolve and de-dup every path we'll touch, then parse each one through
    # the LRU cache. On a second call with the same target_path, every target
    # is a cache hit and the only filesystem work is the new input recs.
    unique_paths = {os.path.abspath(p) for pair in valid_pairs for p in pair}
    parsed: dict[str, dict | None] = {}
    for p in unique_paths:
        try:
            parsed[p] = _load_pose_dict_cached(p)
        except Exception as e:
            logger.warning(f"Failed to read reconstruction at {p}: {e}")
            parsed[p] = None

    work = [
        (
            parsed[os.path.abspath(inp)],
            parsed[os.path.abspath(tgt)],
        )
        for inp, tgt in valid_pairs
    ]

    parallel_results = Parallel(n_jobs=n_jobs)(
        delayed(_eval_from_pose_dicts)(
            input_pd,
            target_pd,
            thrs,
            return_df,
            AUC_col,
            verbose,
        )
        for input_pd, target_pd in tqdm(
            work,
            desc="Evaluating scenes",
            total=len(work),
        )
    )

    results = [r[0] for r in parallel_results]
    num_images = [r[1] for r in parallel_results]
    reg_images = [r[0] for r in num_images]
    tot_images = [r[1] for r in num_images]
    dfs = [r[2] for r in parallel_results] if return_df else None

    if return_df:
        dfs_path = Path(input_path + "_results_dfs")
        dfs_path.mkdir(parents=True, exist_ok=True)
        for scene_name, df in zip(valid_scenes, dfs, strict=False):
            if df is not None:
                df.to_csv(dfs_path / f"results_{scene_name}.csv", index=False)
        logger.info(f"Saved individual result dataframes to {dfs_path}")

    res = {}
    for auc_scores, scene_name in zip(results, valid_scenes, strict=False):
        if auc_scores is not None:
            res[scene_name] = auc_scores

    df_res_colmap = pd.DataFrame(res, index=thrs).transpose()

    df_res_colmap["reg_images"] = reg_images
    df_res_colmap["tot_images"] = tot_images
    df_res_colmap = df_res_colmap.sort_index()

    df_res_colmap.columns = [f"auc@{thr}" for thr in thrs] + [
        "reg_images",
        "tot_images",
    ]
    df_res_colmap = df_res_colmap[
        ["reg_images", "tot_images"] + [f"auc@{thr}" for thr in thrs]
    ]

    df_res_colmap.loc["mean"] = df_res_colmap.mean(numeric_only=True)

    df_res_colmap = df_res_colmap.round(round_to)

    return df_res_colmap


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-model", type=str, required=True)
    parser.add_argument("--target-model", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="benchmark_results/results")
    parser.add_argument("--many-scenes", action="store_true")
    parser.add_argument("--input-folder", type=str, default="colmap/sparse/0")
    parser.add_argument("--target-folder", type=str, default="sparse")
    parser.add_argument("--mapper", type=str, default="colmap")
    parser.add_argument("--thrs", type=float, nargs="+", default=[1, 3, 5, 10, 15, 30])
    args = parser.parse_args()

    s = time.time()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.many_scenes:
        df_res = eval_colmap_model_all_scenes(
            args.input_model,
            args.target_model,
            thrs=args.thrs,
            n_jobs=16,
            input_folder=args.input_folder,
            target_folder=args.target_folder,
        )
        df_res.to_csv(
            os.path.join(args.output_dir, f"results_all_scenes_{args.mapper}.csv"),
            index=True,
        )
        print(df_res)
    else:
        auc_scores, _, df = eval_colmap_model(
            args.input_model,
            args.target_model,
            thrs=args.thrs,
            return_df=True,
        )
        print(f"AUC scores at {args.thrs}: {auc_scores}")
        if df is not None:
            df.to_csv(
                os.path.join(
                    args.output_dir, f"results_single_scene_{args.mapper}.csv"
                ),
                index=False,
            )
            print(df)

    print(f"Total time: {time.time() - s:.2f} seconds.")
