r"""Dense depth benchmarking (Table 2): AbsRel, delta-1.05, and coverage.

:func:`eval_scene_depth` aligns a predicted COLMAP model's scale to a
ground-truth COLMAP model via Umeyama Sim(3) on camera centers, resizes each
predicted depth map (respecting ``letterbox_box`` when present) to the
evaluation resolution (long side 512 px by default), and scores against
per-image ground-truth depth maps (``.h5`` with a ``depth`` dataset, or
``.npy``):

- ``abs_rel`` (%): mean ``|d_pred - d_gt| / d_gt`` over confident valid pixels;
- ``delta_105`` (%): share of confident valid pixels with
  ``max(d_pred / d_gt, d_gt / d_pred) < 1.05``;
- ``cov`` (%): share of valid ground-truth pixels above ``conf_thres``.

Single scene::

    python benchmark/benchmark_depth.py \
        --pred-model out/courtyard/sparse_epo \
        --depths out/courtyard/depths.pth \
        --gt-model courtyard/sparse \
        --gt-depths courtyard/depths

Many scenes (``<scene>/<--pred-folder>`` against ``<scene>/<--gt-folder>``)::

    python benchmark/benchmark_depth.py --many-scenes \
        --pred-model out/eth3d --pred-folder sparse_epo --depths-file depths.pth \
        --gt-model data/eth3d --gt-folder sparse_gt --gt-depths-folder depths
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pycolmap
import torch
import torch.nn.functional as F

from epo.helpers.load import crop_letterbox_map
from epo.helpers.similarity import umeyama


def scene_scale(pred_model: str | Path, gt_model: str | Path) -> float:
    """Umeyama Sim(3) scale factor mapping ``pred_model`` cameras to ``gt_model``."""
    pr = pycolmap.Reconstruction(str(pred_model))
    gt = pycolmap.Reconstruction(str(gt_model))
    p_by_name = {
        im.name: np.asarray(im.cam_from_world().inverse().translation, dtype=np.float64)
        for im in pr.images.values()
    }
    g_by_name = {
        im.name: np.asarray(im.cam_from_world().inverse().translation, dtype=np.float64)
        for im in gt.images.values()
    }
    common = sorted(set(p_by_name) & set(g_by_name))
    if len(common) < 3:
        raise ValueError(
            f"need at least 3 shared cameras for scale alignment, got {len(common)}"
        )
    src = np.stack([p_by_name[n] for n in common])
    dst = np.stack([g_by_name[n] for n in common])
    scale, _, _ = umeyama(src, dst)
    return float(scale)


def _load_gt_depth(gt_depths_dir: str | Path, stem: str) -> np.ndarray | None:
    """Load ``<stem>.npy`` or ``<stem>.h5`` (dataset ``depth``) as float32."""
    npy_path = os.path.join(str(gt_depths_dir), f"{stem}.npy")
    if os.path.isfile(npy_path):
        return np.load(npy_path).astype(np.float32)
    h5_path = os.path.join(str(gt_depths_dir), f"{stem}.h5")
    if os.path.isfile(h5_path):
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "h5py is required to read .h5 ground-truth depth maps "
                "(pip install h5py)"
            ) from exc
        with h5py.File(h5_path, "r") as f:
            return f["depth"][:].astype(np.float32)
    return None


def _resize_pred(
    entry: dict, target_hw: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray | None]:
    """Resize predicted depth & confidence to ``target_hw``, respecting ``letterbox_box``."""
    d = entry["depth"].float()[None, None]
    c = (
        entry["confidence"].float()[None, None]
        if entry.get("confidence") is not None
        else None
    )
    if "letterbox_box" in entry:
        d = crop_letterbox_map(d, entry["letterbox_box"], target_hw)
        if c is not None:
            c = crop_letterbox_map(c, entry["letterbox_box"], target_hw, fill=0.0)
    else:
        d = F.interpolate(d, size=target_hw, mode="bilinear", align_corners=False)
        if c is not None:
            c = F.interpolate(c, size=target_hw, mode="bilinear", align_corners=False)
    return d[0, 0].numpy(), None if c is None else c[0, 0].numpy()


def eval_scene_depth(
    pred_model: str | Path,
    depths_path: str | Path,
    gt_model: str | Path,
    gt_depths_dir: str | Path,
    *,
    conf_thres: float = 2.5,
    eval_long_side: int = 512,
) -> dict[str, float | int]:
    """Score one scene's predicted dense depth against ground-truth depth maps.

    Returns a dict with ``abs_rel`` (%), ``delta_105`` (%), ``cov`` (%),
    ``scale``, and ``num_images``.
    """
    scale = scene_scale(pred_model, gt_model)
    depths = torch.load(str(depths_path), map_location="cpu", weights_only=False)
    pr = pycolmap.Reconstruction(str(pred_model))

    ars, d105s, covs = [], [], []
    for im in pr.images.values():
        stem = os.path.splitext(im.name)[0]
        if stem not in depths:
            continue
        gt_raw = _load_gt_depth(gt_depths_dir, stem)
        if gt_raw is None:
            continue

        h, w = gt_raw.shape
        if eval_long_side and max(h, w) != eval_long_side:
            s = eval_long_side / max(h, w)
            target_hw = (int(round(h * s)), int(round(w * s)))
            gt_eval = F.interpolate(
                torch.from_numpy(gt_raw)[None, None],
                size=target_hw,
                mode="nearest-exact",
            )[0, 0].numpy()
        else:
            target_hw = (h, w)
            gt_eval = gt_raw

        valid_gt = np.isfinite(gt_eval) & (gt_eval > 0)
        n_gt = int(valid_gt.sum())
        if n_gt == 0:
            continue

        pred_d, pred_c = _resize_pred(depths[stem], target_hw)
        pred_d = pred_d * scale
        valid = valid_gt & np.isfinite(pred_d) & (pred_d > 0)
        if pred_c is not None:
            valid = valid & (pred_c >= conf_thres)
        n_valid = int(valid.sum())
        covs.append(100.0 * n_valid / n_gt)
        if n_valid == 0:
            continue

        p = pred_d[valid]
        g = gt_eval[valid]
        ars.append(float(np.mean(np.abs(p - g) / g) * 100.0))
        ratio = np.maximum(p / g, g / p)
        d105s.append(float(np.mean(ratio < 1.05) * 100.0))

    if not ars:
        raise ValueError(f"no valid depth pixels evaluated for {pred_model}")

    return {
        "abs_rel": float(np.mean(ars)),
        "delta_105": float(np.mean(d105s)),
        "cov": float(np.mean(covs)),
        "scale": scale,
        "num_images": len(ars),
    }


def parse_args() -> argparse.Namespace:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--pred-model", required=True, help="Predicted COLMAP model (or scenes root)."
    )
    p.add_argument(
        "--depths", default=None, help="Predicted depths.pth (single-scene mode)."
    )
    p.add_argument(
        "--gt-model", required=True, help="Ground-truth COLMAP model (or scenes root)."
    )
    p.add_argument(
        "--gt-depths",
        default=None,
        help="Ground-truth depth folder (single-scene mode).",
    )
    p.add_argument(
        "--many-scenes", action="store_true", help="Evaluate all scenes under roots."
    )
    p.add_argument(
        "--pred-folder", default="sparse_epo", help="Subfolder under each pred scene."
    )
    p.add_argument(
        "--depths-file",
        default="depths.pth",
        help="Depths file relative to pred scene.",
    )
    p.add_argument(
        "--gt-folder", default="sparse_gt", help="Subfolder under each GT scene."
    )
    p.add_argument(
        "--gt-depths-folder",
        default="depths",
        help="Depths folder under each GT scene.",
    )
    p.add_argument(
        "--conf-thres", type=float, default=2.5, help="Confidence threshold."
    )
    p.add_argument(
        "--eval-long-side",
        type=int,
        default=512,
        help="Evaluation long side (0 = native).",
    )
    return p.parse_args()


def main() -> None:
    """Evaluate one scene or a folder of scenes."""
    args = parse_args()
    if not args.many_scenes:
        depths = args.depths or os.path.join(args.pred_model, "depths.pth")
        if not args.gt_depths:
            raise SystemExit("--gt-depths is required in single-scene mode")
        res = eval_scene_depth(
            args.pred_model,
            depths,
            args.gt_model,
            args.gt_depths,
            conf_thres=args.conf_thres,
            eval_long_side=args.eval_long_side,
        )
        print(
            f"AbsRel: {res['abs_rel']:.2f}% | delta<1.05: {res['delta_105']:.2f}% | "
            f"Cov: {res['cov']:.2f}% ({res['num_images']} images, scale={res['scale']:.4f})"
        )
        return

    scenes = sorted(
        d
        for d in os.listdir(args.pred_model)
        if os.path.isdir(os.path.join(args.pred_model, d))
    )
    rows = []
    print(
        f"{'scene':<24} | {'AbsRel%':>8} | {'d<1.05%':>8} | {'Cov%':>7} | {'imgs':>4}"
    )
    print("-" * 62)
    for sc in scenes:
        pred_m = os.path.join(args.pred_model, sc, args.pred_folder)
        pred_d = os.path.join(args.pred_model, sc, args.depths_file)
        gt_m = os.path.join(args.gt_model, sc, args.gt_folder)
        gt_d = os.path.join(args.gt_model, sc, args.gt_depths_folder)
        if not (
            os.path.isdir(pred_m) and os.path.isfile(pred_d) and os.path.isdir(gt_d)
        ):
            continue
        res = eval_scene_depth(
            pred_m,
            pred_d,
            gt_m,
            gt_d,
            conf_thres=args.conf_thres,
            eval_long_side=args.eval_long_side,
        )
        rows.append(res)
        print(
            f"{sc:<24} | {res['abs_rel']:8.2f} | {res['delta_105']:8.2f} | "
            f"{res['cov']:7.2f} | {res['num_images']:4d}"
        )
    if rows:
        print("-" * 62)
        print(
            f"{f'mean ({len(rows)} scenes)':<24} | "
            f"{np.mean([r['abs_rel'] for r in rows]):8.2f} | "
            f"{np.mean([r['delta_105'] for r in rows]):8.2f} | "
            f"{np.mean([r['cov'] for r in rows]):7.2f} |"
        )


if __name__ == "__main__":
    main()
