r"""Online reconstruction benchmarking: Sim(3) ATE RMSE on TUM trajectories.

:func:`eval_trajectory` aligns a predicted TUM trajectory
(``timestamp tx ty tz qx qy qz qw``, camera-to-world) to a ground-truth TUM
trajectory by matching each predicted frame to the nearest ground-truth
timestamp within ``max_dt`` seconds (the rule of TUM's ``associate.py``) and
fitting a Sim(3) transform via Umeyama alignment.

Single sequence::

    python benchmark/benchmark_online.py \
        --pred out/desk/trajectory.txt \
        --gt data/tum/rgbd_dataset_freiburg1_desk/groundtruth.txt

Many sequences (``<seq>/<--pred-file>`` against ``<seq>/<--gt-file>``)::

    python benchmark/benchmark_online.py --many-scenes \
        --pred out/tum --pred-file trajectory.txt \
        --gt data/tum --gt-file groundtruth.txt
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from epo.helpers.similarity import umeyama


def _match_timestamps(
    times: np.ndarray, gt_times: np.ndarray, max_dt: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Nearest ``gt_times`` index for each timestamp in ``times``, within ``max_dt``."""
    if gt_times.size == 0:
        return np.zeros(len(times), dtype=int), np.zeros(len(times), dtype=bool)
    order = np.argsort(gt_times)
    gt_sorted = gt_times[order]
    idx = np.searchsorted(gt_sorted, times)
    left = np.clip(idx - 1, 0, len(gt_sorted) - 1)
    right = np.clip(idx, 0, len(gt_sorted) - 1)
    d_left = np.abs(times - gt_sorted[left])
    d_right = np.abs(times - gt_sorted[right])
    pick_right = d_right < d_left
    nearest = order[np.where(pick_right, right, left)]
    keep = np.where(pick_right, d_right, d_left) <= max_dt
    return nearest, keep


def eval_trajectory(
    pred_path: str | Path,
    gt_path: str | Path,
    *,
    max_dt: float = 0.02,
) -> dict[str, float | int]:
    """Compute Sim(3)-aligned ATE RMSE between two TUM trajectory files.

    Returns a dict with ``ate_rmse`` (in ground-truth units), ``scale``,
    ``matched``, and ``total``.
    """
    pred = np.loadtxt(str(pred_path), ndmin=2)
    gt = np.loadtxt(str(gt_path), ndmin=2)
    if pred.size == 0 or gt.size == 0:
        raise ValueError("trajectory file is empty")

    times = pred[:, 0]
    gt_times = gt[:, 0]
    nearest, keep = _match_timestamps(times, gt_times, max_dt=max_dt)
    matched = int(keep.sum())
    distinct = int(np.unique(gt_times[nearest[keep]]).size)
    if distinct < 3:
        raise ValueError(
            f"fewer than 3 distinct timestamps matched within {max_dt} s "
            f"(got {distinct} across {matched} frames)"
        )

    src = pred[keep, 1:4]
    dst = gt[nearest[keep], 1:4]
    scale, R, t = umeyama(src, dst)
    err = dst - (scale * src @ R.T + t)
    rmse = float(np.sqrt((err**2).sum(axis=1).mean()))
    return {
        "ate_rmse": rmse,
        "scale": float(scale),
        "matched": matched,
        "total": len(pred),
    }


def parse_args() -> argparse.Namespace:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--pred", required=True, help="Predicted TUM trajectory (or sequences root)."
    )
    p.add_argument(
        "--gt", required=True, help="Ground-truth TUM trajectory (or sequences root)."
    )
    p.add_argument(
        "--many-scenes", action="store_true", help="Evaluate all sequences under roots."
    )
    p.add_argument(
        "--pred-file",
        default="trajectory.txt",
        help="File inside each predicted sequence.",
    )
    p.add_argument(
        "--gt-file", default="groundtruth.txt", help="File inside each GT sequence."
    )
    p.add_argument(
        "--max-dt",
        type=float,
        default=0.02,
        help="Timestamp association tolerance (s).",
    )
    return p.parse_args()


def main() -> None:
    """Evaluate one trajectory or a folder of sequences."""
    args = parse_args()
    if not args.many_scenes:
        res = eval_trajectory(args.pred, args.gt, max_dt=args.max_dt)
        print(
            f"ATE RMSE: {res['ate_rmse']:.4f} "
            f"({res['matched']}/{res['total']} matched, scale={res['scale']:.4f})"
        )
        return

    seqs = sorted(
        d for d in os.listdir(args.pred) if os.path.isdir(os.path.join(args.pred, d))
    )
    rows = []
    print(f"{'sequence':<32} | {'ATE RMSE':>10} | {'matched':>11} | {'scale':>8}")
    print("-" * 70)
    for seq in seqs:
        pf = os.path.join(args.pred, seq, args.pred_file)
        gf = os.path.join(args.gt, seq, args.gt_file)
        if not (os.path.isfile(pf) and os.path.isfile(gf)):
            continue
        res = eval_trajectory(pf, gf, max_dt=args.max_dt)
        rows.append(res)
        print(
            f"{seq:<32} | {res['ate_rmse']:10.4f} | "
            f"{res['matched']:5d}/{res['total']:<5d} | {res['scale']:8.4f}"
        )
    if rows:
        print("-" * 70)
        print(
            f"{f'mean ({len(rows)} sequences)':<32} | "
            f"{np.mean([r['ate_rmse'] for r in rows]):10.4f} |"
        )


if __name__ == "__main__":
    main()
