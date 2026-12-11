"""EPO online: video frames -> keyframes -> VGGT-Omega + EPO-LM -> trajectory.

python epo_online.py --frames_path <sequence>/rgb --output_path out/<sequence> \
    [--gt_path <sequence>/groundtruth.txt]

``--frames_path`` is a folder of frames, taken in file-name order (the numbers
in the names as numbers: ``frame_2`` before ``frame_10``, ``0.05`` before
``0.1``), or a TUM ``rgb.txt`` (rows ``time path``). Two keyframes must not have
the same file name. One pass over the sequence
(``epo.online.EPOOnline``): keyframes by optical flow, VGGT-Omega on windows of
16 keyframes chained through 4 shared ones, EPO-LM over the last windows, loop
closures. No intrinsics needed. Writes ``<output_path>/trajectory.txt``, one
keyframe per row in the TUM format ``time tx ty tz qx qy qz qw`` (camera to
world; for a folder, ``time`` is the file name when the names are decimal
timestamps, else the frame index). The last lines say how many EPO-LM solves
were accepted, which failed or were rejected (the map stays as it was then),
and which windows were placed without all their shared keyframes.
"""

import argparse
import collections
import os
import re
import time

import numpy as np
from scipy.spatial.transform import Rotation

from epo.helpers.similarity import umeyama
from epo.online import EPOOnline, VGGTOmegaChunker, camera_center, select_keyframes

IMAGE_TYPES = (".jpg", ".jpeg", ".png")
_NUMBER = re.compile(r"\d+(\.\d+)?")


def in_order(names):
    """File names in the order of their numbers; the name itself breaks a tie.

    Names that are all numbers (frame counts, times: ``0.05.png``) go by
    their value, any others by the integers in them (``frame_2`` before
    ``frame_10``).
    """
    stems = [os.path.splitext(n)[0] for n in names]
    if all(_NUMBER.fullmatch(stem) for stem in stems):
        parts = [stem.partition(".") for stem in stems]
        keys = [(int(whole), digits) for whole, _, digits in parts]
    else:
        split = [re.split(r"(\d+)", n) for n in names]
        keys = [[(t.isdigit(), int(t) if t.isdigit() else t) for t in n] for n in split]
    return [n for _, n in sorted(zip(keys, names, strict=True))]


def read_frames(path):
    """Frame paths in order, and their times."""
    if os.path.isdir(path):
        names = [n for n in os.listdir(path) if n.lower().endswith(IMAGE_TYPES)]
        names = in_order(names)
        stems = [os.path.splitext(n)[0] for n in names]
        if all(_NUMBER.fullmatch(s) for s in stems) and any("." in s for s in stems):
            times = [float(s) for s in stems]
        else:
            times = list(range(len(names)))
        return [os.path.join(path, n) for n in names], times
    with open(path) as file:
        rows = [line.split() for line in file if line.strip()]
    rows = [row for row in rows if not row[0].startswith("#")]
    root = os.path.dirname(os.path.abspath(path))
    return [os.path.join(root, row[1]) for row in rows], [float(row[0]) for row in rows]


def _match_gt(times, gt_times, max_dt=0.02):
    """Nearest original row index in ``gt_times`` and ``<= max_dt`` mask for ``times``."""
    times = np.asarray(times, dtype=float)
    gt_times = np.asarray(gt_times, dtype=float)
    if gt_times.size == 0 or times.size == 0:
        return np.zeros(len(times), dtype=np.intp), np.zeros(len(times), dtype=bool)
    vals, first = np.unique(gt_times, return_index=True)
    idx = np.searchsorted(vals, times)
    left = np.clip(idx - 1, 0, len(vals) - 1)
    right = np.clip(idx, 0, len(vals) - 1)
    d_left, d_right = np.abs(vals[left] - times), np.abs(vals[right] - times)
    i_left, i_right = first[left], first[right]
    pick_right = (d_right < d_left) | ((d_right == d_left) & (i_right < i_left))
    nearest = np.where(pick_right, i_right, i_left)
    keep = np.where(pick_right, d_right, d_left) <= max_dt
    return nearest, keep


def check_inputs(paths, gt_path, times=None, max_dt=0.02):
    """Stop, before the model is loaded, on what the run cannot use."""
    if not paths:
        raise SystemExit("no frames (.jpg, .jpeg, .png) at --frames_path")
    if gt_path is not None and not os.path.isfile(gt_path):
        raise SystemExit(f"--gt_path {gt_path} is not a file (a TUM trajectory)")
    if gt_path is not None and times is not None:
        gt_times = np.loadtxt(gt_path, usecols=(0,), ndmin=1)
        nearest, keep = _match_gt(times, gt_times, max_dt)
        matched = int(keep.sum())
        distinct = int(np.unique(gt_times[nearest[keep]]).size)
        if distinct < 3:
            raise SystemExit(
                f"fewer than 3 distinct timestamps in --gt_path {gt_path} matched "
                f"within {max_dt} s (got {distinct} across {matched} frames): "
                "give rgb.txt, or a folder whose names are timestamps"
            )


def frame_keys(paths):
    """The map's keys of the keyframes ``paths``: their file names, each once."""
    names = [os.path.basename(p) for p in paths]
    twice = sorted(n for n, count in collections.Counter(names).items() if count > 1)
    if twice:
        raise SystemExit(
            f"{len(twice)} keyframes' file names are there twice (the first: "
            f"{twice[0]}): the map keys a keyframe by its file name"
        )
    return [f"0/{n}" for n in names]


def save_trajectory(path, poses, times):
    """Write world-to-camera 4x4 ``poses`` as a TUM trajectory (camera to world)."""
    rows = []
    for T, stamp in zip(poses, times, strict=True):
        quat = Rotation.from_matrix(T[:3, :3].T).as_quat()  # x, y, z, w
        rows.append((stamp, *camera_center(T), *quat))
    np.savetxt(path, np.array(rows), fmt="%.9f")


def ate_rmse(poses, times, gt_path, max_dt=0.02):
    """Trajectory error after a similarity fit to a TUM ground-truth file.

    Each keyframe takes the ground-truth row nearest in time, within
    ``max_dt`` seconds (the rule of TUM's ``associate.py``). Returns the RMSE
    in the ground truth's units and the number of keyframes scored.
    """
    gt = np.loadtxt(gt_path, ndmin=2)
    gt_times = gt[:, 0] if gt.size else np.empty(0, dtype=float)
    nearest, keep = _match_gt(times, gt_times, max_dt)
    matched = int(keep.sum())
    distinct = int(np.unique(gt_times[nearest[keep]]).size)
    if distinct < 3:
        raise ValueError(
            f"fewer than 3 distinct timestamps in {gt_path} matched within "
            f"{max_dt} s (got {distinct} across {matched} keyframes)"
        )
    src = np.stack([camera_center(T) for T in poses])[keep]
    dst = gt[nearest[keep], 1:4]
    s, R, t = umeyama(src, dst)
    error = dst - (s * src @ R.T + t)
    return float(np.sqrt((error**2).sum(1).mean())), matched


def report(online):
    """What became of the run's EPO-LM solves and hand-offs, as lines to print.

    A solve that fails or is rejected leaves the map as it was: said here, or
    a run whose solves were all lost reads like any other.
    """
    tried = [s for s in online.solves if not s.get("deferred") and not s.get("skipped")]
    lost = [s for s in tried if s.get("rejected") or "error" in s]
    lines = [f"EPO-LM solves: {len(tried) - len(lost)} of {len(tried)} accepted"]
    if tried and len(lost) == len(tried):
        lines = [
            f"no EPO-LM solve was accepted ({len(tried)} tried): the trajectory is "
            "VGGT-Omega's windows as chained"
        ]
    for s in lost:
        what = f"rejected: {s['why']}" if s.get("rejected") else f"failed: {s['error']}"
        lines.append(f"  solve {s['when']} {what}")
    lines += [f"  hand-off: {w['warning']}" for w in online.windows if w.get("warning")]
    return lines if tried or len(lines) > 1 else []


def parse_args():
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--frames_path", required=True, help="Folder or rgb.txt.")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--gt_path", default=None, help="TUM trajectory, ATE only.")
    parser.add_argument("--cuda_id", type=int, default=0)
    return parser.parse_args()


def main():
    """Pick the keyframes, run EPO online on them, write the trajectory."""
    args = parse_args()
    paths, times = read_frames(args.frames_path)
    check_inputs(paths, args.gt_path, times)
    # "weak": a solve whose probe judges a keyframe weak is built again without
    # it, where it raised and left the map as chained (in a short clip, for good).
    # image_cache + prefetch: decode each image once and prefetch the
    # next window while the current one is solved (bit-identical CPU loader).
    online = EPOOnline(
        VGGTOmegaChunker(cuda_id=args.cuda_id, image_cache=64),
        f"cuda:{args.cuda_id}",
        fixes=frozenset({"weak"}),
        speedups=frozenset({"prefetch"}),
    )
    start = time.perf_counter()
    keyframes = select_keyframes(paths)
    keys = frame_keys([paths[i] for i in keyframes])
    online.run([paths[i] for i in keyframes], keys)
    wall = time.perf_counter() - start
    poses, times = [online.poses[k] for k in keys], [times[i] for i in keyframes]
    os.makedirs(args.output_path, exist_ok=True)
    out = os.path.join(args.output_path, "trajectory.txt")
    save_trajectory(out, poses, times)
    loops = sum(bool(loop.get("accepted")) for loop in online.loops)
    print(
        f"{len(paths)} frames, {len(keys)} keyframes, {loops} loops closed, "
        f"{wall:.1f} s ({len(paths) / wall:.1f} frames/s), trajectory in {out}"
    )
    print("\n".join(report(online)))
    if args.gt_path is not None:
        ate, count = ate_rmse(poses, times, args.gt_path)
        print(f"ATE RMSE {ate:.4f} (ground-truth units) over {count} keyframes")


if __name__ == "__main__":
    main()
