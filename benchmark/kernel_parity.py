"""Triton vs plain-torch parity of the whole pipeline: VGGT-Omega and EPO-LM on one scene, per path.

python benchmark/kernel_parity.py omega --images <scene>/images --out <dir> --path {gpu,gpu_torch,cpu,mps}
python benchmark/kernel_parity.py epo --images <scene>/images --start <omega output> --out <dir> --path {gpu,gpu_torch,cpu}
python benchmark/kernel_parity.py compare <model dir> <model dir> [--gt <scene>/sparse]

Paths: ``gpu`` the kernels (Triton, SageAttention, bf16 autocast) as every
benchmark run; ``gpu_torch`` the same GPU with ``EPO_KERNELS=torch`` (the
plain-torch versions of the kernels, triton_dev/dispatch.py); ``cpu`` plain
torch, fp32, on the CPU; ``mps`` VGGT-Omega on Apple's GPU (fp32), what a Mac
picks by itself. ``compare`` prints the per-image differences of two
models after a similarity alignment (rotation in degrees, camera centre in
units of the median camera spacing) and their pose AUC against ``--gt``.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)


def _setup(path):
    """The environment of a path: set before torch is imported."""
    if path == "gpu_torch":
        os.environ["EPO_KERNELS"] = "torch"
    if path == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["EPO_DEVICE"] = "cpu"  # a Mac would pick MPS


def omega(args):
    """VGGT-Omega's COLMAP model and depths of the scene on one path."""
    _setup(args.path)
    import torch

    from epo.wrapper import WRAPPERS, load_wrapper_class

    model = "vggt_omega_416"
    t0 = time.time()
    w = load_wrapper_class(model)(args.weights or WRAPPERS[model][2], cuda_id=0)
    if (
        args.path == "gpu_torch"
    ):  # the model's own torch path on the GPU: no fused blocks, no SageAttention
        print(
            "note: the wrapper's fused blocks follow its own switches, not EPO_KERNELS"
        )
    import contextlib

    if (
        args.path == "cpu" and args.bf16
    ):  # the GPU path's precision: the aggregator in bfloat16, the heads in fp32
        agg = w.model.aggregator
        run = agg.forward

        def bf16(*a, **k):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                return run(*a, **k)

        agg.forward = bf16
    with contextlib.nullcontext():
        w.forward(args.images, args.out, max_images=150, use_ba=False, save_depth=True)
    print(
        json.dumps(
            {
                "path": args.path,
                "bf16": args.bf16,
                "seconds": round(time.time() - t0, 1),
                "device": str(getattr(w, "device", "")),
                "cuda": torch.cuda.is_available(),
            }
        )
    )


def epo(args):
    """EPO-LM from a saved VGGT-Omega output on one path, exported to ``out``."""
    _setup(args.path)
    import torch

    from epo import EPOLM

    dev = "cpu" if args.path == "cpu" else "cuda:0"
    t0 = time.time()
    e = EPOLM(
        reconstruction_path=args.start,
        images_path=args.images,
        depths_path=os.path.join(args.start, "depths.pth"),
        device=dev,
        backend="triton",
        fuse_reduction=True,
        use_amp=args.path != "cpu",
    )
    e()
    secs = time.time() - t0
    e.to_colmap(
        args.out,
        save_points=True,
        max_points_per_image=100_000 // max(len(e.images), 1),
    )
    print(
        json.dumps(
            {
                "path": args.path,
                "seconds": round(secs, 1),
                "device": dev,
                "cuda": torch.cuda.is_available(),
            }
        )
    )


def _poses(model_dir):
    """Map image basename to ``(R world-to-camera, camera centre)`` of a COLMAP model."""
    import pycolmap

    rec = pycolmap.Reconstruction(model_dir)
    out = {}
    for im in rec.images.values():
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        R = np.asarray(T.rotation.matrix())
        t = np.asarray(T.translation)
        out[os.path.basename(im.name)] = (R, -R.T @ t)
    return out


def _umeyama(src, dst):
    """Similarity (s, R, t) with dst ~ s R src + t (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / a.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def compare(args):
    """Per-image rotation / centre differences of two models, and AUC against GT."""
    A, B = _poses(args.a), _poses(args.b)
    names = sorted(set(A) & set(B))
    ca, cb = np.array([A[n][1] for n in names]), np.array([B[n][1] for n in names])
    s, R, t = _umeyama(ca, cb)
    d = np.linalg.norm(cb[:, None] - cb[None], axis=-1)
    np.fill_diagonal(d, np.inf)
    spacing = np.median(d.min(1))

    def ang(M):
        return np.degrees(np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1)))

    rot = [
        ang((A[n][0] @ A[m][0].T) @ (B[n][0] @ B[m][0].T).T)
        for i, n in enumerate(names)
        for m in names[i + 1 :]
    ]  # relative rotations: no frame to align
    cen = [
        np.linalg.norm(s * R @ ca[i] + t - cb[i]) / spacing for i in range(len(names))
    ]
    out = {
        "images": len(names),
        "only_a": len(set(A) - set(B)),
        "only_b": len(set(B) - set(A)),
        "relrot_deg_median": float(np.median(rot)),
        "relrot_deg_max": float(np.max(rot)),
        "centre_median_spacing": float(np.median(cen)),
        "centre_max_spacing": float(np.max(cen)),
    }
    if args.gt:
        from benchmark.benchmark_pose import eval_colmap_model

        for k, m in (("a", args.a), ("b", args.b)):
            auc = eval_colmap_model(m, args.gt, return_df=False, thrs=[1, 3, 5])[0]
            out[f"auc_{k}"] = [round(float(x), 2) for x in auc]
    print(json.dumps(out))


def main():
    """CLI entry point."""
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("omega", "epo"):
        q = sub.add_parser(name)
        q.add_argument("--images", required=True)
        q.add_argument("--out", required=True)
        q.add_argument(
            "--path", choices=["gpu", "gpu_torch", "cpu", "mps"], required=True
        )
        q.add_argument(
            "--bf16",
            action="store_true",
            help="cpu: bfloat16 autocast, the GPU path's precision",
        )
        q.add_argument(
            "--weights",
            help="omega: a local checkpoint (default: the registry's, downloaded)",
        )
        if name == "epo":
            q.add_argument("--start", required=True)
    q = sub.add_parser("compare")
    q.add_argument("a")
    q.add_argument("b")
    q.add_argument("--gt")
    args = p.parse_args()
    {"omega": omega, "epo": epo, "compare": compare}[args.cmd](args)


if __name__ == "__main__":
    main()
