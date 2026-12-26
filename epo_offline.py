"""EPO offline: images -> a 3D foundation model -> EPO-LM (or EPO) -> COLMAP model.

python epo_offline.py --images_path <scene>/images --output_path out/<scene> \
    [--model vggt_omega_416] [--version 2] [--gt_path <scene>/sparse] \
    [--model_output DIR] [--max_images N] [--3dgsfy]

Writes ``<output_path>/sparse_<model>`` (the network's cameras and depths) and
``<output_path>/sparse_epo`` (the refined cameras and edge points, and a
``depths.pth`` with per image the network's dense depth refit onto the edges,
``"depth"``, the edge pixels, ``"edges"``, and the network's depth
confidence, ``"confidence"``; written before the fallback pass, whose failure
leaves it as it is).

``--version 2`` (default) refines with EPO-LM, ``--version 1`` with EPO (the
ECCV 2026 method: Adam and a pose MLP). ``--model`` picks the network, any key
of ``epo.wrapper.WRAPPERS``. ``--model_output`` reuses a saved network output
instead of running it. ``--3dgsfy`` predicts 3D Gaussians with ReSplat on the
refined cameras (``splat_epo/gaussians.ply``).

A scene with more images than one VGGT-Omega pass fits in 95 % of the GPU's
memory (:func:`capacity`) runs the large-scene pipeline instead, with
``--version 2`` and VGGT-Omega 416 (:func:`run_large`): the images are cut
into chunks of similar images, each chunk gets a VGGT-Omega pass and EPO-LM,
the chunks are merged by motion averaging and a window of EPO-LM is rolled
over the merged map. It also writes ``large.json`` (times, counts, the images
left out) and keeps the merged map in ``<output_path>/work/merged.pt``. Other
models and ``--version 1`` take a random subset of that many images instead.
"""

import argparse
import gc
import inspect
import logging
import os
import time
import warnings

# No progress bars: the stage headers and "Optimizing..." stand for them. Set
# before anything imports tqdm (torch does), which reads it then.
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from epo import EPO, EPOLM, chunks  # noqa: E402
from epo.lm_helpers import fallback  # noqa: E402
from epo.wrapper import WRAPPERS, load_wrapper_class  # noqa: E402
from epo.wrapper.deps import ensure_deps  # noqa: E402

MODEL = "vggt_omega_416"
# The models' names in the console output, as the paper writes them.
NAMES = {
    "vggt": "VGGT",
    "vggt_omega": "VGGT-Omega 512",
    "vggt_omega_416": "VGGT-Omega",
    "vggt_omega_416_r512": "VGGT-Omega 416 at 512",
    "dvlt": "Déjà View",
    "da3": "DA3",
    "da3_giant": "DA3-Giant",
    "mapanything": "MapAnything",
    "pi3x": "Pi3X",
    "loopmap": "LoopMap",
}
# Fused kernels and mixed precision, as in every benchmark run.
EPO_KWARGS = dict(backend="triton", fuse_reduction=True, use_amp=True)
# EPO (version 1) as the public demo runs it.
EPO1_KWARGS = dict(
    EPO_KWARGS, detector="canny", camera_model="SIMPLE_RADIAL",
    max_num_iterations=2000, single_camera_per_folder=True, verbose=False,
    log_granular_time=False,
)  # fmt: skip
# Peak GPU memory of one network pass, GiB: fixed + per image. VGGT-Omega 416
# measured on a TerraSky3D scene at 25 to 400 images (RTX 4090):
# linear, 6.4 GiB at 25 images and 23.2 GiB at 400; its "balanced" input gives
# every image the same pixel budget, so the cost per image does not depend on
# the aspect ratio. Models not listed are not checked.
PASS_MEMORY = {"vggt_omega_416": (5.0, 0.0455)}
MEMORY_SHARE = 0.95
IMAGE_TYPES = (".jpg", ".jpeg", ".png")


class QuietLogs(logging.Filter):
    """Keep EPO's and numexpr's INFO lines off the console.

    The stage costs and thread counts: the script prints its own progress.
    """

    def filter(self, record):
        """Pass warnings and other loggers' records."""
        noisy = record.name.startswith(("epo.", "numexpr"))
        return record.levelno >= logging.WARNING or not noisy


def section(title):
    """Print a stage header, so each stage's lines sit under it."""
    print(f"\n===== {title} =====", flush=True)


def free_gpu():
    """Release the cached GPU memory before the next model."""
    gc.collect()
    torch.cuda.empty_cache()


def find_images(root):
    """The images under ``root``, as names relative to it, sorted."""
    return sorted(
        os.path.relpath(os.path.join(d, f), root)
        for d, _, files in os.walk(root, followlinks=True)
        for f in files
        if f.lower().endswith(IMAGE_TYPES)
    )


def capacity(model, cuda_id):
    """Images one pass of ``model`` fits in 95 % of the GPU, or None if unknown."""
    if model not in PASS_MEMORY or not torch.cuda.is_available():
        return None
    total = torch.cuda.get_device_properties(cuda_id).total_memory / 2**30
    fixed, per_image = PASS_MEMORY[model]
    return max(1, int((MEMORY_SHARE * total - fixed) / per_image))


def plan(args):
    """``("single", max_images)`` or ``("large", chunk capacity)`` for the run."""
    if args.model_output is not None:
        return "single", None
    count = len(find_images(args.images_path))
    if args.max_images is not None and count > args.max_images:
        return "single", args.max_images
    cap = capacity(args.model, args.cuda_id)
    if cap is None or count <= cap:
        return "single", None
    if args.version == 2:
        return "large", cap
    warnings.warn(
        f"{count} images: one pass of {args.model} fits {cap}; --version 1 "
        f"has no large-scene pipeline, so {cap} images are taken at random"
    )
    return "single", cap


def run_model(args, out, max_images):
    """The network on the images; its cameras and depths are written to ``out``."""
    section(f"3DFM: {NAMES.get(args.model, args.model)}")
    t0 = time.time()
    wrapper = load_wrapper_class(args.model)
    model = wrapper(
        WRAPPERS[args.model][2],
        cuda_id=args.cuda_id,
        framing=getattr(args, "framing", "auto"),
    )
    print(f"Running {NAMES.get(args.model, args.model)}...", flush=True)
    # build_ff_data=False (VGGT-Omega's drivers): the in-memory images are for
    # a caller that takes the return value; refine() reads the written cameras
    # and depths.
    params = inspect.signature(model.forward).parameters.values()
    takes = any(p.name == "build_ff_data" or p.kind == p.VAR_KEYWORD for p in params)
    extra = {"build_ff_data": False} if takes else {}
    model.forward(
        args.images_path, out, max_images=max_images, use_ba=False, save_depth=True,
        **extra,
    )  # fmt: skip
    del model  # free the GPU for the refinement
    free_gpu()
    print(f"Done, {time.time() - t0:.1f} s", flush=True)


def need_metric():
    """Stop now if ``--gt_path``'s pose metric cannot be imported.

    Its packages are the ``[benchmark]`` extra: found missing only when the
    AUC is taken, they would end the run after all its work.
    """
    try:
        import benchmark.benchmark_pose  # noqa: F401
    except ImportError as error:
        raise SystemExit(
            f"--gt_path needs the pose metric's packages ({error}): "
            'pip install -e ".[benchmark]"'
        ) from error


def print_auc(rows, gt_path, start=None):
    """Print pose AUC@1/3/5 of each ``(label, model_path)`` as a table.

    Over the GT images in ``start``, when given.
    """
    from benchmark.benchmark_pose import eval_colmap_model

    width = max(len(label) for label, _ in rows)
    print(f"{'':<{width}}  " + " ".join(f"{h:>6}" for h in ("AUC@1", "AUC@3", "AUC@5")))
    for label, path in rows:
        auc = eval_colmap_model(path, gt_path, target_subset_path=start)[0]
        print(f"{label:<{width}}  " + " ".join(f"{float(a):6.2f}" for a in auc))


def export(epo, args):
    """Write the refined cameras, edge points and depths; returns the path."""
    out = os.path.join(args.output_path, "sparse_epo")
    per_image = 100_000 // max(len(epo.images), 1)
    # depths.pth: the 3DFM's dense depth refit onto the edges, the edge mask
    # and the 3DFM's confidence.
    epo.to_colmap(
        out,
        save_points=True,
        max_points_per_image=per_image,
        save_depth=True,
        depth_refit="field",
    )
    return out


def refine_epo(args, start):
    """EPO (version 1) on the network's output, then the export; returns the path."""
    section("EPO")
    t0 = time.time()
    epo = EPO(
        reconstruction_path=start,
        images_path=args.images_path,
        depths_path=os.path.join(start, "depths.pth"),
        device=f"cuda:{args.cuda_id}",
        **EPO1_KWARGS,
    )
    print("Optimizing...", flush=True)
    epo(early_stop="pose")
    out = export(epo, args)
    print(f"Done, {len(epo.images)} images, {time.time() - t0:.1f} s", flush=True)
    return out


def refine(args, start):
    """EPO-LM on the network's output, then the export; returns its path."""
    depths = os.path.join(start, "depths.pth")
    section("EPO-LM")
    t0 = time.time()
    epo = EPOLM(
        reconstruction_path=start,
        images_path=args.images_path,
        depths_path=depths,
        device=f"cuda:{args.cuda_id}",
        **EPO_KWARGS,
    )
    print("Optimizing...", flush=True)
    epo()
    count = len(epo.images)
    # Written before the fallback: that pass is optional work on the GPU (the
    # network again, then EPO-LM again), and its failure must not cost the run.
    out = export(epo, args)
    try:
        # A block of cameras the network misplaced gets one more network pass.
        new, info = fallback.run(
            epo,
            work_dir=os.path.join(args.output_path, "fallback"),
            images_path=args.images_path,
            depths=depths,
            model=args.model,
            cuda_id=args.cuda_id,
        )
    except Exception as error:  # noqa: BLE001 - the model above stays
        new, info = epo, {"outcome": f"failed ({str(error)[:200]}), EPO-LM's own"}
    if new is not epo:
        out = export(new, args)
    if info["outcome"] != "no block":
        print(f"fallback: {info['outcome']}")
    print(f"Done, {count} images, {time.time() - t0:.1f} s", flush=True)
    return out


def run_tour(sfm, t0):
    """Run the large pipeline's tour; on failure keep the merged map and warn."""
    from epo.online import free_failed_solve  # noqa: PLC0415

    before_poses, before_entries = sfm.poses, sfm.entries
    failed = None
    try:
        sfm.tour()
    except Exception as error:  # noqa: BLE001 - the merged map stays
        failed = f"{type(error).__name__}: {error}"
    if failed is not None:
        sfm.poses, sfm.entries, sfm._graph = before_poses, before_entries, None
        free_failed_solve()
        msg = f"tour failed ({failed[:200]}): exporting the merged map"
        warnings.warn(msg)
        print(msg, flush=True)
    else:
        print(f"tour: {time.time() - t0:.0f} s", flush=True)


def run_large(args, cap):
    """Retrieval, chunks, merge, tour, export (:mod:`epo.chunks`); returns the path."""
    from epo.online import VGGTOmegaChunker  # noqa: PLC0415

    torch.manual_seed(42)
    np.random.seed(42)
    keys = find_images(args.images_path)
    paths = [os.path.join(args.images_path, k) for k in keys]
    chunks.check_image_shapes(paths)
    work = os.path.join(args.output_path, "work")
    os.makedirs(work, exist_ok=True)
    section(f"EPO-LM, large scene: {len(keys)} images, one pass fits {cap}")
    t0 = time.time()
    sfm = chunks.ChunkedSfM(
        VGGTOmegaChunker(cuda_id=args.cuda_id, default_inference="triton_fast"),
        args.images_path, work,
        f"cuda:{args.cuda_id}", capacity=min(args.chunk, cap),
        round_capacity=args.window, log=lambda m: print(m, flush=True),
    )  # fmt: skip
    sfm.run(paths, keys)
    sfm.save(os.path.join(work, "merged.pt"))
    print(f"merged: {time.time() - t0:.0f} s", flush=True)
    run_tour(sfm, t0)
    left_out = sfm.leave_out()
    if left_out:
        print(f"left out, {len(left_out)} cameras not placed: {', '.join(left_out)}")
    out = os.path.join(args.output_path, "sparse_epo")
    sfm.export(out, depth_refit="field")
    kept = len(keys) - len(left_out)
    print(f"{kept} of {len(keys)} images, {time.time() - t0:.0f} s")
    loose = len(sfm.info["not_tied"]) - len(left_out)
    if loose:
        print(f"{loose} of them are not tied to a main part of the scene")
    return out


def splat(epo_out, args):
    """Feed-forward 3D Gaussians on the refined cameras (ReSplat)."""
    # Imported here: ReSplat's top-level `src` package joins sys.path only
    # when it runs.
    from epo.wrapper.resplat_wrapper import ReSplatWrapper

    section("3DGS: ReSplat")
    ply = ReSplatWrapper(cuda_id=args.cuda_id).forward(epo_out, args.images_path)
    print(f"3D Gaussians in {ply}")


def parse_args():
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--images_path", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--model", default=MODEL, choices=sorted(WRAPPERS))
    parser.add_argument(
        "--version", type=int, default=2, choices=(1, 2), help="1: EPO, 2: EPO-LM."
    )
    parser.add_argument("--gt_path", default=None, help="COLMAP model, AUC only.")
    parser.add_argument(
        "--max_images", type=int, default=None, help="Random subset of the images."
    )
    parser.add_argument(
        "--model_output",
        default=None,
        help="A saved network output (COLMAP model + depths.pth) to start from.",
    )
    parser.add_argument(
        "--3dgsfy", dest="splat", action="store_true", help="ReSplat 3D Gaussians."
    )
    parser.add_argument(
        "--chunk", type=int, default=100, help="Large scenes: images of a pass."
    )
    parser.add_argument(
        "--window", type=int, default=250, help="Large scenes: images of a round."
    )
    parser.add_argument(
        "--framing",
        default="auto",
        choices=("auto", "square", "aspect"),
        help="The network's input: black-padded square, aspect ratio kept, or "
        "the model's best for the scene.",
    )
    parser.add_argument("--cuda_id", type=int, default=0)
    return parser.parse_args()


def run_single(args, max_images):
    """One network pass, then EPO-LM or EPO.

    Returns the refined model's path and the network's.
    """
    start = args.model_output
    if start is None:
        start = os.path.join(args.output_path, f"sparse_{args.model}")
        run_model(args, start, max_images)
    out = (refine if args.version == 2 else refine_epo)(args, start)
    return out, start


def main():
    """Run the network, refine, export, then the optional stages."""
    args = parse_args()
    for handler in logging.getLogger().handlers:
        handler.addFilter(QuietLogs())
    t0 = time.time()
    if args.gt_path is not None:
        need_metric()
    # First use of --3dgsfy: fetch what it needs now, not after the network
    # and the refinement have run.
    if args.splat:
        ensure_deps("resplat")
    mode, limit = plan(args)
    label = "+ EPO-LM" if args.version == 2 else "+ EPO"
    if mode == "large":
        out = run_large(args, limit)
        rows, start = [(label, out)], None
    else:
        out, start = run_single(args, limit)
        rows = [(NAMES.get(args.model, args.model), start), (label, out)]
    free_gpu()  # the refinement is gone with refine()
    if args.splat:
        splat(out, args)
    section("Result")
    print(f"model in {out}")
    print(f"end to end: {time.time() - t0:.1f} s")
    if args.gt_path is not None:
        print()
        print_auc(rows, args.gt_path, start)
    print()


if __name__ == "__main__":
    main()
