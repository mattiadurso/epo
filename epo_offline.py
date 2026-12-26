"""EPO offline: images -> a 3D foundation model -> EPO-LM (or EPO) -> COLMAP model.

python epo_offline.py --images_path <scene>/images --output_path out/<scene> \
    [--model vggt_omega_416] [--version 2] [--gt_path <scene>/sparse] \
    [--model_output DIR] [--max_images N] [--skip-feature-stage] \
    [--calibration PATH] [--3dgsfy]

Writes ``<output_path>/sparse_<model>`` (the network's cameras and depths) and
``<output_path>/sparse_epo`` (the refined cameras and edge points, and a
``depths.pth`` with per image the network's dense depth refit onto the edges,
``"depth"`` (missing and low-confidence pixels filled for ``--version 2``, left
0 for ``--version 1``), the edge pixels, ``"edges"``, and the network's depth
confidence, ``"confidence"``; written before the fallback pass, whose failure
leaves it as it is).

``--version 2`` (default) refines with EPO-LM, ``--version 1`` with EPO (the
ECCV 2026 method: Adam and a pose MLP). ``--model`` picks the network, any key
of ``epo.wrapper.WRAPPERS``. ``--model_output`` reuses a saved network output
instead of running it. Single-pass ``--version 2`` runs include the
coarse-to-fine featuremetric stage by default; ``--skip-feature-stage``
disables it. ``--calibration`` holds known camera calibration (COLMAP model dir
or JSON file) fixed for single-pass ``--version 2`` scenes. ``--3dgsfy``
predicts 3D Gaussians with ReSplat on the refined cameras
(``splat_epo/gaussians.ply``).

A scene with more images than one VGGT-Omega pass fits in 95 % of the GPU's
memory (:func:`capacity`) runs the large-scene pipeline instead, with
``--version 2`` and VGGT-Omega 416 (:func:`run_large`): the images are cut
into chunks of similar images, each chunk gets a VGGT-Omega pass and EPO-LM,
the chunks are merged by motion averaging and a window of EPO-LM is rolled
over the merged map; large scenes keep the large-scene pipeline's own settings.
It also writes ``large.json`` (times, counts, the images left out) and keeps
the merged map in ``<output_path>/work/merged.pt``. Other models and
``--version 1`` take a random subset of that many images instead.
"""

import argparse
import gc
import inspect
import logging
import os
import threading
import time
import warnings

# No progress bars: the stage headers and "Optimizing..." stand for them. Set
# before anything imports tqdm (torch does), which reads it then.
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from epo import EPO, EPOLM, SolverConfig, chunks  # noqa: E402
from epo.epolm import EDGE_GATE, FINE_SIZE, IMAGES_SIZE  # noqa: E402
from epo.helpers.calibration import load_calibration  # noqa: E402
from epo.helpers.load import read_reconstruction_without_points  # noqa: E402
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
# Offline EPO-LM (--version 2): edges hidden in the other photo do not count,
# the fine stage goes on from the depth found so far, scenes with few edges
# get weaker ones in the fine stage, and weak starts get more iterations.
EPO2_KWARGS = dict(EPO_KWARGS, edge_gate={**EDGE_GATE, "fine_step": True})
EPO2_CONFIG = SolverConfig.offline()
EPO2_FEATURES = {"feature_stage": {"levels": (0.25, 0.5)}}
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


def _start_writer(fn):
    """Run ``fn`` on a background CPU thread; returns ``(thread, err_box)``."""
    err = []

    def _run():
        """Execute ``fn`` and store any exception in ``err``."""
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - reported on join
            err.append(exc)

    thread = threading.Thread(target=_run, name="epo-model-save", daemon=True)
    thread.start()
    return thread, err


def _join_writer(bg, raise_error=True):
    """Join a background writer from :func:`_start_writer`.

    Idempotent: a second join does nothing. Re-raises a writer failure by
    default, or emits a warning when ``raise_error`` is False.
    """
    if bg is None:
        return
    thread, err = bg
    thread.join()
    if not err:
        return
    exc = err.pop()
    if raise_error:
        raise exc
    warnings.warn(f"background model export failed: {exc}")


def _validate_feature_flags(args):
    """Reject conflicting ``--features`` and ``--skip-feature-stage`` flags."""
    if getattr(args, "features", False) and getattr(args, "skip_feature_stage", False):
        raise SystemExit("Cannot pass both --features and --skip-feature-stage.")


def _validate_calibration(args, mode):
    """Reject ``--calibration`` outside single-pass ``--version 2`` runs."""
    if getattr(args, "calibration", None) is None:
        return
    if getattr(args, "version", 2) != 2:
        raise SystemExit("--calibration is only supported with --version 2.")
    if mode == "large":
        raise SystemExit(
            "--calibration is only supported for single-pass scenes "
            "(not large-scene mode)."
        )


def _calibration_solver_kwargs(recon, calibration):
    """Build fixed per-camera ``EPOLM`` kwargs from a loaded calibration."""
    model = calibration["camera_model"]
    intrinsics = calibration["intrinsics"]
    k1_src, k2_src = calibration.get("k1") or {}, calibration.get("k2") or {}
    use_k1, use_k2 = model in ("SIMPLE_RADIAL", "RADIAL"), model == "RADIAL"
    per_cam = {}
    for im in recon.images.values():
        name = im.name
        if name not in intrinsics:
            raise ValueError(f"Calibration is missing reconstruction image {name!r}.")
        cid, K = str(im.camera_id), intrinsics[name]
        vals = (
            0.5 * (float(K[0, 0]) + float(K[1, 1])),
            float(K[0, 2]),
            float(K[1, 2]),
            float(k1_src.get(name, 0.0)) if use_k1 else 0.0,
            float(k2_src.get(name, 0.0)) if use_k2 else 0.0,
        )
        if cid in per_cam and not np.allclose(per_cam[cid], vals, rtol=1e-6, atol=1e-6):
            raise ValueError(
                f"Images sharing camera_id {cid!r} in the start model have "
                f"conflicting calibration values (image {name!r})."
            )
        per_cam[cid] = vals
    keys = ("f", "cx", "cy") + (("k1",) if use_k1 else ()) + (("k2",) if use_k2 else ())
    out = {"single_camera_per_folder": False, "camera_model": model}
    for i, key in enumerate(keys):
        out[key] = {"value": {cid: v[i] for cid, v in per_cam.items()}, "optim": False}
    return out


def run_model(args, out, max_images, in_memory=False, calibration=None):
    """The network on the images; its cameras and depths are written to ``out``.

    With ``in_memory=True`` (single-pass ``--version 2``), returns an in-memory
    handoff dict ``{"recon", "depths", "preloaded", "writer"}`` when the
    wrapper supports single-decode prefetch and async saving, else ``None``.
    """
    section(f"3DFM: {NAMES.get(args.model, args.model)}")
    t0 = time.time()
    wrapper = load_wrapper_class(args.model)
    model = wrapper(
        WRAPPERS[args.model][2],
        cuda_id=args.cuda_id,
        framing=getattr(args, "framing", "auto"),
    )
    print(f"Running {NAMES.get(args.model, args.model)}...", flush=True)
    params = inspect.signature(model.forward).parameters
    has_var = any(p.kind == p.VAR_KEYWORD for p in params.values())
    extra = {"build_ff_data": False} if ("build_ff_data" in params or has_var) else {}
    if calibration is not None:
        if "intrinsics" not in params and not has_var:
            raise SystemExit(
                f"--calibration is not supported by --model {args.model!r} "
                "(wrapper forward() does not accept intrinsics)."
            )
        extra["intrinsics"] = calibration["intrinsics"]
    use_mem = in_memory and ("prefetch_sizes" in params or has_var)
    if use_mem:
        extra.update(save="async", prefetch_sizes=(IMAGES_SIZE, FINE_SIZE))
    res = model.forward(
        args.images_path, out, max_images=max_images, use_ba=False, save_depth=True,
        **extra,
    )  # fmt: skip
    mem = None
    if use_mem and isinstance(res, tuple) and len(res) >= 3:
        mem = {
            "recon": res[1],
            "depths": res[2],
            "preloaded": getattr(model, "last_preloaded", None),
            "writer": getattr(model, "last_writer", None),
        }
    del model  # free the GPU for the refinement
    free_gpu()
    print(f"Done, {time.time() - t0:.1f} s", flush=True)
    return mem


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
    # and the 3DFM's confidence; --version 2 fills missing/low-confidence pixels.
    epo.to_colmap(
        out,
        save_points=True,
        max_points_per_image=per_image,
        save_depth=True,
        depth_refit="field",
        fill_depth=getattr(args, "version", 2) == 2,
    )
    return out


def refine_epo(args, start):
    """EPO (version 1) on the network's output, then the export; returns the path."""
    if getattr(args, "features", False):
        print("Note: --features is skipped with --version 1.", flush=True)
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


def _build_solver(args, start, mem, calibration=None):
    """Build ``EPOLM`` and return ``(epo, depths)`` from disk or in-memory handoff."""
    recon = start if mem is None else mem["recon"]
    depths = os.path.join(start, "depths.pth") if mem is None else mem["depths"]
    extra = (
        {"_preloaded": mem["preloaded"]}
        if mem is not None and mem.get("preloaded") is not None
        else {}
    )
    if calibration is not None:
        start_rec = (
            read_reconstruction_without_points(recon)
            if isinstance(recon, str | os.PathLike)
            else recon
        )
        extra.update(_calibration_solver_kwargs(start_rec, calibration))
    epo = EPOLM(
        reconstruction_path=recon,
        images_path=args.images_path,
        depths_path=depths,
        device=f"cuda:{args.cuda_id}",
        **extra,
        **EPO2_KWARGS,
    )
    return epo, depths


def _run_fallback(epo, args, depths, cfg, fwd):
    """Run the optional fallback pass, keeping ``epo`` on failure."""
    try:
        # A block of cameras the network misplaced gets one more network pass.
        return fallback.run(
            epo,
            work_dir=os.path.join(args.output_path, "fallback"),
            images_path=args.images_path,
            depths=depths,
            model=args.model,
            config=cfg,
            forward_kwargs=fwd,
            cuda_id=args.cuda_id,
        )
    except Exception as error:  # noqa: BLE001 - the model above stays
        return epo, {"outcome": f"failed ({str(error)[:200]}), EPO-LM's own"}


def refine(args, start, mem=None, calibration=None):
    """EPO-LM on the network's output, then the export; returns its path."""
    _validate_feature_flags(args)
    cfg = EPO2_CONFIG
    fwd = {} if getattr(args, "skip_feature_stage", False) else dict(EPO2_FEATURES)
    section("EPO-LM")
    t0, bg, failed, writer_exc = time.time(), None, False, None
    writer = None if mem is None else mem.get("writer")
    preloaded = None if mem is None else mem.get("preloaded")
    try:
        epo, depths = _build_solver(args, start, mem, calibration=calibration)
        if writer is not None:
            bg = _start_writer(writer)
        print("Optimizing...", flush=True)
        epo(cfg, **fwd)
        count = len(epo.images)
        # Written before the fallback: that pass is optional work on the GPU (the
        # network again, then EPO-LM again), and its failure must not cost the run.
        out = export(epo, args)
        try:
            _join_writer(bg)
        except Exception as exc:  # noqa: BLE001 - finish fallback before raising
            writer_exc = exc
        new, info = _run_fallback(epo, args, depths, cfg, fwd)
        if new is not epo:
            out = export(new, args)
        if info["outcome"] != "no block":
            print(f"fallback: {info['outcome']}")
        print(f"Done, {count} images, {time.time() - t0:.1f} s", flush=True)
        if writer_exc is not None:
            raise writer_exc
        return out
    except BaseException as exc:
        failed = True
        if writer_exc is not None and exc is not writer_exc:
            warnings.warn(f"background model export failed: {writer_exc}")
        if bg is None and writer is not None:
            bg = _start_writer(writer)
        raise
    finally:
        if preloaded is not None and hasattr(preloaded, "close"):
            preloaded.close()
        _join_writer(bg, raise_error=not failed)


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

    if getattr(args, "features", False):
        print("Note: --features is skipped on large scenes.", flush=True)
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
    sfm.export(out, depth_refit="field", fill_depth=True)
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
        "--skip-feature-stage",
        action="store_true",
        help="Skip the coarse-to-fine featuremetric stage "
        "(on by default for single-pass --version 2).",
    )
    parser.add_argument("--features", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--calibration",
        default=None,
        help="Known camera calibration: COLMAP model dir or JSON file "
        "(3x3 K or {image: 3x3 K}); held fixed (--version 2, single-pass only).",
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
    args = parser.parse_args()
    _validate_feature_flags(args)
    return args


def run_single(args, max_images, calibration=None):
    """One network pass, then EPO-LM or EPO.

    Returns the refined model's path and the network's.
    """
    _validate_feature_flags(args)
    if calibration is None and getattr(args, "calibration", None) is not None:
        _validate_calibration(args, "single")
        calibration = load_calibration(args.calibration, find_images(args.images_path))
    start, mem = args.model_output, None
    if start is None:
        start = os.path.join(args.output_path, f"sparse_{args.model}")
        mem = run_model(
            args,
            start,
            max_images,
            in_memory=args.version == 2,
            calibration=calibration,
        )
    out = (
        refine(args, start, mem=mem, calibration=calibration)
        if args.version == 2
        else refine_epo(args, start)
    )
    return out, start


def main():
    """Run the network, refine, export, then the optional stages."""
    args = parse_args()
    _validate_feature_flags(args)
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
    _validate_calibration(args, mode)
    calibration = (
        load_calibration(args.calibration, find_images(args.images_path))
        if args.calibration is not None
        else None
    )
    label = "+ EPO-LM" if args.version == 2 else "+ EPO"
    if mode == "large":
        out = run_large(args, limit)
        rows, start = [(label, out)], None
    else:
        out, start = run_single(args, limit, calibration=calibration)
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
