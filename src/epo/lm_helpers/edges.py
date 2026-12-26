"""Re-extraction of the edges of a built EPO object with another Canny.

Used by :meth:`epo.EPOLM.forward`'s ``fine_edges``: the last stage runs
again on finer edges. Everything derived from the edge set is rebuilt (edge
maps, padded edges, pad masks, distance fields, sampled depth and its
correction module); the viewgraph, the rows and the cameras do not depend on
it and stay as they are.
"""

import logging
import os
import threading

import torch

from epo.epo import EDGE_BATCH_SIZE
from epo.extractors.canny import CannyEdgeDetector
from epo.helpers.cuda_graph_ops import release_captured_graph
from epo.helpers.load import (
    also_entry,
    load_and_preprocess_depths,
    load_and_preprocess_images,
)
from epo.lm_helpers.depth import make_depth_module
from epo.lm_helpers.tangent import rgb_to_grey
from epo.modules.base_module import BaseModule

logger = logging.getLogger(__name__)

_GREY_TILE_PIXELS = 1024**2
_RESIDENT_GREY_MAX_IMAGES = 64


class FineGrey:
    """Image-name views of one resident canvas or packed CPU buffer."""

    def __init__(self, images, canvas=None):
        self.images = images
        self.canvas = canvas

    def copy_batch(self, names, rgb):
        """Fill one tile at a time and discard the cache on conversion OOM."""
        if not self.images:
            return
        h, w = rgb.shape[-2:]
        rows = max(1, _GREY_TILE_PIXELS // w)
        try:
            for name, image in zip(names, rgb, strict=True):
                target = self.images[name]
                for y in range(0, h, rows):
                    for x in range(0, w, _GREY_TILE_PIXELS):
                        tile = (
                            ...,
                            slice(y, y + rows),
                            slice(x, x + _GREY_TILE_PIXELS),
                        )
                        target[tile].copy_(rgb_to_grey(image[tile].float()))
        except torch.OutOfMemoryError:
            self.images.clear()
            self.canvas = None


def make_fine_grey(epo, device_budget, host_budget):
    """Allocate optional grey storage within the scene and host-byte budgets."""
    names = sorted(epo.image_id_map, key=epo.image_id_map.get)
    sizes = [epo.images[n]["image"].shape[-2:] for n in names]
    hmax, wmax = map(max, zip(*sizes, strict=True))
    bins = (getattr(epo, "_on_cfg", None) or {}).get("bins", 0)
    itemsize = max(4, epo.images[names[0]]["image"].element_size())
    # Budget RGB, depth, confidence, edges, isotropic EDT, tangent, photo,
    # int16 oriented EDT and cache at padded size, plus existing CUDA memory.
    estimate = len(names) * hmax * wmax * (12 * itemsize + bins * torch.int16.itemsize)
    if (
        len(names) <= _RESIDENT_GREY_MAX_IMAGES
        and estimate + torch.cuda.memory_allocated(epo.device) <= device_budget
    ):
        try:
            canvas = torch.zeros(
                len(names), hmax, wmax, dtype=torch.float32, device=epo.device
            )
        except torch.OutOfMemoryError:
            pass
        else:
            images = {
                n: canvas[i : i + 1, :h, :w]
                for i, (n, (h, w)) in enumerate(zip(names, sizes, strict=True))
            }
            return FineGrey(images, canvas)
    stack_saving = _host_stack_saving(epo.images)
    return _host_fine_grey(names, sizes, host_budget, stack_saving)


def _host_stack_saving(images):
    """Bytes saved at the host RGB stack peak by detector batching."""
    groups = {}
    for data in images.values():
        rgb = data["image"]
        if rgb.device.type == "cpu":
            groups.setdefault(tuple(rgb.shape), []).append(rgb)
    full, batched = 0, 0
    for group in groups.values():
        first = group[0]
        if any(rgb.dtype != first.dtype for rgb in group):
            return 0  # dtype promotion would change the stack size
        full = max(full, len(group) * first.nbytes)
        batched = max(batched, min(len(group), EDGE_BATCH_SIZE) * first.nbytes)
    return full - batched


def _host_fine_grey(names, sizes, host_budget, stack_saving):
    """Keep greyscale on the CPU within the budget and saved stack bytes."""
    pixels = sum(h * w for h, w in sizes)
    if pixels * 4 > host_budget or pixels * 4 >= stack_saving:
        return None
    try:
        storage = torch.empty(pixels, dtype=torch.float32, device="cpu")
    except (MemoryError, RuntimeError):  # PyTorch's CPU allocator raises RuntimeError.
        return None
    images, offset = {}, 0
    for n, (h, w) in zip(names, sizes, strict=True):
        end = offset + h * w
        images[n] = storage[offset:end].view(1, h, w)
        offset = end
    return FineGrey(images)


def reextract_edges(epo, detector_params, *, on_batch=None, max_edges=None):
    """Replace ``epo``'s edges with those of a Canny with ``detector_params``.

    ``detector_params`` overrides the construction's detector parameters key
    by key. The result is what a fresh object built with those parameters
    would hold: the edge cap is the constructor's ``max_edges_points`` again
    (``_pad_edges`` lowered it to the kept count), and the random subsample
    of images with more edges draws from the generator re-seeded as at
    construction. The per-edge depth correction module restarts at 0.

    Mirrors ``EPO.__init__`` (epo.py): its ``detector == "canny"`` branch and
    the stacking of the per-image tensors; keep them in step.
    ``on_batch`` is forwarded to the edge extractor's batch loop.
    ``max_edges`` lowers the edge cap for this extraction only.

    Raises:
        ValueError: If ``epo`` was not built with the Canny detector.
    """
    if not isinstance(epo.edge_extractor, CannyEdgeDetector):
        raise ValueError("fine_edges re-runs Canny: build with detector='canny'")
    p = {**epo.detector_params, **detector_params}
    epo.edge_extractor = CannyEdgeDetector(
        low_threshold=p["low_threshold"], high_threshold=p["high_threshold"],
        hysteresis=p["hysteresis"], kernel_size=p["kernel_size"],
        sigma=p["sigma"], device=epo.device, verbose=epo.verbose,
    )  # fmt: skip
    cap = epo.max_edges_points
    epo.max_edges = cap if max_edges is None else min(cap, max_edges)
    epo.rng.manual_seed(epo.seed)
    epo._extract_edges(on_batch=on_batch)
    epo._compute_distance_fields()
    _restack_edges(epo)


def _restack_edges(epo):
    """Install the new edge and depth tensors in image ID order."""
    names = sorted(epo.image_id_map, key=epo.image_id_map.get)

    def stack(key):
        return torch.stack([epo.images[n][key] for n in names]).to(epo.device)

    ids, dev = epo.image_id_map, epo.device
    epo.edges_padded = BaseModule(ids, stack("edges_padded").to(epo.dtype), dev)
    epo.pad_masks = BaseModule(ids, stack("pad_mask").bool(), dev)
    epo.dt_fields = BaseModule(ids, stack("dt_field").to(epo.dtype)[:, None], dev)
    depth = stack("sampled_depth").to(epo.dtype)
    epo.sampled_depth = make_depth_module(epo, True, grad=False, depth=depth)
    # The warm start's captured graph holds the old edge tensors.
    release_captured_graph(getattr(epo, "_geometry_graph", None))
    epo._geometry_graph = None


class InputPrefetch(threading.Thread):
    """:func:`prefetch_inputs` (or another CPU loader ``fn``, e.g. the
    feature stage's image reload) on a thread, started at once.

    The thread never touches CUDA (a device allocation from a second thread
    would break the probe graphs' capture); :meth:`result` joins it and
    returns ``fn``'s result (the per-image dict), or ``None`` if it failed
    (the caller then reloads synchronously).
    """

    def __init__(self, *args, fn=None):
        super().__init__(name="epo-lm-prefetch", daemon=True)
        self._fn = prefetch_inputs if fn is None else fn
        self._args = args
        self._out = self._err = None
        self.start()

    def run(self):
        """Decode and resize the inputs (thread body); errors are kept for
        :meth:`result`.
        """
        try:
            try:
                # On Linux this priority is per thread and inherited by its
                # pools, so the optimisation thread wins every contended core.
                os.setpriority(os.PRIO_PROCESS, 0, 19)
            except OSError:
                pass
            self._out = self._fn(*self._args)
        except Exception as e:  # noqa: BLE001  (reported, then the sync path)
            self._err = repr(e)
        finally:
            self._args = ()

    def result(self):
        """The prefetched inputs, or ``None`` if the prefetch failed."""
        self.join()
        if self._err is not None:
            logger.warning(
                "input prefetch failed (%s): reloading synchronously", self._err
            )
        return self._out


def prefetch_inputs(epo, images_size):
    """The CPU half of :func:`reload_inputs`: ``epo``'s registered images and
    their depth maps decoded and resized to ``images_size``, as the loaders
    at construction produce them (half the parallelism, see the body: with
    much fewer decoder threads the small scenes' optimisation ends before
    the decode), but left on the CPU.

    When the construction's decode already resized every image to
    ``images_size`` (``EPO._decode_also``), those pixels are used instead of
    decoding the files again: the same uint8 resize of the same decoded file,
    converted as :func:`helpers.load.load_and_preprocess_images` converts it.

    Returns:
        The per-image dict of ``helpers.load`` (``image``, ``depth``, ``hw``,
        ``coords``, ...), CPU tensors; :func:`reload_inputs` moves them.
    """
    names = set(epo.images)  # the reconstruction's images (as reload_inputs)
    also = getattr(epo, "_decoded_also", None) or {}
    epo._decoded_also = None  # used once; frees the copies with the result
    if names and all(images_size in also.get(n, {}) for n in names):
        imgs = {
            n: also_entry(also[n][images_size], dtype=epo.dtype, device="cpu")
            for n in sorted(names)
        }
        return load_and_preprocess_depths(
            epo.depths_path, imgs, target_size=images_size,
            max_workers=max(1, min(epo.max_workers, (os.cpu_count() or 2) // 2)),
            load_with_pad=epo.load_with_pad, dtype=epo.dtype, device="cpu",
            load_confidence=epo.use_depth_confidence,
        )  # fmt: skip
    # At most one decoder per two logical CPUs: the optimisation's dispatch
    # thread runs meanwhile, and a decoder on every logical CPU also takes
    # its SMT sibling (ETH3D bridge: coarse stages 0.24 -> 0.71 s with 20 on
    # 20 CPUs, 0.30 s with 8, the decode still done before the fine stage).
    workers = max(1, min(epo.max_workers, (os.cpu_count() or 2) // 2))
    imgs = load_and_preprocess_images(
        epo.image_path_list, epo.images_path, target_size=images_size,
        max_workers=workers, load_with_pad=epo.load_with_pad,
        dtype=epo.dtype, device="cpu",
    )  # fmt: skip
    imgs = {n: d for n, d in imgs.items() if n in names}
    return load_and_preprocess_depths(
        epo.depths_path, imgs, target_size=images_size,
        max_workers=workers, load_with_pad=epo.load_with_pad,
        dtype=epo.dtype, device="cpu", load_confidence=epo.use_depth_confidence,
    )  # fmt: skip


def reload_inputs(epo, images_size, prefetched=None):
    """Reload ``epo``'s images and depth maps at ``images_size``, in place.

    Used by :meth:`epo.EPOLM.forward`'s ``fine_size``: the fine-edge stage
    runs at another working resolution. Images and depth maps are read from
    disk again as at construction, ``images_hw`` and the per-image axis
    scales follow, and the camera module is moved to the new frame: the
    focal and the principal point map per axis (``f`` scaled, ``c + 0.5``
    scaled, EPO's pixel centres), ``aspect`` keeps ``f_y`` continuous. The
    edges are not touched (:func:`reextract_edges` comes next). With
    ``prefetched`` (:func:`prefetch_inputs`'s dict) the decoded inputs are
    moved to the device instead of read again: the same tensors, bit for bit.

    Returns:
        ``(C, 2)`` per-camera ``(x, y)`` ratios new / old px, for the caller's
        own principal-point state.

    Raises:
        ValueError: If ``epo`` was built from in-memory feed-forward data.
    """
    fine_loader = getattr(epo, "_fine_loader", None)
    if prefetched is None and fine_loader is not None:
        prefetched = fine_loader(epo, images_size)
    if prefetched is None and getattr(epo, "image_path_list", None) is None:
        raise ValueError("fine_size reloads from disk: not for feed-forward data")
    sx0, sy0, _, _ = epo._camera_geometry()
    cam = {n: d["cam_id"] for n, d in epo.images.items()}
    epo.images_size = images_size
    if prefetched is None:
        epo._load_and_preprocess_images()
        for name in [n for n in epo.images if n not in cam]:
            del epo.images[name]  # not in the reconstruction (as at construction)
        epo._load_and_preprocess_depths()
    else:
        # "image" stays on the CPU: the edge detection moves its own batches
        # and EPOLM._park_inputs keeps it there
        moved = ("depth", "confidence")
        epo.images = {
            n: {k: v.to(epo.device) if k in moved else v for k, v in d.items()}
            for n, d in prefetched.items()
        }
        epo._verify_and_pad_depths()
    for name, d in epo.images.items():
        d["cam_id"] = cam[name]
        if not epo.load_with_pad:  # as EPO._camera_params
            h, w = d["hw"]
            d["axis_scale"] = (w / float(d["coords"][4]), h / float(d["coords"][5]))
    names = sorted(epo.image_id_map, key=epo.image_id_map.get)
    hw = torch.tensor([epo.images[n]["hw"] for n in names], dtype=torch.int32)
    epo.images_hw = BaseModule(epo.image_id_map, hw.to(epo.device), epo.device)
    sx1, sy1, _, _ = epo._camera_geometry()
    ratio = torch.stack([sx1 / sx0, sy1 / sy0], 1).to(epo.intrinsics.k_params)
    K = epo.intrinsics.k_params
    K[:, 0] *= ratio[:, 0]
    K[:, 1:3] = (K[:, 1:3] + 0.5) * ratio - 0.5
    epo.intrinsics.aspect = epo.intrinsics.aspect * ratio[:, 1] / ratio[:, 0]
    epo.intrinsics.update_all_matrices()
    return ratio
