# Helpers
"""I/O helpers: image / depth loading and COLMAP intrinsics & pose unpacking.

All loaders return tensors already on the requested device and dtype, with
shapes matching the optional padding + resize convention used by EPO.
"""

import glob
import logging
import math
import os
import tempfile
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
import torchvision.io
from PIL import Image  # fallback only — kept for unusual formats / RGBA blends
from torchvision.io import ImageReadMode
from torchvision.transforms.v2 import InterpolationMode
from torchvision.transforms.v2.functional import resize as tv_resize

logger = logging.getLogger(__name__)


### Loading and preprocessing images and depths
def find_images(images_path: str, verbose: bool = False) -> list[str]:
    """Find all images in the given path, including subdirectories.

    Args:
        images_path: Path to directory containing images.
        verbose: If True, log the number of images found.

    Returns:
        Sorted list of image file paths.
    """
    valid_extensions = ["jpg", "jpeg", "png", "JPG", "JPEG", "PNG"]
    image_paths = []

    for ext in valid_extensions:
        # Search in root and one level deep
        root = glob.escape(images_path)  # "[" in a folder's name is no pattern
        image_paths.extend(glob.glob(os.path.join(root, f"*.{ext}")))
        image_paths.extend(glob.glob(os.path.join(root, "*", f"*.{ext}")))

    # Remove duplicates and sort
    image_paths = sorted(list(set(image_paths)))

    if len(image_paths) == 0:
        raise ValueError(
            f"No images found in {images_path}. Path {images_path} is invalid or empty."
        )

    if verbose:
        logger.info(f"Found {len(image_paths)} images in {images_path}")
    return image_paths


def _decode_via_pil(image_path: str) -> torch.Tensor:
    """PIL fallback: decode → RGB, any transparency blended onto white → CHW uint8."""
    with Image.open(image_path) as img:
        has_alpha = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
        if has_alpha:
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = img.convert("RGB")
    arr = np.asarray(rgb)  # HWC uint8 RGB
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def is_palette_png(image_path: str) -> bool:
    """Whether a file is a PNG of palette indices (colour type 3 in its header).

    torchvision's unchanged decode returns such a file as one channel, which
    reads as a grey image; PIL's RGB conversion gives the picture.
    """
    with open(image_path, "rb") as f:
        head = f.read(26)
    return head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) == 26 and head[25] == 3


def _is_16bit_png_header(header: bytes) -> bool:
    """Whether a 26-byte prefix is a 16-bit PNG IHDR header."""
    return len(header) == 26 and header[:8] == b"\x89PNG\r\n\x1a\n" and header[24] == 16


def _decode_16bit_png_via_pil(path: str, color_type: int) -> torch.Tensor:
    """Recover a 16-bit PNG that torchvision refuses, as CHW uint8."""
    if color_type == 4:  # grayscale+alpha
        return _decode_via_pil(path)
    with Image.open(path) as image:
        pixels = np.array(image)
    # PIL keeps only the high byte of RGB(A) PNGs but the full samples of
    # grayscale ones, which would saturate on the RGB conversion.
    if pixels.ndim == 2:
        pixels = np.right_shift(pixels, 8, out=pixels).astype(np.uint8)[..., None]
        return torch.from_numpy(pixels).permute(2, 0, 1).expand(3, -1, -1).contiguous()
    return torch.from_numpy(pixels).permute(2, 0, 1)


def decode_rgb(image_path: str) -> torch.Tensor:
    """Decode an image file to a CPU ``(3, H, W)`` uint8 RGB tensor.

    The one decoder of EPO and of every model's input: torchvision
    (libjpeg-turbo, libpng; it releases the GIL, so threads decode in
    parallel). JPEGs decode straight to RGB (grey and CMYK ones included);
    16-bit PNGs keep their high byte, grey PNGs repeat to RGB, RGBA is
    blended onto white, and PIL takes palette and grey+alpha PNGs and the
    16-bit PNGs and other files torchvision refuses. EXIF orientation is not
    applied (the stored pixels, as COLMAP reads them).

    Raises:
        ValueError: naming the file, when neither decoder can read it.
    """
    try:
        return _decode_rgb(image_path)
    except Exception as err:  # noqa: BLE001 - any decoder failure, one message
        raise ValueError(f"Cannot decode image {image_path}: {err}") from err


def _decode_rgb(image_path: str) -> torch.Tensor:
    """:func:`decode_rgb` without the error wrapping."""
    encoded = torchvision.io.read_file(image_path)
    header = bytes(encoded[:26].tolist())
    jpeg = header[:2] == b"\xff\xd8"  # no alpha; may be grey or CMYK
    mode = ImageReadMode.RGB if jpeg else ImageReadMode.UNCHANGED
    try:
        rgb = torchvision.io.decode_image(encoded, mode=mode)
    except RuntimeError:
        rgb = None
    del encoded  # before any PIL decode: the file is in memory twice otherwise
    if rgb is None:
        if _is_16bit_png_header(header):
            rgb = _decode_16bit_png_via_pil(image_path, header[25])
        else:
            return _decode_via_pil(image_path)
    channels = rgb.shape[0]
    if channels == 2 or (channels == 1 and is_palette_png(image_path)):
        return _decode_via_pil(image_path)
    if rgb.dtype == torch.uint16:
        # int32: PyTorch has no right shift for uint16 on the CPU.
        rgb = (rgb.to(torch.int32) >> 8).to(torch.uint8)
    elif rgb.dtype != torch.uint8:
        return _decode_via_pil(image_path)
    if channels == 1:
        return rgb.expand(3, -1, -1).contiguous()
    if channels == 4:
        alpha = rgb[3:4].float() / 255.0
        blended = rgb[:3].float() * alpha + 255.0 * (1.0 - alpha)
        return blended.round_().clamp_(0, 255).to(torch.uint8)
    if channels != 3:
        return _decode_via_pil(image_path)
    return rgb


def relative_image_name(image_path, images_path):
    """The name EPO keys an image by: its path relative to ``images_path``."""
    return Path(image_path).relative_to(images_path).as_posix()


def image_sizes(image_path_list, images_path, max_workers=20):
    """``{image name: (width, height)}`` of the files, from their headers.

    What :func:`load_and_preprocess_images` keys its entries by, without the
    decode: EPO's constructor derives the resize geometry
    (:func:`resize_geometry`) from it and loads the depth maps, cameras and
    viewgraph while the pixels decode in the background.
    """

    def size(path):
        with Image.open(path) as img:  # the header only
            return relative_image_name(path, images_path), img.size

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return dict(sorted(executor.map(size, image_path_list)))


FITS = ("pad", "stretch", "crop")


def resize_uint8(rgb: torch.Tensor, hw) -> torch.Tensor:
    """Bicubic, antialiased resize of a ``(3, H, W)`` uint8 image to ``hw``.

    Torchvision's resize on the CPU. On a GPU the same resize with one float32
    pass instead of two (bit-identical to torchvision's there): the cast writes
    the contiguous NCHW tensor directly, then torchvision's own tail (clamp,
    round, uint8).
    """
    hw = [int(hw[0]), int(hw[1])]
    if rgb.device.type == "cpu":
        return tv_resize(
            rgb, hw, interpolation=InterpolationMode.BICUBIC, antialias=True
        )
    x = torch.empty((1, 3, *rgb.shape[-2:]), device=rgb.device, dtype=torch.float32)
    x.copy_(rgb.unsqueeze(0))
    y = F.interpolate(x, size=hw, mode="bicubic", align_corners=False, antialias=True)
    return y.clamp_(min=0, max=255).round_().to(torch.uint8)[0]


def frame_image(rgb: torch.Tensor, canvas_hw, fit: str):
    """Place a ``(3, h, w)`` uint8 image on a ``canvas_hw`` model input.

    ``fit``:

    - ``"pad"``: the image is padded with black to the canvas' aspect ratio in
      its own pixels (``//2`` offsets), then resized; on a square canvas this
      is VGGT's loader geometry;
    - ``"stretch"``: resized to the canvas (per-axis scales);
    - ``"crop"``: resized to cover the canvas, aspect ratio kept, then
      centre-cropped.

    Returns the uint8 canvas and ``coords`` ``[x1, y1, x2, y2, w, h]``: where
    the whole image lands in canvas pixels (beyond the canvas for a crop) and
    its file size.
    """
    H, W = int(canvas_hw[0]), int(canvas_hw[1])
    h, w = rgb.shape[-2:]
    if fit == "pad":
        if w * H >= h * W:
            pw, ph = w, round(w * H / W)
        else:
            pw, ph = round(h * W / H), h
        left, top = (pw - w) // 2, (ph - h) // 2
        padded = rgb.new_zeros(3, ph, pw)
        padded[:, top : top + h, left : left + w] = rgb
        sx, sy = W / pw, H / ph
        coords = [left * sx, top * sy, (left + w) * sx, (top + h) * sy]
        return resize_uint8(padded, (H, W)), np.array([*coords, w, h], dtype=np.float64)
    if fit == "stretch":
        return resize_uint8(rgb, (H, W)), np.array([0, 0, W, H, w, h], dtype=np.float64)
    if fit == "crop":
        scale = max(H / h, W / w)
        rh, rw = max(H, round(h * scale)), max(W, round(w * scale))
        top, left = (rh - H) // 2, (rw - W) // 2
        out = resize_uint8(rgb, (rh, rw))[:, top : top + H, left : left + W]
        coords = [-left, -top, rw - left, rh - top, w, h]
        return out.contiguous(), np.array(coords, dtype=np.float64)
    raise ValueError(f"fit must be one of {FITS}, got {fit!r}")


def _resize_preload(path, rgb, images_path, target_size, also_sizes, sem):
    """Resize one decoded RGB image for EPO's working sizes, then release ``sem``."""
    try:
        h, w = rgb.shape[-2:]
        name = relative_image_name(path, images_path)
        also = {s: _resize_rgb(rgb, w, h, s, False) for s in also_sizes}
        sq, coords, scale = _resize_rgb(rgb, w, h, target_size, False)
        entry = {
            "image_u8": sq.contiguous(),
            "coords": coords,
            "scale": scale,
            "hw": (sq.shape[-2], sq.shape[-1]),
            "path": path,
        }
        if also:
            entry["also"] = also
        return name, entry
    finally:
        del rgb
        sem.release()


class ImagePreloader:
    """Resize decoded RGB tensors for EPO on background CPU threads (one decode)."""

    def __init__(
        self, images_path, target_size, also_sizes=(), max_workers=8, max_pending=16
    ):
        """Initialize the background resize pool for ``target_size`` and ``also_sizes``."""
        self._root, self._size, self._also = images_path, target_size, also_sizes
        self._sem = threading.Semaphore(max_pending)
        self._pool = ThreadPoolExecutor(max_workers=max(1, max_workers))
        self._futures = []

    def submit(self, path, rgb):
        """Queue ``rgb`` (CPU uint8 CHW); blocks if ``max_pending`` are in flight."""
        self._sem.acquire()
        self._futures.append(
            self._pool.submit(
                _resize_preload,
                path,
                rgb,
                self._root,
                self._size,
                self._also,
                self._sem,
            )
        )

    def close(self):
        """Shut down the worker pool without waiting (error cleanup)."""
        self._futures.clear()
        self._pool.shutdown(wait=False)

    def result(self):
        """Wait for all resizes and return ``{name: entry}`` sorted by image name."""
        try:
            out = dict(f.result() for f in self._futures)
        finally:
            self.close()
        return dict(sorted(out.items()))


def load_frames(
    image_paths, canvas_hw, fit, device="cpu", max_workers=16, chunk=32, on_decode=None
):
    """Every model's input loader: decode, frame, stack.

    The files are decoded on ``max_workers`` threads (:func:`decode_rgb`) and
    framed on ``device`` (:func:`frame_image`), ``chunk`` at a time to bound
    the full-resolution images held in memory. ``canvas_hw`` is one ``(h,
    w)`` for the batch; ``fit`` one of :data:`FITS`, or one per image.
    ``on_decode(path, rgb)`` receives each decoded CPU uint8 tensor right after
    its upload so callers can resize for EPO without decoding a second time.

    Returns the ``(N, 3, H, W)`` float32 images in ``[0, 1]`` on ``device``
    and the ``(N, 6)`` float64 ``coords`` of :func:`frame_image`.
    """
    if len(image_paths) == 0:
        raise ValueError("At least 1 image is required")
    fits = [fit] * len(image_paths) if isinstance(fit, str) else list(fit)
    H, W = int(canvas_hw[0]), int(canvas_hw[1])
    images = torch.empty(len(image_paths), 3, H, W, device=device)
    coords = np.empty((len(image_paths), 6))
    workers = max(1, min(max_workers, len(image_paths)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(image_paths), chunk):
            batch = image_paths[start : start + chunk]
            for i, rgb in enumerate(pool.map(decode_rgb, batch)):
                rgb_dev = rgb.to(device, non_blocking=True)
                if on_decode is not None:
                    on_decode(batch[i], rgb)
                del rgb
                framed, coords[start + i] = frame_image(
                    rgb_dev, (H, W), fits[start + i]
                )
                images[start + i] = framed.float().div_(255.0)
    return images, coords


def image_file_sizes(image_paths, max_workers=20):
    """``(width, height)`` of each file, in order, from the headers."""

    def size(path):
        with Image.open(path) as img:  # the header only
            return img.size

    with ThreadPoolExecutor(
        max_workers=max(1, min(max_workers, len(image_paths)))
    ) as pool:
        return list(pool.map(size, image_paths))


def is_mixed_aspect(sizes, tol=0.01) -> bool:
    """Whether ``(w, h)`` sizes hold more than one aspect ratio (or orientation)."""
    ratios = [w / h for w, h in sizes]
    return max(ratios) > min(ratios) * (1 + tol)


def resize_geometry(width, height, target_size, load_with_pad):
    """Where an image of ``width x height`` lands in EPO's working frame.

    Returns ``(coords, scale, hw)``: ``coords`` the float64 tensor ``[x1, y1,
    x2, y2, width, height]`` of the image's extent in the resized (with
    ``load_with_pad``, square-padded) frame plus its file size, ``scale`` the
    resize factor and ``hw`` the frame's shape. :func:`_process_single_image`
    resizes the pixels by the same arithmetic.
    """
    if load_with_pad:
        # The shorter side is centre-padded to a square before the resize.
        max_dim = max(width, height)
        left, top = (max_dim - width) // 2, (max_dim - height) // 2
        scale = target_size / max_dim
        extent = [
            left * scale,
            top * scale,
            (left + width) * scale,
            (top + height) * scale,
        ]
        hw = (target_size, target_size)
    else:
        # The longest edge becomes target_size, the aspect ratio is kept.
        scale = target_size / max(width, height)
        extent = [0, 0, width * scale, height * scale]
        hw = (int(height * scale), int(width * scale))
    return torch.from_numpy(np.array([*extent, width, height])), scale, hw


def _process_single_image(
    image_path, images_path, target_size, load_with_pad, also_sizes=(), as_uint8=False
):
    """Helper function to process a single image.

    ``also_sizes``: further target sizes resized from the same decoded pixels,
    returned as uint8 ``{size: (image, coords, scale)}``; :func:`also_entry`
    turns one into what a load at that size returns, bit for bit.
    """
    rgb = decode_rgb(image_path)  # CHW uint8
    height, width = rgb.shape[-2:]
    also = {s: _resize_rgb(rgb, width, height, s, load_with_pad) for s in also_sizes}
    square, coords, scale = _resize_rgb(rgb, width, height, target_size, load_with_pad)

    if as_uint8:
        img_tensor = square.contiguous()
    else:
        # CHW uint8 → CHW float32 ∈ [0, 1] (same semantics as torchvision ToTensor)
        img_tensor = square.contiguous().float().div_(255.0)

    return relative_image_name(image_path, images_path), img_tensor, coords, scale, also


def _resize_rgb(rgb, width, height, target_size, load_with_pad):
    """``rgb`` (CHW uint8) padded if asked and resized to ``target_size``:
    ``(uint8 image, coords, scale)``.
    """
    coords, scale, hw = resize_geometry(width, height, target_size, load_with_pad)

    # Bicubic + antialias matches PIL's BICUBIC, which is what we ultimately
    # want parity with. Works for both up- and downsample (antialias kicks in
    # only when downsampling).
    interp = InterpolationMode.BICUBIC

    if load_with_pad:
        # Black-padded square, then antialiased resize to target.
        max_dim = max(width, height)
        left, top = (max_dim - width) // 2, (max_dim - height) // 2
        square = torch.zeros((3, max_dim, max_dim), dtype=torch.uint8)
        square[:, top : top + height, left : left + width] = rgb
    else:
        square = rgb
    square = tv_resize(square, list(hw), interpolation=interp, antialias=True)
    return square, coords, scale


def also_entry(also, dtype=torch.float32, device="cuda"):
    """One ``also_sizes`` image of :func:`load_and_preprocess_images` as the
    entry a load at that size returns (the same uint8 pixels, converted the
    same way).
    """
    square, coords, scale = also
    img_tensor = square.contiguous().float().div_(255.0)
    return {
        "image": img_tensor.to(device, dtype=dtype),
        "coords": coords,
        "scale": scale,
        "hw": (img_tensor.shape[-2], img_tensor.shape[-1]),
    }


def load_and_preprocess_images(
    image_path_list,
    images_path,
    target_size=1024,
    max_workers=20,
    load_with_pad=True,
    dtype=torch.float32,
    device="cuda",
    also_sizes=(),
):
    """Load and preprocess images by center padding to square and resizing to target size.
    Returns a dictionary mapping image names to tensors.

    Args:
        image_path_list (list): List of paths to image files
        images_path (str | Path): Root directory used to derive relative image names.
        target_size (int, optional): Target size for both width and height. Defaults to 1024.
        max_workers (int, optional): Maximum number of threads for parallel processing.
                                    Defaults to 20.
        load_with_pad (bool, optional): If True, images are resized to square with padding. Depth maps are resized accordingly.
                                        Use this if images might have different aspect ratios.
        dtype (torch.dtype, optional): Dtype of the returned image tensors. Defaults to ``torch.float32``.
        device (str, optional): Device on which the image tensors are placed. Defaults to ``"cuda"``.
        also_sizes (tuple, optional): Further target sizes resized from the same decoded pixels (one decode
                                      per file), kept as uint8 on the CPU under each entry's ``"also"``
                                      (``{size: ...}``, for :func:`also_entry`). Defaults to none.

    Returns:
        dict: Dictionary mapping image names (str) to image tensors (torch.Tensor)
              with shape (3, target_size, target_size)

    Raises:
        ValueError: If the input list is empty
    """
    # Check for empty list
    if len(image_path_list) == 0:
        raise ValueError("At least 1 image is required")

    images_dict = {}

    # Process images in parallel
    as_uint8 = dtype == torch.uint8
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        futures = [
            executor.submit(
                _process_single_image,
                img_path,
                images_path,
                target_size,
                load_with_pad,
                also_sizes,
                as_uint8,
            )
            for img_path in image_path_list
        ]

        for future in as_completed(futures):
            name, img_tensor, coords, scale, also = future.result()
            images_dict[name] = {
                "image": img_tensor.to(device, dtype=dtype),
                # Host-only: read with .item()/int(); on the device every
                # read would be a blocking copy.
                "coords": coords,
                "scale": scale,
                "hw": (img_tensor.shape[-2], img_tensor.shape[-1]),
            }
            if also:
                images_dict[name]["also"] = also

    # ``as_completed`` returns futures in completion order — non-deterministic
    # across runs (depends on OS thread scheduling). Several downstream sites
    # iterate ``self.images.keys()`` and consume from a shared RNG (e.g.
    # ``_pad_edges`` does ``torch.randperm(...)`` per image, advancing the
    # generator). If dict order varies run-to-run, each image gets a different
    # permutation and the initial loss + convergence step count drift by ~1e-4
    # / ±10s of steps. Sort here so all downstream iteration is deterministic.
    return {k: images_dict[k] for k in sorted(images_dict.keys())}


def letterbox_content_box(
    orig_w: int, orig_h: int, res: int
) -> tuple[float, float, float, float]:
    """Continuous ``(x1, y1, x2, y2)`` content box in a square ``res`` letterbox.

    Matches the VGGT family's square-pad-then-resize preprocessing
    (``left = (M - W) // 2``, ``top = (M - H) // 2``, ``scale = res / M``).
    """
    max_dim = max(orig_w, orig_h)
    pad_left = (max_dim - orig_w) // 2
    pad_top = (max_dim - orig_h) // 2
    scale = res / max_dim
    return (
        pad_left * scale,
        pad_top * scale,
        (pad_left + orig_w) * scale,
        (pad_top + orig_h) * scale,
    )


def crop_letterbox_map(
    tensor: torch.Tensor,
    box: tuple[float, float, float, float],
    out_hw: tuple[int, int],
    fill: float = float("nan"),
) -> torch.Tensor:
    """Extract a letterboxed ``(1, 1, H, W)`` map's content onto ``out_hw``.

    Slices directly when ``box`` lands on integer pixel boundaries (keeping
    exact ratios such as 4:3 at 416 or square images bit-identical); otherwise
    resamples the continuous ``[x1, y1, x2, y2]`` window with nearest-neighbour
    ``grid_sample`` so depth discontinuities are never blended. A window
    reaching past the map (a model input cropped from the image) reads
    ``fill`` there: NaN, unknown depth, by default.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    h_map, w_map = tensor.shape[-2:]
    pad = [
        max(0, -math.floor(x1)),
        max(0, math.ceil(x2) - w_map),
        max(0, -math.floor(y1)),
        max(0, math.ceil(y2) - h_map),
    ]
    if any(pad):
        work = tensor if tensor.is_floating_point() else tensor.float()
        tensor = F.pad(work, pad, mode="constant", value=fill)
        x1, x2, y1, y2 = x1 + pad[0], x2 + pad[0], y1 + pad[2], y2 + pad[2]
    out_h, out_w = int(out_hw[0]), int(out_hw[1])
    if all(abs(v - round(v)) <= 1e-6 for v in (x1, y1, x2, y2)):
        ix1, iy1, ix2, iy2 = round(x1), round(y1), round(x2), round(y2)
        cropped = tensor[:, :, iy1:iy2, ix1:ix2]
        if (iy2 - iy1, ix2 - ix1) == (out_h, out_w):
            return cropped
        return F.interpolate(
            cropped, size=(out_h, out_w), mode="bilinear", align_corners=False
        )
    h_in, w_in = tensor.shape[-2:]
    ys = y1 + (torch.arange(out_h, dtype=torch.float64) + 0.5) * ((y2 - y1) / out_h)
    xs = x1 + (torch.arange(out_w, dtype=torch.float64) + 0.5) * ((x2 - x1) / out_w)
    orig_dtype = tensor.dtype
    work = tensor if orig_dtype in (torch.float32, torch.float64) else tensor.float()
    gy = (2.0 * ys / h_in - 1.0).to(device=work.device, dtype=work.dtype)
    gx = (2.0 * xs / w_in - 1.0).to(device=work.device, dtype=work.dtype)
    grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
    out = F.grid_sample(
        work, grid, mode="nearest", padding_mode="border", align_corners=False
    )
    return out.to(orig_dtype)


def _process_single_depth(
    depth_data, image_name, image_info, target_size, load_with_pad, load_confidence
):
    """Helper function to process a single depth map.

    Looks the entry up in ``depth_data`` (a dict keyed by the image name
    without its extension), un-letterboxes it if needed, then resizes it to
    match the preprocessed image exactly.
    """
    # ``with_suffix`` (not ``split(".")[0]``) so dotted names such as
    # ``frame.0001.png`` keep their stem; matches the wrappers' writer.
    entry = depth_data.get(Path(image_name).with_suffix("").as_posix())
    if entry is None:
        return image_name, None, None

    depth_tensor = entry["depth"]
    if not torch.is_tensor(depth_tensor):
        depth_tensor = torch.as_tensor(depth_tensor)
    # Ensure (1, 1, H, W) for F.pad / F.interpolate.
    while depth_tensor.ndim < 4:
        depth_tensor = depth_tensor.unsqueeze(0)

    confidence = entry.get("confidence") if load_confidence else None
    if confidence is not None:
        confidence_tensor = (
            confidence if torch.is_tensor(confidence) else torch.as_tensor(confidence)
        )
        while confidence_tensor.ndim < 4:
            confidence_tensor = confidence_tensor.unsqueeze(0)
    else:
        confidence_tensor = None

    # Size of the resized (unpadded) image, computed exactly as in
    # _process_single_image. coords stores [x1, y1, x2, y2, orig_w, orig_h].
    orig_w = int(image_info["coords"][4].item())
    orig_h = int(image_info["coords"][5].item())
    scale = target_size / max(orig_w, orig_h)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)

    depth_h, depth_w = depth_tensor.shape[-2:]

    # A square depth map for a non-square image is a letterbox (VGGT family
    # pads the input to a square): un-letterbox it over the image's extent in
    # the depth map's pixels (exact fractional window when recorded in
    # ``letterbox_box``, legacy integer crop otherwise). Any other non-square
    # map is assumed to cover the full uncropped image (cropping wrappers pad
    # back to the uncropped frame with NaN) and is resized onto the image grid.
    if "letterbox_box" in entry:
        box = entry["letterbox_box"]
        depth_tensor = crop_letterbox_map(depth_tensor, box, (new_h, new_w))
        if confidence_tensor is not None:
            confidence_tensor = crop_letterbox_map(
                confidence_tensor, box, (new_h, new_w), fill=0.0
            )
    elif depth_h == depth_w and new_h != new_w:
        if new_w > new_h:
            crop_h = round(depth_h * new_h / new_w)
            crop_top = (depth_h - crop_h) // 2
            rows, cols = slice(crop_top, crop_top + crop_h), slice(None)
        else:
            crop_w = round(depth_w * new_w / new_h)
            crop_left = (depth_w - crop_w) // 2
            rows, cols = slice(None), slice(crop_left, crop_left + crop_w)
        depth_tensor = depth_tensor[:, :, rows, cols]
        if confidence_tensor is not None:
            confidence_tensor = confidence_tensor[:, :, rows, cols]

    def _resize(t, size):
        if tuple(t.shape[-2:]) == tuple(size):
            return t
        return F.interpolate(t, size=size, mode="bilinear", align_corners=False)

    # Bring the depth onto the resized image grid.
    depth_tensor = _resize(depth_tensor, (new_h, new_w))
    if confidence_tensor is not None:
        confidence_tensor = _resize(confidence_tensor, (new_h, new_w))

    if load_with_pad:
        # Pad to square around the image content (same placement as the
        # image loader), NaN = invalid depth, then resize to the square target.
        max_dim = max(new_h, new_w)
        pad_h = max_dim - new_h
        pad_w = max_dim - new_w
        # Symmetric pad: (left, right, top, bottom)
        pad = (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2)
        depth_tensor = F.pad(depth_tensor, pad, mode="constant", value=float("nan"))
        depth_tensor = _resize(depth_tensor, (target_size, target_size))
        if confidence_tensor is not None:
            confidence_tensor = F.pad(
                confidence_tensor, pad, mode="constant", value=0.0
            )
            confidence_tensor = _resize(confidence_tensor, (target_size, target_size))

    # Remove batch and channel dimensions
    depth_tensor = depth_tensor.squeeze()
    if confidence_tensor is not None:
        confidence_tensor = confidence_tensor.squeeze()

    return image_name, depth_tensor, confidence_tensor


def load_and_preprocess_depths(
    depth_path,
    images_dict,
    target_size=518,
    max_workers=20,
    load_with_pad=False,
    dtype=torch.float32,
    device="cuda",
    load_confidence=True,
):
    """Load and preprocess depth maps by center padding to square and resizing to target size.
    Updates images_dict with depth information.

    Args:
        depth_path (str): Path to a ``.pth`` file (or directory containing
            ``depths.pth``) mapping image stem → ``{"depth": tensor,
            optional "confidence": tensor}``.
        images_dict (dict): Dictionary mapping image names to image data
        target_size (int, optional): Target size for both width and height. Defaults to 518.
        max_workers (int, optional): Maximum number of threads for parallel processing.
        load_with_pad (bool, optional): If True, depth maps are padded to square before
                                        being resized so they align with padded images.
        dtype (torch.dtype, optional): Dtype of the returned depth tensors. Defaults to ``torch.float32``.
        device (str, optional): Device on which the depth tensors are placed. Defaults to ``"cuda"``.
        load_confidence (bool, optional): If False, confidence maps are skipped
            (not resized nor uploaded). Defaults to ``True``.

    Returns:
        dict: Updated images_dict with depth maps added
    """
    if isinstance(depth_path, dict):
        depth_data = depth_path
    else:
        depth_path = Path(depth_path)
        if depth_path.is_dir():
            depth_file = depth_path / "depths.pth"
        else:
            depth_file = depth_path

        if not depth_file.exists():
            warnings.warn(
                f"Depth file {depth_file} does not exist. Skipping depth loading.",
                stacklevel=2,
            )
            return images_dict

        # Single read up front; downstream workers only touch the in-memory dict,
        # so no file-handle / threading concerns. Crop + resize still release the
        # GIL via PyTorch ops, so threading remains worthwhile. Memory-mapped: the
        # tensors are read where used, not copied first (garden's 315 MB: 0.06-0.20
        # -> 0.015 s with every map touched; EPO-LM reads the file twice).
        depth_data = torch.load(
            depth_file, map_location="cpu", weights_only=False, mmap=True
        )

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Map future → image name so failures can be attributed (result()
        # raises, so the name can't be recovered from the return value).
        future_names = {
            executor.submit(
                _process_single_depth,
                depth_data,
                image_name,
                images_dict[image_name],
                target_size,
                load_with_pad,
                load_confidence,
            ): image_name
            for image_name in images_dict.keys()
        }

        for future in as_completed(future_names):
            image_name = future_names[future]
            try:
                _, depth_tensor, confidence_tensor = future.result()
            except Exception as e:
                warnings.warn(
                    f"Error processing depth for {image_name}: {e}", stacklevel=2
                )
                continue

            if depth_tensor is not None:
                images_dict[image_name].update(
                    {"depth": depth_tensor.to(device, dtype=dtype)}
                )
            else:
                warnings.warn(f"Depth map not found for {image_name}", stacklevel=2)

            if confidence_tensor is not None:
                images_dict[image_name].update(
                    {"confidence": confidence_tensor.to(device, dtype=dtype)}
                )
    return images_dict


def read_reconstruction_without_points(recon_path):
    """Read a COLMAP model's cameras and images, skipping its 3D points.

    EPO only uses the poses and intrinsics, and parsing ``points3D`` is most
    of the read (0.2 s for vggt's 100k points, 0.6 s for vggt_omega's 460k).
    The other files are symlinked into a temporary folder next to an empty
    ``points3D`` of the same format, so pycolmap parses them unchanged.
    """
    if os.path.isfile(os.path.join(recon_path, "cameras.bin")) and os.path.isfile(
        os.path.join(recon_path, "images.bin")
    ):
        ext = ".bin"
    elif os.path.isfile(os.path.join(recon_path, "cameras.txt")) and os.path.isfile(
        os.path.join(recon_path, "images.txt")
    ):
        ext = ".txt"
    else:
        return pycolmap.Reconstruction(recon_path)  # let pycolmap report it
    src = os.path.abspath(recon_path)
    with tempfile.TemporaryDirectory() as tmp:
        for name in os.listdir(src):
            if not name.startswith("points3D"):
                os.symlink(os.path.join(src, name), os.path.join(tmp, name))
        # The binary format starts with the point count (uint64).
        with open(os.path.join(tmp, "points3D" + ext), "wb") as f:
            f.write(b"\0" * 8 if ext == ".bin" else b"")
        return pycolmap.Reconstruction(tmp)


def load_reconstruction(recon_path):
    """Load COLMAP reconstruction."""
    if isinstance(recon_path, str):
        recon = pycolmap.Reconstruction(recon_path)
        path = recon_path
    else:
        recon = recon_path  # already loaded
        path = None  # No file path available

    cams = recon.cameras
    imgs = recon.images
    id_to_name = {img.image_id: img.name for img in imgs.values()}
    return recon, cams, imgs, id_to_name, path


def process_camera(
    camera,
    load_with_pad: bool = False,
    images_size: int = 518,
    image_wh=None,
    resized_wh=None,
):
    """Convert a ``pycolmap.Camera`` into the layout expected by EPO.

    Returns ``(cam_id, params, aspect)``: ``params`` is ``[f, cx, cy]`` in the
    resized (and optionally padded-to-square) image and ``aspect`` the fixed
    ``fy / fx`` of that frame. Supports ``SIMPLE_PINHOLE`` and ``PINHOLE``.

    The intrinsics are mapped per axis, from the camera's own frame to the
    image file (``image_wh``, default: the camera's size) and from the file
    to the resized image (``resized_wh``). Why: a 3DFM may export its
    network frame, an anisotropic resize of the file (VGGT-Omega: 512 x 336
    for a 6214 x 4138 image, 1.5 % apart), and the resize rounds the short
    side down (``int``), which leaves its scale up to 0.3 % below the long
    side's. Square pixels are imposed in the file frame (``fx`` and ``fy``
    averaged there), so ``aspect`` is the resize's own anisotropy.
    """
    model = camera.model.name
    params = camera.params
    if model == "SIMPLE_PINHOLE":
        fx = fy = params[0]
        cx, cy = params[1], params[2]
    elif model == "PINHOLE":
        fx, fy, cx, cy = params[0], params[1], params[2], params[3]
    else:
        raise NotImplementedError(f"Camera model {model} not supported.")

    # Camera frame -> image-file frame.
    width, height = image_wh if image_wh is not None else (camera.width, camera.height)
    ax, ay = width / camera.width, height / camera.height
    f = 0.5 * (fx * ax + fy * ay)
    cx, cy = cx * ax, cy * ay

    # Image-file frame -> resized frame (padding shift first when squaring).
    max_dim = max(width, height)
    if load_with_pad or resized_wh is None:
        pad_x = (max_dim - width) // 2 if load_with_pad else 0
        pad_y = (max_dim - height) // 2 if load_with_pad else 0
        sx = sy = images_size / max_dim
    else:
        pad_x = pad_y = 0
        sx, sy = resized_wh[0] / width, resized_wh[1] / height

    # Then move from COLMAP's pixel convention (centre of pixel i at i + 0.5)
    # to EPO's (edge coordinates are integer pixel indices, i.e. centre of
    # pixel i at i). The resize keeps the half-integer convention
    # (torchvision/F.interpolate, antialias on), so the half-pixel shift is
    # applied once, in the working frame. ``build_reconstruction`` undoes it.
    params = torch.tensor(
        [f * sx, (cx + pad_x) * sx - 0.5, (cy + pad_y) * sy - 0.5],
        dtype=torch.float64,
    )
    return camera.camera_id, params, sy / sx


def process_pose(image):
    """Convert a ``pycolmap.Image`` into ``(R, t, cam_id)`` torch tensors.

    ``R`` and ``t`` are world-to-camera (COLMAP's native convention); ``t`` is
    returned with shape ``(3, 1)`` to match downstream stacking.
    """
    P = torch.tensor(image.cam_from_world().matrix())
    R = P[:3, :3]
    t = P[:3, 3].unsqueeze(1)

    return R, t, image.camera_id


def _load_square_pil_one(image_path: str, target_size: int):
    """Center-pad one image on black to square and PIL-BICUBIC resize to ``target_size``."""
    with Image.open(image_path) as raw:
        if raw.mode == "RGBA":
            bg = Image.new("RGBA", raw.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, raw).convert("RGB")
        else:
            img = raw.convert("RGB")
    width, height = img.size
    max_dim = max(width, height)
    left = (max_dim - width) // 2
    top = (max_dim - height) // 2
    scale = target_size / max_dim
    coords = np.array(
        [
            left * scale,
            top * scale,
            (left + width) * scale,
            (top + height) * scale,
            width,
            height,
        ]
    )
    square = Image.new("RGB", (max_dim, max_dim), (0, 0, 0))
    square.paste(img, (left, top))
    square = square.resize((target_size, target_size), Image.Resampling.BICUBIC)
    arr = np.asarray(square, dtype=np.uint8)
    tensor = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)
    return tensor, coords


def load_square_pil(
    image_path_list: list[str], target_size: int = 768, max_workers: int = 20
) -> tuple[torch.Tensor, torch.Tensor]:
    """Threaded PIL square-pad + BICUBIC resize to ``(target_size, target_size)``.

    Matches VGGT's ``load_and_preprocess_images_square`` pixel-for-pixel without
    modifying the upstream submodule. Returns ``(images (N, 3, S, S) float32,
    coords (N, 6) float32)`` with ``[x1, y1, x2, y2, orig_w, orig_h]``.
    """
    if not image_path_list:
        raise ValueError("At least 1 image is required")
    workers = min(max_workers, len(image_path_list))
    if workers <= 1:
        results = [_load_square_pil_one(p, target_size) for p in image_path_list]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(
                    lambda p: _load_square_pil_one(p, target_size), image_path_list
                )
            )
    images = torch.stack([r[0] for r in results])
    coords = torch.from_numpy(np.stack([r[1] for r in results])).float()
    return images, coords
