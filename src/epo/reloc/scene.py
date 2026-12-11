"""A scene's images: where they are, their cameras, and how they are loaded.

Every image of a scene (map and queries) is centre-cropped to one aspect
ratio and resized to one size, so a query and its map images stack into one
batch for the network.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pycolmap
import torch
from PIL import Image

PATCH = 16


@dataclass
class Images:
    """Images with a camera each; ``w2c`` is their pose where it is known."""

    names: list  # relative to ``root``
    root: str
    focal: np.ndarray  # (N,) pixels of the image file
    principal: np.ndarray  # (N, 2) pixels of the image file
    w2c: np.ndarray  # (N, 4, 4) world-to-camera

    def path(self, i):
        """File of image ``i``."""
        return f"{self.root}/{self.names[i]}"


def _say_unread(cameras, model_path):
    """Warn of what the cameras hold and the frames do not carry.

    A frame is its image cropped and resized: a pinhole with one focal, the
    camera's fx. Lens distortion and a second focal are not applied.
    """
    bent = sum(any(c.params[i] != 0 for i in c.extra_params_idxs()) for c in cameras)
    two = sum(c.focal_length_x != c.focal_length_y for c in cameras)
    if bent or two:
        warnings.warn(
            f"{model_path}: {bent} of {len(cameras)} images have lens distortion and "
            f"{two} two focal lengths; relocalization reads a pinhole with one focal "
            "(fx) and leaves both out: undistort the images for the poses they deserve"
        )


def read_colmap(model_path, images_path, skip=()):
    """The images of a COLMAP model, in name order, without those in ``skip``."""
    rec = pycolmap.Reconstruction(model_path)
    images = sorted(
        (im for im in rec.images.values() if im.name not in skip),
        key=lambda im: im.name,
    )
    w2c = np.tile(np.eye(4), (len(images), 1, 1))
    for i, image in enumerate(images):
        w2c[i, :3] = image.cam_from_world().matrix()
    cameras = [image.camera for image in images]
    _say_unread(cameras, model_path)
    return Images(
        names=[image.name for image in images],
        root=str(images_path),
        focal=np.array([c.focal_length_x for c in cameras]),
        principal=np.array(
            [[c.principal_point_x, c.principal_point_y] for c in cameras]
        ),
        w2c=w2c,
    )


def _size(path):
    """``(w, h)`` of an image file, from its header."""
    with Image.open(path) as image:
        return image.size


def readable(paths):
    """The image files of ``paths`` whose header can be read."""

    def opens(path):
        try:
            _size(path)
        except OSError:
            return False
        return True

    return [path for path in paths if opens(path)]


def one_orientation(paths):
    """Refuse landscape and portrait images together.

    A frame keeps its image's orientation (:func:`load_frame`), and frames of
    the two do not stack into one batch.
    """
    tall = sum(h > w for w, h in map(_size, paths))
    if 0 < tall < len(paths):
        raise ValueError(
            f"the map holds {len(paths) - tall} landscape and {tall} portrait images, "
            "which do not stack into one batch: a map needs one orientation "
            "(turn the others, or leave them out)"
        )


def frame_size(paths, budget=416):
    """``(long, short)`` side of a scene's frames, in pixels.

    The aspect is the squarest of the scene's images (never flatter than
    2:1), so that every image reaches it by cropping its long side alone. The
    size spends VGGT-Omega's balanced budget of ``(budget / 16) ** 2`` patches
    at that aspect, as the model's own loader does.
    """
    ratios = [min(size) / max(size) for size in map(_size, paths)]
    ratio = max(0.5, max(ratios))
    n = (budget // PATCH) ** 2
    long_patches = (n / ratio) ** 0.5
    long_side = PATCH * max(1, round(long_patches))
    return long_side, PATCH * max(1, round(n / long_patches))


def _crop(w, h, aspect):
    """Centred crop ``(left, top, width, height)`` of aspect ``width / height``."""
    if w / h > aspect:
        cw, ch = int(round(h * aspect)), h
    else:
        cw, ch = w, int(round(w / aspect))
    cw, ch = min(cw, w), min(ch, h)
    return (w - cw) // 2, (h - ch) // 2, cw, ch


def _lift(frame, target):
    """Raise a frame darker than ``target`` mean intensity to it, by a gamma."""
    mean = float(frame.mean().clamp(1e-3, 1 - 1e-3))
    if mean >= target:
        return frame
    return frame.clamp(0, 1).pow(np.log(target) / np.log(mean))


def load_frame(path, size, lift=0.35):
    """An image as the network reads it, and the size of its file.

    Centre-cropped to the aspect of ``size`` = ``(long, short)`` (a portrait
    image stays portrait), resized to it and, if darker than ``lift`` mean
    intensity, lifted to it: dark frames lose their edges otherwise.

    Returns:
        The frame ``(3, H, W)`` in [0, 1] and the file's ``(w, h)``.
    """
    with Image.open(path) as image:
        w, h = image.size
        out_w, out_h = size[::-1] if h > w else size
        left, top, cw, ch = _crop(w, h, out_w / out_h)
        image = image.convert("RGB").crop((left, top, left + cw, top + ch))
        image = image.resize((out_w, out_h), Image.BICUBIC)
    frame = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1) / 255.0
    return _lift(frame, lift), (w, h)


def frame_focal(focal, file_size, size):
    """A focal in file pixels, in frame pixels: the uncropped side's scale."""
    short = min(size) / min(file_size)
    return focal * max(short, max(size) / max(file_size))


def frame_principal(principal, file_size, size):
    """A principal point ``(cx, cy)`` in file pixels, in frame pixels.

    The frame is :func:`load_frame`'s: the file's centre crop, resized to
    ``size`` = ``(long, short)`` in the file's orientation.
    """
    w, h = file_size
    out_w, out_h = size[::-1] if h > w else size
    left, top, cw, ch = _crop(w, h, out_w / out_h)
    return (principal[0] - left) * out_w / cw, (principal[1] - top) * out_h / ch
