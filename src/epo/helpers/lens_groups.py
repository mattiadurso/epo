"""Which lens took an image: its size and the focal length in its EXIF.

Images of one lens can share one camera.

A phone's wide, main and tele cameras write images of one size (an iPhone 13 Pro:
3024 x 4032 at 1.57, 5.7 and 9 mm), so the size alone does not tell them apart;
portrait and landscape shots of one lens differ in size. The lens is told by its
own focal length (EXIF FocalLength), not by the 35 mm equivalent: a phone rounds
that one differently from shot to shot (13 and 14 mm for one 1.57 mm lens). A
digital zoom crops the image, which changes the camera, so it tells images apart
too (to one decimal).
"""

import math
import os
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import median

from PIL import Image

# The EXIF sub-IFD; FocalLength, FocalLengthIn35mmFilm, DigitalZoomRatio.
EXIF_IFD, FOCAL_MM, FOCAL_35MM, ZOOM = 0x8769, 0x920A, 0xA405, 0xA404

# Lens groups from a 3D Foundation Model's focal lengths. Within one lens
# VGGT-Omega's focal (over the image's long side) varies by 0.3-1 % (std of its
# log); its largest gap between sorted neighbours was 0.15 (one outlier image),
# between two lenses 0.64 or more (TerraSky3D's 13 / 26 / 77 mm): split at a gap
# of 0.25, a focal ratio of 1.28. Measured on 175 saved VGGT-Omega starts
# (TerraSky3D, big400, ETH3D, Mip-NeRF 360, T&T, DTU, ScanNet++, 7-Scenes)
# pooled into one folder each: every scene grouped as its lens folders, none
# split, none merged. Lenses closer than that (a zoom at 24 and 28 mm) are not
# told apart.
FOCAL_GAP = 0.25


def _exif_float(exif, tag, default):
    """Read a finite float EXIF tag, returning ``default`` if absent or invalid."""
    try:
        val = float(exif.get(tag) or default)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return default
    return val if math.isfinite(val) else default


def lens_of(path):
    """Return ``(width, height, focal)`` of an image file.

    ``focal`` is the EXIF focal length as text (``"5.7mm"``, ``"5.7mm_x2"`` with
    a digital zoom of 2), else the 35 mm equivalent when that is all the camera
    wrote (``"eq26mm"``), else ``None`` (no EXIF, e.g. a screenshot).
    """
    with Image.open(path) as im:
        size = im.size
        try:
            # Image.Image.getexif avoids PngImageFile.getexif decoding pixels.
            exif = Image.Image.getexif(im).get_ifd(EXIF_IFD)
        except (OSError, SyntaxError, ValueError, struct.error):
            exif = {}
    f = _exif_float(exif, FOCAL_MM, 0.0)
    try:
        eq = int(exif.get(FOCAL_35MM) or 0)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        eq = 0
    zoom = round(_exif_float(exif, ZOOM, 1.0), 1)
    focal = f"{f:.3g}mm" if f > 0 else f"eq{eq}mm" if eq > 0 else None
    return (*size, focal + (f"_x{zoom:g}" if zoom > 1 else "") if focal else None)


def folder_name(lens):
    """Name of a lens group: ``3024x4032_5.7mm``, or ``720x1280`` without focal."""
    w, h, focal = lens
    return f"{w}x{h}" + (f"_{focal}" if focal else "")


def gaps(values, gap=FOCAL_GAP):
    """Cluster labels (0, 1, ... from the shortest focal) of log focal lengths.

    Starts a new cluster wherever sorted neighbours are more than ``gap`` apart.
    """
    order = sorted(range(len(values)), key=lambda k: values[k])
    labels, k = [0] * len(values), 0
    for a, b in zip(order, order[1:], strict=False):
        k += values[b] - values[a] > gap
        labels[b] = k
    return labels


def _group_size_without_exif(size, names, log, exif, out, lenses, gap):
    """Cluster EXIF-less images of one ``(w, h)`` size by log focal length."""
    w, h = size
    seen = [n for n in names if n in log]
    found = defaultdict(list)
    for n, k in zip(seen, gaps([log[n] for n in seen], gap), strict=True):
        found[k].append(n)
    used = set()
    for members in found.values():
        mid = median(log[n] for n in members)
        near = [
            (abs(median(v) - mid), g)
            for (s, g), v in exif.items()
            if s == size and abs(median(v) - mid) <= gap
        ]
        if near:
            g = min(near)[1]
        else:
            fov = round(math.degrees(2 * math.atan(0.5 / math.exp(mid))))
            g = f"{w}x{h}_fov{fov}"
            if g in used:
                # Two long lenses whose angles round to one degree.
                g += f"_{len(used) + 1}"
        for n in members:
            out[n] = g
        used.add(g)
    rest = [n for n in names if n not in log]
    if rest:
        # EXIF lenses of the same size count too.
        same = [g for n, g in out.items() if lenses[n][:2] == size]
        biggest = max(dict.fromkeys(same), key=same.count) if same else f"{w}x{h}"
        for n in rest:
            out[n] = biggest


def focal_groups(lenses, focal, gap=FOCAL_GAP):
    """Map ``{name: group}`` of images by EXIF lens or 3DFM focal length.

    An image whose EXIF gives its lens (``lenses``: ``{name: lens_of(...)}``)
    takes that lens's group; the others are grouped by size, then by the model's
    focal length (``focal``: ``{name: focal / long side}``, of the images the
    model took) split where :func:`gaps` splits: ``4032x3024_fov65`` (the field
    of view over the long side, in degrees). Such a group joins an EXIF lens of
    the size whose median focal is within ``gap`` of its own (one lens, some
    images without EXIF). An image with neither joins the largest group of its
    size, else ``4032x3024``.
    """
    out, by_size = {}, defaultdict(list)
    for name, lens in lenses.items():
        if lens[2]:
            out[name] = folder_name(lens)
        else:
            by_size[lens[:2]].append(name)
    log = {n: math.log(f) for n, f in focal.items() if f > 0 and math.isfinite(f)}
    # (size, group): the log focals of its images the model took.
    exif = defaultdict(list)
    for n, g in out.items():
        if n in log:
            exif[(lenses[n][:2], g)].append(log[n])
    for size, names in by_size.items():
        _group_size_without_exif(size, names, log, exif, out, lenses, gap)
    return out


def _read_lenses(names, sizes, images_path, max_workers):
    """Read ``(w, h, exif_focal)`` per image, from disk when available."""
    if images_path is None:
        return {n: (*sizes[n], None) for n in names}

    def read_one(name):
        path = os.path.join(images_path, name)
        if os.path.isfile(path):
            return name, (*sizes[name], lens_of(path)[2])
        return name, (*sizes[name], None)

    workers = max(1, min(int(max_workers or 1), len(names)))
    if workers == 1:
        return dict(read_one(n) for n in names)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(read_one, names))


def camera_groups(
    names,
    sizes,
    focal,
    images_path=None,
    max_workers=1,
    gap=FOCAL_GAP,
):
    """Map ``{name: cam_id}`` when ``single_camera_per_folder=True``.

    Subfolder layouts (any name containing ``"/"``) keep the first path
    component ``name.split("/")[0]`` verbatim without touching disk. Flat
    folders (all images directly under ``images_path``) group images by EXIF
    lens (:func:`lens_of`), else by size and 3DFM focal length
    (:func:`focal_groups`).
    """
    names = list(names)
    if not names or any("/" in n for n in names):
        return {n: n.split("/")[0] for n in names}
    ordered = sorted(names)
    lenses = _read_lenses(ordered, sizes, images_path, max_workers)
    return focal_groups(lenses, focal, gap=gap)
