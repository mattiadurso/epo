"""Retrieval: the map images a query is solved against.

Every image has one global descriptor (MegaLoc, or the DINO class token of
VGGT-Omega's encoder), kept in a ``.pth`` file with the image names::

    {"descriptor": "megaloc", "map_names": [...], "map": (M, D) tensor,
     "query_names": [...], "query": (Q, D) tensor}

A query's local map is the walk over the map images most similar to it,
skipping those that look the same way as one already kept.
"""

import functools
import os

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from epo.reloc.scene import frame_size, load_frame, readable

# The most similar map images a walk considers.
POOL = 1024
# MegaLoc's input: longest side, as HLoc feeds it.
MEGALOC_SIZE = 1024
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _megaloc_input(path):
    """An image as HLoc feeds MegaLoc: RGB in [0, 1], longest side <= 1024."""
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    image = cv2.imread(str(path), flags)[:, :, ::-1].astype(np.float32)
    h, w = image.shape[:2]
    if max(h, w) > MEGALOC_SIZE:
        s = MEGALOC_SIZE / max(h, w)
        size = (int(round(w * s)), int(round(h * s)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return torch.from_numpy((image.transpose(2, 0, 1) / 255.0).copy())


def load_megaloc(device="cuda"):
    """MegaLoc (Berton and Masone, CVPR 2025), ready to describe images."""
    model = torch.hub.load("gmberton/MegaLoc", "get_trained_model")
    return model.eval().to(device)


@torch.no_grad()
def megaloc_descriptor(model, path):
    """MegaLoc's descriptor ``(D,)`` of an image file."""
    device = next(model.parameters()).device
    mean = torch.tensor(IMAGENET_MEAN, device=device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, device=device)[:, None, None]
    x = (_megaloc_input(path).to(device) - mean) / std
    return model(x[None])[0].float().cpu()


def megaloc_descriptors(paths, device="cuda"):
    """MegaLoc descriptors ``(N, D)`` of ``paths``."""
    model = load_megaloc(device)
    return torch.stack([megaloc_descriptor(model, path) for path in paths])


@torch.no_grad()
def dino_descriptors(paths, size, aggregator, batch=32):
    """Class tokens ``(N, D)`` of VGGT-Omega's DINO encoder, unit norm.

    Args:
        paths: the image files.
        size: the scene's frame size (:func:`epo.reloc.scene.frame_size`).
        aggregator: the model's aggregator, which holds the encoder.
        batch: images per encoder pass.
    """
    device = aggregator._resnet_mean.device
    out = []
    for lo in range(0, len(paths), batch):
        frames = [load_frame(path, size)[0] for path in paths[lo : lo + batch]]
        x = torch.stack(frames).to(device)
        x = ((x[None] - aggregator._resnet_mean) / aggregator._resnet_std)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            tokens = aggregator.patch_embed(x)["x_norm_clstoken"]
        out.append(torch.nn.functional.normalize(tokens.float(), dim=-1).cpu())
    return torch.cat(out)


def _compute(kind, device, paths, size, aggregator):
    """Global descriptors ``(N, D)`` of the image files ``paths``."""
    if kind == "megaloc":
        return megaloc_descriptors(paths, device)
    return dino_descriptors(paths, size, aggregator)


def _usable(path, size, shape):
    """Whether a file can be read and its frame stacks with frames ``shape``."""
    try:
        return load_frame(path, size)[0].shape[-2:] == shape
    except OSError:
        return False


def _make(kind, network, map_images, queries):
    """The descriptors of a scene, as the retrieval file holds them.

    A query that cannot be read, or whose frame does not stack with the
    map's (a portrait query of a landscape map), gets a row of zeros: the
    relocalization leaves it without a pose, and it must not end the run here.
    """
    maps = [map_images.path(i) for i in range(len(map_images.names))]
    asked = [queries.path(i) for i in range(len(queries.names))]
    size = frame_size(maps + readable(asked))
    args = (network.device, size, network.model.aggregator)
    rows = _compute(kind, args[0], maps, *args[1:])
    shape = load_frame(maps[0], size)[0].shape[-2:]
    good = [i for i, path in enumerate(asked) if _usable(path, size, shape)]
    query = torch.zeros(len(asked), rows.shape[1])
    if good:
        found = _compute(kind, args[0], [asked[i] for i in good], *args[1:])
        query[good] = found.to(query)
    return {"descriptor": kind, "map_names": map_images.names, "map": rows,
            "query_names": queries.names, "query": query}  # fmt: skip


def load_descriptors(path, kind, network, map_images, queries):
    """The retrieval file's descriptors in the images' order, made if missing.

    Args:
        path: the ``.pth`` file (module docstring); written when it is missing.
            One that exists must hold every image (their pixels are not
            compared: delete the file when the images change).
        kind: ``"megaloc"`` or ``"dino"``: what a file made here holds, and
            what one that exists must hold if it says.
        network: the VGGT-Omega wrapper (its device, its encoder for ``"dino"``).
        map_images: the map's :class:`~epo.reloc.scene.Images`.
        queries: the queries' :class:`~epo.reloc.scene.Images`.

    Returns:
        ``{"map": (M, D), "query": (Q, D)}``, rows matched by image name.
    """
    if not os.path.exists(path):
        data = _make(kind, network, map_images, queries)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(data, path)
    data = torch.load(path)
    held = data.get("descriptor")  # a file made elsewhere may not name it
    if held not in (None, kind):
        raise ValueError(
            f"{path} holds {held} descriptors and {kind} is asked for: "
            "give the matching --descriptor, or another --retrieval file"
        )
    rows = {}
    for key, images in (("map", map_images), ("query", queries)):
        index = {name: i for i, name in enumerate(data[f"{key}_names"])}
        new = [name for name in images.names if name not in index]
        if new:
            raise ValueError(
                f"{len(new)} of the {len(images.names)} {key} images are not in "
                f"{path} (the first: {new[0]}): delete the file to have it made "
                "again, or give another --retrieval file"
            )
        rows[key] = data[key][[index[name] for name in images.names]]
    return rows


class Retrieval:
    """Local maps of a scene: similarity walks over the map's descriptors."""

    def __init__(self, map_descriptors, map_w2c, min_angle=3.0):
        """Keep the map's descriptors and viewing directions.

        Args:
            map_descriptors: ``(M, D)`` descriptors of the map images.
            map_w2c: their known world-to-camera ``(M, 4, 4)``.
            min_angle: a map image within this rotation (degrees) of one
                already kept is skipped (Park et al., 2026: retrieval
                diversity), since it adds no baseline.
        """
        self.descriptors = map_descriptors.float()
        w2c = np.asarray(map_w2c, dtype=np.float64)
        self.rotations = torch.as_tensor(w2c[:, :3, :3])
        centres = -np.einsum("nji,nj->ni", w2c[:, :3, :3], w2c[:, :3, 3])
        self.centres = torch.as_tensor(centres)
        self.min_angle = min_angle

    def _same_view(self, order, min_distance=0.0):
        """``(P, P)`` mask: which of the images ``order`` look the same way.

        With ``min_distance``, also those standing within it of each other.
        """
        r = self.rotations[order]
        cos = ((torch.einsum("nij,mij->nm", r, r) - 1) / 2).clamp(-1, 1)
        same = torch.rad2deg(torch.acos(cos)) < self.min_angle
        if min_distance > 0:
            c = self.centres[order]
            same |= torch.cdist(c, c) < min_distance
        return same.numpy()

    def _walk(self, order, kept, k, min_distance=0.0, fill=True):
        """Extend ``kept`` (positions in ``order``) to ``k``, best first."""
        same, skipped = self._same_view(order, min_distance), []
        for j in range(len(kept), len(order)):
            (skipped if same[kept, j].any() else kept).append(j)
            if len(kept) == k:
                break
        # Too few distinct views: the best skipped images fill the map.
        return order[kept + skipped[: max(0, k - len(kept)) if fill else 0]]

    def _ranked(self, descriptor):
        """The ``POOL`` map images most similar to ``descriptor``, best first."""
        similarity = self.descriptors @ descriptor.float()
        return similarity.topk(min(POOL, len(similarity))).indices

    def top(self, descriptor, k):
        """The ``k`` map images of a query's local map, best first."""
        return self._walk(self._ranked(descriptor), [], k)

    def refill(self, descriptor, keep, drop, k):
        """A local map again: ``keep`` stays, ``drop`` never enters.

        The next most similar images replace the dropped ones.
        """
        order = self._ranked(descriptor)
        known = torch.cat([torch.as_tensor(keep), torch.as_tensor(drop)]).long()
        order = torch.cat([known[: len(keep)], order[~torch.isin(order, known)]])
        return self._walk(order, list(range(len(keep))), k)

    @functools.cached_property
    def step(self):
        """The map's median distance from a camera to its nearest one."""
        nearest = cKDTree(self.centres.numpy()).query(self.centres.numpy(), k=2)[0]
        return float(np.median(nearest[:, 1]))

    def compact(self, descriptor, k, pool=20):
        """A local map of images standing close together, best first.

        Of the ``pool`` most similar images that neither look the same way
        nor stand within two map steps of each other, the ``k`` nearest to
        the most similar image of all. A scattered local map leaves the
        network no common scene to place the query in.
        """
        order = self._ranked(descriptor)
        walk = self._walk(order, [], pool, 2 * self.step, fill=False)
        distance = (self.centres[walk] - self.centres[order[0]]).norm(dim=1)
        near = walk[np.argsort(distance.numpy(), kind="stable")[:k]].tolist()
        # A short list is topped up with the most similar images left.
        near += [i for i in order.tolist() if i not in near][: k - len(near)]
        rank = {i: n for n, i in enumerate(order.tolist())}
        return torch.as_tensor(sorted(near, key=rank.get))
