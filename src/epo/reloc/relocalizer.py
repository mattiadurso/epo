"""Visual relocalization: query images localized in a map of posed images.

The map is the images, their cameras and one global descriptor each: no 3D
model. For a query, VGGT-Omega runs on the query and its retrieved map
images, and EPO-LM refines the query against those images held at their
known poses (:mod:`epo.reloc.solve`).
"""

import gc
import logging

import numpy as np
import torch

from epo.reloc.encoding import encode, encode_map, forward
from epo.reloc.gauge import DegenerateGauge, rot_centres, similarity, to_world
from epo.reloc.retrieval import Retrieval
from epo.reloc.scene import (
    frame_focal,
    frame_principal,
    frame_size,
    load_frame,
    one_orientation,
    readable,
)
from epo.reloc.solve import Solve, solve_query
from epo.wrapper import WRAPPERS, load_wrapper_class

MODEL = "vggt_omega_416"
# Map images of a query's local map, and of the smaller map it falls back on.
FAR, NEAR = 20, 10
# A query paired with fewer map images than this is solved on the smaller map.
MIN_PAIRS = 4

logger = logging.getLogger(__name__)


def load_network(cuda_id=0):
    """VGGT-Omega (the 416 checkpoint), as the offline script runs it."""
    return load_wrapper_class(MODEL)(WRAPPERS[MODEL][2], cuda_id=cuda_id)


def pose_errors(poses, truth):
    """Position (map units) and rotation (degrees) errors; inf without a pose."""
    position, rotation = [], []
    for pose, true in zip(poses, truth, strict=True):
        if pose is None:
            position.append(np.inf)
            rotation.append(np.inf)
            continue
        centre, true_centre = -pose[:, :3].T @ pose[:, 3], -true[:3, :3].T @ true[:3, 3]
        position.append(np.linalg.norm(centre - true_centre))
        cos = (np.trace(pose[:, :3] @ true[:3, :3].T) - 1) / 2
        rotation.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.array(position), np.array(rotation)


class Relocalizer:
    """The queries of one scene, localized one at a time."""

    def __init__(
        self, network, map_images, queries, descriptors, rescue=False, floor=0.50
    ):
        """Read the scene's frame size, encode the map, set up its retrieval.

        Args:
            network: :func:`load_network`'s wrapper.
            map_images: the map's :class:`~epo.reloc.scene.Images` (posed).
            queries: the queries' :class:`~epo.reloc.scene.Images`.
            descriptors: ``{"map": (M, D), "query": (Q, D)}``, rows in the
                order of the two image sets (:mod:`epo.reloc.retrieval`).
            rescue: give a query that no map image pairs with a second
                chance (:meth:`localize`).
            floor: the smallest bound on a map camera's centre when the
                network's cameras are fitted to the map's, in the map's
                units: half a metre in a metric map. In a map that is not
                metric, 0.5 can be more than the local map is wide, and
                the bound then tests nothing: give it in the map's units.
        """
        self.network, self.map, self.queries = network, map_images, queries
        self.rescue, self.floor = rescue, floor
        paths = [map_images.path(i) for i in range(len(map_images.names))]
        # A query that cannot be read has no pose (_frame), and no say here.
        asked = [queries.path(i) for i in range(len(queries.names))]
        self.size = frame_size(paths + readable(asked))
        if self.size[0] != self.size[1]:  # square frames stack either way
            one_orientation(paths)
        self.encoding = encode_map(network, map_images, self.size)
        self.retrieval = Retrieval(descriptors["map"], map_images.w2c)
        self.query_descriptors = descriptors["query"]
        # Every solve builds an EPO-LM, which collects garbage: the network
        # and the map, which stay, are taken out of what a collection walks.
        gc.freeze()

    def _cameras(self, query, top, file_size):
        """Focals and principal points of the local map and the query (last).

        The principal points are None when all are at the frame centre.
        """
        camera = (self.queries.focal[query], self.queries.principal[query])
        focal = frame_focal(camera[0], file_size, self.size)
        point = frame_principal(camera[1], file_size, self.size)
        principal = [*self.encoding.principal[top], point]
        h, w = self.encoding.frames.shape[-2:]
        if np.allclose(principal, (w / 2, h / 2), atol=1e-6):
            principal = None
        return [*self.encoding.focal[top], focal], principal

    def _predict(self, frame, top):
        """VGGT-Omega on the query's frame and its local map.

        The query goes first: it anchors the forward. Returns the solver's
        frames (the map's, then the query's) and their predicted poses.
        """
        device = self.network.device
        frame = frame.to(device)[None]
        local = self.encoding.frames[top].to(device) / 255
        tokens = [encode(self.network, frame), self.encoding.tokens[top].to(device)]
        images = torch.cat([frame, local])
        pose, depth, confidence = forward(self.network, torch.cat(tokens), images)
        back = list(range(1, len(images))) + [0]
        frames = {
            # The solver reads 8-bit frames.
            "image": torch.cat([local, (frame * 255).round() / 255]),
            "depth": depth[back],
            "confidence": confidence[back],
        }
        return frames, pose[back]

    def _frame(self, query):
        """The query's frame and the size of its file, or None.

        None for a file that cannot be read and for a frame that does not
        stack with the map's (a portrait query of a landscape map): that
        query alone has no pose. A failure of the network is the run's.
        """
        try:
            frame, file_size = load_frame(self.queries.path(query), self.size)
        except OSError as error:
            logger.warning("query %d: its image cannot be read (%r)", query, error)
            return None
        if frame.shape[-2:] != self.encoding.frames.shape[-2:]:
            logger.warning("query %d: its frame does not stack with the map's", query)
            return None
        return frame, file_size

    def _solve(self, query, top, **limits):
        """One forward on the query and the map images ``top``, then the solve."""
        top = np.asarray(top)
        loaded = self._frame(query)
        if loaded is None:
            return Solve(None, np.ones(len(top), dtype=bool), 0, False)
        focal, principal = self._cameras(query, top, loaded[1])
        frames, predicted = self._predict(loaded[0], top)
        known = self.map.w2c[top]
        try:
            return solve_query(
                frames, predicted, known, focal, principal, floor=self.floor, **limits
            )
        except DegenerateGauge:
            return Solve(None, np.zeros(len(top), dtype=bool), 0, False)
        except Exception as error:  # noqa: BLE001 - any solver failure, see below
            # As the paper's runs: a solve that fails keeps the network's
            # pose, carried by the similarity of all the map's cameras, and
            # counts as unpaired, so the next stage of the cascade runs.
            logger.warning("query %d: the solve failed (%r)", query, error)
            k = len(known)
            sim = similarity(*rot_centres(predicted[:k]), *rot_centres(known))
            pose = to_world(predicted[k:], sim)[0] if sim[0] > 0 else None
            return Solve(pose, np.ones(k, dtype=bool), 0, False)

    def localize(self, query):
        """Localize query ``query`` (its index).

        The local map is the ``FAR`` retrieved images; those the gauge rejects
        are replaced by the next retrieved ones and the network runs again. A
        query that pairs with fewer than ``MIN_PAIRS`` of them is solved on
        its ``NEAR`` best images instead. With ``rescue``, a query that none
        of those pairs with is paired under a wider test, and failing that
        solved on ``NEAR`` images that stand close together.

        Returns:
            A :class:`~epo.reloc.solve.Solve`; its ``pose`` is None when the
            map's predicted cameras do not fit their known poses.
        """
        descriptor = self.query_descriptors[query]
        top = self.retrieval.top(descriptor, FAR)
        out = self._solve(query, top, min_inliers=len(top), min_pairs=MIN_PAIRS)
        if not out.inliers.all():
            kept = torch.as_tensor(out.inliers)
            keep, drop = top[kept], top[~kept]
            top = self.retrieval.refill(descriptor, keep, drop, FAR)
            out = self._solve(query, top, min_pairs=MIN_PAIRS)
        if out.pairs < MIN_PAIRS:
            near = self.retrieval.top(descriptor, NEAR)
            out = self._solve(query, near, rescue=self.rescue)
            if self.rescue and not out.refined:
                near = self.retrieval.compact(descriptor, NEAR)
                out = self._solve(query, near, rescue=True)
        return out
