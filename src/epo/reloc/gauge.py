"""The gauge of a local map: a Sim(3) from the network's frame to the map's.

The network places a query and its retrieved map images in a frame of its
own. The map images have known poses, so a similarity fitted on them carries
the query's coarse pose and every depth map into the map's frame.
"""

import itertools

import numpy as np

# Every triplet is tried up to this count (10 images: 120); above it, this
# many seeded draws.
MAX_TRIPLETS = 120
# A fit that sends the map this far from the origin has a collapsed scale.
MAX_TRANSLATION = 1e3


class DegenerateGauge(RuntimeError):
    """The map's predicted cameras fit their known poses with no usable scale."""


def rot_centres(w2c):
    """World-to-camera ``(N, 3|4, 4)`` -> rotations ``(N, 3, 3)``, centres ``(N, 3)``."""
    w2c = np.asarray(w2c, dtype=np.float64)
    R = w2c[:, :3, :3]
    return R, -np.einsum("nji,nj->ni", R, w2c[:, :3, 3])


def similarity(r_src, c_src, r_dst, c_dst):
    """``(s, R, t)`` with ``X_dst = s R X_src + t`` between two sets of cameras.

    The rotation is the chordal L2 mean of the cameras' own relative
    orientations (Hartley et al., "Rotation Averaging", IJCV 2013), so it does
    not depend on the shape of the trajectory: Umeyama's rotation, read off
    the centres alone, is undetermined about the axis of a straight walk.
    Scale and translation are then least squares on the centres.
    """
    u, _, vt = np.linalg.svd(np.einsum("nji,njk->nik", r_dst, r_src).sum(0))
    R = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    a = c_src @ R.T
    xa, xd = a - a.mean(0), c_dst - c_dst.mean(0)
    var = (xa**2).sum()
    s = float((xa * xd).sum() / var) if var > 1e-12 else 1.0
    return s, R, c_dst.mean(0) - s * a.mean(0)


def _angles(a, b):
    """Angles in degrees between row-matched rotations ``(N, 3, 3)``."""
    cos = (np.einsum("nij,nij->n", a, b) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _checked(sim, known):
    """``sim``, or :class:`DegenerateGauge` when it has no usable scale."""
    s, R, t = sim
    if not (np.isfinite(s) and s > 0):
        raise DegenerateGauge(f"the map's similarity has scale {s:.3g}")
    if not np.abs(from_world(known, sim)[:, :, 3]).max() <= MAX_TRANSLATION:
        raise DegenerateGauge(f"the map's similarity has scale {s:.3g}")
    return float(s), R, t


def _triplets(n):
    """The image triplets a fit is tried on: all of them, or seeded draws."""
    triplets = list(itertools.combinations(range(n), 3))
    if len(triplets) <= MAX_TRIPLETS:
        return triplets
    rng = np.random.default_rng(0)
    return [
        tuple(sorted(rng.choice(n, 3, replace=False).tolist()))
        for _ in range(MAX_TRIPLETS)
    ]


def _best_inliers(cams, tol, rot_tol):
    """Inlier mask of the triplet fit most images agree with, or None."""
    (r_p, c_p), (r_g, c_g), spread = cams
    best = None
    for triplet in _triplets(len(c_g)):
        i = list(triplet)
        s, R, t = similarity(r_p[i], c_p[i], r_g[i], c_g[i])
        if not (np.isfinite(s) and s > 0):
            continue
        res = np.linalg.norm(c_p @ (s * R).T + t - c_g, axis=1) / spread
        inl = (res <= tol) & (_angles(r_p @ R.T, r_g) <= rot_tol)
        key = (int(inl.sum()), -float(res[inl].sum()))
        if best is None or key > best[0]:
            best = (key, inl)
    return None if best is None else best[1]


def ransac_gauge(predicted, known, tol=0.10, rot_tol=10.0, floor_m=0.50):
    """The Sim(3) of the map's predicted cameras onto their known poses.

    RANSAC (Fischler and Bolles, 1981) over camera triplets: an image is an
    inlier of a triplet's fit when its centre lands within ``tol`` times the
    map's spread (mean distance of the known centres to their centroid; at
    least ``floor_m`` in the map's units) of its known centre and its rotation
    within ``rot_tol`` degrees. The fit is repeated on the inliers of the
    best triplet. With every image an inlier, fewer than three, or a refit
    without a positive scale, the fit is the one on all images.

    Args:
        predicted: the network's world-to-camera ``(K, 3, 4)`` of the map images.
        known: their known world-to-camera ``(K, 4, 4)``.
        tol: inlier bound on the centre, as a fraction of the map's spread.
        rot_tol: inlier bound on the rotation, in degrees.
        floor_m: smallest centre bound, in the map's units.

    Returns:
        ``((s, R, t), inliers)``: ``X_map = s R X_net + t`` and a ``(K,)`` mask.
    """
    known = np.asarray(known, dtype=np.float64)
    (r_p, c_p), (r_g, c_g) = rot_centres(predicted), rot_centres(known)
    n = len(c_g)
    everyone = np.ones(n, dtype=bool)
    spread = max(float(np.linalg.norm(c_g - c_g.mean(0), axis=1).mean()), 1e-9)
    tol = max(tol, floor_m / spread)
    inl = _best_inliers(((r_p, c_p), (r_g, c_g), spread), tol, rot_tol)
    full = similarity(r_p, c_p, r_g, c_g)
    if inl is None or inl.all() or inl.sum() < 3:
        return _checked(full, known), everyone
    s, R, t = similarity(r_p[inl], c_p[inl], r_g[inl], c_g[inl])
    if not (np.isfinite(s) and s > 0):
        return _checked(full, known), everyone
    return _checked((s, R, t), known), inl


def to_world(w2c, sim):
    """World-to-camera rows ``(N, 3, 4)`` of the network's frame, in the map's."""
    s, R, t = sim
    w2c = np.asarray(w2c, dtype=np.float64)
    r = w2c[:, :3, :3] @ R.T
    trans = s * w2c[:, :3, 3] - np.einsum("nij,j->ni", r, t)
    return np.concatenate([r, trans[..., None]], -1)


def from_world(w2c, sim):
    """The inverse of :func:`to_world`."""
    s, R, t = sim
    w2c = np.asarray(w2c, dtype=np.float64)
    r = w2c[:, :3, :3]
    trans = (w2c[:, :3, 3] + np.einsum("nij,j->ni", r, t)) / s
    return np.concatenate([r @ R, trans[..., None]], -1)
