"""Similarity between two sets of matched 3D points."""

import numpy as np


def umeyama(src, dst):
    """``(s, R, t)`` minimising ``|dst - (s R src + t)|``; src, dst are (N, 3).

    Umeyama, "Least-squares estimation of transformation parameters between
    two point patterns", TPAMI 1991.
    """
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(a))
    E = np.eye(3)
    E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / (a**2).sum(1).mean()
    return s, R, md - s * R @ ms
