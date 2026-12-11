"""Local parameter layout of one ``(source -> target)`` row.

Every residual row touches 18 parameters, in this order::

    [pose_s(6) alpha_s k1_s | pose_t(6) alpha_t k1_t | a_s b_s]

so the first 16 columns are camera parameters shared with the dense system
(``k1`` is the camera's radial distortion) and the last two are the source
image's depth correction. With per-pixel depth only column :data:`A_COL` is
used, one scale per edge pixel.

When a second radial term or the principal point is optimised, the row
carries six more camera columns after the 16 (the *extended* layout)::

    [... 16 ... | k2_s cx_s cy_s | k2_t cx_t cy_t | a_s b_s]

so the first 16 columns keep their meaning and the base layout's kernels and
system are unchanged. :func:`local_layout` gives the column sets of either.
"""

from epo.triton_dev.lm_helpers.pack import (
    DT_EMPTY_DIST,
    DT_PACK_BIAS,
    DT_PACK_EMPTY,
    DT_PACK_EMPTY_I16,
    DT_PACK_SAT,
    DT_PACK_SAT_I16,
)

__all__ = [
    "A_COL",
    "DT_EMPTY_DIST",
    "DT_PACK_BIAS",
    "DT_PACK_EMPTY",
    "DT_PACK_EMPTY_I16",
    "DT_PACK_SAT",
    "DT_PACK_SAT_I16",
    "N_CAM_EXT",
    "N_CAM_LOCAL",
    "N_IMG_LOCAL",
    "N_INTR",
    "N_LOCAL",
    "local_layout",
]

N_LOCAL = 18
N_CAM_LOCAL = 16
N_IMG_LOCAL = 8  # camera columns of one image: 6 pose + focal scale + k1
A_COL = 16  # per-pixel depth scale column

N_CAM_EXT = 22  # extended layout: + k2, cx, cy of source and target
N_INTR = 5  # intrinsics per camera in the dense system: alpha, k1, k2, cx, cy


def local_layout(ext):
    """``(n_cam, own, tgt)``: camera columns of a row and which are whose.

    ``own`` lists the source image's camera columns (shared by all of its
    rows), ``tgt`` the target's, in the order of the global parameters
    ``[pose(6), alpha, k1(, k2, cx, cy)]``.
    """
    if not ext:
        return N_CAM_LOCAL, list(range(8)), list(range(8, 16))
    return N_CAM_EXT, list(range(8)) + [16, 17, 18], list(range(8, 16)) + [19, 20, 21]
