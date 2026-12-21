"""Reprojection utilities and compile-friendly geometric primitives.

This module is the single home for reprojection code: NaN-safe sampling,
viewgraph filtering, the full 1-to-1 reprojection used to seed the viewgraph,
and the tensor-only primitives used in the optimized EPO forward pass.
"""

import functools
import logging
import math

import torch
import torch.nn.functional as F
from torch import Tensor

from epo.losses.dt_loss import sample_distance_field
from epo.triton_dev.dispatch import on_triton

logger = logging.getLogger(__name__)


def normalize_pixel_coordinates(xy: Tensor, shape: tuple[int, int] | Tensor) -> Tensor:
    """Normalize integer pixel indices to ``[-1, +1]`` with ``align_corners=True``
    semantics: pixel 0 maps to -1 and pixel ``size-1`` maps to +1, so the pixel
    *center* sits at integer coordinates (the same convention used by the
    Triton kernels in ``triton_dev/helpers/reprojection/`` and by ``sample_distance_field``
    in ``losses/dt_loss.py``). Edges produced by ``edges_map.nonzero()`` are
    integer indices, so callers should pass them without a ``+0.5`` offset.

    xy ordered as (x, y) and shape ordered as (H, W).

    Args:
        xy: input coordinates in order (x, y), integer pixel indices in
            ``[0, W-1] x [0, H-1]``.
            ...x2
        shape: shape of the image in the order (H, W).

    Returns:
        xy_norm: normalized coordinates between [-1, 1].
    """
    xy_norm_x = 2 * xy[..., 0] / (shape[1] - 1) - 1
    xy_norm_y = 2 * xy[..., 1] / (shape[0] - 1) - 1
    xy_norm = torch.stack([xy_norm_x, xy_norm_y], dim=-1)
    return xy_norm


def grid_sample_nan(xy: Tensor, img: Tensor, mode="nearest") -> tuple[Tensor, Tensor]:
    """Pytorch grid_sample with embedded coordinate normalization and grid nan handling (if a nan is present in xy,
    the output will be nan). Works both with input with shape B,n,2 and B,n0,n1,2
    xy point that fall outside the image are treated as nan (those which are really close are interpolated using
    border padding mode)

    Args:
        xy: input coordinates with integer-pixel-center convention (pixel 0
            center at (0, 0), pixel (W-1) center at (W-1, 0)). Matches the
            ``align_corners=True`` semantics used by ``normalize_pixel_coordinates``
            and the Triton kernels.
            B,n,2 or B,n0,n1,2
        img: the image where the sampling is done
            BxCxHxW or BxHxW
        mode: the interpolation mode
    Returns:
        sampled: the sampled values
            BxCxN or BxCxN0xN1 (if no C dimension in input BxN or BxN0xN1)
        mask_img_nan: mask of the points that had a nan in the img. The points xy that were nan appear as false in the
            mask in the same way as point that had a valid img value. This is done to discriminate between invalid
            sampling position and valid sampling position with a nan value in the image
            BxN or BxN0xN1
    """
    assert img.dim() in {3, 4}
    if img.dim() == 3:
        # ? remove the channel dimension from the result at the end of the function
        squeeze_result = True
        img = img.unsqueeze(1)
    else:
        squeeze_result = False

    assert xy.shape[-1] == 2
    assert xy.dim() == 3 or xy.dim() == 4
    B, C, H, W = img.shape

    xy_norm = normalize_pixel_coordinates(xy, img.shape[-2:])  # BxNx2 or BxN0xN1x2
    # ? set to nan the point that fall out of the second image
    xy_norm[(xy_norm < -1) + (xy_norm > 1)] = float("nan")
    if xy.ndim == 3:
        sampled_raw = F.grid_sample(
            img,
            xy_norm[:, :, None, ...],
            align_corners=True,
            mode=mode,
            padding_mode="border",
        )
        sampled = sampled_raw.view(B, C, xy.shape[1])  # BxCxN
    else:
        sampled = F.grid_sample(
            img, xy_norm, align_corners=True, mode=mode, padding_mode="border"
        )  # BxCxN0xN1
    # ? points xy that are not nan and have nan img. The sum is just to squash the channel dimension
    mask_img_nan = torch.isnan(sampled.sum(1))  # BxN or BxN0xN1
    # ? set to nan the sampled values for points xy that were nan (grid_sample consider those as (-1, -1))
    xy_invalid = xy_norm.isnan().any(-1)  # BxN or BxN0xN1
    # masked_fill_ broadcasts over C, handling both 3D and 4D xy inputs
    sampled.masked_fill_(xy_invalid.unsqueeze(1), float("nan"))

    if squeeze_result:
        img = img.squeeze(1)
        sampled = sampled.squeeze(1)

    return sampled, mask_img_nan


def create_grid(image, permute=False, sampling_factor=10, border=0):  # noqa: D417
    """Function to create a grid of the same size as the image.

    Args:
        image: image of shape BxCxHxW or CxHxW
        permute: if True, the grid is permuted
    Returns:
        grid: grid of the same size as the image HxWx2
    """
    dtype = image.dtype
    image = image[None] if image.dim() == 3 else image
    H, W = image.shape[-2:]

    grid_y, grid_x = torch.meshgrid(
        torch.arange(border, H - border, sampling_factor),
        torch.arange(border, W - border, sampling_factor),
        indexing="ij",
    )
    grid = torch.stack((grid_x, grid_y), dim=-1).view(-1, 2).to(dtype=dtype)

    grid = grid[torch.randperm(grid.shape[0])] if permute else grid

    return grid


def compute_121_reprojection(  # noqa: D417
    data,
    img0,
    img1,
    verbose=True,
    reprojection_error=3.0,
    border=1,
    sampling_factor=10,
    device="cuda",
):
    """Reproject a regular grid of points from ``img0`` to ``img1`` and back.

    Used as a coarse cycle-consistency check when seeding the viewgraph: a
    point is kept if its round-trip (img0 → img1 → img0) error is below
    ``reprojection_error`` pixels.

    Args:
        data: Dict with the per-image extrinsics, intrinsics and depths
            indexed by image name.
        img0, img1: Image names (keys in ``data``).
        verbose: Currently unused. Kept for API compatibility.
        reprojection_error: Round-trip pixel error threshold.
        border: Pixels excluded around the image boundary.
        sampling_factor: Stride of the regular grid in img0.
        device: Torch device for the computation.

    Returns:
        Dict with the kept points and per-stage masks. See call sites in
        :mod:`epo` for the exact fields consumed.
    """
    border = max(border, 1)  # to cut out pixels at 0,0

    # create a grid of points in img 0
    kpts0 = create_grid(img0, sampling_factor=sampling_factor, border=border)[None].to(
        device, dtype=img0.dtype
    )

    tot = kpts0.shape[1]  # B, num_points, z

    # project the points to img1
    kpts1 = reproject_2D_2D(
        xy0=kpts0,
        depthmap0=data["depth0"],
        P0=data["P0"],
        P1=data["P1"],
        K0=data["K0"],
        K1=data["K1"],
        img1_shape=(img1.shape[-2], img1.shape[-1]),
    )

    # back project the points to img0
    kpts0_back = reproject_2D_2D(
        xy0=kpts1,
        depthmap0=data["depth1"],
        P0=data["P1"],
        P1=data["P0"],
        K0=data["K1"],
        K1=data["K0"],
        img1_shape=(img0.shape[-2], img0.shape[-1]),
    )

    # detect nans and remove if any, no need for kpts0
    # a nan in either projection direction invalidates the point (same rule
    # as filter_viewgraph_by_reprojection_batched)
    nan_mask = torch.logical_or(
        torch.isnan(kpts1).any(dim=-1), torch.isnan(kpts0_back).any(dim=-1)
    )
    kpts0 = kpts0[~nan_mask]
    kpts1 = kpts1[~nan_mask]
    kpts0_back = kpts0_back[~nan_mask]

    # check if back projections is close enough to the original points
    mask = torch.sqrt(((kpts0 - kpts0_back) ** 2).sum(dim=-1)) < reprojection_error
    kpts0 = kpts0[mask]
    kpts1 = kpts1[mask]

    # check projection to be within border margin for kpt1
    mask_x = torch.logical_and(
        kpts1[:, 0] > border, kpts1[:, 0] < img1.shape[-1] - border
    )
    mask_y = torch.logical_and(
        kpts1[:, 1] > border, kpts1[:, 1] < img1.shape[-2] - border
    )
    mask = torch.logical_and(mask_x, mask_y)
    kpts0 = kpts0[mask]
    kpts1 = kpts1[mask]

    return kpts0, kpts1, tot


def change_reference_3D_points(
    xyz0: Tensor,
    P0: Tensor,
    P1: Tensor,
) -> Tensor:
    """Move 3D points from P0 to P1 reference systems
    Args:
        xyz0: the 3D points in the P0 coordinate system
            B,n,3
        P0: the source coordinate system
            B,4,4
        P1: the destination coordinate system
            B,4,4
    Returns
        xyz1: the 3D points in the P1 coordinate system
            B,n,3
    """
    if not (xyz0.shape[0] == P0.shape[0] and xyz0.shape[0] == P1.shape[0]):
        raise AssertionError(
            f"Expected xyz0/P0 same batch, got {xyz0.shape[0]} and {P0.shape[0]}"
        )
    if xyz0.shape[2] != 3:
        raise AssertionError(f"Expected xyz0 to have 3 channels, got {xyz0.shape[2]}")
    if not (P0.shape[1] == 4 and P0.shape[2] == 4):
        raise AssertionError(f"Expected P0 shape Bx4x4, got {P0.shape}")
    if not (P1.shape[1] == 4 and P1.shape[2] == 4):
        raise AssertionError(f"Expected P1 shape Bx4x4, got {P1.shape}")

    xyz0_hom = to_homogeneous(xyz0)  # B,n,4
    # Compose the relative transform in FP64 (cheap: 4x4 matrices only), then
    # apply it to the points in their working precision. Keeps the stability
    # of the double-precision composition without paying FP64 throughput on
    # the (B,4,n) matmul, and matches the Triton path's FP32 point math.
    P_rel = (P1.to(torch.double) @ invert_P(P0.to(torch.double))).to(xyz0.dtype)
    xyz1_hom = P_rel @ xyz0_hom.permute(0, 2, 1)  # B,4,n
    xyz1 = from_homogeneous(xyz1_hom.permute(0, 2, 1))  # B,n,3

    return xyz1


def reproject_2D_2D(
    xy0: Tensor,
    depthmap0: Tensor,
    P0: Tensor,
    P1: Tensor,
    K0: Tensor,
    K1: Tensor,
    img1_shape: tuple[int, int] | None = None,
    border: int = 0,
    mode: str = "nearest",
    backend: str = "torch",
    depth_indices: Tensor | None = None,
    depth_div: Tensor | None = None,
) -> Tensor:
    """Projects xy0 points from img0 to img1 using depth0. Points that have an invalid depth='nan' are
        set to 'nan' (if bilinear sampling is used, all the 4 closest depth values must be valid to get a valid projection).
        If img1_shape is provided, also the points that project out of the second image are set to Nan
        (torch backend only — the Triton backend ignores img1_shape/border and relies on the caller's
        downstream nan/border masks, see filter_viewgraph_by_reprojection_batched).

    Args:
        xy0: xy points in img0 (with convention top-left pixel coordinate (0.5, 0.5)
            B,n,2
        depthmap0: depthmap of img0
            B,H,W or B,n
        P0: camera0 extrinsics matrix
            B,4,4
        P1: camera1 extrinsics matrix
            B,4,4
        K0: camera0 intrinsics matrix
            B,3,3
        K1: camera1 intrinsics matrix
            B,3,3
        img1_shape: shape of img1 (H, W)
        border: if > 0, the points that project closer to the image borders are set to nan
        mode: depthmap interpolation mode, can be 'nearest' or 'bilinear'
        backend: 'torch' (reference chain) or 'triton' (fused kernel, no-grad)
        depth_indices: optional ``(B,)`` int indices into ``depthmap0`` to avoid
            gathering a ``(B, H, W)`` copy.
        depth_div: optional ``(B,)`` per-pair scale divisors applied to sampled depth.

    Returns:
        xy0_proj: the projected keypoints in img1; invalid points (invalid depth,
            out of bounds) are NaN
            B,n,2
    """
    if on_triton(xy0, when=backend == "triton"):
        if depthmap0.dim() != 3:
            raise ValueError("Triton reproject_2D_2D requires depthmap0=(B,H,W)")
        if mode != "nearest":
            raise ValueError("Triton reproject_2D_2D supports mode='nearest' only")
        from epo.triton_dev.helpers.reprojection.reproject_2d_2d import (
            reproject_2D_2D_triton,
        )

        xy_proj = reproject_2D_2D_triton(
            xy0, depthmap0, P0, P1, K0, K1,
            depth_indices=depth_indices, depth_div=depth_div,
        )  # fmt: skip
        return xy_proj

    if backend not in ("torch", "triton"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'torch' or 'triton'")

    if depth_indices is not None:
        depthmap0 = depthmap0[depth_indices]
    if depth_div is not None:
        view = (-1, 1, 1) if depthmap0.dim() == 3 else (-1, 1)
        depthmap0 = depthmap0 / depth_div.view(*view)

    if depthmap0.dim() == 3:
        selected_depths0, _ = grid_sample_nan(xy0, depthmap0, mode=mode)  # Bxn
    else:
        # pre-sampled depths
        if depthmap0.shape != xy0.shape[:2]:
            raise AssertionError(
                f"If depthmap0 is not BxHxW, it must be Bxn, got {depthmap0.shape} and {xy0.shape}"
            )
        selected_depths0 = depthmap0

    # ? use the depth to define the 3D coordinates of points in the ref system of camera0
    K0_dtype = K0.dtype
    K0_inv = invert_K(K0.float()).to(K0_dtype)  # does not support bfloat16
    xyz0 = unproject_to_3D(xy0, K0_inv, selected_depths0)  # B,n,3

    # ? change the ref system of the 3d point to camera1
    xyz0_proj = change_reference_3D_points(xyz0, P0, P1)  # B,n,3

    # ? project the point in the destination image. Invalid-depth points are
    # already NaN; mark out-of-bounds points as NaN too, matching the Triton
    # branch's invalid-encoding (reproject_2D_2D_triton).
    xy0_proj = project_to_2D(xyz0_proj, K1)  # B,n,2
    if img1_shape is not None:
        _, outside_mask = filter_outside_safe(xy0_proj, img1_shape, border)
        xy0_proj = xy0_proj.masked_fill(outside_mask[..., None], float("nan"))
    else:
        assert border == 0, "border must be 0 if img1_shape is not provided"
    return xy0_proj


def _stack_pair_inputs(images: dict, intrinsics, poses, device: str):
    """Stack the per-image inputs both pair filters index by pair.

    Args:
        images: EPO's per-image dict (needs ``depth``, ``hw``, ``cam_id``).
        intrinsics: ``CameraModule``.
        poses: ``PoseModule``.
        device: device the stacked tensors land on.

    Returns:
        ``name_to_idx`` plus ``(N, 4, 4)`` poses, ``(N, 3, 3)`` intrinsics,
        ``(N, H, W)`` depths and ``(N, 2)`` image shapes, all in
        ``sorted(images)`` order (EPO's ``image_id_map`` order).
    """
    image_names = sorted(list(images.keys()))
    name_to_idx = {name: idx for idx, name in enumerate(image_names)}

    all_Ps = poses.get_projection_matrix(image_names)  # (N, 4, 4)
    cam_ids = [images[name]["cam_id"] for name in image_names]
    all_Ks = intrinsics.get_intrinsic_matrix(cam_ids)  # (N, 3, 3)

    # Stack ALL depths into one (N_img, H, W) tensor once, instead of
    # per-batch torch.stack on Python-list comprehensions.
    all_depths_stacked = torch.stack(
        [images[name]["depth"].to(device) for name in image_names], dim=0
    )
    # Likewise stack image shapes once (``hw``: the constructor runs the pair
    # test before the images are decoded).
    all_shapes = torch.tensor(
        [images[name]["hw"] for name in image_names], device=device, dtype=torch.long
    )
    return name_to_idx, all_Ps, all_Ks, all_depths_stacked, all_shapes


def _world_points(xy, d, K, P):
    """Pinhole pixels ``xy`` of ``K`` at depth ``d`` in camera ``P`` -> world
    points, ``(B, n, 3)``.
    """
    x = torch.stack(
        [
            d * (xy[..., 0] - K[:, 0, 2, None]) / K[:, 0, 0, None],
            d * (xy[..., 1] - K[:, 1, 2, None]) / K[:, 1, 1, None],
            d,
        ],
        dim=-1,
    )
    return (x - P[:, None, :3, 3]) @ P[:, :3, :3]  # R^T (x - t), row form


def _pair_depth_scale(
    kpts0, kpts1, depth0, depth1, P0, P1, K0, shape1, border, src=None, dst=None
):
    """Per-pair median of ``depth1`` at ``kpts1`` over the depth, in camera 1, of
    the point ``kpts0`` lifts with ``depth0``; 1 where no point lands.

    Depths are read at the nearest pixel and the lift mirrors
    ``reproject_2D_2D_triton``, so the ratio is the scale between the two depth
    maps where the forward trip lands.
    """
    H, W = depth0.shape[-2:]
    b0 = (
        src[:, None]
        if src is not None
        else torch.arange(kpts0.shape[0], device=kpts0.device)[:, None]
    )
    b1 = (
        dst[:, None]
        if dst is not None
        else torch.arange(kpts0.shape[0], device=kpts0.device)[:, None]
    )
    u0 = (kpts0[..., 0] + 0.5).floor().long().clamp(0, W - 1)
    v0 = (kpts0[..., 1] + 0.5).floor().long().clamp(0, H - 1)
    d0 = depth0[b0, v0, u0]
    xw = _world_points(kpts0, d0, K0, P0)
    z1 = (xw * P1[:, None, 2, :3]).sum(-1) + P1[:, 2, 3, None]
    ok = (
        (kpts1[..., 0] > border)
        & (kpts1[..., 0] < shape1[:, 1:2] - border)
        & (kpts1[..., 1] > border)
        & (kpts1[..., 1] < shape1[:, 0:1] - border)
    )  # False on NaN
    xy1 = torch.where(ok[..., None], kpts1, torch.zeros_like(kpts1))
    u1 = (xy1[..., 0] + 0.5).floor().long().clamp(0, W - 1)
    v1 = (xy1[..., 1] + 0.5).floor().long().clamp(0, H - 1)
    d1 = depth1[b1, v1, u1]
    ok = ok & (z1 > 0) & (d1 > 0)
    ratio = torch.where(ok, d1 / z1, torch.full_like(d1, float("nan")))
    scale = ratio.nanmedian(dim=1).values
    return torch.where(torch.isfinite(scale), scale, torch.ones_like(scale))


def _lifted_depth(kpts, depth, P_from, P_to, K_from, idx=None, div=None):
    """``(B, n)`` depth, in camera ``P_to``, of the points ``kpts`` lifts with
    ``depth`` from camera ``P_from``.

    The lift mirrors ``reproject_2D_2D_triton`` (depth at the nearest pixel);
    NaN points read pixel ``(0, 0)``, their value is meaningless (callers
    mask them).
    """
    H, W = depth.shape[-2:]
    b = (
        idx[:, None]
        if idx is not None
        else torch.arange(kpts.shape[0], device=kpts.device)[:, None]
    )
    xy = kpts.nan_to_num(0.0)
    u = (xy[..., 0] + 0.5).floor().long().clamp(0, W - 1)
    v = (xy[..., 1] + 0.5).floor().long().clamp(0, H - 1)
    d = depth[b, v, u]
    if div is not None:
        d = d / div[:, None]
    xw = _world_points(xy, d, K_from, P_from)
    return (xw * P_to[:, None, 2, :3]).sum(-1) + P_to[:, 2, 3, None]


def _round_trip_inliers(
    kpts0, src, dst, inputs, border, reprojection_error, rescale=False,
    cheirality=False, camera=None,
):  # fmt: skip
    """Count, per pair, the grid points of ``src`` that land inside ``dst`` and
    come back within ``reprojection_error`` px.

    The forward trip lifts with ``src``'s depth, the return trip with
    ``dst``'s. With ``rescale``, ``dst``'s depth is first divided by the
    pair's depth scale (:func:`_pair_depth_scale`), so two depth maps that
    agree up to scale still pass. With ``cheirality``, a point also has to
    lie in front of ``dst`` on the forward trip and in front of ``src`` on
    the return trip (:func:`_lifted_depth`): behind a camera, the pinhole
    projection mirrors it back into the image (the scale is positive, so
    ``rescale`` leaves the signs as they are).
    """
    if camera is not None:
        return _round_trip_camera(
            kpts0, src, dst, inputs, border, reprojection_error, rescale,
            cheirality, camera,
        )  # fmt: skip
    all_Ps, all_Ks, all_depths_stacked, all_shapes = inputs
    P0_batch, P1_batch = all_Ps[src], all_Ps[dst]
    K0_batch, K1_batch = all_Ks[src], all_Ks[dst]
    shapes_i, shapes_j = all_shapes[src], all_shapes[dst]

    kpts1 = reproject_2D_2D(
        xy0=kpts0,
        depthmap0=all_depths_stacked,
        P0=P0_batch,
        P1=P1_batch,
        K0=K0_batch,
        K1=K1_batch,
        img1_shape=shapes_j,
        border=border,
        backend="triton",
        depth_indices=src,
    )
    depth_div = None
    if rescale:
        depth_div = _pair_depth_scale(
            kpts0, kpts1, all_depths_stacked, all_depths_stacked, P0_batch, P1_batch,
            K0_batch, shapes_j, border, src=src, dst=dst,
        )  # fmt: skip

    kpts0_back = reproject_2D_2D(
        xy0=kpts1,
        depthmap0=all_depths_stacked,
        P0=P1_batch,
        P1=P0_batch,
        K0=K1_batch,
        K1=K0_batch,
        img1_shape=shapes_i,
        border=border,
        backend="triton",
        depth_indices=dst,
        depth_div=depth_div,
    )

    nan_mask = torch.isnan(kpts1).any(dim=-1) | torch.isnan(kpts0_back).any(dim=-1)

    reproj_dist = torch.sqrt(((kpts0 - kpts0_back) ** 2).sum(dim=-1))
    reproj_mask = reproj_dist < reprojection_error

    H_j = shapes_j[:, 0:1]
    W_j = shapes_j[:, 1:2]

    border_mask_x = (kpts1[..., 0] > border) & (kpts1[..., 0] < W_j - border)
    border_mask_y = (kpts1[..., 1] > border) & (kpts1[..., 1] < H_j - border)
    border_mask = border_mask_x & border_mask_y
    # Source-side border for image i's real extent (the grid spans the
    # padded canvas; its lower bound already starts at `border`).
    src_mask = (kpts0[..., 0] < shapes_i[:, 1:2] - border) & (
        kpts0[..., 1] < shapes_i[:, 0:1] - border
    )

    valid_mask = (~nan_mask) & reproj_mask & border_mask & src_mask
    if cheirality:
        z_dst = _lifted_depth(
            kpts0, all_depths_stacked, P0_batch, P1_batch, K0_batch, idx=src
        )
        z_src = _lifted_depth(
            kpts1,
            all_depths_stacked,
            P1_batch,
            P0_batch,
            K1_batch,
            idx=dst,
            div=depth_div,
        )
        valid_mask = valid_mask & (z_dst > 0) & (z_src > 0)
    return valid_mask.sum(dim=1)


def _nearest_depth(depth, xy):
    """``(B, n)`` depth at the nearest pixel of ``xy`` (``floor(x + 0.5)``, as
    ``reproject_2D_2D_triton`` reads it); NaN where ``xy`` is NaN, outside
    the map, or the depth is not positive.
    """
    H, W = depth.shape[-2:]
    b = torch.arange(xy.shape[0], device=xy.device)[:, None]
    u = (xy[..., 0] + 0.5).floor()
    v = (xy[..., 1] + 0.5).floor()
    ok = torch.isfinite(u) & torch.isfinite(v) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ui = torch.where(ok, u, torch.zeros_like(u)).long()
    vi = torch.where(ok, v, torch.zeros_like(v)).long()
    d = depth[b, vi, ui]
    return torch.where(ok & (d > 0), d, torch.full_like(d, float("nan")))


def _distort_pixels(xy, K, k1, k2=None):
    """Pinhole pixels of ``K`` -> pixels of the RADIAL camera ``(K, k1, k2)``
    (``x_d = x_u (1 + k1 r^2 + k2 r^4)``, normalised coordinates).
    """
    fx, fy = K[:, 0, 0, None], K[:, 1, 1, None]
    cx, cy = K[:, 0, 2, None], K[:, 1, 2, None]
    x = (xy[..., 0] - cx) / fx
    y = (xy[..., 1] - cy) / fy
    r2 = x * x + y * y
    s = 1 + k1[:, None] * r2
    if k2 is not None:
        s = s + k2[:, None] * r2 * r2
    return torch.stack([cx + fx * x * s, cy + fy * y * s], dim=-1)


def _camera_trip(xy, depth, cam_a, cam_b):
    """One trip of :func:`_round_trip_camera`: pixels ``xy`` of camera ``a``,
    lifted with its ``depth``, -> pixels of camera ``b`` and their depth in
    it. Each camera is ``(K, P, k1, k2)``.
    """
    Ka, Pa, ka1, ka2 = cam_a
    Kb, Pb, kb1, kb2 = cam_b
    d = _nearest_depth(depth, xy)
    xw = _world_points(undistort_pixels(xy, Ka, ka1, k2=ka2), d, Ka, Pa)
    X = xw @ Pb[:, :3, :3].transpose(1, 2) + Pb[:, None, :3, 3]
    z = X[..., 2]
    ok = torch.isfinite(z) & (z.abs() > 1e-8)
    z = torch.where(ok, z, torch.full_like(z, float("nan")))
    uv = torch.stack(
        [
            Kb[:, 0, 0, None] * X[..., 0] / z + Kb[:, 0, 2, None],
            Kb[:, 1, 1, None] * X[..., 1] / z + Kb[:, 1, 2, None],
        ],
        dim=-1,
    )
    return _distort_pixels(uv, Kb, kb1, kb2), z


def _round_trip_camera(
    kpts0, src, dst, inputs, border, reprojection_error, rescale, cheirality, camera,
):  # fmt: skip
    """:func:`_round_trip_inliers` with each image's radial distortion and
    depth scale (``camera``, see :func:`filter_viewgraph_by_reprojection_batched`).

    The depth maps are in the captured (distorted) pixels, so each trip reads
    the depth where the grid point is, moves the pixel to its pinhole ray
    (:func:`undistort_pixels`), lifts, projects with the target's pinhole and
    distorts into the target's pixels. With ``k1 = k2 = 0`` and unit scales
    this is the pinhole test of the construction (same nearest-pixel reads).
    On CUDA float32 tensors the trips run as Triton kernels
    (``triton_dev.helpers.reprojection.round_trip``), the same values bit for
    bit; :func:`_round_trip_camera_torch` is their PyTorch chain.
    """
    if on_triton(kpts0, when=kpts0.dtype == torch.float32):
        from epo.triton_dev.helpers.reprojection.round_trip import (  # noqa: PLC0415
            round_trip_camera_triton,
        )

        return round_trip_camera_triton(
            kpts0, src, dst, inputs, border, reprojection_error, rescale,
            cheirality, camera,
        )  # fmt: skip
    return _round_trip_camera_torch(
        kpts0, src, dst, inputs, border, reprojection_error, rescale, cheirality,
        camera,
    )  # fmt: skip


def _round_trip_camera_torch(
    kpts0, src, dst, inputs, border, reprojection_error, rescale, cheirality, camera,
):  # fmt: skip
    """The PyTorch chain of :func:`_round_trip_camera`."""
    all_Ps, all_Ks, all_depths_stacked, all_shapes = inputs
    P0, P1 = all_Ps[src], all_Ps[dst]
    K0, K1 = all_Ks[src], all_Ks[dst]
    sc = camera["depth_scale"]
    depths_i = all_depths_stacked[src] * sc[src][:, None, None]
    depths_j = all_depths_stacked[dst] * sc[dst][:, None, None]
    shapes_i, shapes_j = all_shapes[src], all_shapes[dst]
    k1, k2 = camera["k1"], camera.get("k2")
    k1_i, k1_j = k1[src], k1[dst]
    k2_i, k2_j = (None, None) if k2 is None else (k2[src], k2[dst])
    cam_i, cam_j = (K0, P0, k1_i, k2_i), (K1, P1, k1_j, k2_j)

    kpts1, z_dst = _camera_trip(kpts0, depths_i, cam_i, cam_j)
    H_j, W_j = shapes_j[:, 0:1], shapes_j[:, 1:2]
    border_mask = (
        (kpts1[..., 0] > border) & (kpts1[..., 0] < W_j - border)
        & (kpts1[..., 1] > border) & (kpts1[..., 1] < H_j - border)
    )  # fmt: skip
    if rescale:  # as _pair_depth_scale: median of dst's depth over the lifted one
        d1 = _nearest_depth(depths_j, kpts1)
        ratio = torch.where(border_mask & (z_dst > 0), d1 / z_dst, torch.nan)
        scale = ratio.nanmedian(dim=1).values
        scale = torch.where(torch.isfinite(scale), scale, torch.ones_like(scale))
        depths_j = depths_j / scale[:, None, None]
    kpts0_back, z_src = _camera_trip(kpts1, depths_j, cam_j, cam_i)

    nan_mask = torch.isnan(kpts1).any(dim=-1) | torch.isnan(kpts0_back).any(dim=-1)
    reproj_mask = ((kpts0 - kpts0_back) ** 2).sum(dim=-1).sqrt() < reprojection_error
    src_mask = (kpts0[..., 0] < shapes_i[:, 1:2] - border) & (
        kpts0[..., 1] < shapes_i[:, 0:1] - border
    )
    valid = (~nan_mask) & reproj_mask & border_mask & src_mask
    if cheirality:
        valid = valid & (z_dst > 0) & (z_src > 0)
    return valid.sum(dim=1)


@torch.no_grad()
def pair_magnification(
    pairs, images, intrinsics, poses, device="cuda", sampling_factor=10,
    border=10, rel_tol=0.1, min_points=20, batch_size=256, signed=False,
    camera=None, return_both=False,
):  # fmt: skip
    """Scale ratio between the two views of each pair, ``max(m, 1 / m)``.

    ``m = (f_j / z_j) / (f_i / z_i)`` is the ratio of the two views' pixels
    per unit of surface at a point of ``i`` lifted with its depth; the
    pair's value is the median over the grid points of ``i`` that land in
    front of ``j``, inside it, and within ``rel_tol`` of ``j``'s own depth
    there (co-visible). A pair with fewer than ``min_points`` of them gets 1.

    Args:
        pairs: ``(name_i, name_j)`` pairs.
        images: Per-image dict (``depth``, ``image``, ``cam_id``) keyed by name.
        intrinsics: The ``CameraModule``.
        poses: The ``PoseModule``.
        device: Device of the batched tensors.
        sampling_factor: Grid step in pixels.
        border: Margin in pixels.
        rel_tol: Relative depth agreement of a co-visible point.
        min_points: Co-visible points a pair needs for a value.
        batch_size: Pairs per batch.
        signed: Return the median of ``m`` itself (``> 1``: ``j`` is the more
            magnified view) instead of ``max(m, 1 / m)``.
        camera: ``None`` (pinhole, raw depth) or per-image ``k1``, optional
            ``k2`` and ``depth_scale``, as in
            :func:`filter_viewgraph_by_reprojection_batched`: the depth maps
            are scaled, a grid point of ``i`` is undistorted before the lift
            and its projection distorted into ``j``'s pixels before the
            inside test and the depth read; ``m`` keeps the pinhole focals.
            Why: once a lens's depth scale has moved, the raw depths of two
            lenses disagree and every pair would read as unmeasured (1).
        return_both: When ``True``, return ``(unsigned, signed)`` medians in one pass.

    Returns:
        ``(len(pairs),)`` float64 tensor.
    """
    name_to_idx, Ps, Ks, D, shapes = _stack_pair_inputs(
        images, intrinsics, poses, device
    )
    Ps, Ks, D = Ps.double(), Ks.double(), D.double()
    grid = create_grid(D, sampling_factor=sampling_factor, border=border).to(device)
    grid = grid.double()
    if camera is not None:
        D = D * camera["depth_scale"].to(D)[:, None, None]
        k1 = camera["k1"].to(D)
        k2 = camera.get("k2")
        k2 = None if k2 is None else k2.to(D)
    H, W = D.shape[-2:]
    u = (grid[:, 0] + 0.5).floor().long().clamp(0, W - 1)
    v = (grid[:, 1] + 0.5).floor().long().clamp(0, H - 1)
    idx_i_all = torch.tensor([name_to_idx[p[0]] for p in pairs], device=device)
    idx_j_all = torch.tensor([name_to_idx[p[1]] for p in pairs], device=device)
    out = torch.ones(len(pairs), dtype=torch.float64, device=device)
    out_s = (
        torch.ones(len(pairs), dtype=torch.float64, device=device)
        if return_both
        else None
    )
    for s in range(0, len(pairs), batch_size):
        i, j = idx_i_all[s : s + batch_size], idx_j_all[s : s + batch_size]
        Ki, Kj = Ks[i], Ks[j]
        zi = D[i][:, v, u]  # (B, n)
        gx, gy = grid[None, :, 0], grid[None, :, 1]
        if camera is not None:  # the depth is read where the grid point is
            g = grid[None].expand(len(i), -1, -1)
            g = undistort_pixels(g, Ki, k1[i], k2=None if k2 is None else k2[i])
            gx, gy = g[..., 0], g[..., 1]
        x = torch.stack(
            [
                zi * (gx - Ki[:, 0, 2, None]) / Ki[:, 0, 0, None],
                zi * (gy - Ki[:, 1, 2, None]) / Ki[:, 1, 1, None],
                zi,
            ],
            dim=-1,
        )
        xw = (x - Ps[i][:, None, :3, 3]) @ Ps[i][:, :3, :3]  # R^T (x - t), row form
        xj = xw @ Ps[j][:, :3, :3].transpose(1, 2) + Ps[j][:, None, :3, 3]
        zj = xj[..., 2]
        uj = Kj[:, 0, 0, None] * xj[..., 0] / zj + Kj[:, 0, 2, None]
        vj = Kj[:, 1, 1, None] * xj[..., 1] / zj + Kj[:, 1, 2, None]
        if camera is not None:
            uv = torch.stack([uj, vj], dim=-1)
            uv = _distort_pixels(uv, Kj, k1[j], None if k2 is None else k2[j])
            uj, vj = uv[..., 0], uv[..., 1]
        hj, wj = shapes[j][:, 0, None], shapes[j][:, 1, None]
        inside = (zi > 0) & (zj > 0) & (uj >= 0) & (uj <= wj - 1)
        inside &= (vj >= 0) & (vj <= hj - 1)
        b = torch.arange(len(j), device=device)[:, None]
        uu = uj.nan_to_num(0.0).round().long().clamp(0, W - 1)
        vv = vj.nan_to_num(0.0).round().long().clamp(0, H - 1)
        dj = D[j][b, vv, uu]
        ok = inside & ((dj - zj).abs() < rel_tol * zj)  # NaN depth fails
        m = (Kj[:, 0, 0, None] / zj) / (Ki[:, 0, 0, None] / zi)
        enough = ok.sum(1) >= min_points
        if return_both:
            med_s = torch.nanmedian(torch.where(ok, m, torch.nan), dim=1).values
            mu = torch.maximum(m, 1.0 / m)
            med_u = torch.nanmedian(torch.where(ok, mu, torch.nan), dim=1).values
            ones = torch.ones_like(med_u)
            out[s : s + batch_size] = torch.where(enough, med_u, ones)
            out_s[s : s + batch_size] = torch.where(enough, med_s, ones)
        else:
            if not signed:
                m = torch.maximum(m, 1.0 / m)
            med = torch.nanmedian(torch.where(ok, m, torch.nan), dim=1).values
            out[s : s + batch_size] = torch.where(enough, med, torch.ones_like(med))
    return (out, out_s) if return_both else out


def limit_cross_camera_magnification(
    viewgraph, images, intrinsics, poses, max_ratio, device="cuda", **kwargs
):
    """``viewgraph`` without the pairs of two different cameras whose views
    differ by more than ``max_ratio`` in scale (:func:`pair_magnification`).

    Why: edges come from one Canny scale, so across more than about an
    octave of scale they stop corresponding, and between two lenses the
    mismatch is systematic: every pair of a tele and a wide lens differs
    alike and drags the whole lens group (TerraSky3D munich_marienplatz:
    +4.8 / +13.0 AUC@5 / @1 without its 3-5.6x tele-wide pairs, VGGT-Omega).
    Pairs of one camera are left alone: their scale differences come from
    distance and are scattered over the scene; dropping them costs (ETH3D
    courtyard, ScanNet++). With one camera nothing is computed. ``kwargs``
    go to :func:`pair_magnification`.
    """
    cross = [p for p in viewgraph if images[p[0]]["cam_id"] != images[p[1]]["cam_id"]]
    if not cross:
        return viewgraph
    ratio = pair_magnification(
        cross, images, intrinsics, poses, device=device, **kwargs
    )
    drop = {p for p, r in zip(cross, ratio.tolist(), strict=False) if r > max_ratio}
    return [p for p in viewgraph if p not in drop]


def bridge_components(viewgraph, counts, names, k=5, min_count=50, k_single=5):
    """``viewgraph`` plus pairs that join its connected components.

    The filter's rejected pairs that still have ``min_count`` round-trip
    inliers are grouped by the two components they join. The components are
    then joined like Kruskal's maximum spanning tree, strongest link first,
    and every join brings the ``k`` best pairs between its two groups, so a
    group never hangs on a single pair. Groups with no such pair stay apart.

    A join whose smaller side is a single image takes ``min(k, k_single)``
    pairs: one camera is fixed by a few links, while two groups need more of
    them to pin their relative pose and scale. Why: ETH3D lounge's two
    opposite-facing groups of 5 have 7 candidates and need them all
    (``k=10``: 43-74 -> 78-87 AUC@1 over 6 re-framings); on bridge the same
    ``k=10`` added 10 pairs to lone cameras (1215, 1217) already holding 5,
    8 of them not co-visible at GT, for -4 expected AUC@1 (12 re-framings).

    Args:
        viewgraph: kept pairs ``(name_i, name_j)``.
        counts: round-trip inliers of every tested pair (the filter's
            ``valid_points_per_pair``).
        names: every image name.
        k: pairs added per join of two groups.
        min_count: inliers a bridging pair needs.
        k_single: cap on the pairs of a join whose smaller side is one image.

    Returns:
        The kept pairs followed by the bridging pairs.
    """
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in viewgraph:
        parent[find(i)] = find(j)
    comp = {n: find(n) for n in names}
    size = {}
    for c in comp.values():
        size[c] = size.get(c, 0) + 1
    kept = set(viewgraph)
    links = {}
    cands = sorted(
        (p for p, c in counts.items() if p not in kept and c >= min_count),
        key=lambda p: (-counts[p], p),
    )
    for i, j in cands:
        if comp[i] != comp[j]:
            links.setdefault(tuple(sorted((comp[i], comp[j]))), []).append((i, j))
    added = []
    for a, b in sorted(links, key=lambda ab: (-counts[links[ab][0]], ab)):
        if find(a) != find(b):
            parent[find(a)] = find(b)
            kk = min(k, k_single) if min(size[a], size[b]) == 1 else k
            added += links[(a, b)][:kk]
    return list(viewgraph) + added


def component_sizes(pairs):
    """``name -> size`` of its connected component in the graph of ``pairs``."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        parent[find(i)] = find(j)
    size = {}
    for n in list(parent):
        size[find(n)] = size.get(find(n), 0) + 1
    return {n: size[find(n)] for n in parent}


def top_up_low_degree(viewgraph, counts, min_degree=10, min_count=300, full_count=750):
    """Down-weighted pairs for the images with fewer than ``min_degree`` pairs.

    The filter keeps a pair from ``full_count`` round-trip inliers on. Its
    rejected pairs with at least ``min_count`` are candidates, strongest
    first: one is added while either of its images has fewer than
    ``min_degree`` pairs (an added pair counts for both). Images that already
    have ``min_degree`` pairs get no candidate of their own, so a viewgraph
    whose images all reach it is returned unchanged. An added pair with ``n``
    inliers weighs ``smoothstep((n - min_count) / (full_count - min_count))``:
    1 at ``full_count`` and 0 at ``min_count``, both with zero slope, so a
    pair's weight changes smoothly as its count crosses either threshold.
    Pairs that would only form a component of fewer than 3 images are
    dropped, as EPO drops such components.

    Args:
        viewgraph: kept pairs ``(name_i, name_j)``.
        counts: round-trip inliers of the candidate pairs (the filter's
            ``valid_points_per_pair``, already screened by any other gate).
        min_degree: pairs an image should have.
        min_count: inliers a candidate needs.
        full_count: the filter's ``min_points``.

    Returns:
        A list of ``((name_i, name_j), weight)``.
    """
    kept = {tuple(sorted(p)) for p in viewgraph}
    deg = {}
    for i, j in kept:
        deg[i], deg[j] = deg.get(i, 0) + 1, deg.get(j, 0) + 1
    cands = sorted(
        (
            (tuple(sorted(p)), c) for p, c in counts.items()
            if min_count <= c < full_count and tuple(sorted(p)) not in kept
        ),
        key=lambda pc: (-pc[1], pc[0]),
    )  # fmt: skip
    added = []
    for (i, j), c in cands:
        if deg.get(i, 0) < min_degree or deg.get(j, 0) < min_degree:
            added.append(((i, j), c))
            deg[i], deg[j] = deg.get(i, 0) + 1, deg.get(j, 0) + 1
    if not added:
        return []
    # Components of the kept + added pairs; keep the added pairs of those
    # with at least 3 images.
    size = component_sizes(list(kept) + [p for p, _ in added])
    out = []
    for (i, j), c in added:
        if size[i] >= 3:
            # smoothstep, the cubic Hermite step of GLSL's smoothstep()
            s = (c - min_count) / (full_count - min_count)
            out.append(((i, j), s * s * (3 - 2 * s)))
    return out


def _batch_pair_counts(
    idx_i, idx_j, grid, trip, two_way, scale_tolerant, cross_sub=None, same_sub=None
):
    """Round-trip inlier counts for one batch of pairs under ``two_way``."""

    def run(ii, jj, rescale):
        return trip.func(
            grid.expand(len(ii), -1, -1), ii, jj, rescale=rescale, **trip.keywords
        )

    if two_way == "all":
        return torch.maximum(
            trip(idx_i, idx_j, rescale=scale_tolerant),
            trip(idx_j, idx_i, rescale=scale_tolerant),
        )
    if two_way == "symmetric":
        if cross_sub is None or not cross_sub.numel():
            return torch.maximum(trip(idx_i, idx_j), trip(idx_j, idx_i))
        if not same_sub.numel():
            return torch.maximum(
                trip(idx_i, idx_j, rescale=True), trip(idx_j, idx_i, rescale=True)
            )
        num_valid = torch.empty(len(idx_i), device=idx_i.device, dtype=torch.long)
        for part, rs in ((same_sub, False), (cross_sub, True)):
            ii, jj = idx_i[part], idx_j[part]
            num_valid[part] = torch.maximum(run(ii, jj, rs), run(jj, ii, rs))
        return num_valid
    num_valid = trip(idx_i, idx_j)
    # With "cross", extra trips run on cross-camera pairs only.
    if two_way == "cross" and cross_sub is not None and cross_sub.numel():
        ii, jj = idx_i[cross_sub], idx_j[cross_sub]
        fwd = run(ii, jj, True) if scale_tolerant else num_valid[cross_sub]
        num_valid[cross_sub] = torch.maximum(fwd, run(jj, ii, scale_tolerant))
    return num_valid


@torch.no_grad()
def filter_viewgraph_by_reprojection_batched(
    viewgraph: list[tuple[str, str]],
    images: dict,
    intrinsics,  # CameraModule
    poses,  # PoseModule
    min_points: int = 100,
    border: int = 10,
    sampling_factor: int = 5,
    reprojection_error: float = 5.0,
    device: str = "cuda",
    batch_size: int = 512,
    verbose: bool = False,
    two_way: str | None = None,
    scale_tolerant: bool = False,
    cheirality: bool = False,
    camera: dict | None = None,
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], int]]:
    """Batched version of filter_viewgraph_by_reprojection.
    Processes multiple pairs in parallel for better GPU utilization.

    A pair ``(i, j)`` is kept when at least ``min_points`` grid points of
    ``i`` survive the round trip ``i -> j -> i`` (:func:`_round_trip_inliers`).

    Args:
        viewgraph: Candidate pairs ``(name_i, name_j)``.
        images: Per-image dict (``depth``, ``cam_id``, ...) keyed by name.
        intrinsics: The ``CameraModule``.
        poses: The ``PoseModule``.
        min_points: Round-trip inliers a pair needs to be kept.
        border: Margin in pixels; grid points nearer an image edge are dropped.
        sampling_factor: Grid step in pixels.
        reprojection_error: Round-trip tolerance in pixels.
        device: Device of the batched tensors.
        batch_size: Pairs per batch.
        verbose: Unused; kept for API compatibility.
        two_way: ``None`` tests only the trip from the pair's first image.
            ``"cross"`` also tests ``j -> i -> j`` on pairs whose images use
            different cameras and keeps the better count; ``"all"`` does so
            on every pair; ``"symmetric"`` tests both directions on every pair
            and keeps the better count, rescaling depth under
            ``scale_tolerant`` on cross-camera pairs only. With one camera,
            ``"cross"`` changes nothing.
        scale_tolerant: on the pairs ``two_way`` covers (cross-camera pairs
            only under ``"cross"`` and ``"symmetric"``; every pair under
            ``"all"``), rescale the return trip's depth to the forward trip's
            (``_pair_depth_scale``), so lenses whose 3DFM depths differ in
            scale still pair.
        cheirality: count a point only if it is in front of the target
            camera on the forward trip and of the source camera on the
            return trip (:func:`_round_trip_inliers`).
        camera: ``None`` (pinhole, raw depth: the construction's test) or
            per-image ``(N,)`` tensors in ``sorted(images)`` order: ``k1``,
            optional ``k2`` (COLMAP RADIAL) and ``depth_scale`` (multiplies
            each depth map). Used by EPO-LM's pair re-test once LM has fitted
            distortion or moved the depth scale (:func:`_round_trip_camera`).

    Note: This assumes all images have the same resolution for batching.
    """
    if two_way not in (None, "cross", "all", "symmetric"):
        raise ValueError(
            f"two_way must be None, 'cross', 'all' or 'symmetric', got {two_way!r}"
        )
    name_to_idx, all_Ps, all_Ks, all_depths_stacked, all_shapes = _stack_pair_inputs(
        images, intrinsics, poses, device
    )
    inputs = (all_Ps, all_Ks, all_depths_stacked, all_shapes)
    cam_index = {
        c: k for k, c in enumerate(sorted({v["cam_id"] for v in images.values()}))
    }
    cams = torch.tensor(
        [cam_index[images[n]["cam_id"]] for n in sorted(images)], device=device
    )
    # Sort pairs by (idx_i, idx_j) so consecutive pairs share their source
    # image. The Triton kernel grid is (n_tiles, B=pair_idx), with pid_b on
    # the slow-varying axis — consecutive program blocks now reuse the same
    # depthmap0/K0/P0 in L2 (keeps per-sample registers low).
    # +5-7% on the EPO inner-loop kernels). For exhaustive matchers
    # combinations() already returns this order, so the sort is a no-op
    # there; for sequential / pre-loaded viewgraphs it's a real reorder.
    viewgraph = sorted(viewgraph, key=lambda p: (name_to_idx[p[0]], name_to_idx[p[1]]))

    # Pair-index tensors for the entire viewgraph (no Python comprehension
    # in the per-batch loop).
    idx_i_all = torch.tensor(
        [name_to_idx[p[0]] for p in viewgraph], device=device, dtype=torch.long
    )
    idx_j_all = torch.tensor(
        [name_to_idx[p[1]] for p in viewgraph], device=device, dtype=torch.long
    )

    # Sample the grid over the stacked (padded) depth canvas rather than the
    # first image's shape: on mixed-aspect scenes a grid sized on image 0
    # under-covers larger / rotated images and biases their pair counts low.
    # Points in another image's NaN pad, or within `border` of its own real
    # edge, are dropped per row below.
    grid = create_grid(
        all_depths_stacked, sampling_factor=sampling_factor, border=border
    ).to(device)[None]

    num_pairs = len(viewgraph)
    # Per-batch indices when cross-camera pairs follow a different rule.
    cross = same = None
    if len(cam_index) > 1 and (
        two_way == "cross" or (two_way == "symmetric" and scale_tolerant)
    ):
        diff = (cams[idx_i_all] != cams[idx_j_all]).cpu()
        if bool(diff.any()):
            cross = [
                torch.nonzero(diff[b : b + batch_size])[:, 0].to(device)
                for b in range(0, num_pairs, batch_size)
            ]
            if two_way == "symmetric":
                same = [
                    torch.nonzero(~diff[b : b + batch_size])[:, 0].to(device)
                    for b in range(0, num_pairs, batch_size)
                ]
    # On-device num_valid accumulator → single bulk .cpu() at end instead of
    # one .item() (CUDA sync) per pair.
    num_valid_all = torch.empty(num_pairs, device=device, dtype=torch.long)

    for batch_start in range(0, num_pairs, batch_size):
        batch_end = min(batch_start + batch_size, num_pairs)
        idx_i = idx_i_all[batch_start:batch_end]
        idx_j = idx_j_all[batch_start:batch_end]
        kpts0 = grid.expand(batch_end - batch_start, -1, -1)  # (B, N, 2)
        trip = functools.partial(
            _round_trip_inliers, kpts0, inputs=inputs, border=border,
            reprojection_error=reprojection_error, cheirality=cheirality,
            camera=camera,
        )  # fmt: skip
        bi = batch_start // batch_size
        num_valid_all[batch_start:batch_end] = _batch_pair_counts(
            idx_i, idx_j, grid, trip, two_way, scale_tolerant,
            None if cross is None else cross[bi],
            None if same is None else same[bi],
        )  # fmt: skip

    num_valid_cpu = num_valid_all.cpu().tolist()
    filtered_viewgraph = [
        viewgraph[k] for k in range(num_pairs) if num_valid_cpu[k] >= min_points
    ]
    valid_points_per_pair = {viewgraph[k]: num_valid_cpu[k] for k in range(num_pairs)}
    if verbose:
        logger.info(
            f"Filtered viewgraph: {len(filtered_viewgraph):,}/{len(viewgraph):,} pairs retained"
        )
    return filtered_viewgraph, valid_points_per_pair


@torch.no_grad()
def filter_pairs_by_forward_projection(
    pairs: list[tuple[str, str]],
    images: dict,
    intrinsics,  # CameraModule
    poses,  # PoseModule
    points_xy: Tensor,
    points_mask: Tensor,
    min_points: int = 750,
    min_frac: float = 0.0,
    max_view_angle: float | None = None,
    max_baseline_ratio: float | None = None,
    border: int = 10,
    dt_fields: Tensor | None = None,
    dt_max: float | None = None,
    device: str = "cuda",
    batch_size: int = 256,
    verbose: bool = False,
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], int]]:
    """Keep ``(source, target)`` pairs whose source points land in the target.

    One-way counterpart of :func:`filter_viewgraph_by_reprojection_batched`,
    for a target that has no depth of its own: the source's points are lifted
    to 3D with the source's depth and projected into the target, and the pair
    survives when at least ``min_points`` of them fall inside the target
    frame. The test is therefore directed -- the source must be an image
    whose depth is trusted.

    Dropping the cycle check costs the protection it gave for free, so the
    chain is spelled out here instead of calling :func:`reproject_2D_2D`:
    a point *behind* the target camera still divides by its negative z and
    lands on a perfectly plausible pixel, which would let every pair pass.
    The depth in the target frame is kept and required to be positive.

    Args:
        pairs: candidate ``(source_name, target_name)`` pairs.
        images: EPO's per-image dict (needs ``depth``, ``image``, ``cam_id``).
        intrinsics: ``CameraModule``.
        poses: ``PoseModule``.
        points_xy: ``(N_img, P, 2)`` source points per image, in
            ``sorted(images)`` order (EPO's padded edge pixels).
        points_mask: ``(N_img, P)`` which of those points are real, not pad.
        min_points: how many must land in the target to keep the pair.
        min_frac: the same test as a fraction of the source's real points,
            which transfers across scenes where an absolute count does not.
        max_view_angle: maximum angle between the two optical axes, degrees.
        max_baseline_ratio: maximum distance between the camera centres, in
            units of the source's median depth. Together with the angle this
            is the part of the two-way filter's decision that survives
            without the target's depth (see the module note).
        border: margin of the target frame a point must stay inside of.
        dt_fields: ``(N_img, 1, H, W)`` distance transforms of the targets'
            edges. With ``dt_max``, a point only counts when it lands within
            ``dt_max`` px of an edge of the target, which tests whether the
            two images agree rather than merely overlap. The target's DT
            needs only its RGB frame, no depth.
        dt_max: distance-to-edge a projected point must be under, in target
            pixels. ``None`` counts every point inside the frame.
        device: device of the stacked tensors.
        batch_size: pairs per projection batch.
        verbose: log how many pairs were retained.

    Returns:
        The surviving pairs and the valid-point count of every candidate.
    """
    name_to_idx, all_Ps, all_Ks, all_depths_stacked, all_shapes = _stack_pair_inputs(
        images, intrinsics, poses, device
    )
    # Same source-major ordering as the two-way filter: consecutive pairs
    # reuse one source's depth map / K / P.
    pairs = sorted(pairs, key=lambda p: (name_to_idx[p[0]], name_to_idx[p[1]]))

    idx_i_all = torch.tensor(
        [name_to_idx[p[0]] for p in pairs], device=device, dtype=torch.long
    )
    idx_j_all = torch.tensor(
        [name_to_idx[p[1]] for p in pairs], device=device, dtype=torch.long
    )

    num_pairs = len(pairs)
    num_valid_all = torch.empty(num_pairs, device=device, dtype=torch.long)
    geom_ok_all = torch.ones(num_pairs, device=device, dtype=torch.bool)
    frac_all = torch.zeros(num_pairs, device=device)

    # Camera centres, optical axes and per-image median depth: the geometry
    # gates need no target depth.
    centres = -torch.einsum(
        "bij,bj->bi", all_Ps[:, :3, :3].transpose(1, 2), all_Ps[:, :3, 3]
    )
    axes = all_Ps[:, 2, :3]
    med_depth = torch.stack(
        [torch.nanmedian(d[d > 0]) if (d > 0).any() else d.new_tensor(1.0)
         for d in all_depths_stacked]
    )  # fmt: skip

    for batch_start in range(0, num_pairs, batch_size):
        batch_end = min(batch_start + batch_size, num_pairs)
        idx_i = idx_i_all[batch_start:batch_end]
        idx_j = idx_j_all[batch_start:batch_end]

        kpts0 = points_xy[idx_i]  # (B, P, 2)
        real0 = points_mask[idx_i].bool()  # (B, P)
        K0 = all_Ks[idx_i]

        # Lift with the source's depth (NaN where it is invalid), move to the
        # target camera, keep its z, then project.
        depths0, _ = grid_sample_nan(kpts0, all_depths_stacked[idx_i])
        xyz0 = unproject_to_3D(kpts0, invert_K(K0.float()).to(K0.dtype), depths0)
        xyz1 = change_reference_3D_points(xyz0, all_Ps[idx_i], all_Ps[idx_j])
        kpts1 = project_to_2D(xyz1, all_Ks[idx_j])

        shapes_j = all_shapes[idx_j]
        H_j, W_j = shapes_j[:, 0:1], shapes_j[:, 1:2]
        inside = (
            (kpts1[..., 0] > border)
            & (kpts1[..., 0] < W_j - border)
            & (kpts1[..., 1] > border)
            & (kpts1[..., 1] < H_j - border)
        )
        in_front = xyz1[..., 2] > 0
        valid = real0 & in_front & inside & ~torch.isnan(kpts1).any(dim=-1)
        geom = torch.ones(len(idx_i), device=device, dtype=torch.bool)
        if max_view_angle is not None:
            cos = (axes[idx_i] * axes[idx_j]).sum(-1).clamp(-1, 1)
            geom &= cos >= math.cos(math.radians(max_view_angle))
        if max_baseline_ratio is not None:
            base = (centres[idx_i] - centres[idx_j]).norm(dim=-1) / med_depth[idx_i]
            geom &= base <= max_baseline_ratio
        geom_ok_all[batch_start:batch_end] = geom
        if dt_max is not None:
            # Distance to the nearest target edge at the projected pixel:
            # the residual the localization itself minimizes.
            dt, _ = grid_sample_nan(kpts1.nan_to_num(), dt_fields[idx_j, 0])
            valid = valid & (dt <= dt_max)
        n_valid = valid.sum(dim=1)
        num_valid_all[batch_start:batch_end] = n_valid
        frac_all[batch_start:batch_end] = n_valid / real0.sum(dim=1).clamp(min=1)

    num_valid_cpu = num_valid_all.cpu().tolist()
    ok_cpu = (
        (num_valid_all >= min_points) & (frac_all >= min_frac) & geom_ok_all
    ).cpu().tolist()  # fmt: skip
    kept = [pairs[k] for k in range(num_pairs) if ok_cpu[k]]
    valid_points_per_pair = {pairs[k]: num_valid_cpu[k] for k in range(num_pairs)}
    if verbose:
        logger.info(
            f"Forward-projection filter: {len(kept):,}/{num_pairs:,} pairs retained"
        )
    return kept, valid_points_per_pair


# Compile-friendly geometric primitives used in the EPO inner loop.
# Keep argument and return shapes uniform so torch.compile can fuse the hot path.


def to_homogeneous(xy: Tensor) -> Tensor:
    """Converts 2D points to homogeneous coordinates."""
    batch_shape = xy.shape[:-1]
    ones = torch.ones(*batch_shape, 1, dtype=xy.dtype, device=xy.device)
    return torch.cat((xy, ones), dim=-1)


def unproject_to_virtual_plane(
    xy: Tensor,
    K_inv: Tensor,
) -> Tensor:
    """Unproject points to the camera virtual plane at depth 1
    Args:
        xy: xy points in img0 (with convention top-left pixel coordinate (0.5, 0.5)
            B,n,2
        K: intrinsics of the camera
            B,3,3
    Returns:
        xyz: 3D points laying on the virtual plane
            B,n,3
    """
    xy_hom = to_homogeneous(xy)  # B,n,3
    xyz = K_inv @ (xy_hom.permute(0, 2, 1))
    return xyz.permute(0, 2, 1)


def unproject_to_3D(xy: Tensor, K_inv: Tensor, depths: Tensor) -> Tensor:
    """Unproject points to 3D in the camera ref system
    Args:
        xy: xy points in img0 (with convention top-left pixel coordinate (0.5, 0.5)
            B,n,2
        K: intrinsics of the camera
            B,3,3
        depths: the points depth
            B,n
    Returns:
        xyz: unprojected 3D points in the camera reference system
            B,n,3
    """
    # commented to make torch.compile happy
    # assert xy.shape[0] == K.shape[0] and xy.shape[0] == depths.shape[0]
    # assert (
    #     xy.shape[1] == depths.shape[1]
    # ), f"Expected xy and depths to have the same number of points, got {xy.shape[1]} and {depths.shape[1]}"
    # assert xy.shape[2] == 2

    xyz = unproject_to_virtual_plane(xy, K_inv)  # B,n,3
    depths = depths.unsqueeze(-1)  # B,n,1
    xyz_scaled = xyz * depths  # B,n,3

    return xyz_scaled


def invert_K(K: Tensor) -> Tensor:
    """Closed-form inversion of batched 3x3 intrinsic matrices.
    K is expected to have shape (B, 3, 3).
    """
    K_inv = torch.zeros_like(K)

    fx = K[:, 0, 0]
    fy = K[:, 1, 1]
    cx = K[:, 0, 2]
    cy = K[:, 1, 2]

    K_inv[:, 0, 0] = 1.0 / fx
    K_inv[:, 1, 1] = 1.0 / fy
    K_inv[:, 0, 2] = -cx / fx
    K_inv[:, 1, 2] = -cy / fy
    K_inv[:, 2, 2] = 1.0

    return K_inv


def invert_P(P: Tensor, return_Rt=False) -> Tensor:
    """Invert the extrinsics P matrix in a more stable way
    Args:
        P: input extrinsics P matrix
            Bx4x4
    Return:
        P_inv: the inverse of the P matrix
            Bx4x4
    """
    if return_Rt:
        # Extract R and t directly from the 3x4 or 4x4 P0 matrix
        R = P[:, :3, :3]
        t = P[:, :3, 3:]

        # Mathematical inverse of SE(3) is just R^T and -R^T @ t
        R_inv = R.transpose(-2, -1)
        t_inv = -R_inv @ t
        return R_inv, t_inv

    B = P.shape[0]
    R = P[:, 0:3, 0:3]
    t = P[:, 0:3, 3:4]
    # 3x4
    P_inv = torch.cat((R.permute(0, 2, 1), -R.permute(0, 2, 1) @ t), dim=2)

    # Ensure device matches P
    template = torch.tensor([[[0, 0, 0, 1]]], device=P.device, dtype=P.dtype)
    # Expand
    bottom_row = template.expand(B, 1, 4)

    # 4x4
    P_inv = torch.cat((P_inv, bottom_row), dim=1)
    return P_inv


def undistort_pixels(
    xy: Tensor, K: Tensor, k1: Tensor, iters: int = 4, k2: Tensor | None = None
) -> Tensor:
    """Pixels of a SIMPLE_RADIAL (or RADIAL) camera -> pinhole pixels of the same rays.

    The camera maps a normalised ray ``x_u`` to ``x_d = x_u (1 + k1 r_u^2)``.
    Its scale ``s = 1 + k1 r_u^2`` solves ``s^3 - s^2 - k1 r_d^2 = 0`` (``r_u
    = r_d / s``); Newton from ``1 + k1 r_d^2`` converges quadratically (same
    solver as EPO-LM's ``_undistort``). ``k1 r_d^2`` is floored at -0.14, just
    above the -4/27 where the root on the branch through ``s = 1`` vanishes,
    so the step stays finite for any ``k1``. Differentiable w.r.t. ``K`` and
    ``k1`` (autograd through the fixed Newton iterations).

    Args:
        xy: ``(B, N, 2)`` pixel coordinates.
        K: ``(B, 3, 3)`` pinhole part of the camera.
        k1: ``(B,)`` radial distortion.
        iters: Newton steps.
        k2: ``(B,)`` second radial term (COLMAP's RADIAL, ``x_d = x_u (1 +
            k1 r_u^2 + k2 r_u^4)``); inverted with EPO-LM's two-term solver
            (``lm_helpers.residuals._undistort``). Not differentiable through
            the convergence test.

    Returns:
        ``(B, N, 2)`` pixels the same rays hit in the pinhole camera ``K``.
    """
    fx, fy = K[:, 0, 0, None], K[:, 1, 1, None]
    cx, cy = K[:, 0, 2, None], K[:, 1, 2, None]
    xd = (xy[..., 0] - cx) / fx
    yd = (xy[..., 1] - cy) / fy
    if k2 is not None:
        from epo.lm_helpers.residuals import _undistort  # noqa: PLC0415

        xu, yu = _undistort(xd, yd, k1[:, None], k2=k2[:, None])
        return torch.stack([cx + fx * xu, cy + fy * yu], dim=-1)
    c = (k1[:, None] * (xd * xd + yd * yd)).clamp(min=-0.14)
    s = 1 + c
    for _ in range(iters):
        s = s - (s * s * s - s * s - c) / (3 * s * s - 2 * s)
    return torch.stack([cx + fx * (xd / s), cy + fy * (yd / s)], dim=-1)


def unproject_2D_to_world(
    xy0: Tensor,
    K0: Tensor,
    depth0: Tensor,
    P0: Tensor,
    backend: str = "torch",
    k1: Tensor | None = None,
) -> Tensor:
    """Unproject points to world coordinates
    Args:
        xy: xy points in img0 (with convention top-left pixel coordinate (0.5, 0.5)
            B,n,2
        K: intrinsics of the camera
            B,3,3
        depths: the points depth
            B,n
        P: camera extrinsics matrix
            B,4,4
        backend: ``"torch"`` (default) uses the closed-form PyTorch chain
            ``invert_K → unproject_to_3D → R_inv @ xyz_cam + t_inv``.
            ``"triton"`` swaps in a fused CUDA kernel with an analytical
            backward (numerically equivalent up to fp32 noise; requires
            CUDA tensors).
        k1: optional ``(B,)`` radial distortion (SIMPLE_RADIAL): the pixels
            are first undistorted (:func:`undistort_pixels`; the Triton
            kernel runs the same solver in-kernel).

    Returns:
        xyz_world: unprojected 3D points in the world reference system
            B,n,3
    """
    if on_triton(xy0, when=backend == "triton"):
        # Local import so CPU-only setups don't need triton installed.
        from epo.triton_dev.helpers.reprojection.unproject import (
            unproject_2D_to_world_triton,
        )

        return unproject_2D_to_world_triton(xy0, K0, depth0, P0, k1=k1)

    if backend not in ("torch", "triton"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'torch' or 'triton'")
    if k1 is not None:
        xy0 = undistort_pixels(xy0, K0, k1)

    # invert K and P
    K0_inv = invert_K(K0)
    R_inv, t_inv = invert_P(P0, return_Rt=True)

    # 2D -> 3D camera
    xyz_camera = unproject_to_3D(xy0, K0_inv, depth0)  # B,n,3

    # 3D camera -> world
    xyz_world = (R_inv @ xyz_camera.permute(0, 2, 1) + t_inv).permute(0, 2, 1)  # B,n,3

    return xyz_world


#### From homogeneous coordinates to 2D


def from_homogeneous(points: Tensor) -> Tensor:
    """Converts homogeneous coordinates to 2D points."""
    eps = 1e-10
    z_vec = points[..., -1:]
    # set the results of division by zero/near-zero to 1.0
    # follow the convention of opencv:
    # https://github.com/opencv/opencv/pull/14411/files
    mask = torch.abs(z_vec) > eps
    scale = torch.where(mask, 1.0 / (z_vec + eps), torch.ones_like(z_vec))
    output = scale * points[..., :-1]
    return output


def filter_outside_safe(
    xy: Tensor, shape: Tensor | tuple[int, int], border: int = 0
) -> tuple[Tensor, Tensor]:
    """Identifies points outside the image.

    Returns:
        xy_safe: Points with outside values replaced by 0.0 (safe for graph execution)
        outside_mask: Boolean mask where True indicates the point was outside.
    """
    # Handle both single shape [H, W] and batched shapes [B, 2]
    if isinstance(shape, tuple) or (shape).ndim == 1:
        H, W = shape[0], shape[1]
    else:
        # shape is (B, 2). We need (B, 1) for broadcasting against (B, n)
        H = shape[..., 0:1]
        W = shape[..., 1:2]

    outside_mask = (
        (xy[..., 0] < border)
        | (xy[..., 0] >= W - border)
        | (xy[..., 1] < border)
        | (xy[..., 1] >= H - border)
    )

    # Replace outside points with 0.0 (valid coordinate, but masked later)
    # This prevents NaNs from propagating through the graph. The scalar
    # overload avoids building a 0-d CUDA tensor (H2D copy) per call.
    xy_safe = torch.where(outside_mask[..., None], 0.0, xy)

    return xy_safe, outside_mask


def project_to_2D(
    xyz: Tensor,
    K: Tensor,
    img_shape: Tensor | tuple[int, int] | None = None,
    border: int = 0,
) -> Tensor | tuple[Tensor, Tensor]:
    """Project 3D points to 2D using the provided intrinsics matrix K."""
    original_dtype = xyz.dtype
    # B,3,3 * B,3,n =  B,3,n  -> B,n,3 after permutation
    xy_proj_hom = (K @ xyz.permute(0, 2, 1)).permute(0, 2, 1)
    xy_proj = from_homogeneous(xy_proj_hom).to(original_dtype)  # B,n,2

    if img_shape is None:
        assert border == 0, "border must be 0 if img_shape is not provided"
        return xy_proj

    # Use safe filtering: sets outside points to 0.0, returns mask
    xy_proj, outside_mask = filter_outside_safe(xy_proj, img_shape, border)

    return xy_proj, outside_mask


def project_world_to_2D(
    xyz_world: Tensor,
    P1: Tensor,
    K1: Tensor,
    img1_shape: Tensor,
    border: int = 0,
    k1: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Project world-frame 3D points into pixel coordinates of the target view.

    Args:
        xyz_world: ``(B, N, 3)`` 3D points in world coordinates.
        P1: ``(B, 4, 4)`` world-to-camera extrinsics of the target view.
        K1: ``(B, 3, 3)`` intrinsics of the target view.
        img1_shape: ``(2,)`` ``(H, W)`` of the target image.
        border: Pixels excluded around the image boundary.
        k1: optional ``(B,)`` radial distortion of the target camera
            (SIMPLE_RADIAL): ``uv = c + f (x, y) (1 + k1 r^2)`` on the
            normalised point; points off the distortion's monotonic branch
            (``1 + 3 k1 r^2 <= 0``) are invalid, as in the Triton kernel.

    Returns:
        ``(uv, invalid_mask)`` where ``uv`` is ``(B, N, 2)`` (with values
        zeroed for invalid points) and ``invalid_mask`` is the boolean mask
        of points that fall outside the image, sit behind the camera
        (``zc <= 0``), or project to non-finite coordinates.
    """
    # Extract R, t
    R1 = P1[:, :3, :3]
    t1 = P1[:, :3, 3:].transpose(-2, -1)  # B, 1, 3

    # World -> Camera
    # Formula: Camera = R * World + t
    # Shape optimized: (World @ R^T) + t
    xyz_camera1 = xyz_world @ R1.transpose(-2, -1) + t1

    if k1 is None:
        xy_proj, outside_mask = project_to_2D(xyz_camera1, K1, img1_shape, border)
        off_branch = torch.zeros_like(outside_mask)
    else:
        # A zero depth would give 0 / 0 = NaN gradients through the masked
        # branch; such points are invalid anyway (zc <= 0 below).
        zc = xyz_camera1[..., 2:3]
        zc = torch.where(zc.abs() > 1e-10, zc, 1.0)
        xn = xyz_camera1[..., :2] / zc
        r2 = (xn * xn).sum(dim=-1)
        s = 1 + k1[:, None] * r2
        f = torch.stack([K1[:, 0, 0], K1[:, 1, 1]], dim=-1)[:, None]
        c = torch.stack([K1[:, 0, 2], K1[:, 1, 2]], dim=-1)[:, None]
        xy_proj = c + f * (xn * s[..., None])
        xy_proj, outside_mask = filter_outside_safe(xy_proj, img1_shape, border)
        off_branch = (1 + 3 * k1[:, None] * r2) <= 0

    # Match the Triton inside test (_project_sample_fwd_kernel): points behind
    # the camera (zc <= 0) or with non-finite projections are invalid even if
    # the perspective divide mirrors them into the image bounds.
    invalid_mask = (
        outside_mask
        | off_branch
        | (xyz_camera1[..., 2] <= 0)
        | ~torch.isfinite(xy_proj).all(dim=-1)
    )
    xy_proj = torch.where(invalid_mask[..., None], 0.0, xy_proj)

    return xy_proj, invalid_mask


### Forward step


def project_and_sample_logic(  # noqa: D417
    xyz_world: torch.Tensor,
    K1: torch.Tensor,
    P1: torch.Tensor,
    img1_shape: torch.Tensor,
    dt_fields: torch.Tensor,
    dt_indices: torch.Tensor | None = None,
    border: int = 0,
    backend: str = "torch",
    xyz_indices: torch.Tensor | None = None,
    k1: torch.Tensor | None = None,
):
    """Fused operation: Projection -> 2D -> Sampling.
    Guarantees no NaNs are produced. Invalid points are zeroed out and tracked via outside_mask.

    Args:
        dt_fields: Either the *source* ``(N_img, 1, H, W)`` distance-field
            tensor (when ``dt_indices`` is provided), or a pre-gathered
            per-batch ``(B, 1, H, W)`` tensor (when ``dt_indices`` is ``None``,
            legacy path).
        dt_indices: Optional ``(B,)`` int64 — for each batch row, the image
            index in ``dt_fields``. When provided, the Triton backend reads
            ``dt_fields`` lazily and **never materialises a per-batch copy**;
            the torch backend gathers internally to feed ``F.grid_sample``.
        xyz_indices: Optional ``(B,)`` int64 — when given, ``xyz_world`` is
            the *source* ``(N_img, N, 3)`` tensor and row ``b`` reads image
            ``xyz_indices[b]``. Same lazy-read trick as ``dt_indices``: the
            Triton backend indexes in-kernel, the torch backend gathers here.
        backend: ``"torch"`` (default) uses the PyTorch chain
            ``project_world_to_2D → sample_distance_field``. ``"triton"``
            calls a fused Triton kernel with an analytical PyTorch backward;
            it requires ``border == 0``, CUDA tensors, and assumes
            ``dt_fields`` does not require gradients (true for EPO).
        k1: optional ``(B,)`` radial distortion of each row's target camera
            (SIMPLE_RADIAL); ``None`` is the pinhole camera.
    """
    if on_triton(xyz_world, when=backend == "triton"):
        assert border == 0, "Triton backend currently supports border=0 only"
        assert dt_indices is not None, (
            "Triton backend requires dt_indices (the (B,) image-index "
            "lookup into the source dt_fields tensor)."
        )
        # Local import keeps Triton off the import path for CPU-only setups.
        from epo.triton_dev.helpers.reprojection.project_sample import (
            project_and_sample_triton,
        )

        return project_and_sample_triton(
            xyz_world, K1, P1, dt_fields, dt_indices, img1_shape, xyz_indices, k1
        )

    if backend not in ("torch", "triton"):
        raise ValueError(f"Unknown backend {backend!r}; expected 'torch' or 'triton'")

    # Torch backend: F.grid_sample needs (B, C, H, W). If we were given the
    # source + indices, materialise the per-batch view here. (The Triton
    # backend avoids this copy entirely.)
    if dt_indices is not None:
        dt_fields = dt_fields[dt_indices]
    if xyz_indices is not None:
        xyz_world = xyz_world[xyz_indices]

    # 1. Project World Points to 2D
    # uv_proj contains safe values (0.0) where points are invalid (outside,
    # behind the camera, or non-finite — same test as the Triton kernel)
    uv_proj, invalid_mask = project_world_to_2D(
        xyz_world, P1, K1, img1_shape, border, k1=k1
    )

    # 2. Prepare Distance Fields
    # Ensure 4D shape (B, C, H, W) for grid_sample
    if dt_fields.dim() == 3:
        dt_fields = dt_fields.unsqueeze(1)

    # 3. Sample Distance Field
    # uv_proj is guaranteed safe, so we don't need NaN checks inside
    sampled_vals = sample_distance_field(dt_fields, uv_proj)
    # Zero residuals at invalid points, matching the Triton kernel's output
    # (otherwise they hold the DT value sampled at the zeroed coordinate).
    sampled_vals = sampled_vals.masked_fill(invalid_mask, 0.0)

    return sampled_vals, ~invalid_mask
