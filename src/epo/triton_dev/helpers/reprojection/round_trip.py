"""The pair test's camera-aware round trip in Triton.

Used by :func:`helpers.reprojection._round_trip_camera` on CUDA float32
tensors: EPO-LM's pair re-test (:meth:`epo.EPOLM.retest_pairs`) runs it
on every missing pair of the weakly linked images, three trips a batch of
512 pairs. Its PyTorch chain is ~80 launches over the ``(pairs, grid
points)`` tensors and first writes every pair's scaled depth map (``(B, H,
W)``, 0.4 GB a batch) to read it at one pixel per grid point. Here a trip
is one kernel that reads the depth at the grid point, scales it, undistorts
the pixel, lifts it and takes off the camera centre (:func:`_lift_kernel`),
the two ``3 x 3`` products in PyTorch (cuBLAS, see :mod:`triton_dev`) and
one kernel that adds the target's centre, projects and distorts
(:func:`_project_kernel`); the ``rescale`` ratio and the masked count are a
kernel each, the median stays in PyTorch. Every kernel evaluates the chain's
expressions in its order (``enable_fp_fusion=False``, ``div_rn``,
``sqrt_rn``), so the pixels, depths, ratios and counts are the PyTorch
path's bit for bit (``tests/test_triton_round_trip.py``).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from epo.triton_dev.lm_helpers.residuals import _undistort_k2

_BLOCK = 256
_KW = {"BLOCK": _BLOCK, "num_warps": 4, "enable_fp_fusion": False}


@triton.jit
def _finite(x):
    """``torch.isfinite``."""
    return tl.abs(x) < float("inf")


@triton.jit
def _nearest_depth(depth_ptr, img, H, W, u, v, scale, pdiv, HAS_PDIV: tl.constexpr):
    """``helpers.reprojection._nearest_depth`` on the map ``img`` of the
    stack, times ``scale`` (over ``pdiv`` with ``HAS_PDIV``): the depth at
    the nearest pixel, NaN off the map or where it is not positive.
    """
    uf = tl.floor(u + 0.5)
    vf = tl.floor(v + 0.5)
    ok = _finite(uf) & _finite(vf) & (uf >= 0.0) & (uf < W) & (vf >= 0.0) & (vf < H)
    ui = tl.where(ok, uf, 0.0).to(tl.int32)
    vi = tl.where(ok, vf, 0.0).to(tl.int32)
    d = tl.load(depth_ptr + (img * H + vi) * W + ui, mask=ok, other=0.0) * scale
    if HAS_PDIV:
        d = libdevice.div_rn(d, pdiv)
    return tl.where(ok & (d > 0.0), d, float("nan"))


@triton.jit
def _undistort(u, v, fx, fy, cx, cy, k1, k2, HAS_K2: tl.constexpr):
    """``helpers.reprojection.undistort_pixels``: the pinhole pixel of the
    ray through the RADIAL camera's pixel ``(u, v)``.
    """
    xd = libdevice.div_rn(u - cx, fx)
    yd = libdevice.div_rn(v - cy, fy)
    if HAS_K2:
        xu, yu, _ = _undistort_k2(xd, yd, k1, k2)
    else:
        c = k1 * (xd * xd + yd * yd)
        c = tl.where((c > -0.14) | (c != c), c, -0.14)  # clamp(min=-0.14), NaN kept
        s = 1.0 + c
        for _ in tl.static_range(4):
            s = s - libdevice.div_rn(s * s * s - s * s - c, 3.0 * s * s - 2.0 * s)
        xu = libdevice.div_rn(xd, s)
        yu = libdevice.div_rn(yd, s)
    return cx + fx * xu, cy + fy * yu


@triton.jit
def _lift_kernel(  # noqa: PLR0913
    xy_ptr, s_xy_b, s_xy_n, depth_ptr, img_ptr, dsc_ptr, pdiv_ptr, K_ptr, P_ptr,
    k1_ptr, k2_ptr, Y_ptr, n, H, W,
    HAS_PDIV: tl.constexpr, HAS_K2: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """One pair (axis 1) by ``BLOCK`` grid points: the camera point of each
    point's ray at its depth, less the camera's centre, ``Y = x - t``
    (``_world_points`` before its product with ``R``).
    """
    b = tl.program_id(1).to(tl.int64)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < n
    off = b * s_xy_b + p * s_xy_n
    u = tl.load(xy_ptr + off, mask=m, other=0.0)
    v = tl.load(xy_ptr + off + 1, mask=m, other=0.0)
    img = tl.load(img_ptr + b)
    scale = tl.load(dsc_ptr + b)
    pdiv = tl.load(pdiv_ptr + b)
    d = _nearest_depth(depth_ptr, img, H, W, u, v, scale, pdiv, HAS_PDIV)
    K = K_ptr + b * 9
    fx = tl.load(K + 0)
    cx = tl.load(K + 2)
    fy = tl.load(K + 4)
    cy = tl.load(K + 5)
    k1 = tl.load(k1_ptr + b)
    k2 = tl.load(k2_ptr + b)
    pu, pv = _undistort(u, v, fx, fy, cx, cy, k1, k2, HAS_K2)
    x0 = libdevice.div_rn(d * (pu - cx), fx)
    x1 = libdevice.div_rn(d * (pv - cy), fy)
    P = P_ptr + b * 16
    out = Y_ptr + (b * n + p) * 3
    tl.store(out, x0 - tl.load(P + 3), mask=m)
    tl.store(out + 1, x1 - tl.load(P + 7), mask=m)
    tl.store(out + 2, d - tl.load(P + 11), mask=m)


@triton.jit
def _project_kernel(  # noqa: PLR0913
    X_ptr, P_ptr, K_ptr, k1_ptr, k2_ptr, uv_ptr, z_ptr, n,
    HAS_K2: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """One pair by ``BLOCK`` points: the camera point ``X`` (the second
    product plus the centre) projected and distorted into the camera's pixels
    and its depth, NaN where the point is unusable (``_camera_trip``).
    """
    b = tl.program_id(1).to(tl.int64)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < n
    src = X_ptr + (b * n + p) * 3
    P = P_ptr + b * 16
    X0 = tl.load(src, mask=m, other=0.0) + tl.load(P + 3)
    X1 = tl.load(src + 1, mask=m, other=0.0) + tl.load(P + 7)
    z = tl.load(src + 2, mask=m, other=0.0) + tl.load(P + 11)
    z = tl.where(_finite(z) & (tl.abs(z) > 1e-8), z, float("nan"))
    K = K_ptr + b * 9
    fx = tl.load(K + 0)
    cx = tl.load(K + 2)
    fy = tl.load(K + 4)
    cy = tl.load(K + 5)
    u = libdevice.div_rn(fx * X0, z) + cx
    v = libdevice.div_rn(fy * X1, z) + cy
    # _distort_pixels
    x = libdevice.div_rn(u - cx, fx)
    y = libdevice.div_rn(v - cy, fy)
    r2 = x * x + y * y
    s = 1.0 + tl.load(k1_ptr + b) * r2
    if HAS_K2:
        s = s + tl.load(k2_ptr + b) * r2 * r2
    out = uv_ptr + (b * n + p) * 2
    tl.store(out, cx + fx * x * s, mask=m)
    tl.store(out + 1, cy + fy * y * s, mask=m)
    tl.store(z_ptr + b * n + p, z, mask=m)


@triton.jit
def _ratio_kernel(  # noqa: PLR0913
    uv_ptr, z_ptr, depth_ptr, img_ptr, dsc_ptr, hw_ptr, border, ratio_ptr, n, H, W,
    BLOCK: tl.constexpr,
):  # fmt: skip
    """One pair by ``BLOCK`` points: the second camera's depth at the landing
    pixel over the lifted depth there, NaN off the image or behind it
    (``_round_trip_camera``'s ``ratio``; its median is the pair's scale).
    """
    b = tl.program_id(1).to(tl.int64)
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = p < n
    off = (b * n + p) * 2
    u = tl.load(uv_ptr + off, mask=m, other=0.0)
    v = tl.load(uv_ptr + off + 1, mask=m, other=0.0)
    z = tl.load(z_ptr + b * n + p, mask=m, other=0.0)
    Hb = tl.load(hw_ptr + b * 2)
    Wb = tl.load(hw_ptr + b * 2 + 1)
    inside = (u > border) & (u < Wb - border) & (v > border) & (v < Hb - border)
    img = tl.load(img_ptr + b)
    scale = tl.load(dsc_ptr + b)
    d = _nearest_depth(depth_ptr, img, H, W, u, v, scale, scale, False)
    ratio = tl.where(inside & (z > 0.0), libdevice.div_rn(d, z), float("nan"))
    tl.store(ratio_ptr + b * n + p, ratio, mask=m)


@triton.jit
def _count_kernel(  # noqa: PLR0913
    xy0_ptr, s0_b, s0_n, uv1_ptr, z1_ptr, uv2_ptr, z2_ptr, hwi_ptr, hwj_ptr, border,
    err, cnt_ptr, n, B, CHEIRALITY: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """One pair by ``BLOCK`` points: how many come back within ``err`` of
    where they started, landed inside the target off its border and started
    inside the source (and, with ``CHEIRALITY``, in front of both cameras).
    """
    blk = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    p = blk * BLOCK + tl.arange(0, BLOCK)
    m = p < n
    off0 = b * s0_b + p * s0_n
    u0 = tl.load(xy0_ptr + off0, mask=m, other=0.0)
    v0 = tl.load(xy0_ptr + off0 + 1, mask=m, other=0.0)
    off = (b * n + p) * 2
    u1 = tl.load(uv1_ptr + off, mask=m, other=0.0)
    v1 = tl.load(uv1_ptr + off + 1, mask=m, other=0.0)
    u2 = tl.load(uv2_ptr + off, mask=m, other=0.0)
    v2 = tl.load(uv2_ptr + off + 1, mask=m, other=0.0)
    not_nan = (u1 == u1) & (v1 == v1) & (u2 == u2) & (v2 == v2)
    dx = u0 - u2
    dy = v0 - v2
    close = tl.sqrt_rn(dx * dx + dy * dy) < err
    Hj = tl.load(hwj_ptr + b * 2)
    Wj = tl.load(hwj_ptr + b * 2 + 1)
    inside = (u1 > border) & (u1 < Wj - border) & (v1 > border) & (v1 < Hj - border)
    Hi = tl.load(hwi_ptr + b * 2)
    Wi = tl.load(hwi_ptr + b * 2 + 1)
    src_ok = (u0 < Wi - border) & (v0 < Hi - border)
    valid = not_nan & close & inside & src_ok
    if CHEIRALITY:
        z1 = tl.load(z1_ptr + b * n + p, mask=m, other=0.0)
        z2 = tl.load(z2_ptr + b * n + p, mask=m, other=0.0)
        valid = valid & (z1 > 0.0) & (z2 > 0.0)
    valid = valid & m
    tl.store(cnt_ptr + blk * B + b, tl.sum(valid.to(tl.int32), axis=0))


def _trip(xy, depths, img, cam_a, cam_b, pdiv=None):
    """``_camera_trip`` on the stacked depth maps: the pixels ``xy`` ``(B, n,
    2)`` (any batch stride) of the images ``img`` ``(B,)`` of camera ``a``,
    lifted with their depth (over ``pdiv`` ``(B,)`` when given) -> their
    pixels and depth in camera ``b``. A camera is ``(K, P, k1, k2 or None,
    depth_scale)`` with ``(B, ...)`` entries.
    """
    Ka, Pa, k1a, k2a, sca = cam_a
    Kb, Pb, k1b, k2b, _ = cam_b
    B, n = xy.shape[:2]
    _, H, W = depths.shape
    grid = (triton.cdiv(n, _BLOCK), B)
    Y = torch.empty(B, n, 3, device=xy.device, dtype=xy.dtype)
    _lift_kernel[grid](
        xy, xy.stride(0), xy.stride(1), depths, img, sca, sca if pdiv is None else pdiv,
        Ka, Pa, k1a, k1a if k2a is None else k2a, Y, n, H, W,
        HAS_PDIV=pdiv is not None, HAS_K2=k2a is not None, **_KW,
    )  # fmt: skip
    X = (Y @ Pa[:, :3, :3]) @ Pb[:, :3, :3].transpose(1, 2)
    uv = torch.empty(B, n, 2, device=xy.device, dtype=xy.dtype)
    z = torch.empty(B, n, device=xy.device, dtype=xy.dtype)
    _project_kernel[grid](
        X, Pb, Kb, k1b, k1b if k2b is None else k2b, uv, z, n,
        HAS_K2=k2b is not None, **_KW,
    )  # fmt: skip
    return uv, z


def _ratio(uv, z, depths, img, dsc, hw, border):
    """``_round_trip_camera``'s ``ratio``: the depth of the images ``img``
    (scaled by ``dsc``) at ``uv`` over ``z``, ``(B, n)``, NaN where not
    inside ``hw`` off ``border`` or ``z <= 0``.
    """
    B, n = uv.shape[:2]
    _, H, W = depths.shape
    ratio = torch.empty(B, n, device=uv.device, dtype=uv.dtype)
    _ratio_kernel[(triton.cdiv(n, _BLOCK), B)](
        uv, z, depths, img, dsc, hw, int(border), ratio, n, H, W, **_KW
    )
    return ratio


def _count(xy0, uv1, z1, uv2, z2, hw_i, hw_j, border, err, cheirality):
    """``_round_trip_camera``'s ``valid.sum(dim=1)``: ``(B,)`` int64."""
    B, n = uv1.shape[:2]
    blocks = triton.cdiv(n, _BLOCK)
    cnt = torch.empty(blocks, B, device=uv1.device, dtype=torch.int32)
    _count_kernel[(blocks, B)](
        xy0, xy0.stride(0), xy0.stride(1), uv1, z1, uv2, z2, hw_i, hw_j, int(border),
        float(err), cnt, n, B, CHEIRALITY=bool(cheirality), **_KW,
    )  # fmt: skip
    return cnt.sum(0)


def round_trip_camera_triton(
    kpts0, src, dst, inputs, border, reprojection_error, rescale, cheirality, camera,
):  # fmt: skip
    """:func:`helpers.reprojection._round_trip_camera` (same arguments and
    values) with the trips as Triton kernels.
    """
    all_Ps, all_Ks, depths, shapes = inputs
    sc, k1, k2 = camera["depth_scale"], camera["k1"], camera.get("k2")
    assert depths.is_contiguous() and kpts0.stride(2) == 1

    def cam(idx):
        return (
            all_Ks[idx],
            all_Ps[idx],
            k1[idx],
            None if k2 is None else k2[idx],
            sc[idx],
        )

    cam_i, cam_j = cam(src), cam(dst)
    hw_i, hw_j = shapes[src], shapes[dst]
    kpts1, z_dst = _trip(kpts0, depths, src, cam_i, cam_j)
    pdiv = None
    if rescale:  # as _pair_depth_scale: median of dst's depth over the lifted one
        ratio = _ratio(kpts1, z_dst, depths, dst, cam_j[4], hw_j, border)
        scale = ratio.nanmedian(dim=1).values
        pdiv = torch.where(torch.isfinite(scale), scale, torch.ones_like(scale))
    kpts0_back, z_src = _trip(kpts1, depths, dst, cam_j, cam_i, pdiv)
    return _count(
        kpts0, kpts1, z_dst, kpts0_back, z_src, hw_i, hw_j, border, reprojection_error,
        cheirality,
    )  # fmt: skip
