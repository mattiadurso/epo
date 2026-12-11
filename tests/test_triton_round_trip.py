"""Bit-exactness of the pair test's camera-aware round trip in Triton
(``triton_dev.helpers.reprojection.round_trip``) against its PyTorch chain
(``helpers.reprojection._round_trip_camera_torch``).

EPO-LM's pair re-test adds pairs by these counts, so the kernels must return
the chain's values to the last bit: each trip's pixels and depths, the
``rescale`` ratio and the counts are compared on their raw bits. The
synthetic scene covers what the plane of ``test_lm_retest`` does not: both
radial terms (``k2``, with rays past the first branch), a ``k1`` past the
clamp of ``undistort_pixels``, depth scales off one, depth maps with holes
and a NaN-padded smaller image, points landing off the maps, and the fine
stage's border and tolerance (``round(10 s)``, ``3 s``, ``s = 1024 / 518``).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
import torch

from epo.helpers.reprojection import _camera_trip, _nearest_depth, create_grid
from epo.helpers.reprojection import _round_trip_camera_torch as reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

N, H, W = 4, 96, 128
S = 1024 / 518
BORDER, ERR = round(10 * S), 3 * S


def _skew(w):
    return torch.tensor([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def _scene(k2=True):
    """Four cameras a few degrees and some baseline apart, in front of a
    noisy depth of about 4; returns the pair test's ``inputs``, the camera
    dict, every ordered pair as ``(src, dst)`` and the grid of ``B`` pairs.
    """
    g = torch.Generator().manual_seed(0)
    depth = 4.0 + 2.0 * torch.rand(N, H, W, generator=g)
    depth[0, 10:20, 30:50] = -1.0  # not positive
    depth[1, 50:55, :] = torch.nan  # holes
    depth[3, 80:, :] = torch.nan  # the pad of an 80 x 128 image
    hw = torch.tensor([[H, W]] * 3 + [[80, W]])
    f = torch.tensor([150.0, 140.0, 160.0, 150.0])
    K = torch.eye(3).repeat(N, 1, 1)
    K[:, 0, 0], K[:, 1, 1] = f, f * 1.01
    K[:, 0, 2] = W / 2 + torch.tensor([0.0, 1.5, -2.0, 0.5])
    K[:, 1, 2] = H / 2 + torch.tensor([0.5, -1.0, 0.0, 2.0])
    P = torch.eye(4).repeat(N, 1, 1)
    for i in range(N):
        P[i, :3, :3] = torch.linalg.matrix_exp(
            _skew(0.2 * (torch.rand(3, generator=g) - 0.5))
        )
        P[i, :3, 3] = (torch.rand(3, generator=g) - 0.5) * torch.tensor([1.0, 0.5, 0.3])
    cuda = lambda x: x.cuda()  # noqa: E731
    inputs = tuple(map(cuda, (P, K, depth, hw)))
    camera = {
        "k1": cuda(torch.tensor([-1.5, 0.05, -0.02, 0.0])),  # -1.5: past the clamp
        "k2": cuda(torch.tensor([0.01, -0.02, 0.0, 0.005])) if k2 else None,
        "depth_scale": cuda(torch.tensor([1.0, 1.1, 0.93, 1.0])),
    }
    pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
    src, dst = (cuda(torch.tensor(x)) for x in zip(*pairs, strict=True))
    grid = cuda(create_grid(inputs[2], sampling_factor=3, border=BORDER))[None]
    return inputs, camera, src, dst, grid.expand(len(pairs), -1, -1)


def _same(a, b):
    """Bit-identical (NaN included)."""
    a, b = a.contiguous(), b.contiguous()
    return a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.parametrize("k2", [True, False])
def test_each_trip_and_the_ratio_match_the_chain_bit_for_bit(k2):
    """The forward trip, the rescale ratio and the rescaled return trip."""
    from epo.triton_dev.helpers.reprojection import round_trip as rt

    (P, K, D, hw), cam, src, dst, g = _scene(k2)
    sc, k1, k2v = cam["depth_scale"], cam["k1"], cam["k2"]
    sub = lambda idx: None if k2v is None else k2v[idx]  # noqa: E731
    cam_i = (K[src], P[src], k1[src], sub(src))
    cam_j = (K[dst], P[dst], k1[dst], sub(dst))
    # The scene reaches the two branches the kernels special-case: the clamp
    # of undistort_pixels (k1 r^2 < -0.14) and, with k2, rays past the first
    # branch (_undistort's ok = False).
    xd = (g[..., 0] - K[src][:, 0, 2, None]) / K[src][:, 0, 0, None]
    yd = (g[..., 1] - K[src][:, 1, 2, None]) / K[src][:, 1, 1, None]
    assert (k1[src][:, None] * (xd * xd + yd * yd) < -0.14).any()
    if k2:
        from epo.lm_helpers.residuals import _undistort

        ok = _undistort(xd, yd, k1[src][:, None], k2=k2v[src][:, None], return_ok=True)[
            2
        ]
        assert (~ok).any() and ok.any()
    d_i, d_j = D[src] * sc[src][:, None, None], D[dst] * sc[dst][:, None, None]
    uv_ref, z_ref = _camera_trip(g, d_i, cam_i, cam_j)
    uv, z = rt._trip(g, D, src, cam_i + (sc[src],), cam_j + (sc[dst],))
    assert _same(uv, uv_ref) and _same(z, z_ref)
    assert torch.isnan(z).any() and torch.isfinite(z).any()  # both kinds of point

    inside = (
        (uv_ref[..., 0] > BORDER) & (uv_ref[..., 0] < hw[dst][:, 1:2] - BORDER)
        & (uv_ref[..., 1] > BORDER) & (uv_ref[..., 1] < hw[dst][:, 0:1] - BORDER)
    )  # fmt: skip
    d1 = _nearest_depth(d_j, uv_ref)
    ratio_ref = torch.where(inside & (z_ref > 0), d1 / z_ref, torch.nan)
    ratio = rt._ratio(uv, z, D, dst, sc[dst], hw[dst], BORDER)
    assert _same(ratio, ratio_ref)
    scale = ratio_ref.nanmedian(dim=1).values
    scale = torch.where(torch.isfinite(scale), scale, torch.ones_like(scale))
    assert (scale != 1).any()

    back_ref, zs_ref = _camera_trip(uv_ref, d_j / scale[:, None, None], cam_j, cam_i)
    back, zs = rt._trip(uv, D, dst, cam_j + (sc[dst],), cam_i + (sc[src],), scale)
    assert _same(back, back_ref) and _same(zs, zs_ref)


@pytest.mark.parametrize("k2", [True, False])
@pytest.mark.parametrize("cheirality", [False, True])
@pytest.mark.parametrize("rescale", [False, True])
def test_the_counts_are_the_chain_s(rescale, cheirality, k2):
    from epo.triton_dev.helpers.reprojection.round_trip import (
        round_trip_camera_triton,
    )

    inputs, cam, src, dst, g = _scene(k2)
    args = (g, src, dst, inputs, BORDER, ERR, rescale, cheirality, cam)
    ref = reference(*args)
    out = round_trip_camera_triton(*args)
    assert out.dtype == ref.dtype and torch.equal(out, ref), (
        out.tolist(),
        ref.tolist(),
    )
    assert 0 < ref.max() < g.shape[1]  # some points pass, not all
