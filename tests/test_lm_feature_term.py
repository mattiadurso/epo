"""The featuremetric stage's term of EPO-LM on the torch row chain.

Float64 CPU problem of ``test_lm_jacobian`` with dense feature maps at another
resolution than the working frame (per-axis scales, as the 1600 px maps of
``EPOLM._feature_stage`` against its 1024 px frame): the normal equations
``lm_system`` assembles for the featuremetric residual (bicubic sampling,
L2 normalisation, Tukey's biweight) must have the gradient autograd finds for
the same cost along the LM tangent step, cameras and per-pixel depth alike;
the two whitened samples per edge must reproduce the ``C``-row Gauss-Newton
sum; and the sampler's gradient must match finite differences.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch
from test_lm_jacobian import CLAMP, DELTA, MIN_DEPTH, _make_problem, _skew

from epo.lm_helpers import lm_system, quat_to_rotmat, rotmat_to_quat
from epo.lm_helpers.dense_features import normalized, sample_bicubic
from epo.lm_helpers.features import whitened_tuples

DT = torch.float64


def _smooth_maps(g, n_img, H, W, channels):
    maps = torch.randn(n_img, H, W, channels, generator=g, dtype=DT)
    maps = maps.cumsum(1).cumsum(2) / max(H, W)
    return maps - maps.mean(dim=(1, 2), keepdim=True) + 0.3


def _feature_problem(seed=5, n_img=4, n_pts=96, channels=5, canvas=40):
    """``_make_problem`` (per-pixel depth) with feature maps of ``1.5 x 1.25``
    the canvas; the features alone measure the pad's edges (the pad is
    emptied, as in the stage).
    """
    base, geo, rows, num_pairs = _make_problem(
        seed=seed, n_img=n_img, n_pts=n_pts, canvas=canvas, per_pixel=True
    )
    g = torch.Generator().manual_seed(seed + 100)
    sx, sy = 1.5, 1.25
    maps = _smooth_maps(g, n_img, int(canvas * sy), int(canvas * sx), channels)
    scale = torch.tensor([[sx, sy]], dtype=DT).expand(n_img, 2).contiguous()
    mask = geo["pad"].clone()
    geo["pad"] = torch.zeros_like(geo["pad"])
    xy = geo["edges"]
    ref = sample_bicubic(
        maps, torch.arange(n_img), (xy[..., 0] + 0.5) * sx - 0.5,
        (xy[..., 1] + 0.5) * sy - 0.5, grad=False,
    )  # fmt: skip
    ref = ref + 0.2 * torch.randn(ref.shape, generator=g, dtype=DT)  # not a match
    geo["feat"] = {
        "maps": maps, "mask": mask, "src": normalized(ref), "scale": scale,
        "cutoff": 0.3,  # leaves edges on both sides of the cutoff
    }  # fmt: skip
    return base, geo, rows, num_pairs


def _retract(base, delta, n_img, n_cam):
    """``base`` moved by the LM tangent step ``delta`` (``[6 per pose |
    alpha, k1, k2, cx, cy per camera]``, then the per-pixel ``a``)."""
    dpose = delta[: 6 * n_img].reshape(n_img, 6)
    Rd = torch.linalg.matrix_exp(_skew(dpose[:, :3]))
    R = Rd @ quat_to_rotmat(base["q"])
    t = (Rd @ base["t"][..., None])[..., 0] + dpose[:, 3:]
    off = 6 * n_img
    out = {
        "q": rotmat_to_quat(R),
        "t": t,
        "alpha": base["alpha"] + delta[off : off + n_cam],
        "k1": base.get("k1", 0.0) + delta[off + n_cam : off + 2 * n_cam],
    }
    out["a"] = base["a"] + delta[off + 5 * n_cam :].reshape(base["a"].shape)
    return out


def _system(params, geo, rows, num_pairs, need_jac):
    n_img, n_cam = params["q"].shape[0], params["alpha"].shape[0]
    return lm_system(
        params, geo, rows, 6 * n_img + 5 * n_cam, num_pairs, need_jac=need_jac,
        clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH, backend="torch",
    )  # fmt: skip


def test_gradient_matches_autograd():
    """Tukey's biweight: edges past the cutoff cost a constant, pull nothing."""
    base, geo, rows, num_pairs = _feature_problem()
    n_img, n_cam = base["q"].shape[0], base["alpha"].shape[0]
    base["k1"] = torch.zeros(n_cam, dtype=DT)  # the k1 columns move too
    cost, _, g, land = _system(base, geo, rows, num_pairs, True)
    n = 6 * n_img + 5 * n_cam + base["a"].numel()
    delta = torch.zeros(n, dtype=DT, requires_grad=True)
    ref = _system(_retract(base, delta, n_img, n_cam), geo, rows, num_pairs, False)[0]
    assert torch.allclose(ref, cost)
    (g_ref,) = torch.autograd.grad(ref, delta)
    n_c = 6 * n_img + 5 * n_cam
    scale = g_ref.abs().max()
    assert scale > 0
    assert (g - g_ref[:n_c]).abs().max() / scale < 1e-8
    assert (land["g"].reshape(-1) - g_ref[n_c:]).abs().max() / scale < 1e-8
    plain = {k: v for k, v in geo.items() if k != "feat"}
    assert not torch.allclose(_system(base, plain, rows, num_pairs, False)[0], cost)


def test_bicubic_sampler_values_and_gradient():
    """Grid values at integer pixels; the gradient (also through the
    normalisation) matches central finite differences."""
    g = torch.Generator().manual_seed(3)
    maps = _smooth_maps(g, 2, 20, 24, 4)
    idx = torch.tensor([0, 1])
    xi = torch.tensor([[3.0, 7.0], [10.0, 20.0]], dtype=DT)
    yi = torch.tensor([[5.0, 2.0], [14.0, 8.0]], dtype=DT)
    val = sample_bicubic(maps, idx, xi, yi, grad=False)
    ref = maps[idx[:, None], yi.long(), xi.long()]
    assert torch.allclose(val, ref, atol=1e-12)
    x = torch.rand(2, 50, generator=g, dtype=DT) * 18 + 2
    y = torch.rand(2, 50, generator=g, dtype=DT) * 14 + 2
    for norm in (False, True):

        def f(xx, yy, norm=norm):
            v = sample_bicubic(maps, idx, xx, yy, grad=False)
            return normalized(v) if norm else v

        v, gx, gy = sample_bicubic(maps, idx, x, y)
        if norm:
            v, gx, gy = normalized(v, gx, gy)
        h = 1e-6
        fx = (f(x + h, y) - f(x - h, y)) / (2 * h)
        fy = (f(x, y + h) - f(x, y - h)) / (2 * h)
        assert torch.allclose(gx, fx, atol=1e-6) and torch.allclose(gy, fy, atol=1e-6)


def test_whitened_tuples_match_the_channel_sum():
    """Two scalar samples carry the ``C``-row Gauss-Newton terms, also when
    the structure tensor is rank one or the weight is zero."""
    g = torch.Generator().manual_seed(1)
    P, C, n = 64, 6, 18
    gx, gy, r = (torch.randn(P, C, generator=g, dtype=DT) for _ in range(3))
    gy[:12] = -1.5 * gx[:12]  # rank-one structure tensor
    w = torch.rand(P, generator=g, dtype=DT)
    w[:6] = 0
    Ju, Jv = (torch.randn(P, n, generator=g, dtype=DT) for _ in range(2))
    H = torch.zeros(n, n, dtype=DT)
    b = torch.zeros(n, dtype=DT)
    for c in range(C):
        J = gx[:, c : c + 1] * Ju + gy[:, c : c + 1] * Jv
        H += (w[:, None] * J).T @ J
        b += (w[:, None] * J * r[:, c : c + 1]).sum(0)
    H2, b2 = torch.zeros_like(H), torch.zeros_like(b)
    for a, bb, rr in whitened_tuples(gx, gy, r, w):
        J = a[:, None] * Ju + bb[:, None] * Jv
        H2 += J.T @ J
        b2 += (J * rr[:, None]).sum(0)
    assert torch.allclose(H, H2, rtol=1e-12, atol=1e-12 * H.abs().max())
    assert torch.allclose(b, b2, rtol=1e-12, atol=1e-12 * b.abs().max())


def test_bicubic_triton_matches_torch():
    """The CUDA (Triton) sampler gives the torch path's values and gradients."""
    if not torch.cuda.is_available():
        return
    g = torch.Generator().manual_seed(4)
    maps = _smooth_maps(g, 3, 30, 41, 16).float().cuda().half()
    idx = torch.tensor([2, 0, 1, 2]).cuda()
    x = (torch.rand(4, 300, generator=g) * 45 - 2).cuda()  # some taps off-canvas
    y = (torch.rand(4, 300, generator=g) * 34 - 2).cuda()
    for grad in (True, False):
        fast = sample_bicubic(maps, idx, x, y, grad=grad)
        ref = sample_bicubic(
            maps.cpu(), idx.cpu(), x.double().cpu(), y.double().cpu(), grad=grad
        )
        fast, ref = (fast, ref) if grad else ((fast,), (ref,))
        for a, b in zip(fast, ref, strict=False):
            assert torch.allclose(a.double().cpu(), b, atol=1e-5)
