"""Bit-exactness of the fused LM glue kernels (triton_dev.lm_helpers.rotations,
triton_dev.epo_lm).

Each fused kernel must return the PyTorch chain's values to the last bit
(the LM's accept / stop decisions turn last-bit differences into different
trajectories), so every comparison here is on the raw bits.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _bits(x):
    """The raw bit pattern of a float tensor, for exact comparison."""
    return x.contiguous().view(torch.int32 if x.dtype == torch.float32 else torch.int64)


def _same(a, b):
    """Whether two tensors are bit-identical."""
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bits(a), _bits(b))


def _quat_to_rotmat_torch(q):
    """The PyTorch reference of ``lm_helpers.rotations.quat_to_rotmat``."""
    w, x, y, z = q.unbind(-1)
    row0 = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]
    row1 = [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]
    row2 = [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    return torch.stack([torch.stack(r, -1) for r in (row0, row1, row2)], -2)


def _retract_torch(params, delta, scale, N, C):
    """The PyTorch reference of ``EPOLM._retract`` (per-pixel depth)."""
    from epo.lm_helpers.rotations import quat_mul, rotvec_to_quat

    dc = (scale * delta[0]).to(torch.float32)
    dpose = dc[: 6 * N].reshape(N, 6)
    dq = rotvec_to_quat(dpose[:, :3])
    q = quat_mul(dq, params["q"])
    q = q / q.norm(dim=-1, keepdim=True)
    Rd = _quat_to_rotmat_torch(dq)
    t = (Rd @ params["t"][..., None])[..., 0] + dpose[:, 3:]
    moved = dpose.abs().amax(dim=1, keepdim=True) > 0
    q = torch.where(moved, q, params["q"])
    t = torch.where(moved, t, params["t"])
    o = 6 * N
    new = {"q": q, "t": t, "alpha": params["alpha"] + dc[o : o + C]}
    if "k1" in params:
        new["k1"] = params["k1"] + dc[o + C : o + 2 * C]
    if "k2" in params:
        new["k2"] = params["k2"] + dc[o + 2 * C : o + 3 * C]
    if "c" in params:
        new["c"] = params["c"] + torch.stack(
            [dc[o + 3 * C : o + 4 * C], dc[o + 4 * C : o + 5 * C]], 1
        )
    new["a"] = params["a"] + scale * delta[1].to(torch.float32)
    return new


@pytest.mark.parametrize("n", [1, 7, 50, 129, 4096])
def test_quat_to_rotmat(n):
    """One launch, the same matrices as the PyTorch chain."""
    from epo.triton_dev.lm_helpers.rotations import quat_to_rotmat_triton

    g = torch.Generator(device="cuda").manual_seed(n)
    q = torch.randn(n, 4, device="cuda", generator=g)
    q = q / q.norm(dim=-1, keepdim=True)
    assert _same(quat_to_rotmat_triton(q), _quat_to_rotmat_torch(q))


def _state(N, C, P, extra, g):
    """A random LM state and step; every fifth image frozen (zero step),
    rotation steps from 1e-9 (the Taylor branch) to ~1 rad."""
    dev = "cuda"
    q = torch.randn(N, 4, device=dev, generator=g)
    params = {
        "q": q / q.norm(dim=-1, keepdim=True),
        "t": torch.randn(N, 3, device=dev, generator=g),
        "alpha": 0.01 * torch.randn(C, device=dev, generator=g),
        "k1": 0.01 * torch.randn(C, device=dev, generator=g),
        "a": 0.01 * torch.randn(N, P, device=dev, generator=g),
    }
    if extra:
        params["k2"] = 0.01 * torch.randn(C, device=dev, generator=g)
        params["c"] = torch.randn(C, 2, device=dev, generator=g)
    n_c = 6 * N + (5 if extra else 2) * C
    d = torch.randn(n_c, device=dev, dtype=torch.float64, generator=g)
    mag = torch.logspace(-9, 0, N, device=dev, dtype=torch.float64)
    d[: 6 * N] = (d[: 6 * N].view(N, 6) * mag[:, None]).reshape(-1)
    d[: 6 * N].view(N, 6)[::5] = 0.0
    dd = 1e-3 * torch.randn(N, P, device=dev, generator=g)
    return params, (d, dd)


@pytest.mark.parametrize("N,C", [(1, 1), (13, 2), (64, 3), (150, 7)])
@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("scale", [1.0, "t0.25", "t8.0"])
def test_retract(N, C, extra, scale):
    """The fused retraction returns the PyTorch one's state bit for bit."""
    from epo.triton_dev.epo_lm import retract_triton

    g = torch.Generator(device="cuda").manual_seed(N * 10 + C)
    params, delta = _state(N, C, 333, extra, g)
    if isinstance(scale, str):
        scale = torch.tensor(float(scale[1:]), device="cuda")
    ref = _retract_torch(params, delta, scale, N, C)
    out = retract_triton(params, delta[0], delta[1], scale, N, C)
    assert list(out) == list(ref)
    for k in ref:
        assert _same(out[k], ref[k]), k


@pytest.mark.parametrize("N,C", [(1, 1), (13, 2), (150, 7)])
@pytest.mark.parametrize(
    "scale", [0.25, 1.0, 2.0, 8.0, "t0.25", "t1.0", "t2.0", "t8.0"]
)
def test_retract_with_d_own(N, C, scale):
    """Split-depth retraction matches ``_retract_torch`` bit for bit, and stays
    bit-identical to the unsplit retraction for ``scale <= 1``.
    """
    from epo.epolm import _retract_torch as epo_retract_torch
    from epo.triton_dev.epo_lm import retract_triton

    g = torch.Generator(device="cuda").manual_seed(N * 100 + C)
    params, delta = _state(N, C, 333, True, g)
    d_own = 1e-3 * torch.randn(delta[1].shape, device="cuda", generator=g)
    if isinstance(scale, str):
        scale = torch.tensor(float(scale[1:]), device="cuda")
    ref = epo_retract_torch(params, delta[0], delta[1], scale, N, C, d_own=d_own)
    out = retract_triton(params, delta[0], delta[1], scale, N, C, d_own=d_own)
    assert list(out) == list(ref)
    for k in ref:
        assert _same(out[k], ref[k]), k
    if float(scale) <= 1.0:
        plain = retract_triton(params, delta[0], delta[1], scale, N, C)
        assert _same(out["a"], plain["a"])


def test_retract_with_d_own_cuda_graph_replay():
    """Capturing ``retract_triton(..., d_own=...)`` at scale 1 and replaying at
    ``s <= 1`` and ``s > 1`` matches eager ``_retract_torch`` bit for bit.
    """
    from epo.epolm import _retract_torch as epo_retract_torch
    from epo.lm_helpers.graph import ReplayGraph
    from epo.triton_dev.epo_lm import retract_triton

    N, C, P = 13, 2, 333
    g = torch.Generator(device="cuda").manual_seed(17)
    params, delta = _state(N, C, P, True, g)
    d_own = 1e-3 * torch.randn(delta[1].shape, device="cuda", generator=g)
    keys = sorted(params)
    n = len(keys)

    def fn(*xs):
        p = dict(zip(keys, xs[:n], strict=True))
        out = retract_triton(p, xs[n], xs[n + 1], xs[n + 3], N, C, d_own=xs[n + 2])
        return tuple(out[k] for k in keys)

    s1 = torch.tensor(1.0, device="cuda")
    graph = ReplayGraph(fn, [*(params[k] for k in keys), delta[0], delta[1], d_own, s1])
    for val in (0.25, 1.0, 2.0, 4.0, 8.0):
        sc = torch.tensor(val, device="cuda")
        got = dict(
            zip(
                keys,
                graph(*(params[k] for k in keys), delta[0], delta[1], d_own, sc),
                strict=True,
            )
        )
        ref = epo_retract_torch(params, delta[0], delta[1], sc, N, C, d_own=d_own)
        for k in keys:
            assert _same(got[k], ref[k]), (val, k)
