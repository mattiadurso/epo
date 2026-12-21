"""The sparse global attention of the 3DFM wrappers.

``triton_dev.sparse_attention`` must compute exactly the attention its plan
describes (checked against a dense masked PyTorch version), and equal dense
attention when every key block is read. ``wrapper.sparse_attention`` must
route only the listed modules' long, unmasked calls, keep every other call
the module's own, and place the special tokens where each model has them.
"""

from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.wrapper import sparse_attention as spa

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


class _Attention(torch.nn.Module):
    """The smallest module that calls SDPA the way the 3DFMs do."""

    def forward(self, q, k, v, mask=None):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def _qkv(frames, per, heads=2, dim=64, device="cuda", token_major=False):
    n = frames * per
    gen = torch.Generator(device="cpu").manual_seed(frames * 1000 + per)
    if token_major:  # the (B, N, H, D) memory of the fused VGGT-Omega path
        x = torch.randn(1, n, 3, heads, dim, generator=gen).to(device, torch.bfloat16)
        return [x[:, :, i].transpose(1, 2) for i in range(3)]
    x = torch.randn(3, 1, heads, n, dim, generator=gen).to(device, torch.bfloat16)
    return list(x)


def test_frame_start_layout():
    """``count`` tokens at the start of every frame; unknown frames raise."""
    layout = spa.frame_start(3)
    idx = layout(20, 4, "cpu")
    assert idx.tolist() == [0, 1, 2, 5, 6, 7, 10, 11, 12, 15, 16, 17]
    with pytest.raises(LookupError):
        layout(20, None, "cpu")
    with pytest.raises(LookupError):
        layout(21, 4, "cpu")
    assert spa.frame_start(0)(20, None, "cpu") is None


def test_exact_paths_install_nothing_and_bad_names_fail():
    """``"torch"`` and ``"triton"`` keep the model as it is; other names are
    refused.
    """
    m = _Attention()
    forward = m.forward
    for inference in ("torch", "triton"):
        assert spa.setup_sparse(inference, None, [m], 0) is None
        assert m.forward == forward
    with pytest.raises(ValueError):
        spa.setup_sparse("sparse", None, [m], 0)


def test_off_the_gpu_the_module_is_unchanged():
    """On the CPU every call stays the module's own SDPA."""
    m = _Attention()
    owner = spa.install([m], 0, spa.SparseAttention(min_tokens=8))
    q, k, v = _qkv(4, 16, device="cpu")
    q, k, v = q.float(), k.float(), v.float()
    with spa.frames(4):
        out = m(q, k, v)
    assert torch.equal(out, F.scaled_dot_product_attention(q, k, v))
    assert owner.calls == 0


@gpu
@pytest.mark.parametrize("token_major", [False, True])
@pytest.mark.parametrize(
    "special, select, compressed",
    [(None, 0.3, True), (5, 0.2, False), (17, 0.1, True), (4, 0.15, True)],
)
def test_kernel_matches_its_plan(token_major, special, select, compressed):
    """The kernel equals the dense masked attention of its own plan."""
    from epo.triton_dev import sparse_attention as sa

    frames, per = 7, 100
    q, k, v = _qkv(frames, per, token_major=token_major)
    idx = (
        None
        if special is None
        else spa.frame_start(special)(q.shape[2], frames, q.device)
    )
    p = sa.plan(q, k, v, idx, select, groups=16, key_clusters=16, iters=2,
                compressed=compressed)  # fmt: skip
    out = sa.attend(q, k, v, p).float()
    ref = sa.reference(q, k, v, p)
    assert not out.isnan().any()
    assert (out - ref).abs().max().item() < 2e-2


@gpu
def test_reading_every_block_is_dense_attention():
    """With every key block selected and nothing else, the result is SDPA's."""
    from epo.triton_dev import sparse_attention as sa

    q, k, v = _qkv(4, 128)
    p = sa.plan(q, k, v, None, 1.0, groups=16, key_clusters=16, compressed=False)
    out = sa.attend(q, k, v, p).float()
    dense = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    assert (out - dense).abs().max().item() < 2e-2


@gpu
def test_routing_rules():
    """Long unmasked calls of the listed modules go sparse; short calls,
    masked calls, calls without the frame count and other modules do not.
    """
    listed, other = _Attention(), _Attention()
    owner = spa.install([listed], 5, spa.SparseAttention(min_tokens=500))
    q, k, v = _qkv(8, 100)  # 800 tokens
    dense = F.scaled_dot_product_attention(q, k, v)
    with spa.frames(8):
        out = listed(q, k, v)
        assert owner.calls == 1 and out.shape == dense.shape
        assert torch.equal(other(q, k, v), dense)  # not listed
        mask = torch.ones(800, 800, dtype=torch.bool, device="cuda")
        assert torch.equal(listed(q, k, v, mask), other(q, k, v, mask))  # masked
        short = [t[:, :, :400] for t in (q, k, v)]
        assert torch.equal(listed(*short), F.scaled_dot_product_attention(*short))
    assert torch.equal(listed(q, k, v), dense)  # frames unknown
    assert owner.calls == 1


@gpu
def test_dense_fallback_and_dense_layers():
    """``dense`` takes the calls that stay dense; ``dense_layers`` stay dense."""
    a, b = _Attention(), _Attention()
    seen = []

    def dense(q, k, v):
        seen.append(q.shape[2])
        return None  # the module's own SDPA

    cfg = spa.SparseAttention(min_tokens=500, dense_layers=(1,))
    owner = spa.install([a, b], 0, cfg, dense)
    q, k, v = _qkv(8, 100)
    with spa.frames(8):
        a(q, k, v)
        assert torch.equal(b(q, k, v), F.scaled_dot_product_attention(q, k, v))
    assert owner.calls == 1 and seen == [800]


@gpu
def test_autocast_float32_inputs():
    """Under bfloat16 autocast float32 q / k / v are cast, as SDPA would."""
    m = _Attention()
    owner = spa.install([m], 0, spa.SparseAttention(min_tokens=100))
    q, k, v = (t.float() for t in _qkv(4, 100))
    with spa.frames(4), torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(q, k, v)
    assert owner.calls == 1 and out.dtype == torch.bfloat16


@gpu
def test_explicit_scale():
    """An explicit logit scale (MapAnything passes one) is honoured."""
    from epo.triton_dev import sparse_attention as sa

    q, k, v = _qkv(6, 100)
    idx = spa.frame_start(2)(q.shape[2], 6, q.device)
    p = sa.plan(q, k, v, idx, 0.2, groups=16, key_clusters=16, scale=0.05)
    out = sa.attend(q, k, v, p).float()
    assert (out - sa.reference(q, k, v, p)).abs().max().item() < 2e-2
    owner = spa.install([], 2, spa.SparseAttention(min_tokens=100))
    with spa.frames(6):
        out = owner.attend(0, q, k, v, scale=0.05)
    assert owner.calls == 1 and out.shape == q.shape


def test_config_and_special_first_validation():
    """Invalid cluster counts / bounds and custom-layout special='first' raise."""
    for bad in (0, 7, 15, 96, 192):
        with pytest.raises(ValueError):
            spa.SparseAttention(groups=bad)
        with pytest.raises(ValueError):
            spa.SparseAttention(key_clusters=bad)
    with pytest.raises(ValueError):
        spa.SparseAttention(select=0.0)
    with pytest.raises(ValueError):
        spa.SparseAttention(block=48)
    with pytest.raises(ValueError):
        spa.SparseAttention(special="invalid")

    def custom_layout(n, num_frames, device):
        return torch.tensor([0, 1], device=device)

    with pytest.raises(ValueError, match="special='first'"):
        spa.install([_Attention()], custom_layout, spa.SparseAttention(special="first"))


@gpu
@pytest.mark.parametrize(
    "B, N, sp, select, fp16, scale",
    [
        (2, 2113, 33, 0.05, False, None),
        (2, 2113, 33, 0.05, True, None),
        (1, 31 * 64, 0, 0.1, True, None),  # NB=31 bitset boundary
        (1, 32 * 64, 0, 0.1, True, None),  # NB=32 bitset boundary
        (1, 33 * 64, 0, 0.1, True, None),  # NB=33 bitset boundary
        (1, 2048, 0, 1.0, True, None),  # select=1.0 empty tail
        (1, 65, 0, 0.2, False, 0.0),  # explicit zero scale
        (1, 128, 4, 0.2, False, -0.1),  # negative scale
        (1, 15, 0, 0.5, False, None),  # N < BN
    ],
)
def test_tail_correction_edge_cases(B, N, sp, select, fp16, scale):
    """Streaming tail correction + bitset boundaries match FP32 reference."""
    from epo.triton_dev import sparse_attention as sa

    gen = torch.Generator(device="cpu").manual_seed(B * 10000 + N + sp)
    q = torch.randn(B, 2, N, 64, generator=gen).to("cuda", torch.bfloat16)
    k = torch.randn(B, 2, N, 64, generator=gen).to("cuda", torch.bfloat16)
    v = torch.randn(B, 2, N, 64, generator=gen).to("cuda", torch.bfloat16)
    idx = torch.arange(sp, device="cuda") if sp else None
    p = sa.plan(
        q, k, v, idx, select, groups=16, key_clusters=16, iters=1, key_iters=1,
        compressed=True, tail_correction=True, fp16=fp16, scale=scale,
    )  # fmt: skip
    out = sa.attend(q, k, v, p).float()
    ref = sa.reference(q, k, v, p)
    assert torch.isfinite(out).all()
    assert (out - ref).abs().max().item() < 2e-2
    if select == 1.0:
        dense = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
        assert (out - dense).abs().max().item() < 2e-2


@gpu
def test_bad_special_indices_rejected():
    """Out-of-bounds or duplicate special indices raise ValueError."""
    from epo.triton_dev import sparse_attention as sa

    q, k, v = _qkv(4, 32)
    for bad in ([-1, 0], [0, 0], [0, 999]):
        idx = torch.tensor(bad, device="cuda")
        with pytest.raises(ValueError, match="special indices"):
            sa.plan(q, k, v, idx, 0.2, groups=16, key_clusters=16)


@gpu
def test_determinism_under_autocast():
    """Repeated plan + attend calls under BF16 autocast are bit-identical."""
    from epo.triton_dev import sparse_attention as sa

    q, k, v = _qkv(8, 256)
    idx = spa.frame_start(5)(q.shape[2], 8, q.device)
    outs = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(3):
            p = sa.plan(
                q, k, v, idx, 0.1, groups=16, key_clusters=16,
                compressed=True, tail_correction=True, fp16=True,
            )  # fmt: skip
            outs.append(sa.attend(q, k, v, p))
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])


@gpu
def test_fp16_safe_bounds():
    """``_fp16_safe`` gates on Q/K L2 norms, V magnitude, and finiteness."""
    from epo.triton_dev import sparse_attention as sa

    q, k, v = _qkv(2, 64)
    scale = 1.0 / 8.0
    assert sa._fp16_safe(q, k, v, scale, 64)
    assert not sa._fp16_safe(q * 100.0, k * 100.0, v, scale, 64)
    assert not sa._fp16_safe(q, k, v * 1000.0, scale, 64)
    bad = q.clone()
    bad[0, 0, 0, 0] = float("nan")
    assert not sa._fp16_safe(bad, k, v, scale, 64)


@gpu
def test_special_first_selects_one_per_frame():
    """``special='first'`` routes only the first token of each frame."""
    m = _Attention()
    owner = spa.install([m], 5, spa.SparseAttention(min_tokens=100, special="first"))
    with spa.frames(4):
        idx, _, ok = owner._resolve_special(400, torch.device("cuda"), spa._META.get())
    assert ok and idx.tolist() == [0, 100, 200, 300]


@gpu
def test_epo_kernels_torch_disables_sparse(monkeypatch):
    """``EPO_KERNELS=torch`` bypasses the sparse kernel cleanly."""
    monkeypatch.setenv("EPO_KERNELS", "torch")
    m = _Attention()
    owner = spa.install([m], 0, spa.SparseAttention(min_tokens=100))
    q, k, v = _qkv(4, 100)
    with spa.frames(4):
        out = m(q, k, v)
    assert owner.calls == 0
    assert torch.equal(out, F.scaled_dot_product_attention(q, k, v))


def test_import_without_triton():
    """Importing ``wrapper.sparse_attention`` never imports Triton (Mac/CPU safe)."""
    import subprocess

    src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    code = (
        "import sys\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        "sys.modules['triton'] = None\n"
        "sys.modules['triton.language'] = None\n"
        "from epo.wrapper import sparse_attention as spa\n"
        "cfg = spa.SparseAttention()\n"
        "assert cfg.groups == 512 and cfg.select == 0.03 and cfg.special == 'all'\n"
        "assert 'triton' not in {k for k, v in sys.modules.items() if v is not None}\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_two_installs_isolated_in_shared_frames():
    """Two installations with different layouts do not collide in ``_META``."""
    a = spa.install([], 1)
    b = spa.install([], 2)
    with spa.frames(2):
        meta = spa._META.get()
        idx_a, _, ok_a = a._resolve_special(10, torch.device("cpu"), meta)
        idx_b, _, ok_b = b._resolve_special(10, torch.device("cpu"), meta)
    assert ok_a and idx_a.tolist() == [0, 5]
    assert ok_b and idx_b.tolist() == [0, 1, 5, 6]


def test_int32_offset_guard():
    """Tensors whose element offsets exceed int32 are rejected before kernel launch."""
    huge = torch.empty_strided(
        (1, 16, 800_000, 64), (0, 64, 3072, 1), dtype=torch.bfloat16, device="meta"
    )
    assert not spa.fits_int32_offsets(huge, huge, huge)
    small = torch.empty_strided(
        (1, 16, 100_000, 64), (0, 64, 3072, 1), dtype=torch.bfloat16, device="meta"
    )
    assert spa.fits_int32_offsets(small, small, small)


@gpu
def test_cache_reuse_matches_uncached_plan():
    """Second layer in a shared ``frames()`` block is bit-identical to uncached."""
    from epo.triton_dev import sparse_attention as sa

    m = _Attention()
    cfg = spa.SparseAttention(
        min_tokens=100, groups=16, key_clusters=16, select=0.2,
        special="all", tail_correction=True,
    )  # fmt: skip
    owner = spa.install([m], 5, cfg)
    q, k, v = _qkv(8, 100)
    with spa.frames(8):
        out1 = m(q, k, v)
        out2 = m(q, k, v)
    idx = spa.frame_start(5)(q.shape[2], 8, q.device)
    p = sa.plan(
        q, k, v, idx, 0.2, groups=16, key_clusters=16,
        compressed=True, tail_correction=True,
    )  # fmt: skip
    out_uncached = sa.attend(q, k, v, p)
    assert owner.calls == 2
    assert torch.equal(out1, out2) and torch.equal(out2, out_uncached)


@gpu
def test_requires_grad_falls_back_to_native_sdpa():
    """Tensors requiring gradients bypass sparse attention and backprop cleanly."""
    m = _Attention()
    owner = spa.install([m], 0, spa.SparseAttention(min_tokens=100))
    q, k, v = (t.detach().requires_grad_(True) for t in _qkv(4, 100))
    with spa.frames(4):
        out = m(q, k, v)
    out.sum().backward()
    assert owner.calls == 0 and q.grad is not None


@gpu
def test_layer_overrides_routes_per_layer_config():
    """layer_overrides applies a custom SparseAttention only to the named layer."""
    m0, m1 = _Attention(), _Attention()
    ov = spa.SparseAttention(
        min_tokens=100, groups=32, key_clusters=16, select=0.5, special="all"
    )
    base = spa.SparseAttention(
        min_tokens=100,
        groups=16,
        key_clusters=16,
        select=0.2,
        special="all",
        layer_overrides=((1, ov),),
    )
    ref = _Attention()
    spa.install([m0, m1], 5, base)
    spa.install([ref], 5, ov)
    q, k, v = _qkv(8, 100)
    with spa.frames(8):
        out0 = m0(q, k, v)
        out1 = m1(q, k, v)
        out_ref = ref(q, k, v)
    assert torch.equal(out1, out_ref)
    assert not torch.equal(out0, out1)
    with pytest.raises(ValueError):
        spa.SparseAttention(layer_overrides=((True, ov),))
    with pytest.raises(ValueError):
        spa.SparseAttention(layer_overrides=((0, base),))
