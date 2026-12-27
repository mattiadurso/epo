"""With in_place_register_blocks=False, the fused path keeps every aggregator state observable."""

import pytest
import torch

pytest.importorskip("loopmap")
from loopmap.models.loopmap import LoopMap  # noqa: E402

from epo.triton_dev.wrapper.vggt_omega_fused import qk_norm_rope  # noqa: E402
from epo.wrapper.vggt_omega_wrapper import (  # noqa: E402
    _use_fused_blocks,
    _use_fused_rope,
)


def _observe(agg):
    """Wrap the aggregator's two per-block steps; return the list they fill."""
    states = []
    run_frame, run_inter = agg._run_frame_block, agg._run_inter_frame_attention_block

    def frame_step(*args):
        tokens, frame_tokens = run_frame(*args)
        states.append((frame_tokens, frame_tokens.clone()))
        return tokens, frame_tokens

    def inter_step(*args):
        tokens = run_inter(*args)
        states.append((tokens, tokens.clone()))
        return tokens

    agg._run_frame_block, agg._run_inter_frame_attention_block = frame_step, inter_step
    return states


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("in_place", [False, True])
def test_aggregator_states_observable(in_place):
    """Off: 2 * depth states, none changed later. On: register blocks are hidden."""
    torch.manual_seed(0)
    model = LoopMap().cuda().eval()
    for module in model.modules():
        if getattr(module, "bias_mask", None) is not None:
            module.bias_mask.zero_()
    states = _observe(model.aggregator)
    _use_fused_blocks(
        model,
        sage=True,
        layers_pkg="loopmap.models.layers",
        in_place_register_blocks=in_place,
    )
    images = torch.rand(1, 3, 3, 208, 304, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        replay = model.initialize_latent_state(images)
        model.refine_latent_once(images, replay, None)

    depth = model.aggregator.depth
    if in_place:
        assert len(states) < 2 * depth
        return
    assert len(states) == 2 * depth
    for kept, snapshot in states:
        assert torch.equal(kept, snapshot)


def _zero_bias_masks(model):
    """Zero NaN-initialized QKV bias masks on fresh random-weight LoopMap models."""
    for module in model.modules():
        if getattr(module, "bias_mask", None) is not None:
            module.bias_mask.zero_()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_loopmap_image_encoder_fused_bit_exact():
    """``_use_fused_blocks`` fuses LoopMap's 24 ViT-L blocks + RoPE bit-identically."""
    torch.manual_seed(0)
    model = LoopMap().cuda().eval()
    _zero_bias_masks(model)
    images = torch.rand(1, 2, 3, 208, 304, device="cuda")

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = model.image_encoder(images)

    _use_fused_blocks(
        model,
        sage=False,
        layers_pkg="loopmap.models.layers",
        in_place_register_blocks=False,
    )
    blocks = model.image_encoder.patch_embed.blocks
    assert all("_forward_list" in b.__dict__ for b in blocks)
    assert all("compute_attention" in b.attn.__dict__ for b in blocks)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.image_encoder(images)
    assert torch.equal(ref, out)

    # Training mode must fall back cleanly to autograd-capable PyTorch attention.
    model.train()
    x = torch.rand(1, 1, 3, 128, 128, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = model.image_encoder(x)
    y.sum().backward()
    assert x.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_loopmap_fused_rope_layers_pkg():
    """``_use_fused_rope`` wraps LoopMap attentions when given ``layers_pkg``."""
    torch.manual_seed(1)
    model = LoopMap().cuda().eval()
    _zero_bias_masks(model)
    images = torch.rand(1, 2, 3, 208, 304, device="cuda")

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = model.image_encoder(images)

    _use_fused_rope(model, layers_pkg="loopmap.models.layers")
    blocks = model.image_encoder.patch_embed.blocks
    assert all("compute_attention" in b.attn.__dict__ for b in blocks)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.image_encoder(images)
    assert torch.equal(ref, out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("nhd", [False, True])
def test_qk_norm_rope_without_norm_bit_exact(nhd):
    """``qk_norm_rope(..., norm=None)`` matches PyTorch fp32 RoPE bit-for-bit."""
    from loopmap.models.layers.attention import SelfAttention

    torch.manual_seed(2)
    B, N, H, D, prefix = 2, 37, 16, 64, 5
    qkv = torch.randn(B, N, 3 * H * D, device="cuda", dtype=torch.bfloat16)
    sin = torch.randn(N - prefix, D, device="cuda", dtype=torch.float32)
    cos = torch.randn(N - prefix, D, device="cuda", dtype=torch.float32)

    attn = SelfAttention(H * D, num_heads=H, use_qk_norm=False).cuda().eval()
    q_ref, k_ref, _ = torch.unbind(qkv.reshape(B, N, 3, H, D), 2)
    q_ref, k_ref = attn.apply_rope(
        q_ref.transpose(1, 2), k_ref.transpose(1, 2), (sin, cos)
    )

    q_out = qk_norm_rope(qkv, 0, None, H, (sin, cos), nhd=nhd)
    k_out = qk_norm_rope(qkv, 1, None, H, (sin, cos), nhd=nhd)
    assert torch.equal(q_ref, q_out)
    assert torch.equal(k_ref, k_out)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("train_mode", [True, False])
def test_fused_rope_and_blocks_preserve_qk_gradients(train_mode):
    """Grad-enabled runs fall back cleanly even when rope + blocks are both wrapped."""
    torch.manual_seed(3)
    model = LoopMap().cuda()
    _zero_bias_masks(model)
    model.train(train_mode)
    x = torch.rand(1, 1, 3, 128, 128, device="cuda")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        model.image_encoder(x).sum().backward()
    blk0 = model.image_encoder.patch_embed.blocks[0]
    ref_grad = blk0.attn.qkv.weight.grad.clone()

    model.zero_grad()
    _use_fused_rope(model, layers_pkg="loopmap.models.layers")
    _use_fused_blocks(
        model,
        sage=False,
        layers_pkg="loopmap.models.layers",
        in_place_register_blocks=False,
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model.image_encoder(x).sum().backward()
    got_grad = blk0.attn.qkv.weight.grad
    q_g, k_g, v_g = got_grad.chunk(3, dim=0)
    assert q_g.norm().item() > 0.0
    assert k_g.norm().item() > 0.0
    assert v_g.norm().item() > 0.0
    assert torch.equal(ref_grad, got_grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_fast_fused_block_casts_masked_qkv_and_fuses_outside_autocast():
    """``fast=True`` casts ``LinearKMaskedBias`` to bf16 and fuses outside autocast."""
    torch.manual_seed(4)
    model = LoopMap().cuda().eval()
    _zero_bias_masks(model)
    _use_fused_blocks(
        model,
        sage=False,
        layers_pkg="loopmap.models.layers",
        in_place_register_blocks=False,
        fast=True,
    )
    blk0 = model.image_encoder.patch_embed.blocks[0]
    assert blk0.attn.qkv.weight.dtype == torch.bfloat16

    x = torch.randn(2, 16, 1024, device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        out_no_ac = blk0(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out_ac = blk0(x)
    assert torch.equal(out_no_ac, out_ac)
