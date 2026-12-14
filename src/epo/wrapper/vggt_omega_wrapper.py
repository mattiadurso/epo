"""Standalone VGGT-Omega wrapper for EPO.

Drop-in replacement for ``wrapper.vggt_wrapper.VGGTWrapper``: same constructor
arguments, same ``forward`` signature, and the same
``(ff_data, reconstruction, depths)`` return contract, so the two models can
be swapped by changing only the import. Runs against the pristine
``third_party/vggt-omega`` checkout (facebookresearch/vggt-omega); the
NumPy→pycolmap conversion is EPO's own (``to_colmap``).

Differences from ``VGGTWrapper``:
- Model class is ``VGGTOmega`` instead of ``VGGT``.
- Native square resolution is 512 (patch size 16) instead of VGGT's 518.
- Inference is a single ``model(images)`` dict call; the 9D pose encoding
  (translation, quaternion, FoV) is decoded via ``encoding_to_camera``
  instead of ``pose_encoding_to_extri_intri``.
- VGGT-Omega has no bundle-adjustment path, so ``use_ba=True`` raises
  ``NotImplementedError`` (as in ``DA3Wrapper`` / ``DVLTWrapper``) and this
  module never needs lightglue.

The checkpoint (``vggt_omega_1b_512.pt``) is gated on Hugging Face
(https://huggingface.co/facebook/VGGT-Omega), so pass a local path.

Used via ``from epo.wrapper.vggt_omega_wrapper import VGGTOmegaWrapper``.
"""

import os
import sys

from epo import REPO_ROOT
from epo.wrapper.deps import ensure_deps

# epo.online and epo.reloc import this module at their top: a clone without
# --recursive gets the submodules below before they are imported.
ensure_deps("vggt_omega")

# Make the pristine vggt-omega submodule importable as ``vggt_omega``, the
# pristine vggt submodule importable as ``vggt`` (shared vggsfm-derived
# loading/geometry helpers), the SageAttention submodule importable as
# ``sageattention`` (pinned to its 1.0.6 release) — regardless of caller CWD.
for _p in (
    os.path.join(REPO_ROOT, "third_party", "vggt-omega"),
    os.path.join(REPO_ROOT, "third_party", "vggt"),
    os.path.join(REPO_ROOT, "third_party", "SageAttention"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import threading  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from vggt_omega.models import VGGTOmega  # noqa: E402
from vggt_omega.utils.pose_enc import encoding_to_camera  # noqa: E402

from epo.triton_dev.dispatch import on_triton  # noqa: E402
from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402


def _use_sage_attention(aggregator, min_tokens: int = 8192) -> None:
    """Run the aggregator's long-sequence attention with SageAttention.

    Wraps ``compute_attention`` of every inter-frame block: sequences longer
    than ``min_tokens`` (the global blocks, S x 1041 tokens; the register
    blocks' S x 17 and the frame blocks stay on SDPA, where Sage is no
    faster) go to ``sageattention.sageattn`` in the dtype SDPA would run in
    under autocast. Source: SageAttention, Zhang et al., ICLR 2025.
    """
    from sageattention import sageattn

    def wrap(attn):
        orig = attn.compute_attention

        def compute_attention(qkv, attn_bias=None, rope=None):
            if qkv.shape[1] <= min_tokens:
                return orig(qkv, attn_bias=attn_bias, rope=rope)
            assert attn_bias is None
            B, N, _ = qkv.shape
            C = attn.qkv.in_features
            q, k, v = torch.unbind(
                qkv.reshape(B, N, 3, attn.num_heads, C // attn.num_heads), 2
            )
            q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
            if attn.use_qk_norm:
                q, k = attn.q_norm(q), attn.k_norm(k)
            if rope is not None:
                q, k = attn.apply_rope(q, k, rope)
            dt = (
                v.dtype
                if v.dtype in (torch.bfloat16, torch.float16)
                else torch.bfloat16
            )
            x = sageattn(
                q.to(dt), k.to(dt), v.to(dt), tensor_layout="HND", is_causal=False
            )
            return x.transpose(1, 2).reshape(B, N, C).to(qkv.dtype)

        attn.compute_attention = compute_attention

    for blk in aggregator.inter_frame_blocks:
        wrap(blk.attn)


def _use_fused_rope(model) -> None:
    """Apply the rotary position embedding of every attention that has one
    (the DINOv3 patch embedder's 24 blocks and the aggregator's 24 frame
    blocks) in one Triton pass per ``q`` / ``k``
    (:func:`triton_dev.wrapper.vggt_omega_wrapper.rope_bf16_triton`).

    PyTorch's chain runs seven elementwise kernels over float32 copies
    (products, negation, two concatenations, the sum, then autocast's
    cast to bfloat16 for SDPA). The pass rounds as that chain does and
    writes the bfloat16 tensor SDPA would read, so the outputs are
    bit-identical. Calls without RoPE, outside bfloat16 autocast or with
    other dtypes take the original path.
    """
    from vggt_omega.models.layers.attention import SelfAttention

    from epo.triton_dev.wrapper.vggt_omega_wrapper import rope_bf16_triton

    def wrap(attn):
        orig = attn.compute_attention

        def compute_attention(qkv, attn_bias=None, rope=None):
            ok = (
                rope is not None
                and attn_bias is None
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and qkv.dtype == torch.bfloat16
                and rope[0].dtype == torch.float32
            )
            if not ok:
                return orig(qkv, attn_bias=attn_bias, rope=rope)
            B, N, _ = qkv.shape
            C = attn.qkv.in_features
            q, k, v = torch.unbind(
                qkv.reshape(B, N, 3, attn.num_heads, C // attn.num_heads), 2
            )
            q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
            if attn.use_qk_norm:
                q, k = attn.q_norm(q), attn.k_norm(k)
            sin, cos = rope
            q, k = rope_bf16_triton(q, sin, cos), rope_bf16_triton(k, sin, cos)
            x = F.scaled_dot_product_attention(q, k, v)
            return x.transpose(1, 2).reshape([B, N, C])

        attn.compute_attention = compute_attention

    for module in model.modules():
        if isinstance(module, SelfAttention):
            wrap(module)


def _import_loader_modules() -> None:
    """Import the torchvision modules the image loaders use (run on a thread
    by ``__init__``; a later ``import`` of the same module waits for it).
    """
    try:
        import torchvision.io  # noqa: F401
        import torchvision.transforms.v2.functional  # noqa: F401
    except Exception:  # noqa: BLE001 - the loaders import them again anyway
        pass


# Rows per in-place GELU call (_lean_mlp).
GELU_ROWS = 32768


def _lean_mlp(mlp, x):
    """``mlp(x)`` with its GELU applied in place, ``GELU_ROWS`` tokens at a time.

    A block's MLP held fc1's 4x-wide output and GELU's at once, for every
    token of every frame: 4.4 GB at 400 images, the network's peak. GELU
    acts on each value alone, so writing it back into fc1's output is
    bit-exact; fc1 and fc2 stay single calls (splitting them by rows lets
    cuBLAS pick other kernels, which round differently).
    """
    if not (
        type(mlp.act) is torch.nn.GELU
        and isinstance(mlp.drop, torch.nn.Dropout)
        and not mlp.training
    ):
        return mlp(x)
    h = mlp.fc1(x)
    flat = h.view(-1, h.shape[-1])
    for lo in range(0, flat.shape[0], GELU_ROWS):
        flat[lo : lo + GELU_ROWS] = mlp.act(flat[lo : lo + GELU_ROWS])
    return mlp.fc2(h)


def _use_fused_blocks(
    model,
    sage: bool,
    min_tokens: int = 8192,
    layers_pkg: str = "vggt_omega.models.layers",
    in_place_register_blocks: bool = True,
) -> None:
    """Run the transformer blocks' non-matrix work in fused Triton passes,
    bit-identical to PyTorch's (:mod:`triton_dev.wrapper.vggt_omega_fused`).

    Per block (DINOv3 encoder, frame and inter-frame blocks, under bfloat16
    autocast): ``norm1`` + the bfloat16 cast of the following linear in one
    pass; ``x + ls1(attn)`` + ``norm2`` + cast in one pass writing both the
    float32 residual and the bfloat16 input of ``fc1``; ``x + ls2(mlp)`` in
    one pass. PyTorch runs these as seven kernels (LayerScale multiply,
    residual add, float32 LayerNorm, cast, twice, and the last add).
    In the attentions with Q/K normalisation (the aggregator's): ``q`` and
    ``k`` read straight from the ``qkv`` output, LayerNorm per head, RoPE
    where the block has it, cast to bfloat16 and laid out ``(B, H, N, D)``
    in one pass each, where PyTorch casts to float32, normalises, and then
    applies RoPE (``rope_bf16_triton``) or casts back; the attention kernel
    (SageAttention over ``min_tokens`` in the inter-frame blocks when
    ``sage``, PyTorch's SDPA otherwise) is the one the unfused model runs.
    Anything outside that contract (no autocast, other dtypes or layouts,
    training mode) takes the original path.
    ``in_place_register_blocks`` adds :func:`_use_in_place_register_blocks`.
    Turn it off to observe the aggregator's per-block states (method wrappers
    or kept references to a frame block's output): that path skips wrappers
    installed before it on register blocks and overwrites the frame block's
    output in place.
    """
    import importlib

    SelfAttention = importlib.import_module(f"{layers_pkg}.attention").SelfAttention
    SelfAttentionBlock = importlib.import_module(
        f"{layers_pkg}.block"
    ).SelfAttentionBlock
    LayerScale = importlib.import_module(f"{layers_pkg}.layer_scale").LayerScale

    from epo.triton_dev.wrapper.vggt_omega_fused import (
        block_norm,
        qk_norm_rope,
        residual,
    )

    if sage:
        from sageattention import sageattn

    def bf16_autocast():
        return (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )

    def norm_ok(norm, width):
        return (
            type(norm) is torch.nn.LayerNorm
            and tuple(norm.normalized_shape) == (width,)
            and norm.weight is not None
            and norm.bias is not None
            and norm.weight.dtype == torch.float32
        )

    def ls_ok(ls):
        return type(ls) is torch.nn.Identity or (
            isinstance(ls, LayerScale)
            and not ls.inplace
            and ls.gamma.dtype == torch.float32
        )

    def gamma(ls):
        return ls.gamma if isinstance(ls, LayerScale) else None

    def wrap_block(blk):
        orig = blk._forward_list

        def _forward_list(x_list, rope_list=None):
            if rope_list is None:
                rope_list = [None] * len(x_list)
            if (
                blk.training
                or not bf16_autocast()
                or any(
                    x.dtype not in (torch.float32, torch.bfloat16)
                    or not x.is_contiguous()
                    or x.shape[-1] != 1024
                    for x in x_list
                )
            ):
                return orig(x_list, rope_list=rope_list)
            out = []
            for x, rope in zip(x_list, rope_list, strict=True):
                _, n1 = block_norm(x, blk.norm1)
                a = blk.attn(n1, rope=rope)
                if a.dtype != torch.bfloat16 or not a.is_contiguous():
                    xa = x + blk.ls1(a)
                    out.append(xa + blk.ls2(blk.mlp(blk.norm2(xa))))
                    continue
                xa, n2 = block_norm(x, blk.norm2, a, gamma(blk.ls1))
                m = _lean_mlp(blk.mlp, n2)
                if m.dtype != torch.bfloat16 or not m.is_contiguous():
                    out.append(xa + blk.ls2(m))
                    continue
                out.append(residual(xa, m, gamma(blk.ls2)))
            return out

        blk._forward_list = _forward_list

    def wrap_attention(attn, use_sage):
        orig = attn.compute_attention
        H = attn.num_heads

        def compute_attention(qkv, attn_bias=None, rope=None):
            if (
                attn_bias is not None
                or not bf16_autocast()
                or qkv.dtype != torch.bfloat16
                or not qkv.is_contiguous()
                or (rope is not None and rope[0].dtype != torch.float32)
            ):
                return orig(qkv, attn_bias=attn_bias, rope=rope)
            B, N, C3 = qkv.shape
            C = C3 // 3
            # q / k in token-major (B, N, H, 64) memory: FlashAttention then
            # writes its output there too and SageAttention runs its "NHD"
            # layout, so the final (B, N, C) reshape is a view, not a copy
            # (same values: neither kernel's arithmetic depends on strides)
            q = qk_norm_rope(qkv, 0, attn.q_norm, H, rope, nhd=True)
            k = qk_norm_rope(qkv, 1, attn.k_norm, H, rope, nhd=True)
            v = qkv.reshape(B, N, 3, H, C // H)[:, :, 2].transpose(1, 2)
            if use_sage and rope is None and N > min_tokens:
                x = sageattn(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                    tensor_layout="NHD", is_causal=False,
                )  # fmt: skip
                return x.reshape([B, N, C])
            x = F.scaled_dot_product_attention(q, k, v)
            return x.transpose(1, 2).reshape([B, N, C])

        attn.compute_attention = compute_attention

    agg = model.aggregator
    if in_place_register_blocks:
        _use_in_place_register_blocks(agg)
    patch_blocks = getattr(getattr(agg, "patch_embed", None), "blocks", ())
    groups = (
        (patch_blocks, False),
        (agg.frame_blocks, False),
        (agg.inter_frame_blocks, sage),
    )
    for blocks, use_sage in groups:
        for blk in blocks:
            if not isinstance(blk, SelfAttentionBlock):
                continue
            if (
                norm_ok(blk.norm1, 1024)
                and norm_ok(blk.norm2, 1024)
                and ls_ok(blk.ls1)
                and ls_ok(blk.ls2)
            ):
                wrap_block(blk)
            a = blk.attn
            if (
                isinstance(a, SelfAttention)
                and a.use_qk_norm
                and a.qkv.in_features == 1024
                and a.num_heads == 16
                and norm_ok(a.q_norm, 64)
                and norm_ok(a.k_norm, 64)
            ):
                wrap_attention(a, use_sage)


def _use_in_place_register_blocks(agg) -> None:
    """The aggregator's register-only inter-frame blocks (2, 6, 9, 14, 20)
    run on the camera and register tokens only and give the patch tokens back
    unchanged; the module splits the token tensor into two copies and joins
    them with two concatenations (three full copies). Here the block's output
    is written over the first ``patch_token_start`` tokens of each frame of
    ``tokens``, which is the frame block's fresh output and not used again,
    except at a cached (tap) index, which keeps the module's path. Same values.
    Not for callers that observe per-block states: on register blocks it skips
    any ``_run_inter_frame_attention_block`` wrapper installed before it, and it
    changes the frame block's output in place.
    """
    original = agg._run_inter_frame_attention_block
    pts = agg.patch_token_start
    taps = agg.cached_layer_indices

    def run(
        tokens,
        batch_size,
        num_frames,
        num_tokens,
        embed_dim,
        block_idx,
        attention_type=None,
    ):
        attn_type = (
            agg.inter_frame_attention_types[block_idx]
            if attention_type is None
            else attention_type
        )
        if attn_type != "register" or block_idx in taps or not tokens.is_contiguous():
            if attention_type is None:
                return original(
                    tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx
                )
            return original(tokens, batch_size, num_frames, num_tokens, embed_dim,
                            block_idx, attention_type)  # fmt: skip
        tokens = tokens.view(batch_size, num_frames, num_tokens, embed_dim)
        cam = tokens[:, :, :pts].reshape(batch_size, num_frames * pts, embed_dim)
        cam = agg.inter_frame_blocks[block_idx](cam, None)
        tokens[:, :, :pts] = cam.view(batch_size, num_frames, pts, embed_dim)
        return tokens

    agg._run_inter_frame_attention_block = run


def _use_fused_dense_head(model, frames_chunk_size: int = 8) -> bool:
    """Run the dense (depth) head's elementwise chains in fused Triton passes,
    bit-identical to the module (:mod:`triton_dev.wrapper.vggt_omega_fused`).

    Every cuDNN convolution keeps its shapes, layout and dtype and only drops
    its bias, which PyTorch adds in a separate pass anyway; the bias, the
    positional embedding, the fusion blocks' residual sums and the ReLUs that
    follow are one pass each, the positional embedding is computed once per
    size instead of once per call, the depth / confidence tail (bias, pixel
    shuffle, ``exp``, ``1 +``) writes straight into the outputs, so the
    8-frame chunks are not concatenated, and the image chunk is not copied
    (only its shape is read). The tap LayerNorms stay PyTorch's. Installed
    only after a random self-check matches the module bit for bit; anything
    outside the contract (batch > 1, other layers) calls the module.

    Returns:
        Whether the fused head was installed.
    """
    import types

    from vggt_omega.models.heads.dense_head import custom_interpolate
    from vggt_omega.models.heads.utils import create_uv_grid, position_grid_to_embed

    from epo.triton_dev.wrapper.vggt_omega_fused import head_ew, head_tail

    head = getattr(model, "dense_head", None)
    if head is None:
        return False
    s = head.scratch
    blocks = [s.refinenet1, s.refinenet2, s.refinenet3, s.refinenet4]
    units = [b.resConfUnit2 for b in blocks] + [b.resConfUnit1 for b in blocks[:3]]
    ok = (
        all(isinstance(u.activation, torch.nn.ReLU) for u in units)
        and all(u.conv1.bias is not None and u.conv2.bias is not None for u in units)
        and all(isinstance(p, torch.nn.Conv2d) and p.bias is not None for p in head.projects)
        and head.proj.bias is not None and head.proj_conf.bias is not None
        and head.proj.out_channels == head.final_shuffle_factor**2
    )  # fmt: skip
    if not ok:
        return False
    original = head.forward
    R = head.final_shuffle_factor
    pos_cache = {}

    def conv(m, x):
        return F.conv2d(x, m.weight, None, m.stride, m.padding, m.dilation, m.groups)

    def pos(x, width, height):
        """``DenseHead._apply_pos_embed``'s embedding, as a (C, h, w) image."""
        key = (tuple(x.shape[1:]), width, height, x.device)
        if key not in pos_cache:
            pe = create_uv_grid(
                x.shape[-1], x.shape[-2], aspect_ratio=width / height,
                dtype=x.dtype, device=x.device,
            )  # fmt: skip
            pe = position_grid_to_embed(pe, x.shape[1]) * 0.1
            pos_cache[key] = pe.permute(2, 0, 1).contiguous()
        return pos_cache[key]

    def unit(u, relu_x, x, o=None, ob=None, want_relu=False):
        """``ResidualConvUnit`` from ``relu(x)``: ``(c2 + b2) + x`` (with
        ``o (+ ob)`` added first-operand, as ``FeatureFusionBlock`` sums).
        """
        _, h = head_ew(conv(u.conv1, relu_x), b=u.conv1.bias, y=False, z=True)
        return head_ew(
            conv(u.conv2, h), b=u.conv2.bias, r=x, o=o, ob=ob, y=True, z=want_relu
        )

    def fusion(blk, x, xb, residual, size):
        """``FeatureFusionBlock`` with ``x`` = the previous block's out_conv
        output minus its bias ``xb``; returns this block's the same way.
        """
        if blk.has_residual:
            output, relu_out = unit(
                blk.resConfUnit1, torch.relu(residual), residual, o=x, ob=xb,
                want_relu=True,
            )  # fmt: skip
        else:
            output, relu_out = x, torch.relu(x)
        output, _ = unit(blk.resConfUnit2, relu_out, output)
        output = custom_interpolate(
            output, size=size, mode="bilinear", align_corners=True
        )
        return conv(blk.out_conv, output), blk.out_conv.bias

    def chunk(tokens_list, num_frames, height, width, pts, f0, f1, depth, conf):
        patch_h, patch_w = height // head.patch_size, width // head.patch_size
        feats = []
        for i, layer_idx in enumerate(head.intermediate_layer_idx):
            x = tokens_list[layer_idx][:, :, pts:][:, f0:f1]
            if x.dtype != torch.float32:
                x = x.float()
            x = x.reshape(f1 - f0, -1, x.shape[-1])
            x = head.norm(x)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            c = conv(head.projects[i], x)
            x, _ = head_ew(c, b=head.projects[i].bias, p=pos(c, width, height))
            feats.append(head.resize_layers[i](x))
        l1, l2, l3, l4 = (getattr(s, f"layer{k}_rn")(f) for k, f in enumerate(feats, 1))
        out, ob = fusion(s.refinenet4, l4, None, None, l3.shape[2:])
        out, ob = fusion(s.refinenet3, out, ob, l3, l2.shape[2:])
        out, ob = fusion(s.refinenet2, out, ob, l2, l1.shape[2:])
        out, ob = fusion(s.refinenet1, out, ob, l1, l1.shape[2:])
        fused, _ = head_ew(out, b=ob, p=pos(out, width, height))
        head_tail(conv(head.proj, fused), head.proj.bias, depth[0, f0:f1], R, False)
        head_tail(
            conv(head.proj_conf, fused), head.proj_conf.bias, conf[0, f0:f1], R, True
        )

    def forward(
        aggregated_tokens_list,
        images,
        patch_token_start,
        frames_chunk_size=frames_chunk_size,
    ):
        B, S, _, height, width = images.shape
        if (
            B != 1 or patch_token_start is None or torch.is_grad_enabled()
            or any(aggregated_tokens_list[i] is None for i in head.intermediate_layer_idx)
        ):  # fmt: skip
            return original(
                aggregated_tokens_list, images, patch_token_start, frames_chunk_size
            )
        depth = torch.empty(B, S, height, width, 1, device=images.device)
        conf = torch.empty(B, S, height, width, device=images.device)
        step = (
            S
            if frames_chunk_size is None or frames_chunk_size >= S
            else frames_chunk_size
        )
        for f0 in range(0, S, step):
            chunk(aggregated_tokens_list, S, height, width, patch_token_start,
                  f0, min(f0 + step, S), depth, conf)  # fmt: skip
        return depth, conf

    # self-check on random tokens (two frames, 64 x 96, chunks of one and
    # two frames): installed only if both outputs match the module bit for bit
    gen = torch.Generator(device=head.norm.weight.device).manual_seed(0)
    dev = head.norm.weight.device
    toks = [None] * (max(head.intermediate_layer_idx) + 1)
    for i in head.intermediate_layer_idx:
        toks[i] = torch.randn(
            1, 2, 17 + 24, head.norm.normalized_shape[0], device=dev, generator=gen
        )
    imgs = torch.zeros(1, 2, 3, 64, 96, device=dev)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for fc in (1, 8):
            ref = original(toks, imgs, 17, fc)
            new = forward(toks, imgs, 17, fc)
            if not all(torch.equal(a, b) for a, b in zip(ref, new, strict=False)):
                print("fused dense head differs from the module: not installed")
                return False
    head.forward = types.MethodType(lambda self, *a, **k: forward(*a, **k), head)
    return True


class VGGTOmegaWrapper(BaseWrapper):
    """Wrapper class for VGGT-Omega model to perform 3D reconstruction from images.

    Its input (:meth:`BaseWrapper._load_inputs`): ``"aspect"`` is VGGT-Omega's
    own ``"balanced"`` shape (aspect ratio kept, about 1024 tokens of 16 px,
    624 x 416 for 3:2 at 416); ``"square"`` a black-padded
    ``resolution``-sided square.
    """

    PATCH = 16
    CENTRED_PRINCIPAL_POINT = True
    FRAMING = {"uniform": "aspect", "mixed": "square"}

    def __init__(
        self,
        model_path: str,
        cuda_id: int = 0,
        seed: int = 42,
        oom_safe: bool = False,
        global_attention: str = "sage",
        framing: str = "auto",
        resolution: int = 512,
        fused_blocks: bool = True,
        fused_rope: bool = True,
        weights_require_grad: bool = False,
    ):
        """Initialize the VGGT-Omega wrapper.

        Args:
            model_path: Path to the VGGT-Omega weights (a local ``.pt``
                checkpoint, e.g. ``vggt_omega_1b_512.pt``). A URL is also
                accepted and downloaded/cached via ``torch.hub``.
            cuda_id: CUDA device index (CPU fallback if unavailable).
            seed: Random seed for reproducibility.
            oom_safe: Part of the shared wrapper interface (``run_for_dataset.py``
                passes it); inert here — the model is held for the whole run.
            global_attention: Kernel of the aggregator's global (all-frames)
                attention, 19 of its 48 blocks and ~70 % of the network's
                time. ``"flash"`` is PyTorch's SDPA (FlashAttention-2, bf16;
                at the 4090's bf16 peak). ``"sage"`` is SageAttention
                (INT8 Q/K, Zhang et al., ICLR 2025, the
                ``third_party/SageAttention`` submodule): 1.9x on those blocks, ~35 % of the network
                wall, at a quantisation error well above bf16's — accepted
                only if the six-dataset gate holds.
            framing: The input: ``"aspect"``, ``"square"`` or ``"auto"``
                (by the scene's aspect ratios, ``FRAMING``); see
                :meth:`BaseWrapper._load_inputs`.
            resolution: Side of the input's pixel budget (VGGT-Omega's
                ``image_resolution``): 512 for ``vggt_omega_1b_512.pt``, 416
                for ``vggt_omega_1b_416_reproduce.pt``, which was trained at a
                fixed 416 x 416 budget (upstream ``reproduction.md``).
            fused_blocks: Run the blocks' LayerNorms, residuals, LayerScales,
                casts and the attentions' Q/K normalisation in fused Triton
                passes (:func:`_use_fused_blocks`), bit-identical to the
                PyTorch chain; ``False`` keeps PyTorch's kernels.
            fused_rope: Run the RoPE of the attentions that ``fused_blocks``
                leaves to the module (all of them when it is off) in one
                bit-identical Triton pass (:func:`_use_fused_rope`); ``False``
                with ``fused_blocks=False`` and ``global_attention="flash"``
                is the stock model.
            weights_require_grad: Keep ``requires_grad`` on the weights.
                Off by default: inference never needs it, and with it
                bfloat16 autocast caches a cast copy of every weight it
                touches until the forward ends; without it each cast is
                freed after its op (peak 12.6 -> 11.0 GB on 150 images).
                Same outputs either way.
        """
        self._set_framing(framing)
        self._set_seed(seed)

        # CUDA, else Apple's GPU (MPS: a Mac; the model then runs in float32,
        # its autocast being CUDA's), else the CPU. EPO_DEVICE=cpu forces the
        # CPU (to compare the two).
        forced = os.environ.get("EPO_DEVICE")
        if forced:
            device = forced
        elif torch.cuda.is_available():
            device = f"cuda:{cuda_id}"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
        self.device = torch.device(device)

        # Configure CUDA
        if torch.cuda.is_available():
            torch.backends.cudnn.enabled = True
            # benchmark stays off: cuDNN re-tunes per distinct batch size S (so
            # a batch run pays it per scene) and measured no steady-state gain —
            # only cost, ~9s on the first forward here (150 imgs: 27.2 -> 17.1s).
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False

        # Load model. Meanwhile, on two threads: Triton's per-process cache key
        # is hashed, and the image loader's torchvision modules are imported
        # (0.4 s, most of it torch._dynamo, which torchvision.ops pulls in);
        # both overlap the weights' host-to-device copy, which releases the GIL.
        if self.device.type == "cuda":
            from epo.helpers.triton_key import prime_triton_key

            prime_triton_key()
            threading.Thread(target=_import_loader_modules, daemon=True).start()
        self.model = self._load_model(model_path)
        self.model.requires_grad_(weights_require_grad)
        # One decision for every kernel below (SageAttention's are Triton
        # too): where they cannot run the model stays PyTorch's own, with
        # flash attention.
        kernels = on_triton(torch.empty(0, device=self.device))
        sage = False
        if global_attention == "sage" and kernels:
            try:
                _use_sage_attention(self.model.aggregator)
                sage = True
            except ImportError:
                print(
                    "third_party/SageAttention missing: global attention stays on flash"
                )
        elif global_attention not in ("flash", "sage"):
            raise ValueError(
                f"global_attention must be 'flash' or 'sage', got {global_attention!r}"
            )
        if kernels:
            if fused_rope:
                _use_fused_rope(self.model)
            if fused_blocks:
                _use_fused_blocks(self.model, sage)
        # the fused dense head is checked and installed by the warm-up thread
        # (its self-check pays the first cuDNN calls there, not in __init__)
        self._fuse_head = fused_blocks and kernels

        # The checkpoint's training resolution (patch 16).
        self.vggt_fixed_resolution = resolution

        self._warm_thread = self._warm_up_async((resolution, resolution))
        print(f"VGGTOmegaWrapper initialized on {self.device}")

    def _load_model(self, model_path: str) -> VGGTOmega:
        """Load the VGGT-Omega model from a local checkpoint file or a URL."""
        self._announce_weights(model_path)
        # mmap reads the tensors straight from the file instead of copying the
        # whole checkpoint through host memory (1.40 s -> 0.06 s here); mmap
        # needs a path, so weights that are not on disk yet are downloaded
        # first.
        local_file = self._resolve_weights_file(model_path)
        if local_file is None:
            local_file = self._download_weights(model_path)
        if self.device.type == "cuda":
            # Built on the GPU, where the random initialisation that
            # load_state_dict overwrites is ~0.1 s; the meta-device build costs
            # 0.53 s, most of it the imports the meta device pulls in on first
            # use. The RNG states are restored, so nothing downstream sees the
            # initialisation; the parameters are the checkpoint's bytes.
            rng = torch.get_rng_state(), torch.cuda.get_rng_state(self.device)
            with torch.device(self.device):
                model = VGGTOmega()
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state(rng[1], self.device)
            state_dict = torch.load(local_file, map_location="cpu", mmap=True)
            model.load_state_dict(state_dict)
            model.eval()
            # buffers built from CPU constructors (torch.FloatTensor ignores the
            # default device); the parameters are already there
            model = model.to(self.device)
            return model
        # Off the GPU the module is built on the meta device: VGGTOmega()
        # otherwise spends ~3.9 s randomly initialising 1.2 B parameters on the
        # CPU; assign=True makes the mmap tensors the parameters.
        with torch.device("meta"):
            model = VGGTOmega()
        state_dict = torch.load(local_file, map_location="cpu", mmap=True)
        model.load_state_dict(state_dict, assign=True)
        # The only buffers the checkpoint does not hold (non-persistent): the
        # aggregator's ImageNet normalisation constants, still on meta.
        from vggt_omega.models.aggregator import _RESNET_MEAN, _RESNET_STD

        for name, value in (
            ("_resnet_mean", _RESNET_MEAN),
            ("_resnet_std", _RESNET_STD),
        ):
            model.aggregator.register_buffer(
                name, torch.FloatTensor(value).view(1, 1, 3, 1, 1), persistent=False
            )
        left = [n for n, t in model.state_dict().items() if t.device.type == "meta"]
        left += [n for n, b in model.named_buffers() if b.device.type == "meta"]
        assert not left, f"tensors still on the meta device: {left[:5]}"
        model.eval()
        model = model.to(self.device)
        return model

    def _square_side(self) -> int:
        """The square input's side: the checkpoint's resolution."""
        return self.vggt_fixed_resolution

    def _aspect_canvas(self, width: int, height: int) -> tuple[int, int]:
        """VGGT-Omega's own ``"balanced"`` shape for a ``width x height`` image
        (``_balanced_target_shape`` of ``vggt_omega.utils.load_fn``).
        """
        from vggt_omega.utils.load_fn import _balanced_target_shape

        h, w = _balanced_target_shape(
            height / max(width, 1), self.vggt_fixed_resolution, 16
        )
        return int(h), int(w)

    def _run_model(self, images: torch.Tensor) -> dict:
        """VGGT-Omega on the input batch: numpy extrinsic (S, 3, 4), intrinsic
        (S, 3, 3), depth (S, H, W) and confidence (S, H, W). The 9D pose
        encoding (translation, quaternion, FoV) is decoded against the input's
        frame; mixed precision is the model's own.
        """
        self._join_warm_up()
        with torch.no_grad():
            predictions = self.model(images)
        extrinsic, intrinsic = encoding_to_camera(
            predictions["pose_enc"], images.shape[-2:]
        )
        out = {
            "extrinsic": extrinsic.squeeze(0).cpu().numpy(),
            "intrinsic": intrinsic.squeeze(0).cpu().numpy(),
            "depth_map": predictions["depth"].squeeze(0).cpu().numpy().squeeze(-1),
            "depth_conf": predictions["depth_conf"].squeeze(0).cpu().numpy(),
        }
        del predictions
        torch.cuda.empty_cache()
        return out

    def _warm_up_async(self, hw):
        """The process's first forward pays ~0.5 s of one-time set-up (CUDA
        module loading, library handles, Triton kernel loads), whatever the
        number of views or the input size. A two-view forward on a background
        thread, started at the end of ``__init__``, does it while the caller
        lists and decodes the images; the outputs are unchanged (the model
        keeps no state and cuDNN does not autotune). Every forward joins it
        first (:meth:`_join_warm_up`). Returns the thread, or ``None`` once
        warm or off the GPU.
        """
        if getattr(self, "_warm", False) or self.device.type != "cuda":
            return None
        self._warm = True

        def run():
            try:
                if getattr(self, "_fuse_head", False):
                    _use_fused_dense_head(self.model)
                with torch.no_grad():
                    self.model(torch.zeros(2, 3, *hw, device=self.device))
            except Exception as err:  # noqa: BLE001 - the warm-up is optional
                print(f"warm-up forward skipped ({err!r})")

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def _join_warm_up(self) -> None:
        """Wait for the warm-up forward, if one is running."""
        thread, self._warm_thread = getattr(self, "_warm_thread", None), None
        if thread is not None:
            thread.join()

    @staticmethod
    def _unproject_masked(
        depth_map: np.ndarray,
        intrinsic: np.ndarray,
        extrinsic: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Unproject the masked pixels with vggt's point-map arithmetic.

        The same operations, dtypes and order as
        ``vggt.utils.geometry.unproject_depth_map_to_point_map`` applied to
        the full map (``depth_to_cam_coords_points`` + the closed-form SE(3)
        inverse), restricted to the selected pixels, so the points are the
        ones the full map would give, bit for bit. Returns ``points_3d``
        (P, 3) and ``points_xyf`` (P, 3) as ``BaseWrapper._unproject_masked``.
        """
        from vggt.utils.geometry import closed_form_inverse_se3

        points, xyf = [], []
        for i in range(len(depth_map)):
            v, u = np.nonzero(mask[i])
            if v.size == 0:
                continue
            fu, fv = intrinsic[i, 0, 0], intrinsic[i, 1, 1]
            cu, cv = intrinsic[i, 0, 2], intrinsic[i, 1, 2]
            d = depth_map[i][v, u]
            cam = np.stack(((u - cu) * d / fu, (v - cv) * d / fv, d), axis=-1)
            cam = cam.astype(np.float32)
            c2w = closed_form_inverse_se3(extrinsic[i][None])[0]
            points.append(np.dot(cam, c2w[:3, :3].T) + c2w[:3, 3])
            xyf.append(np.stack([u, v, np.full_like(u, i)], axis=-1).astype(np.float64))
        return np.concatenate(points, axis=0), np.concatenate(xyf, axis=0)


class VGGTOmega416Wrapper(VGGTOmegaWrapper):
    """VGGT-Omega's reproduction checkpoint (``vggt_omega_1b_416_reproduce.pt``,
    Sep 2026), at its 416 px pixel budget. Upstream retrained the model on data
    re-checked for overlap with the evaluation benchmarks and asks for this
    checkpoint in benchmark comparisons; the 512 one is for in-the-wild use
    (facebookresearch/vggt-omega README and ``reproduction.md``).
    """

    def __init__(self, model_path: str, **kwargs):
        """As :class:`VGGTOmegaWrapper`, with ``resolution=416`` by default."""
        kwargs.setdefault("resolution", 416)
        super().__init__(model_path, **kwargs)


class VGGTOmega416At512Wrapper(VGGTOmega416Wrapper):
    """The reproduction checkpoint at the 512 px budget it was not trained at
    (input-size comparison).
    """

    def __init__(self, model_path: str, **kwargs):
        """As :class:`VGGTOmega416Wrapper`, with ``resolution=512`` by default."""
        kwargs.setdefault("resolution", 512)
        super().__init__(model_path, **kwargs)


if __name__ == "__main__":
    VGGTOmegaWrapper._cli_main(
        default_model_path="https://huggingface.co/facebook/VGGT-Omega/resolve/main/vggt_omega_1b_512.pt"
    )
