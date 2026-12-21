"""Bit-exact eager FP32 DenseHead projections and fused DenseHead for VGGT-Omega.

Replaces storing four full-sequence ``(1, S, P, 2048)`` aggregator tap tensors
with:
- Pre-projected FP32 patch maps ``(S, oc[i], patch_h, patch_w)`` computed in
  ``DenseHead``'s exact 8-frame chunks as each cached layer finishes
  (``oc = [256, 512, 1024, 1024]``; preserves ``channels_last`` strides).
- Contiguous FP32 final special tokens ``(1, S, patch_token_start, 2048)``,
  consumed directly by unmodified ``CameraHead`` without casting patch tokens.

Compatible with both ``inference="triton"`` (bit-exact) and ``"triton_fast"``.
"""

from __future__ import annotations

import contextvars
import logging
import types

import torch
import torch.nn.functional as F

_LOG = logging.getLogger(__name__)
_EAGER_ACTIVE = contextvars.ContextVar("epo_omega_eager_active", default=False)


class PreProjectedTaps(list):
    """Aggregator output list carrying eager FP32 DenseHead patch chunk lists."""

    def __init__(
        self,
        depth: int,
        chunk_size: int,
        projected: dict[int, list[torch.Tensor | None]],
    ):
        super().__init__([None] * depth)
        self.chunk_size = chunk_size
        self.projected = projected


def _pos_embed(
    cache: dict, c: int, ph: int, pw: int, width: int, height: int, dtype, device
):
    """Cached ``DenseHead._apply_pos_embed`` tensor of shape ``(C, ph, pw)``."""
    from vggt_omega.models.heads.utils import create_uv_grid, position_grid_to_embed

    key = (c, ph, pw, width, height, dtype, device)
    if key not in cache:
        pe = create_uv_grid(
            pw, ph, aspect_ratio=width / height, dtype=dtype, device=device
        )
        cache[key] = (position_grid_to_embed(pe, c) * 0.1).permute(2, 0, 1).contiguous()
    return cache[key]


def _conv_nobias(m, x):
    return F.conv2d(x, m.weight, None, m.stride, m.padding, m.dilation, m.groups)


def _project_layer_eager(
    frame_tokens: torch.Tensor,
    inter_tokens: torch.Tensor,
    pts: int,
    head,
    feature_idx: int,
    height: int,
    width: int,
    chunk_size: int,
    pos_cache: dict,
) -> list[torch.Tensor]:
    """Project one cached layer's patches into exact FP32 frame chunks."""
    from epo.triton_dev.wrapper.vggt_omega_fused import head_ew

    _, num_frames, _, _ = inter_tokens.shape
    patch_h, patch_w = height // head.patch_size, width // head.patch_size
    proj = head.projects[feature_idx]
    chunks: list[torch.Tensor] = []
    with torch.autocast("cuda", enabled=False):
        pos = _pos_embed(
            pos_cache, proj.out_channels, patch_h, patch_w,
            width, height, torch.float32, inter_tokens.device,
        )  # fmt: skip
        for f0 in range(0, num_frames, chunk_size):
            f1 = min(f0 + chunk_size, num_frames)
            x = torch.cat(
                (frame_tokens[:, f0:f1, pts:], inter_tokens[:, f0:f1, pts:]), dim=-1
            )
            if x.dtype != torch.float32:
                x = x.float()
            x = head.norm(x.reshape(f1 - f0, -1, x.shape[-1]))
            x = x.permute(0, 2, 1).reshape(f1 - f0, x.shape[-1], patch_h, patch_w)
            p_out, _ = head_ew(_conv_nobias(proj, x), b=proj.bias, p=pos)
            chunks.append(p_out)
    return chunks


def _can_use_eager(model) -> bool:
    """Check whether ``model`` satisfies the fused + eager head contract."""
    head = getattr(model, "dense_head", None)
    agg = getattr(model, "aggregator", None)
    if (
        head is None
        or agg is None
        or getattr(model, "text_alignment_head", None) is not None
        or head.patch_size != agg.patch_size
    ):
        return False
    needed = set(head.intermediate_layer_idx) | {agg.depth - 1}
    if not needed.issubset(agg.cached_layer_indices):
        return False
    s = head.scratch
    blocks = [s.refinenet1, s.refinenet2, s.refinenet3, s.refinenet4]
    units = [b.resConfUnit2 for b in blocks] + [b.resConfUnit1 for b in blocks[:3]]
    return (
        all(isinstance(u.activation, torch.nn.ReLU) for u in units)
        and all(u.conv1.bias is not None and u.conv2.bias is not None for u in units)
        and all(
            isinstance(p, torch.nn.Conv2d) and p.bias is not None for p in head.projects
        )
        and head.proj.bias is not None
        and head.proj_conf.bias is not None
        and head.proj.out_channels == head.final_shuffle_factor**2
    )


def _embed_tokens(agg, images: torch.Tensor):
    """Run patch embedding, prepend camera/register tokens, and build RoPE."""
    from vggt_omega.models.aggregator import slice_expand_and_flatten

    batch_size, num_frames, num_channels, height, width = images.shape
    if num_channels != 3:
        raise ValueError(f"Expected 3 input channels, got {num_channels}")
    normed = ((images - agg._resnet_mean) / agg._resnet_std).view(
        batch_size * num_frames, num_channels, height, width
    )
    cam = slice_expand_and_flatten(agg.camera_token, batch_size, num_frames)
    reg = slice_expand_and_flatten(agg.register_token, batch_size, num_frames)
    patches = agg.patch_embed(normed)
    if isinstance(patches, dict):
        patches = patches["x_norm_patchtokens"]
    tokens = torch.cat([cam, reg, patches], dim=1)
    with torch.no_grad():
        sin, cos = agg.rope_embed(H=height // agg.patch_size, W=width // agg.patch_size)
        frame_rope = (
            sin.to(device=tokens.device, dtype=torch.float32),
            cos.to(device=tokens.device, dtype=torch.float32),
        )
    return tokens, frame_rope


def _run_aggregator_eager(
    agg, head, images: torch.Tensor, chunk_size: int, pos_cache: dict
):
    """Run ``agg`` with eager chunked FP32 DenseHead projections."""
    batch_size, num_frames, _, height, width = images.shape
    tokens, frame_rope = _embed_tokens(agg, images)
    _, num_tokens, embed_dim = tokens.shape
    tap_to_feat = {idx: i for i, idx in enumerate(head.intermediate_layer_idx)}
    projected: dict[int, list[torch.Tensor | None]] = {}
    taps = PreProjectedTaps(agg.depth, chunk_size, projected)
    pts, last_idx = agg.patch_token_start, agg.depth - 1
    for block_idx in range(agg.depth):
        tokens, frame_tokens = agg._run_frame_block(
            tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx, frame_rope
        )
        if block_idx not in tap_to_feat and block_idx != last_idx:
            frame_tokens = None
        tokens = agg._run_inter_frame_attention_block(
            tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx,
            agg.inter_frame_attention_types[block_idx],
        )  # fmt: skip
        if block_idx in tap_to_feat:
            projected[block_idx] = _project_layer_eager(
                frame_tokens, tokens, pts, head, tap_to_feat[block_idx],
                height, width, chunk_size, pos_cache,
            )  # fmt: skip
        if block_idx == last_idx:
            taps[last_idx] = (
                torch.cat((frame_tokens[:, :, :pts], tokens[:, :, :pts]), dim=-1)
                .float()
                .contiguous()
            )
        frame_tokens = None
    return taps, pts


def _run_fusion_unit(u, relu_x, x, o=None, ob=None, want_relu=False):
    from epo.triton_dev.wrapper.vggt_omega_fused import head_ew

    _, h = head_ew(_conv_nobias(u.conv1, relu_x), b=u.conv1.bias, y=False, z=True)
    return head_ew(
        _conv_nobias(u.conv2, h), b=u.conv2.bias, r=x, o=o, ob=ob, y=True, z=want_relu
    )


def _run_fusion_block(blk, x, xb, residual, size):
    from vggt_omega.models.heads.dense_head import custom_interpolate

    if blk.has_residual:
        out, relu_out = _run_fusion_unit(
            blk.resConfUnit1, torch.relu(residual), residual, o=x, ob=xb, want_relu=True
        )
    else:
        out, relu_out = x, torch.relu(x)
    out, _ = _run_fusion_unit(blk.resConfUnit2, relu_out, out)
    out = custom_interpolate(out, size=size, mode="bilinear", align_corners=True)
    return _conv_nobias(blk.out_conv, out), blk.out_conv.bias


def _project_raw_chunk(
    head, pos_cache, tokens, feat_idx, pts, f0, f1, height, width, patch_h, patch_w
):
    """Project one raw-tap frame slice for non-eager DenseHead calls."""
    from epo.triton_dev.wrapper.vggt_omega_fused import head_ew

    x = tokens[:, :, pts:][:, f0:f1]
    if x.dtype != torch.float32:
        x = x.float()
    x = head.norm(x.reshape(f1 - f0, -1, x.shape[-1]))
    x = x.permute(0, 2, 1).reshape(f1 - f0, x.shape[-1], patch_h, patch_w)
    c = _conv_nobias(head.projects[feat_idx], x)
    pos = _pos_embed(
        pos_cache, c.shape[1], patch_h, patch_w, width, height, c.dtype, c.device
    )
    out, _ = head_ew(c, b=head.projects[feat_idx].bias, p=pos)
    return out


def _run_head_chunk(
    head, pos_cache, tokens_list, height, width, pts, f0, f1, depth, conf,
    pre_proj, chunk_idx,
):  # fmt: skip
    from epo.triton_dev.wrapper.vggt_omega_fused import head_ew, head_tail

    s, r_fac = head.scratch, head.final_shuffle_factor
    patch_h, patch_w = height // head.patch_size, width // head.patch_size
    feats = []
    for i, layer_idx in enumerate(head.intermediate_layer_idx):
        if pre_proj:
            chunks = tokens_list.projected[layer_idx]
            x = chunks[chunk_idx]
            chunks[chunk_idx] = None
        else:
            x = _project_raw_chunk(
                head, pos_cache, tokens_list[layer_idx], i, pts, f0, f1,
                height, width, patch_h, patch_w,
            )  # fmt: skip
        feats.append(head.resize_layers[i](x))
    l1, l2, l3, l4 = (getattr(s, f"layer{k}_rn")(f) for k, f in enumerate(feats, 1))
    out, ob = _run_fusion_block(s.refinenet4, l4, None, None, l3.shape[2:])
    out, ob = _run_fusion_block(s.refinenet3, out, ob, l3, l2.shape[2:])
    out, ob = _run_fusion_block(s.refinenet2, out, ob, l2, l1.shape[2:])
    out, ob = _run_fusion_block(s.refinenet1, out, ob, l1, l1.shape[2:])
    pos_out = _pos_embed(
        pos_cache, out.shape[1], out.shape[-2], out.shape[-1], width, height,
        out.dtype, out.device,
    )  # fmt: skip
    fused, _ = head_ew(out, b=ob, p=pos_out)
    head_tail(
        _conv_nobias(head.proj, fused), head.proj.bias, depth[0, f0:f1], r_fac, False
    )
    head_tail(
        _conv_nobias(head.proj_conf, fused), head.proj_conf.bias,
        conf[0, f0:f1], r_fac, True,
    )  # fmt: skip


def _make_dense_head_forward(head, original, pos_cache: dict, frames_chunk_size: int):
    """Build fused DenseHead forward handling both PreProjectedTaps and raw lists."""

    def forward(
        aggregated_tokens_list, images, patch_token_start,
        frames_chunk_size=frames_chunk_size,
    ):  # fmt: skip
        B, S, _, height, width = images.shape
        pre_proj = isinstance(aggregated_tokens_list, PreProjectedTaps)
        if not pre_proj and (
            B != 1
            or patch_token_start is None
            or torch.is_grad_enabled()
            or any(
                aggregated_tokens_list[i] is None for i in head.intermediate_layer_idx
            )
        ):
            return original(
                aggregated_tokens_list, images, patch_token_start, frames_chunk_size
            )
        depth = torch.empty(B, S, height, width, 1, device=images.device)
        conf = torch.empty(B, S, height, width, device=images.device)
        step = (
            aggregated_tokens_list.chunk_size
            if pre_proj
            else (
                S
                if frames_chunk_size is None or frames_chunk_size >= S
                else frames_chunk_size
            )
        )
        for chunk_idx, f0 in enumerate(range(0, S, step)):
            _run_head_chunk(
                head, pos_cache, aggregated_tokens_list, height, width,
                patch_token_start, f0, min(f0 + step, S), depth, conf, pre_proj, chunk_idx,
            )  # fmt: skip
        if pre_proj:
            aggregated_tokens_list.projected.clear()
        return depth, conf

    return forward


def _self_check(head, orig_head, new_head, pos_cache: dict) -> bool:
    """Verify bit-exact ``torch.equal`` across chunk boundaries (S=3, fc=2)."""
    dev = head.norm.weight.device
    dim_in = head.norm.normalized_shape[0]
    half = dim_in // 2
    gen = torch.Generator(device=dev).manual_seed(0)
    toks = [None] * (max(head.intermediate_layer_idx) + 1)
    for i in head.intermediate_layer_idx:
        toks[i] = torch.randn(1, 3, 17 + 24, dim_in, device=dev, generator=gen)
    imgs = torch.zeros(1, 3, 3, 64, 96, device=dev)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        for fc in (1, 2, 8):
            ref = orig_head(toks, imgs, 17, fc)
            new = new_head(toks, imgs, 17, fc)
            if not all(torch.equal(a, b) for a, b in zip(ref, new, strict=False)):
                _LOG.warning("fused dense head self-check failed for fc=%d", fc)
                return False
        proj = {
            layer_i: _project_layer_eager(
                toks[layer_i][..., :half],
                toks[layer_i][..., half:],
                17,
                head,
                feat_i,
                64,
                96,
                2,
                pos_cache,
            )
            for feat_i, layer_i in enumerate(head.intermediate_layer_idx)
        }
        ref2 = orig_head(toks, imgs, 17, 2)
        eager2 = new_head(PreProjectedTaps(len(toks), 2, proj), imgs, 17, 2)
        if not all(torch.equal(a, b) for a, b in zip(ref2, eager2, strict=False)):
            _LOG.warning("eager dense head cross-chunk self-check failed")
            return False
    return True


def install_eager_head(model, frames_chunk_size: int = 8) -> bool:
    """Install fused DenseHead + eager chunked FP32 aggregator projections.

    Verifies bit-for-bit ``torch.equal`` parity across chunk boundaries before
    installing. Direct ``model.aggregator(images)`` calls outside
    ``model.forward`` keep returning raw 2048-wide tap lists (under
    ``inference="triton_fast"`` on SM80+, block linears are stored in bfloat16
    and non-autocast calls automatically run under bfloat16 autocast).
    """
    if not _can_use_eager(model):
        return False
    head, agg = model.dense_head, model.aggregator
    pos_cache: dict = {}
    orig_head = head.forward
    new_head = _make_dense_head_forward(head, orig_head, pos_cache, frames_chunk_size)
    if not _self_check(head, orig_head, new_head, pos_cache):
        return False

    head.forward = types.MethodType(lambda self, *a, **k: new_head(*a, **k), head)
    orig_agg = agg.forward

    def agg_forward(images: torch.Tensor):
        if (
            not _EAGER_ACTIVE.get()
            or images.dim() != 5
            or images.shape[0] != 1
            or agg.training
            or torch.is_grad_enabled()
            or getattr(model, "text_alignment_head", None) is not None
        ):
            return orig_agg(images)
        return _run_aggregator_eager(agg, head, images, frames_chunk_size, pos_cache)

    agg.forward = agg_forward
    orig_model_fwd = model.forward

    def model_forward(*args, **kwargs):
        tok = _EAGER_ACTIVE.set(True)
        try:
            return orig_model_fwd(*args, **kwargs)
        finally:
            _EAGER_ACTIVE.reset(tok)

    model.forward = model_forward
    return True
