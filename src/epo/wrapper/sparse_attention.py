"""Sparse attention in the 3DFMs' global (all-frames) layers.

Routes ``scaled_dot_product_attention`` of listed global attention modules to
:mod:`triton_dev.sparse_attention` via a :class:`torch.overrides.TorchFunctionMode`
active only while each global attention module runs.
"""

import contextlib
import contextvars
import dataclasses

import torch
from torch.overrides import TorchFunctionMode

from epo.triton_dev.dispatch import on_triton

_SDPA = torch.nn.functional.scaled_dot_product_attention
_FRAMES = contextvars.ContextVar("epo_sparse_frames", default=None)
_META = contextvars.ContextVar("epo_sparse_meta", default=None)
INFERENCE = ("torch", "triton", "triton_fast")


def valid_clusters(c: int) -> bool:
    """Cluster count supported by ``triton_dev.sparse_attention._nearest_centroid``."""
    return (16 <= c <= 128 and (c & (c - 1)) == 0) or (c > 128 and c % 128 == 0)


def fits_int32_offsets(q, k, v) -> bool:
    """Whether ``(B, H, N, D)`` indexing stays strictly within signed int32 offsets."""
    limit = 2**31
    if q.numel() >= limit:
        return False
    for t in (q, k, v):
        max_off = sum(
            max(dim - 1, 0) * st for dim, st in zip(t.shape, t.stride(), strict=True)
        )
        if max_off >= limit:
            return False
    return True


@dataclasses.dataclass(frozen=True)
class SparseAttention:
    """Settings of the sparse global attention.

    Attributes:
        min_tokens: Sequences of at most this many tokens stay dense.
        select: Fraction of the key blocks each query group reads in full.
        groups: Query groups per head.
        key_clusters: Key groups per head (they order the keys into blocks).
        iters, key_iters: k-means rounds of the query and key groups.
        compressed: Include compressed mean keys/values for omitted blocks.
        block: Keys per block.
        dense_layers: Global layers (0-based) that stay dense.
        special: Special tokens read exactly by every query: ``"all"``,
            ``"first"`` (per-frame ``frame_start`` layouts only), or ``"none"``.
        fp16: Float16 block products where ``_fp16_safe`` holds.
        tail_correction: Correct omitted-tail mass and value mean via each
            query group's centroid.
        layer_overrides: Optional ``(layer_idx, SparseAttention)`` pairs
            overriding settings for specific 0-based global layers.
    """

    min_tokens: int = 53248
    select: float = 0.03
    groups: int = 512
    key_clusters: int = 256
    iters: int = 1
    key_iters: int = 2
    compressed: bool = True
    block: int = 64
    dense_layers: tuple = ()
    special: str = "all"
    fp16: bool = True
    tail_correction: bool = True
    layer_overrides: tuple = ()

    def __post_init__(self):
        """Validate configuration bounds before kernel launch."""
        if self.min_tokens < 0:
            raise ValueError(f"min_tokens must be >= 0, got {self.min_tokens}")
        if not (0.0 < self.select <= 1.0):
            raise ValueError(f"select must be in (0, 1], got {self.select}")
        if not valid_clusters(self.groups):
            raise ValueError(f"unsupported groups={self.groups}")
        if not valid_clusters(self.key_clusters):
            raise ValueError(f"unsupported key_clusters={self.key_clusters}")
        if self.iters < 0 or self.key_iters < 0:
            raise ValueError("iters and key_iters must be >= 0")
        if self.block not in (16, 32, 64, 128):
            raise ValueError(f"block must be in (16, 32, 64, 128), got {self.block}")
        if self.special not in ("all", "first", "none"):
            raise ValueError(
                f"special must be 'all', 'first', or 'none', got {self.special!r}"
            )
        for item in self.layer_overrides:
            if (
                not isinstance(item, tuple)
                or len(item) != 2
                or isinstance(item[0], bool)
                or not isinstance(item[0], int)
                or item[0] < 0
                or not isinstance(item[1], SparseAttention)
                or item[1].layer_overrides
            ):
                raise ValueError(
                    "layer_overrides entries must be (non-negative int, "
                    f"flat SparseAttention), got {item!r}"
                )


@contextlib.contextmanager
def frames(count):
    """Establish frame count and forward-local planner cache for one forward."""
    token = _FRAMES.set(int(count))
    meta_token = _META.set({})
    try:
        yield
    finally:
        _META.reset(meta_token)
        _FRAMES.reset(token)


class _Route(TorchFunctionMode):
    """Sends the attention call of one global layer to the sparse kernel."""

    def __init__(self, owner, layer):
        super().__init__()
        self.owner, self.layer = owner, layer

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is _SDPA:
            out = self.owner.attend(self.layer, *args, **kwargs)
            if out is not None:
                return out
        return func(*args, **kwargs)


def frame_start(count):
    """Special-token layout of ``count`` tokens at the start of every frame."""

    def layout(n, num_frames, device):
        if not count:
            return None
        if num_frames is None or num_frames <= 0 or n % num_frames:
            raise LookupError("the number of frames is unknown")
        per = n // num_frames
        if count > per:
            raise LookupError(f"special count {count} exceeds tokens per frame {per}")
        start = torch.arange(num_frames, device=device)[:, None] * per
        return (start + torch.arange(count, device=device)).flatten()

    return layout


class _Installed:
    """The sparse attention of one model (see :func:`install`)."""

    def __init__(self, special, config, dense):
        self.per_frame_special = isinstance(special, int)
        self._layer_cfg = dict(config.layer_overrides)
        for cfg in (config, *self._layer_cfg.values()):
            if cfg.special == "first" and not self.per_frame_special:
                raise ValueError(
                    "special='first' requires a uniform per-frame int special count; "
                    "use special='all' or 'none' for custom layouts"
                )
        self.special = frame_start(special) if self.per_frame_special else special
        self.config, self.dense = config, dense
        self.calls = 0

    def _resolve_special(self, n, device, meta, cfg=None):
        cfg = self.config if cfg is None else cfg
        if cfg.special == "none":
            return None, (self, "none", n, device), True
        count = _FRAMES.get()
        sp_key = (self, n, count, cfg.special, device)
        if meta is not None and sp_key in meta:
            return meta[sp_key], sp_key, True
        try:
            idx = self.special(n, count, device)
        except LookupError:
            return None, sp_key, False
        if idx is not None and cfg.special == "first":
            idx = idx.view(count, -1)[:, 0].contiguous()
        if meta is not None:
            meta[sp_key] = idx
        return idx, sp_key, True

    def attend(
        self, layer, q, k, v, attn_mask=None, dropout_p=0.0,
        is_causal=False, scale=None, **extra,
    ):  # fmt: skip
        """The sparse attention, or ``None`` where native SDPA applies."""
        cfg = self._layer_cfg.get(layer, self.config)
        if (
            attn_mask is not None or dropout_p or is_causal or extra.get("enable_gqa")
            or (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad))
            or q.dim() != 4 or q.shape != k.shape or k.shape != v.shape
            or not on_triton(q)
        ):  # fmt: skip
            return None
        sparse = (
            q.shape[2] > cfg.min_tokens
            and layer not in cfg.dense_layers
            and q.shape[-1] in (16, 32, 64, 128)
            and fits_int32_offsets(q, k, v)
        )
        meta = _META.get()
        special, sp_key = None, (q.shape[2], q.device)
        if sparse:
            special, sp_key, sparse = self._resolve_special(
                q.shape[2], q.device, meta, cfg
            )
        if not sparse:
            return (
                None
                if (self.dense is None or scale is not None)
                else self.dense(q, k, v)
            )
        dtype = q.dtype
        if dtype not in (torch.bfloat16, torch.float16):
            if not torch.is_autocast_enabled("cuda"):
                return None
            dtype = torch.get_autocast_dtype("cuda")
        q, k, v = (t.to(dtype) for t in (q, k, v))
        q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
        from epo.triton_dev import sparse_attention as kernels

        p = kernels.plan(
            q, k, v, special, cfg.select, groups=cfg.groups,
            key_clusters=cfg.key_clusters, iters=cfg.iters,
            key_iters=cfg.key_iters, compressed=cfg.compressed, bn=cfg.block,
            scale=scale, fp16=cfg.fp16, tail_correction=cfg.tail_correction,
            meta=meta, sp_key=sp_key,
        )  # fmt: skip
        self.calls += 1
        return kernels.attend(q, k, v, p)


def install(modules, special, config=None, dense=None):
    """Run global attention of ``modules`` sparsely (idempotent)."""
    owner = _Installed(special, config or SparseAttention(), dense)
    for layer, module in enumerate(modules):
        orig = getattr(module, "_epo_sparse_orig_forward", module.forward)
        module._epo_sparse_orig_forward = orig

        def routed(*args, _forward=orig, _layer=layer, **kwargs):
            with _Route(owner, _layer):
                return _forward(*args, **kwargs)

        module.forward = routed
    return owner


def check_inference(inference):
    """Raise ``ValueError`` unless ``inference`` is one of :data:`INFERENCE`."""
    if inference not in INFERENCE:
        raise ValueError(f"inference must be one of {INFERENCE}, got {inference!r}")


def setup_sparse(inference, config, modules, special, dense=None):
    """:func:`install` for a wrapper's ``inference`` argument."""
    check_inference(inference)
    if inference != "triton_fast":
        return None
    return install(modules, special, config, dense)
