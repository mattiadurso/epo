"""Dense features and their sampling for EPO-LM's featuremetric stage.

The stage follows the featuremetric bundle adjustment of Pixel-Perfect SfM
(Lindenberger, Sarlin, Larsson, Pollefeys, ICCV 2021; cvg/pixel-perfect-sfm,
Apache-2.0): after the edge stages, each edge is measured by the difference
between the target image's dense feature at its reprojection and a fixed
reference, its source image's feature at the edge pixel. The tricks taken
from that code base:

- features computed on images whose longest side is at most 1600 px
  (``dense_features.max_edge``), stored in half precision;
- bicubic (cubic Hermite / Catmull-Rom) sampling with its analytic
  gradient, not bilinear (``base/src/interpolation.h``, ``BICUBIC``);
- every sampled descriptor L2-normalised again after interpolation
  (``InterpolationConfig.l2_normalize``);
- a Cauchy loss of scale 0.25 on the squared norm of the whole residual
  (``CauchyLoss(0.25)`` in ``configs/default.yaml``);
- the reference fixed for the whole optimisation (no drift).

Pixel-Perfect's S2DNet weights are no longer downloadable, so the extractor is torchvision's ImageNet
VGG-16 up to ``conv1_2`` (the stride-1 level S2DNet adapts; Pixel-Perfect
SfM's "VGG-16 ImageNet" ablation), 64 channels. They are L2-normalised and
projected on their top ``channels`` principal directions (uncentred, fitted
per scene on a pixel sample; no GT), which keeps the normalised descriptors'
geometry in the retained subspace (Pixel-Perfect SfM, App. B.5, Fig. 9:
fewer channels cost little). DISK, DINOv3, RoMa v2, DeDoDe and SANDesc maps
were all worse on ETH3D.
"""

import math

import torch
import torch.nn.functional as F

from epo.triton_dev.dispatch import dispatch, kernel, on_triton

bias_relu_triton = kernel(
    "epo.triton_dev.lm_helpers.dense_features", "bias_relu_triton"
)
norm_to_fp16_nhwc_triton = kernel(
    "epo.triton_dev.lm_helpers.dense_features", "norm_to_fp16_nhwc_triton"
)
project_store_nhwc_triton = kernel(
    "epo.triton_dev.lm_helpers.dense_features", "project_store_nhwc_triton"
)
sample_bicubic_triton = kernel(
    "epo.triton_dev.lm_helpers.dense_features", "sample_bicubic_triton"
)

_MODELS = {}
_NORM_CONST = {}
_CONV_HALF = {}
_CUDNN_RELU_OK = {}
_MEAN = (0.485, 0.456, 0.406)  # ImageNet normalisation (VGG-16's)
_STD = (0.229, 0.224, 0.225)


def _norm_consts(device, dtype):
    key = (device, dtype)
    if key not in _NORM_CONST:
        _NORM_CONST[key] = (
            torch.tensor(_MEAN, device=device, dtype=dtype).view(3, 1, 1),
            torch.tensor(_STD, device=device, dtype=dtype).view(3, 1, 1),
        )
    return _NORM_CONST[key]


class _PinnedStager:
    """Two-slot pinned CPU staging buffer with per-slot CUDA events (race-free)."""

    def __init__(self, max_el, dtype):
        self.bufs = [
            torch.empty(max_el, dtype=dtype, pin_memory=True) for _ in range(2)
        ]
        self.events = [torch.cuda.Event(), torch.cuda.Event()]
        self.used = [False, False]
        self.slot = 0
        self.dtype = dtype

    def _stage(self, n_el, shape):
        """Acquire the next pinned staging slot and return ``(slot, view)``."""
        s = self.slot
        self.slot = 1 - s
        if self.used[s]:
            self.events[s].synchronize()
        return s, self.bufs[s][:n_el].view(shape)

    def _send(self, s, stage, dev):
        """Launch an async copy from ``stage`` to ``dev`` and record its event."""
        t = stage.to(dev, non_blocking=True)
        self.events[s].record(torch.cuda.current_stream(dev))
        self.used[s] = True
        return t

    def to_device(self, im, dev):
        """Copy one CPU tensor into a pinned slot and upload asynchronously."""
        if im.dtype != self.dtype or im.numel() > self.bufs[0].numel():
            return im.to(dev)
        s, stage = self._stage(im.numel(), im.shape)
        stage.copy_(im)
        return self._send(s, stage, dev)

    def stack_to_device(self, tensors, dev):
        """Stack equal-shape tensors onto ``dev``, staging CPU batches via pinned RAM."""
        t0 = tensors[0]
        if t0.device == dev:
            return torch.stack(tensors)
        if t0.device.type == "cpu" and len(tensors) == 1 and t0.is_pinned():
            return t0[None].to(dev, non_blocking=True)
        n_el = len(tensors) * t0.numel()
        if (
            t0.device.type != "cpu"
            or t0.dtype != self.dtype
            or n_el > self.bufs[0].numel()
        ):
            return torch.stack(tensors).to(dev)
        s, stage = self._stage(n_el, (len(tensors), *t0.shape))
        torch.stack(tensors, out=stage)
        return self._send(s, stage, dev)


def _to_float_device(im, dev, stager=None):
    """Move ``(3, H, W)`` float or uint8 image to ``dev`` as float32 in [0, 1]."""
    if im.device == dev:
        return im.float().div_(255.0) if im.dtype == torch.uint8 else im
    if stager is not None and dev.type == "cuda" and im.device.type == "cpu":
        t = stager.to_device(im, dev)
    else:
        t = im.to(dev)
    return t.float().div_(255.0) if t.dtype == torch.uint8 else t


def _model(device):
    """VGG-16 (ImageNet) up to ``conv1_2``, cached per device.

    Only the two convolutions are built and loaded (torchvision's
    ``features[:4]``, same weights): building the whole VGG-16 first cost
    ~1 s per process, mostly the random init of its 138 M parameters.
    """
    if device not in _MODELS:
        sd = _conv1_weights()
        m = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, 3, padding=1),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(64, 64, 3, padding=1),
            torch.nn.ReLU(inplace=True),
        )
        m.load_state_dict(sd)
        m = m.to(device).eval()
        if device.type == "cuda":
            m = m.to(memory_format=torch.channels_last)
        _MODELS[device] = m
    return _MODELS[device]


def _conv1_weights():
    """The two convolutions' tensors of torchvision's VGG-16 (ImageNet), as
    ``{"0.weight", "0.bias", "2.weight", "2.bias"}``. The full checkpoint is
    528 MB in torch's legacy format (no mmap: 1.05 s per process for 0.15 MB
    of weights), so the four tensors are saved once next to it and read from
    there afterwards; same tensors, same bits.
    """
    import os

    from torchvision.models import VGG16_Weights

    weights = VGG16_Weights.IMAGENET1K_V1
    cache = os.path.join(
        torch.hub.get_dir(), "checkpoints",
        os.path.basename(weights.url).replace(".pth", "_conv1_2.pt"),
    )  # fmt: skip
    if os.path.exists(cache):
        return torch.load(cache, map_location="cpu", weights_only=True)
    full = weights.get_state_dict(progress=False)
    keep = ("features.0.", "features.2.")
    sd = {k.split(".", 1)[1]: v.clone() for k, v in full.items() if k.startswith(keep)}
    try:
        tmp = f"{cache}.{os.getpid()}.tmp"
        torch.save(sd, tmp)
        os.replace(tmp, cache)
    except OSError:  # a read-only cache: load the full checkpoint every time
        pass
    return sd


def _conv_half_params(conv):
    """Cached fp16 ``channels_last`` weight and fp16 bias for ``conv``."""
    key = (id(conv), conv.weight.data_ptr(), conv.weight.device)
    cached = _CONV_HALF.get(key)
    if cached is None:
        w_h = conv.weight.detach().to(
            dtype=torch.float16, memory_format=torch.channels_last
        )
        b_h = conv.bias.detach().to(dtype=torch.float16).contiguous()
        cached = (w_h, b_h)
        _CONV_HALF[key] = cached
    return cached


def _conv_relu_cudnn(conv, x):
    """Run ``conv + bias + ReLU`` inside cuDNN on fp16 CUDA."""
    w_h, b_h = _conv_half_params(conv)
    try:
        return torch.cudnn_convolution_relu(
            x, w_h, b_h, conv.stride, conv.padding, conv.dilation, conv.groups
        )
    except torch.OutOfMemoryError:
        raise
    except RuntimeError:
        _CUDNN_RELU_OK[x.device] = False
        return _conv_relu(conv, x)


def _conv_relu_fused(conv, x):
    """Dispatch ``conv + bias + ReLU`` to cuDNN on fp16 CUDA, else ``_conv_relu``."""
    ok = (
        x.dtype == torch.float16
        and torch.backends.cudnn.enabled
        and _CUDNN_RELU_OK.get(x.device, True)
    )
    return dispatch(_conv_relu_cudnn, _conv_relu, conv, x, on=x, when=ok)


def _norm_fp16_nhwc_torch(x_raw, mean, std):
    """Torch reference for ImageNet-normalising ``(B, 3, H, W)`` to fp16 NHWC."""
    x = x_raw.float().div_(255.0) if x_raw.dtype == torch.uint8 else x_raw.float()
    m = torch.tensor(mean, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    x = (x - m) / s
    return x.to(dtype=torch.float16, memory_format=torch.channels_last)


def _norm_fp16_nhwc(x_raw):
    """Normalise ``(B, 3, H, W)`` uint8/float to fp16 ``channels_last``."""
    ok = (
        x_raw.ndim == 4
        and x_raw.shape[1] == 3
        and x_raw.dtype in (torch.uint8, torch.float32, torch.float16)
    )
    return dispatch(
        norm_to_fp16_nhwc_triton,
        _norm_fp16_nhwc_torch,
        x_raw,
        _MEAN,
        _STD,
        on=x_raw,
        when=ok,
    )


def _conv_relu(conv, x):
    """``relu(conv(x))`` of one ``nn.Conv2d`` under the caller's autocast:
    cuDNN's convolution as the module calls it minus the bias (PyTorch adds
    the bias in a separate pass anyway), then the bias and the ReLU in one
    pass on half outputs; any other dtype or layout runs the module's ops.
    """
    y = F.conv2d(
        x, conv.weight, None, conv.stride, conv.padding, conv.dilation, conv.groups
    )
    ok_layout = y.is_contiguous() or y.is_contiguous(memory_format=torch.channels_last)
    fused = y.dtype == torch.float16 and ok_layout and y.numel() < 2**31
    return dispatch(bias_relu_triton, _bias_relu_torch, y, conv.bias, on=y, when=fused)


def _bias_relu_torch(y, bias):
    """``relu(y + bias)`` per channel of ``(B, C, H, W)``, the module's ops."""
    return torch.relu_(y + bias.to(y.dtype).view(1, -1, 1, 1))


def _conv(model, image):
    """``(64, H, W)`` ``conv1_2`` responses of ``image`` (``(3, H, W)``, RGB
    in [0, 1]), half precision on CUDA, not normalised.
    """
    mean, std = _norm_consts(image.device, image.dtype)
    x = ((image - mean) / std)[None]
    if image.is_cuda:
        x = x.to(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.float16, enabled=image.is_cuda):
        if image.is_cuda:
            return _conv_relu(model[2], _conv_relu(model[0], x))[0]
        return model(x)[0]


def _descriptors(model, image):
    """``(64, H, W)`` L2-normalised ``conv1_2`` descriptors of ``image``
    (``(3, H, W)``, RGB in [0, 1]).
    """
    return F.normalize(_conv(model, image).float(), dim=0)


def _project_conv(out, U_cast, proj_bias=None):
    """Project a ``(64, H, W)`` ``_conv`` output into ``(H, W, k)`` half."""
    n = torch.linalg.vector_norm(out, dim=0, dtype=torch.float32).clamp_min(1e-12)
    if proj_bias is not None:
        with torch.autocast("cuda", enabled=False):
            p = torch.einsum("chw,ck->hwk", out.float(), U_cast.float()) / n[
                ..., None
            ] + proj_bias.to(device=out.device, dtype=torch.float32)
        return p.half()
    p = torch.einsum("chw,ck->hwk", out, U_cast).float()
    return (p / n[..., None]).half()


def _project_into(
    model, image, U_cast, maps, idx_t, idx_int, proj_bias=None, dev=None, stager=None
):
    """Run ``conv1_1 -> conv1_2`` on one ``(3, H, W)`` uint8/float image on CUDA
    and project directly into ``maps[idx_int, :H, :W]``.
    """
    dst = image.device if dev is None else dev
    if image.device == dst:
        t = image
    elif stager is not None and dst.type == "cuda" and image.device.type == "cpu":
        t = stager.to_device(image, dst)
    else:
        t = image.to(dst)
    x = _norm_fp16_nhwc(t[None])
    del t
    with torch.autocast("cuda", dtype=torch.float16):
        h = _conv_relu_fused(model[0], x)
        del x
        c2 = model[2]
        use_h = on_triton(h, h.dtype == torch.float16)
        w2 = _conv_half_params(c2)[0] if use_h else c2.weight
        y = F.conv2d(h, w2, None, c2.stride, c2.padding, c2.dilation, c2.groups)
        del h
    can_fuse = (
        y.dtype == torch.float16
        and y.is_contiguous(memory_format=torch.channels_last)
        and y.shape[1] == 64
        and maps.is_contiguous()
    )
    if on_triton(y, when=can_fuse):
        project_store_nhwc_triton(
            y, U_cast, maps, idx_t, bias=c2.bias, proj_bias=proj_bias
        )
    else:
        y = _bias_relu_torch(y, c2.bias)
        H, W = y.shape[-2], y.shape[-1]
        maps[idx_int, :H, :W] = _project_conv(y[0], U_cast, proj_bias=proj_bias)
    del y


def _projected(model, image, U, proj_bias=None):
    """``(H, W, k)`` half projections ``U^T d / |d| (+ proj_bias)`` of the
    L2-normalised descriptors, without the full-precision 64-channel map: the
    norm and the projection read the half-precision responses directly (~30 %
    less time per image than normalising first; the maps differ by about one
    half-precision step).
    """
    out = _conv(model, image)
    return _project_conv(out, U.to(out.dtype), proj_bias=proj_bias)


@torch.no_grad()
def _sparse_conv1_2(model, image, idx, dev):
    """Exact ``conv1_2`` responses at flat pixel indices ``idx`` via 5x5 patches.

    Mathematically identical (up to float16 cuDNN/autocast rounding on CUDA) to
    ``_conv(model, image).flatten(1)[:, idx]`` (including exact zero-padding at
    all image borders and corners in both the 5x5 normalised input space and
    inner 3x3 ``conv1_1`` output space), without running full-resolution
    convolutions or transferring whole CPU images to the GPU during PCA
    fitting. Supports uint8 and floating-point inputs on CPU and CUDA.
    """
    H, W = int(image.shape[-2]), int(image.shape[-1])
    K = int(idx.numel())
    if K == 0:
        return torch.empty((64, 0), device=dev, dtype=torch.float32)
    idx_src = idx.to(device=image.device, dtype=torch.long)
    cy = idx_src // W
    cx = idx_src % W
    off = torch.arange(-2, 3, device=image.device, dtype=torch.long)
    ry = cy[:, None, None] + off[None, :, None]
    rx = cx[:, None, None] + off[None, None, :]
    ib5 = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
    ry_c = ry.clamp(0, H - 1)
    rx_c = rx.clamp(0, W - 1)
    patches = image[:, ry_c, rx_c].permute(1, 0, 2, 3).contiguous()
    if patches.device != dev:
        non_blocking = dev.type == "cuda"
        patches = patches.to(dev, non_blocking=non_blocking)
        ib5 = ib5.to(dev, non_blocking=non_blocking)
    x = patches.float().div_(255.0) if patches.dtype == torch.uint8 else patches.float()
    mean, std = _norm_consts(dev, x.dtype)
    x = (x - mean.unsqueeze(0)) / std.unsqueeze(0)
    # Zero out-of-bounds pixels after normalisation (matches conv1_1 padding=1).
    x.mul_(ib5[:, None].to(x.dtype))
    ib3 = ib5[:, 1:4, 1:4]
    c0, c2 = model[0], model[2]
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
        h = F.conv2d(x, c0.weight, c0.bias, padding=0)
        torch.relu_(h)
        # Zero out-of-bounds inner 3x3 taps (matches conv1_2 padding=1).
        h.mul_(ib3[:, None].to(h.dtype))
        y = F.conv2d(h, c2.weight, c2.bias, padding=0)
        torch.relu_(y)
    return y.reshape(K, 64).T


@torch.no_grad()
def fit_feature_projection(
    images,
    channels=8,
    fit_images=16,
    fit_pixels=4096,
    seed=0,
    device="cuda",
    pca_center=False,
    pca_whiten=0.0,
):
    """Fit the shared per-scene PCA projection on ``images`` only.

    Returns ``(U_cast, proj_bias)`` matching :func:`dense_feature_maps`.
    """
    channels = int(channels)
    fit_images = int(fit_images)
    fit_pixels = int(fit_pixels)
    pca_center = bool(pca_center)
    pca_whiten = float(pca_whiten)
    if not (1 <= channels <= 64):
        raise ValueError(f"channels must be in [1, 64], got {channels}")
    if len(images) == 0:
        raise ValueError("images must be non-empty")
    if fit_images < 1 or fit_pixels < 1:
        raise ValueError(
            f"fit_images and fit_pixels must be >= 1, got {(fit_images, fit_pixels)}"
        )
    if not (math.isfinite(pca_whiten) and pca_whiten >= 0.0):
        raise ValueError(f"pca_whiten must be finite and >= 0, got {pca_whiten!r}")
    dev = torch.device(device)
    model = _model(dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = len(images)
    pick = torch.linspace(0, n - 1, min(fit_images, n)).round().long().unique()
    sample = []
    for i in pick.tolist():
        im = images[i]
        n_pix = int(im.shape[-2]) * int(im.shape[-1])
        idx = torch.randint(n_pix, (fit_pixels,), generator=gen)
        picked = _sparse_conv1_2(model, im, idx, dev)
        sample.append(F.normalize(picked.float(), dim=0))
        del picked
    S = torch.cat(sample, 1).float()  # (64, k)
    fin = torch.isfinite(S).all(dim=0)
    if not bool(fin.all()):
        S = S[:, fin]
    out_dtype = torch.float16 if dev.type == "cuda" else S.dtype
    proj_bias = None
    if S.shape[1] == 0:
        W_mat = torch.eye(64, channels, device=dev, dtype=torch.float32)
        U_cast = W_mat.to(out_dtype).contiguous()
    elif not pca_center and pca_whiten == 0.0:
        W_mat = torch.linalg.svd(S @ S.T)[0][:, :channels]  # (64, channels)
        U_cast = W_mat.to(out_dtype).contiguous()
    else:
        mu = S.mean(dim=1, keepdim=True) if pca_center else None
        Sc = (S - mu) if pca_center else S
        M_cov = (Sc @ Sc.T) / max(int(Sc.shape[1]), 1)
        evals, evecs = torch.linalg.eigh(M_cov)
        lam_top = evals[-channels:].flip(0)
        U = evecs[:, -channels:].flip(1).contiguous()
        lam_max = float(lam_top[0].item())
        rank_tol = max(1e-5 * lam_max, 1e-10)
        if pca_center and not (math.isfinite(lam_max) and lam_max > 1e-10):
            W_mat = torch.linalg.svd(S @ S.T)[0][:, :channels]
            U_cast = W_mat.to(out_dtype).contiguous()
            proj_bias = None
        else:
            pos = lam_top > rank_tol
            if pca_whiten > 0.0 and bool(pos.any()):
                lam_med = lam_top[pos].median().clamp(min=1e-10)
                lam_safe = lam_top.clamp(min=1e-5 * lam_med)
                scale_c = (lam_safe / lam_med).pow(-0.5 * pca_whiten).clamp(0.25, 4.0)
                scale_c = torch.where(pos, scale_c, torch.zeros_like(scale_c))
                W_mat = U * scale_c[None, :]
            elif pca_center:
                W_mat = torch.where(pos[None, :], U, torch.zeros_like(U))
            else:
                W_mat = U
            U_cast = W_mat.to(out_dtype).contiguous()
            if pca_center:
                proj_bias = (
                    (-(mu[:, 0] @ U_cast.float())).to(torch.float32).contiguous()
                )
    return U_cast, proj_bias


@torch.no_grad()
def project_feature_images(
    images,
    U_cast,
    proj_bias=None,
    device="cuda",
    canvas_hw=None,
    replicate_pad=False,
    out=None,
):
    """Project ``images`` through a fixed ``(U_cast, proj_bias)`` into a half canvas.

    When ``replicate_pad=True``, each map's real extent ``(H_i, W_i)`` is
    replicate-padded to ``canvas_hw`` so Catmull-Rom taps near small pyramid
    borders never read artificial zero-padded neighbors. When ``out`` is given,
    projected maps are written directly into ``out`` (shape ``(N, Hc, Wc, C)``)
    without an extra canvas allocation.
    """
    dev = torch.device(device)
    model = _model(dev)
    n = len(images)
    channels = int(U_cast.shape[1])
    if out is not None:
        if out.ndim != 4:
            raise ValueError(
                f"out must be 4-D (N, Hc, Wc, C), got shape {tuple(out.shape)}"
            )
        if out.shape[0] < n:
            raise ValueError(f"out batch {out.shape[0]} < len(images) {n}")
        if out.shape[3] != channels:
            raise ValueError(f"out channels {out.shape[3]} != {channels}")
        out_dev = out.device
        dev_match = out_dev.type == dev.type and (
            (
                (
                    torch.cuda.current_device()
                    if out_dev.index is None
                    else out_dev.index
                )
                == (torch.cuda.current_device() if dev.index is None else dev.index)
            )
            if dev.type == "cuda"
            else out_dev.index == dev.index
        )
        if not dev_match:
            raise ValueError(f"out device {out_dev} != {dev}")
        if out.dtype != torch.float16:
            raise ValueError(f"out dtype {out.dtype} != torch.float16")
        Hc, Wc = int(out.shape[1]), int(out.shape[2])
        for i, im in enumerate(images):
            hi, wi = int(im.shape[-2]), int(im.shape[-1])
            if hi > Hc or wi > Wc:
                raise ValueError(
                    f"image {i} shape {(hi, wi)} exceeds out canvas {(Hc, Wc)}"
                )
        maps = out
    else:
        if canvas_hw is None:
            Hc = max((int(im.shape[-2]) for im in images), default=0)
            Wc = max((int(im.shape[-1]) for im in images), default=0)
        else:
            Hc, Wc = int(canvas_hw[0]), int(canvas_hw[1])
        maps = torch.zeros(n, Hc, Wc, channels, dtype=torch.float16, device=dev)
    stager = None
    if dev.type == "cuda" and any(im.device.type == "cpu" for im in images):
        max_el = max(im.numel() for im in images if im.device.type == "cpu")
        pin_dtype = next(im.dtype for im in images if im.device.type == "cpu")
        stager = _PinnedStager(max_el, pin_dtype)
    hw = torch.tensor(
        [(int(im.shape[-2]), int(im.shape[-1])) for im in images],
        dtype=torch.int64,
        device=dev,
    ).reshape(n, 2)
    idx_all = (
        torch.arange(n, device=dev, dtype=torch.int64) if dev.type == "cuda" else None
    )
    for i, im in enumerate(images):
        H, W = int(im.shape[-2]), int(im.shape[-1])
        if dev.type == "cuda":
            _project_into(
                model,
                im,
                U_cast,
                maps,
                idx_all[i : i + 1],
                i,
                proj_bias=proj_bias,
                dev=dev,
                stager=stager,
            )
        else:
            im_dev = _to_float_device(im, dev, stager)
            maps[i, :H, :W] = _projected(model, im_dev, U_cast, proj_bias=proj_bias)
            del im_dev
        if replicate_pad and H > 0 and W > 0:
            if W < Wc:
                maps[i, :H, W:] = maps[i, :H, W - 1 : W]
            if H < Hc:
                maps[i, H:, :] = maps[i, H - 1 : H, :]
    return maps, hw


@torch.no_grad()
def dense_feature_maps(
    images,
    channels=8,
    fit_images=16,
    fit_pixels=4096,
    seed=0,
    device="cuda",
    pca_center=False,
    pca_whiten=0.0,
    return_projection=False,
):
    """Projected dense feature maps of ``images`` on one padded canvas.

    Args:
        images: list of ``(3, H_i, W_i)`` RGB images in [0, 1] (float) or
            [0, 255] (uint8), on any device (each is moved to ``device`` on its
            own, so a scene's images at 1600 px never sit on the GPU together).
        channels: retained principal directions (``1 <= channels <= 64``).
        fit_images: images (evenly spaced) whose pixels fit the projection.
        fit_pixels: pixels sampled per fitting image.
        seed: the pixel sample's generator seed.
        device: where the extractor runs and the maps live.
        pca_center: subtract the per-scene sample mean before projection
            (maps live symmetrically across the unit hypersphere rather than
            inside VGG's positive ReLU orthant; constant/zero-variance scenes
            fall back cleanly to uncentred PCA).
        pca_whiten: soft power-whitening exponent ``alpha >= 0`` scaling
            retained directions by ``(lam_k / lam_med)^(-alpha / 2)`` clamped
            to ``[0.25, 4.0]`` (0 disables whitening).
        return_projection: when ``True``, also return ``(U_cast, proj_bias)``.

    Returns:
        ``maps (N, Hc, Wc, channels)`` half (channel-last, zero padding) and
        ``hw (N, 2)`` int the real ``(H, W)`` of each map (plus the fitted
        projection tuple when ``return_projection=True``).
    """
    U_cast, proj_bias = fit_feature_projection(
        images,
        channels=channels,
        fit_images=fit_images,
        fit_pixels=fit_pixels,
        seed=seed,
        device=device,
        pca_center=pca_center,
        pca_whiten=pca_whiten,
    )
    maps, hw = project_feature_images(
        images, U_cast, proj_bias=proj_bias, device=device
    )
    if return_projection:
        return maps, hw, (U_cast, proj_bias)
    return maps, hw


@torch.no_grad()
def downsample_feature_maps(maps, hw, factor=0.5):
    """Border-exact antialiased downsampling of projected ``(N, Hc, Wc, C)``
    half feature maps, image-by-image into a preallocated half canvas.

    Each image's real region ``maps[i, :H_i, :W_i]`` is resized independently in
    float32 with ``mode="bilinear", align_corners=False, antialias=True`` so
    padded zeros never bleed into real image borders and full-scene float32
    copies are never allocated.

    Returns:
        ``coarse (N, Hh, Wh, C)`` half (zero padded) and ``hw_c (N, 2)`` int64.
    """
    factor = float(factor)
    if not (math.isfinite(factor) and 0.0 < factor < 1.0):
        raise ValueError(f"factor must be in (0, 1), got {factor!r}")
    N, _, _, C = maps.shape
    hw_l = hw.to(device=maps.device, dtype=torch.int64)
    hw_c = (hw_l.float() * factor).floor().long().clamp(min=1)
    hw_c = torch.minimum(hw_c, hw_l.clamp(min=1))
    hw_cpu = hw_l.cpu().tolist()
    hw_c_cpu = hw_c.cpu().tolist()
    Hh = max((r[0] for r in hw_c_cpu), default=0)
    Wh = max((r[1] for r in hw_c_cpu), default=0)
    out = torch.zeros((N, Hh, Wh, C), device=maps.device, dtype=maps.dtype)
    for i, ((hi, wi), (nh, nw)) in enumerate(zip(hw_cpu, hw_c_cpu, strict=True)):
        if hi <= 0 or wi <= 0:
            continue
        if nh == hi and nw == wi:
            out[i, :nh, :nw] = maps[i, :hi, :wi]
            continue
        x = maps[i, :hi, :wi].permute(2, 0, 1).unsqueeze(0).float()
        if nw == 1 and nh > 1:
            # Avoid PyTorch CPU antialiased bilinear bug on single-column outputs.
            y = F.interpolate(
                x.transpose(-2, -1),
                size=(1, nh),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).transpose(-2, -1)
        else:
            y = F.interpolate(
                x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True
            )
        out[i, :nh, :nw] = y[0].permute(1, 2, 0).to(maps.dtype)
        del x, y
    return out, hw_c


def _catmull_rom(t):
    """Weights and their derivatives of the four taps at ``-1, 0, 1, 2``
    (cubic Hermite spline with central-difference tangents, as Ceres'
    ``CubicInterpolator``); each ``(..., 4)``.
    """
    t2, t3 = t * t, t * t * t
    w = torch.stack(
        [-t3 + 2 * t2 - t, 3 * t3 - 5 * t2 + 2, -3 * t3 + 4 * t2 + t, t3 - t2], -1
    )
    d = torch.stack(
        [-3 * t2 + 4 * t - 1, 9 * t2 - 10 * t, -9 * t2 + 8 * t + 1, 3 * t2 - 2 * t], -1
    )
    return 0.5 * w, 0.5 * d


def sample_bicubic(maps, img_idx, x, y, grad=True):
    """Bicubic samples of channel-last maps and their pixel gradients.

    One gather of the 16 taps and one batched product with the stacked
    tap weights ``[w_y w_x, w_y d_x, d_y w_x]`` (value, ``d/dx``, ``d/dy``);
    float32 coordinates on CUDA take one Triton pass instead (same weights,
    taps read once, float32 accumulation).

    Args:
        maps: ``(N, Hc, Wc, C)`` (any float dtype; taps cast to ``x``'s).
        img_idx: ``(m,)`` map index per row.
        x: ``(m, P)`` columns (pixel coordinates; taps clamped to the canvas).
        y: ``(m, P)`` rows.
        grad: also return ``d/dx`` and ``d/dy``.

    Returns:
        ``val (m, P, C)`` and, with ``grad``, ``gx``, ``gy`` (same shape).
    """
    C = maps.shape[-1]
    fused = x.dtype == torch.float32 and C & (C - 1) == 0
    return dispatch(
        sample_bicubic_triton, _sample_bicubic_torch, maps, img_idx, x, y, grad,
        on=x, when=fused,
    )  # fmt: skip


def _sample_bicubic_torch(maps, img_idx, x, y, grad):
    """:func:`sample_bicubic` in plain torch (any dtype, any channel count)."""
    _, Hc, Wc, _ = maps.shape
    x0, y0 = torch.floor(x), torch.floor(y)
    wx, dx = _catmull_rom(x - x0)
    wy, dy = _catmull_rom(y - y0)
    taps = torch.arange(-1, 3, device=x.device)
    xs = (x0.long()[..., None] + taps).clamp(0, Wc - 1)  # (m, P, 4)
    ys = (y0.long()[..., None] + taps).clamp(0, Hc - 1)
    idx = img_idx[:, None, None, None]
    t = maps[idx, ys[..., :, None], xs[..., None, :]].to(wx.dtype)  # (m, P, 4, 4, C)
    t = t.flatten(-3, -2)  # (m, P, 16, C), y-major
    w = [wy[..., :, None] * wx[..., None, :]]
    if grad:
        w += [wy[..., :, None] * dx[..., None, :], dy[..., :, None] * wx[..., None, :]]
    out = torch.stack(w, -3).flatten(-2) @ t  # (m, P, 1 or 3, C)
    if not grad:
        return out[..., 0, :]
    return out[..., 0, :], out[..., 1, :], out[..., 2, :]


def normalized(val, gx=None, gy=None, eps=1e-8):
    """L2-normalise sampled descriptors (and carry their gradients through
    ``f / |f|``: ``d(f/|f|) = (I - f^ f^T) df / |f|``).
    """
    n = val.norm(dim=-1, keepdim=True).clamp(min=eps)
    f = val / n
    if gx is None:
        return f
    gx = (gx - f * (f * gx).sum(-1, keepdim=True)) / n
    gy = (gy - f * (f * gy).sum(-1, keepdim=True)) / n
    return f, gx, gy
