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

import torch
import torch.nn.functional as F

from epo.triton_dev.dispatch import dispatch, kernel

bias_relu_triton = kernel(
    "epo.triton_dev.lm_helpers.dense_features", "bias_relu_triton"
)
sample_bicubic_triton = kernel(
    "epo.triton_dev.lm_helpers.dense_features", "sample_bicubic_triton"
)

_MODELS = {}
_MEAN = (0.485, 0.456, 0.406)  # ImageNet normalisation (VGG-16's)
_STD = (0.229, 0.224, 0.225)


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
        _MODELS[device] = m.to(device).eval()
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


def _conv_relu(conv, x):
    """``relu(conv(x))`` of one ``nn.Conv2d`` under the caller's autocast:
    cuDNN's convolution as the module calls it minus the bias (PyTorch adds
    the bias in a separate pass anyway), then the bias and the ReLU in one
    pass on half outputs; any other dtype or layout runs the module's ops.
    """
    y = F.conv2d(
        x, conv.weight, None, conv.stride, conv.padding, conv.dilation, conv.groups
    )
    fused = y.dtype == torch.float16 and y.is_contiguous()
    fused = fused and y.shape[0] == 1 and y.numel() < 2**31
    return dispatch(bias_relu_triton, _bias_relu_torch, y, conv.bias, on=y, when=fused)


def _bias_relu_torch(y, bias):
    """``relu(y + bias)`` per channel of ``(B, C, H, W)``, the module's ops."""
    return torch.relu_(y + bias.to(y.dtype).view(1, -1, 1, 1))


def _conv(model, image):
    """``(64, H, W)`` ``conv1_2`` responses of ``image`` (``(3, H, W)``, RGB
    in [0, 1]), half precision on CUDA, not normalised.
    """
    mean, std = image.new_tensor(_MEAN), image.new_tensor(_STD)
    x = ((image - mean[:, None, None]) / std[:, None, None])[None]
    with torch.autocast("cuda", dtype=torch.float16, enabled=image.is_cuda):
        if image.is_cuda:
            return _conv_relu(model[2], _conv_relu(model[0], x))[0]
        return model(x)[0]


def _descriptors(model, image):
    """``(64, H, W)`` L2-normalised ``conv1_2`` descriptors of ``image``
    (``(3, H, W)``, RGB in [0, 1]).
    """
    return F.normalize(_conv(model, image).float(), dim=0)


def _projected(model, image, U):
    """``(H, W, k)`` half projections ``U^T d / |d|`` of the L2-normalised
    descriptors, without the full-precision 64-channel map: the norm and
    the projection read the half-precision responses directly (~30 % less
    time per image than normalising first; the maps differ by about one
    half-precision step).
    """
    out = _conv(model, image)
    n = torch.linalg.vector_norm(out, dim=0, dtype=torch.float32).clamp_min(1e-12)
    p = torch.einsum("chw,ck->hwk", out, U.to(out.dtype)).float()
    return (p / n[..., None]).half()


@torch.no_grad()
def dense_feature_maps(
    images, channels=8, fit_images=16, fit_pixels=4096, seed=0, device="cuda"
):
    """Projected dense feature maps of ``images`` on one padded canvas.

    Args:
        images: list of ``(3, H_i, W_i)`` RGB images in [0, 1] (any device;
            each is moved to ``device`` on its own, so a scene's images at
            1600 px never sit on the GPU together).
        channels: retained principal directions.
        fit_images: images (evenly spaced) whose pixels fit the projection.
        fit_pixels: pixels sampled per fitting image.
        seed: the pixel sample's generator seed.
        device: where the extractor runs and the maps live.

    Returns:
        ``maps (N, Hc, Wc, channels)`` half (channel-last, zero padding) and
        ``hw (N, 2)`` int the real ``(H, W)`` of each map.
    """
    dev = torch.device(device)
    model = _model(dev)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = len(images)
    pick = torch.linspace(0, n - 1, min(fit_images, n)).round().long().unique()
    sample = []
    for i in pick.tolist():
        d = _conv(model, images[i].to(dev)).flatten(1)
        idx = torch.randint(d.shape[1], (fit_pixels,), generator=gen).to(dev)
        # Normalise the sampled pixels only (per pixel, as the full map).
        sample.append(F.normalize(d[:, idx].float(), dim=0))
    S = torch.cat(sample, 1)  # (64, k)
    # Uncentred PCA: the top right singular vectors of the sample's descriptors.
    U = torch.linalg.svd(S @ S.T)[0][:, :channels]  # (C_full, channels)
    Hc = max(int(im.shape[-2]) for im in images)
    Wc = max(int(im.shape[-1]) for im in images)
    maps = torch.zeros(n, Hc, Wc, channels, dtype=torch.float16, device=dev)
    hw = torch.zeros(n, 2, dtype=torch.int64, device=dev)
    for i, im in enumerate(images):
        p = _projected(model, im.to(dev), U)
        H, W = p.shape[:2]
        maps[i, :H, :W] = p
        hw[i, 0], hw[i, 1] = H, W
    return maps, hw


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
