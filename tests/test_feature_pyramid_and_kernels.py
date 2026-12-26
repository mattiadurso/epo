"""Tests for the on-device feature pyramid, fused normalisation, and corner kernels."""

from __future__ import annotations

import contextlib
import math
import os
import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import epo.epolm as epolm  # noqa: E402
import epo.lm_helpers.dense_features as df  # noqa: E402
import epo.lm_helpers.feature_corners as fc  # noqa: E402
import epo.triton_dev.lm_helpers.dense_features as tdf  # noqa: E402
import epo.triton_dev.lm_helpers.feature_corners as tfc  # noqa: E402


@contextlib.contextmanager
def _triton_device():
    """Yield a CUDA device if available, or CPU under ``TRITON_INTERPRET=1``."""
    if torch.cuda.is_available():
        yield torch.device("cuda")
        return
    if os.environ.get("TRITON_INTERPRET") == "1":
        with patch.object(torch.cuda, "device", lambda _d: contextlib.nullcontext()):
            yield torch.device("cpu")
        return
    pytest.skip("needs CUDA or TRITON_INTERPRET=1")


def _reference_pyramid_cpu_roundtrip(images, levels, device):
    """Reference top-down bicubic pyramid returning each level to its source device."""
    dev, ref_hw = torch.device(device), [im.shape[-2:] for im in images]
    kw = {"mode": "bicubic", "align_corners": False, "antialias": True}
    cur, out_map = images, {1.0: images}
    for f in reversed(levels):
        out, groups = [None] * len(images), {}
        for i, (im, (h, w)) in enumerate(zip(cur, ref_hw, strict=True)):
            hw = (max(8, round(h * f)), max(8, round(w * f)))
            groups.setdefault((im.shape, im.dtype, im.device, hw), []).append(i)
        for (shape, dtype, src_dev, hw), idxs in groups.items():
            step = max(1, (256 << 20) // max(4 * math.prod(shape), 1))
            for j in range(0, len(idxs), step):
                sub = idxs[j : j + step]
                y = F.interpolate(
                    torch.stack([cur[i] for i in sub]).to(dev).float(), hw, **kw
                )
                y = y.clamp(0, 255).round() if dtype == torch.uint8 else y.clamp(0, 1)
                y = y.to(device=src_dev, dtype=dtype)
                for k, i in enumerate(sub):
                    out[i] = y[k]
        cur = out_map[f] = out
    return out_map


def test_norm_to_fp16_nhwc_matches_torch():
    """Fused uint8/float normalisation matches the torch reference bit-for-bit."""
    gen = torch.Generator().manual_seed(3)
    with _triton_device() as dev:
        u8 = torch.randint(0, 256, (2, 3, 27, 35), generator=gen, dtype=torch.uint8)
        f32 = torch.rand((2, 3, 19, 23), generator=gen, dtype=torch.float32)
        f16 = f32.half()
        empty = torch.empty((0, 3, 4, 4), dtype=torch.uint8)
        for src in (u8, f32, f16, empty):
            x = src.to(dev)
            got = tdf.norm_to_fp16_nhwc_triton(x, df._MEAN, df._STD)
            ref = df._norm_fp16_nhwc_torch(x, df._MEAN, df._STD)
            assert got.dtype == torch.float16
            assert got.is_contiguous(memory_format=torch.channels_last)
            assert torch.equal(got.contiguous(), ref.contiguous())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("stride_ds,hw", [(1, (19, 23)), (2, (35, 41))])
@pytest.mark.parametrize("channels", [8, 16])
def test_structure_lmin_matches_torch(dtype, stride_ds, hw, channels):
    """Fused structure-tensor ``lambda_min`` matches the torch reference."""
    gen = torch.Generator().manual_seed(11)
    with _triton_device() as dev:
        maps = torch.randn((2, hw[0], hw[1], channels), generator=gen).to(dev, dtype)
        ref, ds_r = fc._structure_lmin_torch(maps, stride_ds)
        got, ds_g = tfc.structure_lmin_triton(maps, stride_ds)
        assert ds_g == ds_r
        assert (ref - got).abs().max().item() <= 2e-7


def _full_map_depth_ok(entry, hi_w, wi_w, xwg, ywg, min_d, depth_rng, use_conf, thresh):
    """Full-image reference for 3x3 log-depth range and confidence filtering."""
    dmap = fc._crop_working_map(entry["depth"].float(), hi_w, wi_w)
    hd, wd = dmap.shape
    d_valid = torch.isfinite(dmap) & (dmap > min_d)
    lz4 = torch.log(torch.where(d_valid, dmap, dmap.new_full((), min_d)))[None, None]
    rng = F.max_pool2d(lz4, 3, 1, 1)[0, 0] - (-F.max_pool2d(-lz4, 3, 1, 1)[0, 0])
    ok = d_valid & (rng <= depth_rng)
    if use_conf and entry.get("confidence") is not None:
        cmap = fc._crop_working_map(entry["confidence"].float(), hi_w, wi_w)
        fin = torch.isfinite(cmap)
        if not bool(fin.any()):
            ok = torch.zeros_like(ok)
        else:
            lo, hi = cmap[fin].min(), cmap[fin].max()
            if float(hi - lo) <= 1e-8:
                ok = ok & fin & (cmap > 0)
            else:
                ok = ok & fin & ((cmap - lo) / (hi - lo) > thresh)
    xdg = (xwg * (wd / max(wi_w, 1))).round().long().clamp(0, wd - 1)
    ydg = (ywg * (hd / max(hi_w, 1))).round().long().clamp(0, hd - 1)
    okg = ok[ydg, xdg] & (xwg >= 2) & (xwg <= wi_w - 3) & (ywg >= 2) & (ywg <= hi_w - 3)
    return dmap[ydg, xdg], okg


@pytest.mark.parametrize("use_conf", [False, True])
def test_peak_depth_and_confidence_match_full_map(use_conf):
    """Peak-only 3x3 log-depth and confidence filter matches the full-map version."""
    gen = torch.Generator().manual_seed(19)
    h, w = 40, 48
    dm = torch.full((h, w), 2.0) + 0.02 * torch.randn((h, w), generator=gen)
    dm[10:15, 10:15] = 8.0
    dm[20, 20] = float("nan")
    dm[5, 5] = 0.0
    entry = {"depth": dm}
    if use_conf:
        cm = torch.rand((h, w), generator=gen)
        cm[12, 12] = float("nan")
        entry["confidence"] = cm
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    xwg, ywg = xx.reshape(-1).float(), yy.reshape(-1).float()
    d_ref, ok_ref = _full_map_depth_ok(entry, h, w, xwg, ywg, 1e-3, 0.1, use_conf, 0.2)
    d_got, ok_got = fc._peak_depth_ok(
        entry, h, w, xwg, ywg, 1e-3, 0.1, use_conf, 0.2, torch.device("cpu")
    )
    assert torch.equal(ok_got, ok_ref)
    assert torch.equal(d_got[ok_got], d_ref[ok_ref])


def test_feature_pyramid_matches_cpu_roundtrip():
    """On-device ``_feature_pyramid`` matches the CPU-roundtrip reference bit-for-bit."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator().manual_seed(29)
    sizes = [(64, 96), (101, 103), (64, 96), (96, 64)]
    u8 = [
        torch.randint(0, 256, (3, h, w), generator=gen, dtype=torch.uint8)
        for h, w in sizes
    ]
    f32 = [torch.rand((3, h, w), generator=gen, dtype=torch.float32) for h, w in sizes]
    for imgs in (u8, f32):
        ref = _reference_pyramid_cpu_roundtrip(imgs, (0.25, 0.5), dev)
        got = epolm._feature_pyramid(imgs, (0.25, 0.5), dev)
        for f in (0.25, 0.5, 1.0):
            assert len(got[f]) == len(ref[f])
            for a, b in zip(ref[f], got[f], strict=True):
                assert a.dtype == b.dtype and torch.equal(a.cpu(), b.cpu())
                if f < 1.0:
                    assert b.device.type == dev.type


def test_feature_pyramid_vram_budget_and_stager():
    """``_pyr_stager`` and ``_PinnedStager.stack_to_device`` stage CPU batches."""
    imgs = [torch.randint(0, 256, (3, 32, 48), dtype=torch.uint8) for _ in range(3)]
    groups = {((3, 32, 48), torch.uint8, torch.device("cpu"), (16, 24)): [0, 1, 2]}
    fake_cuda = torch.device("cuda:0")
    rec = {"sync": 0, "rec": 0}

    class _Ev:
        def synchronize(self):
            rec["sync"] += 1

        def record(self, _s):
            rec["rec"] += 1

    class _Stg(df._PinnedStager):
        def __init__(self, max_el, dtype):
            self.bufs = [torch.empty(max_el, dtype=dtype) for _ in range(2)]
            self.events = [_Ev(), _Ev()]
            self.used = [False, False]
            self.slot, self.dtype = 0, dtype

    with (
        patch.object(epolm, "_PinnedStager", _Stg),
        patch.object(torch.cuda, "current_stream", lambda _d: None),
        patch.object(torch.Tensor, "to", lambda self, *a, **kw: self.clone()),
    ):
        stager = epolm._pyr_stager(groups, fake_cuda)
        assert stager is not None and stager.bufs[0].numel() == 3 * 3 * 32 * 48
        out = stager.stack_to_device(imgs, fake_cuda)
        assert torch.equal(out, torch.stack(imgs))
        stager.stack_to_device(imgs, fake_cuda)
        stager.stack_to_device(imgs, fake_cuda)
        assert rec == {"sync": 1, "rec": 3}


def test_feature_pyramid_leaves_full_size_images():
    """The full-size level is the input itself: nothing of it stays on the GPU."""
    imgs = [torch.randint(0, 256, (3, 32, 48), dtype=torch.uint8) for _ in range(2)]
    pyr = epolm._feature_pyramid(imgs, (0.5,), "cpu")
    assert pyr[1.0] is imgs


def test_conv_half_params_cache():
    """``_conv_half_params`` caches fp16 ``channels_last`` weights and fp16 bias."""
    conv = torch.nn.Conv2d(3, 64, 3, padding=1).eval()
    w1, b1 = df._conv_half_params(conv)
    w2, b2 = df._conv_half_params(conv)
    assert w1.dtype == torch.float16 and b1.dtype == torch.float16
    assert w1.is_contiguous(memory_format=torch.channels_last)
    assert w1.data_ptr() == w2.data_ptr() and b1.data_ptr() == b2.data_ptr()


def _install_stub_net(monkeypatch, dev):
    """Install a deterministic two-layer Conv2d feature trunk on ``dev``."""
    gen = torch.Generator().manual_seed(7)
    c1 = torch.nn.Conv2d(3, 64, 3, padding=1)
    c2 = torch.nn.Conv2d(64, 64, 3, padding=1)
    for layer in (c1, c2):
        layer.weight.data.normal_(0.0, 0.2, generator=gen)
        layer.bias.data.normal_(0.0, 0.05, generator=gen)
    net = torch.nn.Sequential(c1, torch.nn.ReLU(), c2, torch.nn.ReLU()).to(dev).eval()
    if dev.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
    net.requires_grad_(False)
    monkeypatch.setitem(df._MODELS, dev, net)
    return net


def test_conv_relu_fused_uses_dispatch(monkeypatch):
    """``_conv_relu_fused`` honours ``EPO_KERNELS=torch`` through ``dispatch``."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    conv = torch.nn.Conv2d(3, 64, 3, padding=1).to(dev).eval()
    x = torch.randn(1, 3, 8, 8, device=dev).half()
    calls = []
    monkeypatch.setattr(df, "_conv_relu_cudnn", lambda c, t: calls.append("cudnn") or t)
    monkeypatch.setattr(df, "_conv_relu", lambda c, t: calls.append("torch") or t)
    monkeypatch.setenv("EPO_KERNELS", "torch")
    df._conv_relu_fused(conv, x)
    assert calls == ["torch"]
    monkeypatch.delenv("EPO_KERNELS", raising=False)
    with patch("epo.triton_dev.dispatch.on_triton", return_value=True):
        df._conv_relu_fused(conv, x)
    assert calls == ["torch", "cudnn"]


def test_conv_relu_cudnn_keeps_out_of_memory(monkeypatch):
    """Out of memory is raised and does not switch the fused convolution off."""
    x = torch.zeros((1, 3, 8, 8), dtype=torch.float16)

    def _oom(*_a, **_k):
        raise torch.OutOfMemoryError("full")

    monkeypatch.setattr(torch, "cudnn_convolution_relu", _oom)
    monkeypatch.setattr(df, "_CUDNN_RELU_OK", {})
    with pytest.raises(torch.OutOfMemoryError):
        df._conv_relu_cudnn(torch.nn.Conv2d(3, 4, 3), x)
    assert df._CUDNN_RELU_OK == {}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_project_feature_images_torch_kernels_matches_base(monkeypatch):
    """With ``EPO_KERNELS=torch``, ``project_feature_images`` matches base ops."""
    dev = torch.device("cuda")
    net = _install_stub_net(monkeypatch, dev)
    gen = torch.Generator().manual_seed(31)
    imgs = [
        torch.randint(0, 256, (3, 32, 48), generator=gen, dtype=torch.uint8).to(dev),
        torch.rand((3, 24, 36), generator=gen, dtype=torch.float32).to(dev),
    ]
    U = torch.randn(64, 8, generator=gen, dtype=torch.float32).to(dev, torch.float16)
    monkeypatch.setenv("EPO_KERNELS", "torch")
    got, _ = df.project_feature_images(imgs, U, device=dev)
    ref = torch.zeros_like(got)
    for i, im in enumerate(imgs):
        im_f = df._to_float_device(im, dev)
        m, s = df._norm_consts(dev, im_f.dtype)
        x = ((im_f - m) / s)[None].to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            h = df._conv_relu(net[0], x)
            c2 = net[2]
            y = F.conv2d(h, c2.weight, None, c2.stride, c2.padding)
        y = df._bias_relu_torch(y, c2.bias)
        ref[i, : im.shape[-2], : im.shape[-1]] = df._project_conv(y[0], U)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("stride_ds", [1, 2])
def test_structure_lmin_nan_matches_torch(dtype, stride_ds):
    """NaN in feature maps propagates identically in Triton and torch ``lmin``."""
    gen = torch.Generator().manual_seed(53)
    with _triton_device() as dev:
        maps = torch.randn((2, 24, 28, 8), generator=gen).to(dev, dtype)
        maps[0, 10, 12, 3] = float("nan")
        maps[1, 0, 5, 0] = float("nan")
        ref, _ = fc._structure_lmin_torch(maps, stride_ds)
        got, _ = tfc.structure_lmin_triton(maps, stride_ds)
        assert torch.isnan(ref).any()
        assert torch.equal(torch.isnan(got), torch.isnan(ref))
        fin = ~torch.isnan(ref)
        assert (ref[fin] - got[fin]).abs().max().item() <= 2e-7


def test_structure_lmin_torch_propagates_nan():
    """Torch reference structure-tensor ``lambda_min`` preserves NaNs."""
    gen = torch.Generator().manual_seed(59)
    maps = torch.randn((1, 20, 24, 8), generator=gen)
    maps[0, 10, 12, 2] = float("nan")
    out, _ = fc._structure_lmin_torch(maps, 1)
    assert torch.isnan(out).any()
