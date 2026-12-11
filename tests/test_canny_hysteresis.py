"""``CannyEdgeDetector`` fp32 precision, hysteresis parity, and edge boost.

The wrapper runs kornia's Canny in fp32 (no bf16 autocast, no TF32) without
hysteresis and does the weak-edge promotion itself
(``CannyEdgeDetector._hysteresis``); the edge maps must be identical to
fp32 ``kornia.filters.canny(..., hysteresis=True)``, and ``EPO._boost_edges``
defaults to ``hysteresis=False`` binarised to ``{0, 1}`` with opt-in
``boost["hysteresis"] = True``.
"""

import os
import sys

import cv2
import kornia
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epolm import EPOLM  # noqa: E402
from epo.extractors.canny import CannyEdgeDetector  # noqa: E402
from epo.lm_helpers.edges import reextract_edges  # noqa: E402
from epo.modules.depth import DepthModule  # noqa: E402

COARSE = {
    "low_threshold": 0.15,
    "high_threshold": 0.20,
    "hysteresis": True,
    "kernel_size": 9,
    "sigma": 2.0,
}
FINE = {"sigma": 1.33, "kernel_size": 7}


def _images(seed, device, b=4, h=388, w=518):
    """Smooth random images: long edges, so hysteresis needs many steps."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.rand((b, 3, h // 8, w // 8), device=device, generator=g)
    return torch.nn.functional.interpolate(x, (h, w), mode="bicubic").clamp(0, 1)


def _midpoint_step_image(device, h=128, w=128):
    """Tilted smooth step edge crossing pixel midpoints (ties in bf16 NMS)."""
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij",
    )
    edge_pos = 63.503 + 0.015 * (yy - 64.0)
    ramp = torch.sigmoid((xx - edge_pos) * 5.0) * 0.5 + 0.25
    return ramp.expand(1, 3, h, w).contiguous()


def _kornia_fp32(images, low, high, ks=(7, 7), sigma=(2.0, 2.0)):
    """Run ``kornia.filters.canny`` in strict fp32 with hysteresis."""
    cudnn = torch.backends.cudnn
    benchmark, allow_tf32 = cudnn.benchmark, cudnn.allow_tf32
    cudnn.benchmark, cudnn.allow_tf32 = False, False
    try:
        with torch.autocast(device_type=images.device.type, enabled=False):
            _, ref = kornia.filters.canny(
                images.float(), low, high, ks, sigma, hysteresis=True
            )
    finally:
        cudnn.benchmark, cudnn.allow_tf32 = benchmark, allow_tf32
    return ref


def _run_canny(image, low, high, ks, sigma, hysteresis):
    """Run CPU ``CannyEdgeDetector`` on one ``(C, H, W)`` image -> ``(H, W)``."""
    det = CannyEdgeDetector(
        low_threshold=low,
        high_threshold=high,
        hysteresis=hysteresis,
        kernel_size=ks,
        sigma=sigma,
        device="cpu",
    )
    return det(image)[0, 0]


def _count_components(edge_map):
    """Number of 8-connected foreground components in a ``(H, W)`` edge map."""
    n, _ = cv2.connectedComponents(
        (edge_map.cpu().numpy() > 0).astype(np.uint8), connectivity=8
    )
    return n - 1


def _boost_shell(edge_boost, boost_names=None):
    """Minimal ``EPOLM`` shell on CPU for testing ``_boost_edges``."""
    h, w = 64, 96
    img_a = torch.full((3, h, w), 0.5)
    img_a[:, 8:24, 16:80] = 0.85  # strong at coarse and fine
    img_a[:, 40:56, 8:42] = 0.575  # isolated weak-only at coarse * 2/3
    img_a[:, 40:56, 54:88] = 0.56  # isolated weak-only at fine * 2/3
    img_b = torch.full((3, h, w), 0.2)
    img_b[:, 12:52, 20:76] = 0.9
    depth = torch.full((h, w), 3.0)

    lm = object.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    lm.device, lm.dtype = torch.device("cpu"), torch.float32
    lm.verbose, lm.seed = False, 0
    lm.rng = torch.Generator().manual_seed(0)
    lm.max_edges = lm.max_edges_points = 1000
    lm.use_depth_confidence = False
    lm.detector_params = dict(COARSE)
    lm.edge_extractor = CannyEdgeDetector(device="cpu", **lm.detector_params)
    lm.images = {
        "a.jpg": {"image": img_a, "depth": depth.clone()},
        "b.jpg": {"image": img_b, "depth": depth.clone()},
    }
    lm.image_id_map = {"a.jpg": 0, "b.jpg": 1}
    lm.edge_boost = dict(edge_boost)
    if boost_names is not None:
        lm._boost_names = list(boost_names)
    lm.z_lr, lm.max_num_iterations, lm.warmup_steps = 5e-3, 100, 25
    lm.depth_mode = "pixel"
    lm.sampled_depth = DepthModule(
        lm.image_id_map, torch.ones(2, 1), grad=False, device="cpu"
    )
    return lm


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("thresholds", [(0.15, 0.25), (0.05, 0.3)])
def test_matches_kornia_hysteresis(seed, thresholds):
    """Same edge map as fp32 kornia's hysteresis loop on CUDA."""
    low, high = thresholds
    images = _images(seed, device="cuda")
    detector = CannyEdgeDetector(low_threshold=low, high_threshold=high)
    ref = _kornia_fp32(images, low, high)
    out = detector(images)
    assert out.dtype == torch.float32 == ref.dtype
    assert torch.equal(out, ref)
    assert 0 < out.sum() < out.numel()


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("thresholds", [(0.15, 0.25), (0.05, 0.3)])
def test_matches_kornia_hysteresis_cpu(seed, thresholds):
    """Same edge map as fp32 kornia's hysteresis loop on CPU."""
    low, high = thresholds
    images = _images(seed, device="cpu", b=2, h=192, w=256)
    detector = CannyEdgeDetector(low_threshold=low, high_threshold=high, device="cpu")
    ref = _kornia_fp32(images, low, high)
    out = detector(images)
    assert out.dtype == torch.float32 == ref.dtype
    assert torch.equal(out, ref)
    assert 0 < out.sum() < out.numel()


def test_canny_fp32_avoids_bf16_holes_and_autocast():
    """fp32 Canny keeps unbroken chains and ignores outer bf16 autocast."""
    step = _midpoint_step_image("cpu")
    det = CannyEdgeDetector(
        low_threshold=0.15, high_threshold=0.20, kernel_size=9, sigma=2.0, device="cpu"
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        _, bf16_step = kornia.filters.canny(
            step, 0.15, 0.20, (9, 9), (2.0, 2.0), hysteresis=True
        )
        out_under_amp = det(step)
    out = det(step)
    ref = _kornia_fp32(step, 0.15, 0.20, ks=(9, 9), sigma=(2.0, 2.0))
    assert torch.equal(out, ref) and torch.equal(out_under_amp, ref)
    assert int((out[0, 0].sum(dim=1) > 0).sum()) == step.shape[-2]
    assert int((bf16_step[0, 0].sum(dim=1) > 0).sum()) < step.shape[-2]

    smooth = _images(0, device="cpu", b=2, h=192, w=256)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        _, bf16_smooth = kornia.filters.canny(
            smooth, 0.15, 0.20, (9, 9), (2.0, 2.0), hysteresis=True
        )
    fp32_smooth = det(smooth)
    assert int(fp32_smooth.sum()) > int(bf16_smooth.sum())
    cc_fp32 = sum(_count_components(fp32_smooth[i, 0]) for i in range(2))
    cc_bf16 = sum(_count_components(bf16_smooth[i, 0]) for i in range(2))
    assert cc_fp32 < cc_bf16
    out_f16 = det(step.to(torch.float16))
    assert out_f16.dtype == torch.float32 and torch.equal(out_f16, out)
    out_bf16 = det(step.to(torch.bfloat16))
    ref_bf16 = _kornia_fp32(
        step.to(torch.bfloat16), 0.15, 0.20, ks=(9, 9), sigma=(2.0, 2.0)
    )
    assert out_bf16.dtype == torch.float32 and torch.equal(out_bf16, ref_bf16)


def test_canny_disables_and_restores_cudnn_flags():
    """``benchmark`` and ``allow_tf32`` are off inside ``self.canny`` and restored."""
    det = CannyEdgeDetector(device="cpu")
    cudnn = torch.backends.cudnn
    orig_bench, orig_tf32 = cudnn.benchmark, cudnn.allow_tf32
    seen = {}

    def record(_mod, args):
        seen["state"] = (cudnn.benchmark, cudnn.allow_tf32, args[0].dtype)

    def boom(_mod, _args):
        raise RuntimeError("injected")

    try:
        cudnn.benchmark, cudnn.allow_tf32 = True, True
        h = det.canny.register_forward_pre_hook(record)
        det(_midpoint_step_image("cpu", h=32, w=32))
        h.remove()
        assert seen["state"] == (False, False, torch.float32)
        assert (cudnn.benchmark, cudnn.allow_tf32) == (True, True)

        h = det.canny.register_forward_pre_hook(boom)
        with pytest.raises(RuntimeError, match="injected"):
            det(_midpoint_step_image("cpu", h=32, w=32))
        h.remove()
        assert (cudnn.benchmark, cudnn.allow_tf32) == (True, True)
    finally:
        cudnn.benchmark, cudnn.allow_tf32 = orig_bench, orig_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_canny_cuda_fp32_vs_bf16():
    """On CUDA, Canny matches strict fp32 kornia even with TF32 and bf16 active."""
    step = _midpoint_step_image("cuda")
    det = CannyEdgeDetector(
        low_threshold=0.15, high_threshold=0.20, kernel_size=9, sigma=2.0, device="cuda"
    )
    ref = _kornia_fp32(step, 0.15, 0.20, ks=(9, 9), sigma=(2.0, 2.0))
    cudnn = torch.backends.cudnn
    orig_bench, orig_tf32 = cudnn.benchmark, cudnn.allow_tf32
    try:
        cudnn.benchmark, cudnn.allow_tf32 = True, True
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, bf16 = kornia.filters.canny(
                step, 0.15, 0.20, (9, 9), (2.0, 2.0), hysteresis=True
            )
            out_amp = det(step)
        assert (cudnn.benchmark, cudnn.allow_tf32) == (True, True)
        out = det(step)
        assert (cudnn.benchmark, cudnn.allow_tf32) == (True, True)
    finally:
        cudnn.benchmark, cudnn.allow_tf32 = orig_bench, orig_tf32
    assert out.dtype == torch.float32
    assert torch.equal(out, ref) and torch.equal(out_amp, ref)
    assert int((out[0, 0].sum(dim=1) > 0).sum()) == step.shape[-2]
    assert int((bf16[0, 0].sum(dim=1) > 0).sum()) < step.shape[-2]


def test_boost_edges_default_keeps_weak_and_binarises():
    """Default boost keeps weak NMS pixels as ``{0, 1}``; opt-in runs hysteresis."""
    f = 2 / 3
    lm = _boost_shell({"names": ["a.jpg"], "factor": f})
    lm._extract_edges()
    img_a = lm.images["a.jpg"]["image"]
    ref_no_hyst = _run_canny(img_a, 0.15 * f, 0.20 * f, 9, 2.0, hysteresis=False)
    ref_hyst = _run_canny(img_a, 0.15 * f, 0.20 * f, 9, 2.0, hysteresis=True)
    boosted = lm.images["a.jpg"]["edges_map"]
    assert (ref_no_hyst == 0.5).any()
    assert set(torch.unique(boosted).tolist()).issubset({0.0, 1.0})
    assert torch.equal(boosted, (ref_no_hyst > 0).float())
    assert int(boosted.sum()) > int(ref_hyst.sum())
    assert torch.equal(
        lm.images["b.jpg"]["edges_map"],
        lm.edge_extractor(lm.images["b.jpg"]["image"])[0, 0],
    )

    lm_hyst = _boost_shell({"names": ["a.jpg"], "factor": f, "hysteresis": True})
    lm_hyst._extract_edges()
    assert torch.equal(lm_hyst.images["a.jpg"]["edges_map"], ref_hyst)


def test_boost_edges_block_preset_names_and_fine_stage():
    """``_block_boost`` pre-set ``_boost_names`` binarises weak edges at coarse/fine."""
    f = 2 / 3
    lm_early = _boost_shell({"block": True, "factor": f})
    lm_early._extract_edges()
    assert torch.equal(
        lm_early.images["a.jpg"]["edges_map"],
        lm_early.edge_extractor(lm_early.images["a.jpg"]["image"])[0, 0],
    )

    lm = _boost_shell({"block": True, "factor": f}, boost_names=["a.jpg"])
    lm._extract_edges()
    img_a = lm.images["a.jpg"]["image"]
    ref_c = _run_canny(img_a, 0.15 * f, 0.20 * f, 9, 2.0, hysteresis=False)
    assert set(torch.unique(lm.images["a.jpg"]["edges_map"]).tolist()) <= {0.0, 1.0}
    assert torch.equal(lm.images["a.jpg"]["edges_map"], (ref_c > 0).float())

    lm._compute_distance_fields()
    reextract_edges(lm, FINE)
    ref_f_no = _run_canny(img_a, 0.15 * f, 0.20 * f, 7, 1.33, hysteresis=False)
    ref_f_hy = _run_canny(img_a, 0.15 * f, 0.20 * f, 7, 1.33, hysteresis=True)
    boosted_f = lm.images["a.jpg"]["edges_map"]
    assert (ref_f_no == 0.5).any()
    assert set(torch.unique(boosted_f).tolist()).issubset({0.0, 1.0})
    assert torch.equal(boosted_f, (ref_f_no > 0).float())
    assert int(boosted_f.sum()) > int(ref_f_hy.sum())
    assert torch.equal(
        lm.images["b.jpg"]["edges_map"],
        lm.edge_extractor(lm.images["b.jpg"]["image"])[0, 0],
    )
