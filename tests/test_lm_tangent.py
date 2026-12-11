"""Sub-pixel point-to-tangent residual (``lm_helpers.tangent``): the torch
reference against hand-made cases, the Devernay offset on a synthetic edge,
and the Triton kernels against the torch chain with site maps (GPU)."""

from __future__ import annotations

import math
import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.lm_helpers.photo import PHOTOMETRIC, photo_shifts
from epo.lm_helpers.residuals import pack_dt, sample_dt_with_corners
from epo.lm_helpers.rows import build_rows
from epo.lm_helpers.tangent import (
    edge_normals,
    lookup_site,
    source_shift,
    tangent_residual,
)
from epo.losses.dt_loss import compute_distance_field


def _line_site(canvas, x_line, n_img=1):
    """Maps whose every pixel is an edge pixel of the vertical line
    ``x = x_line`` (normal ``(1, 0)``, offset ``x_line - s_x``): the residual
    ``e = u - x_line`` does not depend on which pixel the site lands on."""
    s = torch.zeros(n_img, canvas, canvas, 3)
    s[..., 0] = 1.0
    s[..., 2] = x_line - torch.arange(canvas, dtype=torch.float32)[None, None, :]
    return s


def test_tangent_residual_cases():
    """Values, gradients, fallbacks: no site, past the clamp, slot without a map."""
    canvas = 32
    site = torch.zeros(1, canvas, canvas, 3)
    site[0, :, 20, 0] = 1.0  # one vertical edge column at x = 20 ...
    site[0, :, 20, 2] = 0.3  # ... whose sub-pixel position is x = 20.3
    img = torch.zeros(1, dtype=torch.long)
    u = torch.tensor([[21.0, 19.5, 23.0, 10.0]])
    v = torch.full_like(u, 8.0)
    val = torch.tensor([[1.0, 0.5, 3.0, 2.0]])  # |u - 20| as a field would give
    gx = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    gy = torch.zeros_like(gx)
    r, dx, dy = tangent_residual(site, img, u, v, val, gx, gy, clamp_max=2.5)
    # u = 21: site 20, e = 1 - 0.3 = 0.7, gradient +n
    assert (
        torch.allclose(r[0, 0], torch.tensor(0.7)) and dx[0, 0] == 1 and dy[0, 0] == 0
    )
    # u = 19.5: site 20, e = -0.5 - 0.3 = -0.8 -> |e| 0.8, gradient -n
    assert torch.allclose(r[0, 1], torch.tensor(0.8)) and dx[0, 1] == -1
    # past the clamp: untouched
    assert r[0, 2] == 3.0 and dx[0, 2] == 1.0
    # site (10 - 2 * -1 = 12) is no edge pixel: field residual kept
    assert r[0, 3] == 2.0 and dx[0, 3] == -1.0
    # a slot without a map keeps the field everywhere
    r2, dx2, _ = tangent_residual(site, torch.tensor([3]), u, v, val, gx, gy, 2.5)
    assert torch.equal(r2, val) and torch.equal(dx2, gx)


def test_devernay_offset_on_a_ramp_edge():
    """A vertical step edge at x = 20.3 (linear ramp over 3 px) gives
    normals along x and an offset of about +0.3 at the edge column."""
    H = W = 48
    x = torch.arange(W, dtype=torch.float32)
    ramp = ((x - 18.8) / 3.0).clamp(0, 1)  # 0 -> 1 across 18.8 .. 21.8, centre 20.3
    img = ramp[None, None, :].expand(1, 3, H, W).contiguous()
    emap = torch.zeros(1, H, W, dtype=torch.bool)
    emap[:, :, 20] = True
    maps = edge_normals(img, emap, sigma=1.33, kernel_size=7, subpixel=True)
    nx, ny, d = maps[0, 24, 20]
    assert abs(float(nx)) > 0.99 and abs(float(ny)) < 0.05
    assert abs(float(d) * torch.sign(nx) - 0.3) < 0.08, float(d)
    assert maps[0, 24, 21].abs().sum() == 0  # zeros off the edge pixels
    # the source shift moves the edge pixel to the sub-pixel position
    edges = torch.tensor([[[20.0, 24.0], [21.0, 24.0]]])
    pad = torch.tensor([[True, True]])
    sh = source_shift(maps, edges, pad)
    assert abs(float(sh[0, 0, 0]) - 0.3) < 0.08 and float(sh[0, 0, 1].abs()) < 0.05
    assert sh[0, 1].abs().sum() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("bins", [False, True])
def test_kernels_match_reference_with_sites(bins):
    """Cost, blocks and landmark terms of both backends agree with site maps.

    Line maps (:func:`_line_site`) make the residual independent of the
    pixel the site rounding lands on, so the two backends' last-bit
    differences in ``(u, v)`` cannot flip it; the branch logic is covered
    by :func:`test_tangent_residual_cases`.
    """
    from test_lm_jacobian import CLAMP, DELTA, MIN_DEPTH
    from test_lm_oriented import _binned
    from test_lm_triton import _cuda_problem

    from epo.lm_helpers import lm_system

    base, geo, rows, num_pairs = _cuda_problem(seed=21, canvas=64)
    if bins:
        geo = _binned(geo, rows)
    N = geo["edges"].shape[0]
    geo["site"] = _line_site(64, 30.4, N).cuda()
    n_c = 6 * N + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        c0, H0, g0, l0 = lm_system(
            base, geo, rows, n_c, num_pairs, backend="torch", **kw
        )
        c1, H1, g1, l1 = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", **kw
        )
        plain = dict(geo)
        del plain["site"]
        c2 = lm_system(base, plain, rows, n_c, num_pairs, backend="triton", **kw)[0]
    finally:
        torch.set_float32_matmul_precision(prev)
    assert abs(float(c1 - c0)) < 1e-5 * abs(float(c0))
    assert (H1 - H0).abs().max() < 1e-4 * H0.abs().max()
    assert (g1 - g0).abs().max() < 1e-4 * g0.abs().max()
    for k in ("h", "g", "V"):
        assert (l1[k] - l0[k]).abs().max() < 1e-4 * l0[k].abs().max(), k
    assert abs(float(c2 - c1)) > 1e-3 * abs(float(c1)), "the sites changed nothing"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("weighted", [False, True])
def test_kernels_match_reference_with_photometric_shifts(weighted):
    """With per-lane photometric shifts (``geo["ph"]``, :mod:`lm_helpers.photo`)
    and, ``weighted``, per-lane cost weights (``geo["pw"]``), both backends
    agree, and the shifts change the system.
    """
    from test_lm_jacobian import CLAMP, DELTA, MIN_DEPTH
    from test_lm_triton import _cuda_problem

    from epo.lm_helpers import lm_system

    base, geo, rows, num_pairs = _cuda_problem(seed=22, canvas=64)
    N, P = geo["edges"].shape[:2]
    geo["site"] = _line_site(64, 30.4, N).cuda()
    M = rows["src"].shape[0]
    gen = torch.Generator().manual_seed(3)
    geo["ph"] = (0.3 * (torch.rand(M, P, generator=gen) - 0.5)).cuda()
    if weighted:
        geo["pw"] = (0.25 + 0.75 * torch.rand(M, P, generator=gen)).cuda()
    n_c = 6 * N + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        c0, H0, g0, l0 = lm_system(
            base, geo, rows, n_c, num_pairs, backend="torch", **kw
        )
        c1, H1, g1, l1 = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", **kw
        )
        plain = {k: v for k, v in geo.items() if k not in ("ph", "pw")}
        c2 = lm_system(base, plain, rows, n_c, num_pairs, backend="triton", **kw)[0]
    finally:
        torch.set_float32_matmul_precision(prev)
    assert abs(float(c1 - c0)) < 1e-5 * abs(float(c0))
    assert (H1 - H0).abs().max() < 1e-4 * H0.abs().max()
    assert (g1 - g0).abs().max() < 1e-4 * g0.abs().max()
    for k in ("h", "g", "V"):
        assert (l1[k] - l0[k]).abs().max() < 1e-4 * l0[k].abs().max(), k
    assert abs(float(c2 - c1)) > 1e-4 * abs(float(c1)), "the shifts changed nothing"


def _oblique_maps(dev, canvas=48):
    """DT + sparse site maps with 00/11, 01/10 saddles (distinct offsets) and padded border."""
    N, W, inv_s2 = 2, canvas - 4, 1.0 / math.sqrt(2.0)
    seeds = torch.zeros(N, canvas, W, device=dev)
    site = torch.zeros(N, canvas, canvas, 3, device=dev)
    for x in range(4, 18):  # main diagonal y = x (00/11 saddles, alternating offsets)
        seeds[:, x, x] = 1.0
        site[:, x, x] = torch.tensor(
            [inv_s2, -inv_s2, 0.18 if x % 2 else -0.12], device=dev
        )
    for x in range(4, 18):  # anti-diagonal y = 42 - x (01/10 saddles)
        seeds[:, 42 - x, x] = 1.0
        site[:, 42 - x, x] = torch.tensor(
            [inv_s2, inv_s2, 0.15 if x % 2 else -0.10], device=dev
        )
    for y in (10, 14, 18, 22, 26, 30, 34, 35, 36, 37, 38):  # border x = W - 1
        seeds[:, y, W - 1] = 1.0
        site[:, y, W - 1] = torch.tensor([1.0, 0.0, -0.2], device=dev)
    dt_img = compute_distance_field(seeds, device=dev)[:, None]
    dt = F.pad(dt_img, (0, canvas - W, 0, 0), mode="replicate").contiguous()
    return dt, site, W


def _oblique_points(W, dev):
    """64 target saddle / padded-border points covering all 4 corner bits."""
    pts = [
        p
        for k in range(6, 15)
        for p in ((k + 0.65, k + 0.3), (k + 0.7, k + 0.35), (k + 0.5, k + 0.5))
    ]
    pts += [
        p
        for k in range(6, 15)
        for p in (
            (k + 0.35, 41 - k + 0.3),
            (k + 0.3, 41 - k + 0.35),
            (k + 0.5, 41 - k + 0.5),
        )
    ]
    pts += [(W - 0.3, y + 0.2) for y in (10, 14, 18, 22, 26, 30, 34, 35, 36, 37)]
    return torch.tensor(pts, device=dev)


def _oblique_scene(device="cpu", canvas=48):
    """2-image synthetic problem exercising all 4 corner bits and padded-border skips."""
    dev, N = torch.device(device), 2
    dt, site, W = _oblique_maps(dev, canvas)
    p = _oblique_points(W, dev)
    P = p.shape[0]
    # Non-zero baseline & asymmetric depths with binary-exact shifts so both
    # rows still land bit-exact on ``p`` while ``g`` and landmarks are live.
    edges = torch.stack(
        [
            p - torch.tensor([2.0, 4.0], device=dev),
            p + torch.tensor([1.0, 2.0], device=dev),
        ]
    ).contiguous()
    depth = torch.stack(
        [torch.full((P,), 2.0, device=dev), torch.full((P,), 4.0, device=dev)]
    )
    base = {
        "q": torch.tensor([[1.0, 0.0, 0.0, 0.0]] * N, device=dev),
        "t": torch.tensor([[0.0, 0.0, 0.0], [0.125, 0.25, 0.0]], device=dev),
        "alpha": torch.zeros(N, device=dev),
        "a": torch.zeros(N, P, device=dev),
    }
    geo = {
        "k_params": torch.tensor([[32.0, 24.0, 24.0]] * N, device=dev),
        "edges": edges,
        "depth": depth,
        "pad": torch.ones(N, P, dtype=torch.bool, device=dev),
        "hw": torch.tensor([[canvas, W]] * N, dtype=torch.int32, device=dev),
        "dt_fields": dt,
        "site": site,
    }
    rows = build_rows(torch.tensor([[0, 1, 0, 1]], device=dev), N, N, dev)
    return base, geo, rows


def _oblique_photo_ctx(P, device="cpu", canvas=48):
    """Smooth ramps across all three edges of ``_oblique_scene`` (+0.3 px in image 1)."""
    dev, W, inv_s2 = torch.device(device), canvas - 4, 1.0 / math.sqrt(2.0)
    yy, xx = torch.meshgrid(
        torch.arange(canvas, device=dev),
        torch.arange(canvas, device=dev),
        indexing="ij",
    )
    xf, yf = xx.float(), yy.float()
    d = torch.where(
        xf > 22,
        xf - (W - 1),
        torch.where(yf <= 21, (xf - yf) * inv_s2, (xf + yf - 42.0) * inv_s2),
    )
    grey = torch.stack(
        [100.0 + 80.0 * torch.tanh(d / 1.5), 100.0 + 80.0 * torch.tanh((d - 0.3) / 1.5)]
    )
    taps = torch.arange(-PHOTOMETRIC["half"], PHOTOMETRIC["half"] + 1, device=dev) * 0.5
    p0 = 100.0 + 80.0 * torch.tanh(taps / 1.5)
    p0 = (p0 - p0.mean()) / (p0.std() + 1e-6)
    return {
        "grey": grey,
        "prof": p0[None, None].expand(2, P, -1).contiguous(),
        "pok": torch.ones(2, P, dtype=torch.bool, device=dev),
        "cfg": {**PHOTOMETRIC, "weight": "half"},
    }


def test_tangent_residual_oblique_saddle():
    """Saddle cells on diagonal steps recover all four corner bits (00/01/10/11)."""
    inv_s2 = 1.0 / math.sqrt(2.0)
    seeds, site = torch.zeros(1, 16, 16), torch.zeros(1, 16, 16, 3)
    for x in range(2, 7):  # 45-deg edge y = x; distinct offset at (4, 4) vs (3, 3)
        seeds[0, x, x] = 1.0
        site[0, x, x] = torch.tensor([inv_s2, -inv_s2, 0.07 if x % 2 == 0 else 0.0])
    for x, y in ((8, 3), (9, 3), (10, 4), (11, 4)):  # shallow oblique step
        seeds[0, y, x], site[0, y, x] = 1.0, torch.tensor([0.3, -0.9539392, 0.02])
    for x in range(2, 6):  # anti-diagonal edge y = 13 - x
        seeds[0, 13 - x, x] = 1.0
        site[0, 13 - x, x] = torch.tensor([inv_s2, inv_s2, -0.05])
    dt = compute_distance_field(seeds, device=torch.device("cpu"))[:, None]
    u = torch.tensor([[3.6, 3.5, 3.7, 9.65, 3.4, 3.3]])
    v = torch.tensor([[3.4, 3.5, 3.35, 3.3, 9.4, 9.35]])
    img = torch.zeros(1, dtype=torch.long)
    val, gx, gy, corners = sample_dt_with_corners(dt, img, u, v)
    # Without corners, all six saddle lanes miss and stay at val (~0.5).
    assert torch.allclose(tangent_residual(site, img, u, v, val, gx, gy, 2.5)[0], val)
    has, sx, sy, *_ = lookup_site(site, img, u, v, val, gx, gy, 2.5, corners=corners)
    assert bool(has.all())
    assert torch.equal(sx[0], torch.tensor([3.0, 3.0, 4.0, 9.0, 4.0, 3.0]))
    assert torch.equal(sy[0], torch.tensor([3.0, 3.0, 4.0, 3.0, 9.0, 10.0]))
    r, dx, _ = tangent_residual(site, img, u, v, val, gx, gy, 2.5, corners=corners)
    e3 = abs(0.3 * 0.65 - 0.9539392 * 0.3 - 0.02)
    want = torch.tensor([0.2 * inv_s2, 0.0, 0.35 * inv_s2 - 0.07, e3])
    assert torch.allclose(r[0, :4], want, atol=1e-5)
    assert torch.allclose(dx[0, 1], torch.tensor(inv_s2), atol=1e-6)
    # Past clamp or out-of-range slot stays untouched even in a saddle cell.
    r_cl = tangent_residual(site, img, u, v, val, gx, gy, 0.2, corners=corners)[0]
    r_no = tangent_residual(
        site, torch.tensor([2]), u, v, val, gx, gy, 2.5, corners=corners
    )[0]
    assert torch.equal(r_cl, val) and torch.equal(r_no, val)


def test_tangent_fallback_skips_padded_zero_corner():
    """A replicate-padded zero corner with no site entry cannot shadow a real seed."""
    H, W, Wc = 12, 10, 14
    seeds = torch.zeros(1, H, W)
    seeds[0, 5, 9] = 1.0  # border edge pixel at x = W - 1
    dt_img = compute_distance_field(seeds, device=torch.device("cpu"))[:, None]
    dt = F.pad(dt_img, (0, Wc - W, 0, 0), mode="replicate")
    site = torch.zeros(1, H, Wc, 3)  # zero-padded outside [0, W)
    site[0, 5, 9] = torch.tensor([1.0, 0.0, -0.2])
    img = torch.zeros(1, dtype=torch.long)
    # (9.7, 5.2): corner (10, 5) is closer and has dt=0, but no site -> pick (9, 5).
    # (10.3, 5.2): pure padding -> keep field value.
    u, v = torch.tensor([[9.7, 10.3]]), torch.tensor([[5.2, 5.2]])
    val, gx, gy, corners = sample_dt_with_corners(dt, img, u, v)
    has, sx, sy, _, _, _ = lookup_site(
        site, img, u, v, val, gx, gy, 2.5, corners=corners
    )
    assert bool(has[0, 0]) and not bool(has[0, 1])
    assert float(sx[0, 0]) == 9.0 and float(sy[0, 0]) == 5.0
    r, dx, dy = tangent_residual(site, img, u, v, val, gx, gy, 2.5, corners=corners)
    assert torch.allclose(r[0, 0], torch.tensor(0.9), atol=1e-6)
    assert float(dx[0, 0]) == 1.0 and float(dy[0, 0]) == 0.0
    assert torch.equal(r[0, 1], val[0, 1])


def test_photo_shifts_oblique_saddle_cpu():
    """The photometric pass finds all four corner bits and padded-border sites (CPU)."""
    base, geo, rows = _oblique_scene("cpu")
    P = geo["edges"].shape[1]
    ctx = _oblique_photo_ctx(P, "cpu")
    out, w = torch.zeros(2, P), torch.zeros(2, P)
    photo_shifts(base, geo, rows, ctx, 3.0, 1e-3, 64, out, "torch", w)
    # Row 0 targets image 1 (edge at +0.3 along n); offsets in [-0.20, +0.18].
    assert (out[0] > 0.05).all() and (out[0] < 0.65).all()
    assert abs(float(out[0, 0] - out[0, 1]) - 0.3) < 0.05  # corner 00 vs 11 offset
    assert abs(float(out[0, 28] - out[0, 27]) - 0.25) < 0.05  # corner 10 vs 01 offset
    assert (w == 1.0).all()


def test_packed_oblique_saddle_cpu():
    """Packed int16 oriented fields match FP32 on oblique saddles and photo (CPU)."""
    from epo.lm_helpers import lm_system

    base, geo, rows = _oblique_scene("cpu")
    N, P, K = 2, geo["edges"].shape[1], 4
    n_c, dt = 6 * N + 5 * base["alpha"].shape[0], geo["dt_fields"]
    fp32 = dt[:, None].expand(N, K, 1, *dt.shape[-2:]).reshape(N * K, 1, *dt.shape[-2:])
    packed = pack_dt(fp32.square()).contiguous()
    gen = torch.Generator().manual_seed(3)
    bins = torch.randint(0, K, (rows["src"].shape[0], P), generator=gen).to(torch.uint8)
    geo_f = {**geo, "dt_fields": fp32.contiguous(), "dt_bins": bins, "dt_k": K}
    geo_p = {**geo, "dt_fields": packed, "dt_bins": bins, "dt_k": K}
    kw = {"clamp_max": 3.0, "huber_delta": 0.5, "min_depth": 1e-3}
    c0, H0, g0, l0 = lm_system(base, geo_f, rows, n_c, 1, backend="torch", **kw)
    c1, H1, g1, l1 = lm_system(base, geo_p, rows, n_c, 1, backend="torch", **kw)
    plain = {k: v for k, v in geo_p.items() if k != "site"}
    c2 = lm_system(base, plain, rows, n_c, 1, backend="torch", **kw)[0]
    assert torch.allclose(c1, c0, rtol=1e-6, atol=1e-7) and float(c1) < 0.7 * float(c2)
    assert torch.allclose(H1, H0, rtol=1e-5, atol=1e-6)
    assert torch.allclose(g1, g0, rtol=1e-5, atol=1e-6)
    for k in ("h", "g", "V"):
        assert torch.allclose(l1[k], l0[k], rtol=1e-5, atol=1e-6), k
    ctx = _oblique_photo_ctx(P, "cpu")
    o0, o1, w0, w1 = (torch.zeros(2, P) for _ in range(4))
    photo_shifts(base, geo_f, rows, ctx, 3.0, 1e-3, 64, o0, "torch", w0)
    photo_shifts(base, geo_p, rows, ctx, 3.0, 1e-3, 64, o1, "torch", w1)
    assert (o1 != 0).all() and torch.equal(o1, o0) and torch.equal(w1, w0)
    # Raw int16 0 encodes sq=32768 (~181 px), never a zero-distance corner.
    bogus = packed.clone()
    bogus[0, 0, 10, 10] = 0
    site = torch.zeros(1, *dt.shape[-2:], 3)
    site[0, 10, 10, 0] = 1.0
    u, v = torch.tensor([[10.2]]), torch.tensor([[10.2]])
    z1 = torch.zeros(1, dtype=torch.long)
    val, gx, gy, corners = sample_dt_with_corners(bogus, z1[:, None], u, v)
    assert not bool(lookup_site(site, z1, u, v, val, gx, gy, 500.0, corners=corners)[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize(
    ("bins", "packed"), [(False, False), (True, False), (True, True)]
)
def test_kernels_match_reference_on_oblique_edge(bins, packed):
    """Both backends agree on all 4 saddle corners and padded-border sites."""
    from test_lm_oriented import _binned

    from epo.lm_helpers import lm_system

    base, geo, rows = _oblique_scene("cuda")
    if bins:
        geo = _binned(geo, rows, packed=packed)
    N, P = 2, geo["edges"].shape[1]
    n_c = 6 * N + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": 3.0, "huber_delta": 0.5, "min_depth": 1e-3}
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        c0, H0, g0, l0 = lm_system(base, geo, rows, n_c, 1, backend="torch", **kw)
        c1, H1, g1, l1 = lm_system(base, geo, rows, n_c, 1, backend="triton", **kw)
        plain = {k: v for k, v in geo.items() if k != "site"}
        c2 = lm_system(base, plain, rows, n_c, 1, backend="triton", **kw)[0]
    finally:
        torch.set_float32_matmul_precision(prev)
    assert g0.abs().max() > 1e-2 and l0["h"].abs().max() > 1e-3
    assert abs(float(c1 - c0)) < 1e-5 * abs(float(c0))
    assert (H1 - H0).abs().max() < 1e-4 * H0.abs().max()
    assert (g1 - g0).abs().max() < 1e-4 * g0.abs().max()
    for k in ("h", "g", "V"):
        assert (l1[k] - l0[k]).abs().max() < 1e-4 * l0[k].abs().max(), k
    assert float(c1) < 0.7 * float(c2), "oblique saddle sites did not lower cost"
    ctx = _oblique_photo_ctx(P, "cuda")
    o0, o1 = torch.zeros(2, P, device="cuda"), torch.zeros(2, P, device="cuda")
    w0, w1 = torch.zeros(2, P, device="cuda"), torch.zeros(2, P, device="cuda")
    photo_shifts(base, geo, rows, ctx, 3.0, 1e-3, 64, o0, "torch", w0)
    photo_shifts(base, geo, rows, ctx, 3.0, 1e-3, 64, o1, "triton", w1)
    assert (o0 != 0).all() and (o1 - o0).abs().max() < 1e-3
    assert (w1 - w0).abs().max() < 1e-4
