"""Oriented (binned) distance fields: Triton kernels vs the torch path (GPU).

With ``geo["dt_bins"]`` every edge samples field ``tgt K + bin`` of a stack
holding ``K`` fields per image. Both backends must agree, and without bins
the kernels must be the unchanged default path (covered by
``test_lm_triton.py``).
"""

from __future__ import annotations

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_lm_jacobian import ASPECT, CLAMP, DELTA, MIN_DEPTH
from test_lm_triton import _cuda_problem

from epo.lm_helpers import lm_system, oriented
from epo.lm_helpers.oriented import _transported_angle, bin_index, transported_bins
from epo.lm_helpers.residuals import decode_dt, pack_dt
from epo.lm_helpers.rotations import quat_to_rotmat
from epo.lm_helpers.system import _row_aspect, _row_inputs, _row_k1

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernels need a GPU"
)


def _binned(geo, rows, K=4, seed=3, packed=False):
    """``geo`` with ``K`` perturbed copies of each field and random bins."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    dt = geo["dt_fields"]  # (N, 1, Hc, Wc)
    N = dt.shape[0]
    scale = 1 + 0.5 * torch.rand(N, K, 1, 1, 1, generator=g).cuda() * (K > 1)
    fields = (dt[:, None] * scale).reshape(N * K, 1, *dt.shape[-2:]).contiguous()
    if packed:
        fields = pack_dt(fields.square())
    m, P = rows["src"].shape[0], geo["edges"].shape[1]
    bins = torch.randint(0, K, (m, P), generator=g).to(torch.uint8).cuda()
    return {**geo, "dt_fields": fields, "dt_bins": bins, "dt_k": K}


@pytest.mark.parametrize("K", [1, 4])
@pytest.mark.parametrize("packed", [False, True])
def test_binned_system_matches_reference(K, packed):
    torch.set_float32_matmul_precision("highest")
    base, geo, rows, num_pairs = _cuda_problem()
    geo_b = _binned(geo, rows, K=K, packed=packed)
    n = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = dict(need_jac=True, clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)
    out_t = lm_system(base, geo_b, rows, n, num_pairs, backend="triton", **kw)
    out_r = lm_system(base, geo_b, rows, n, num_pairs, backend="torch", **kw)
    assert torch.allclose(out_t[0], out_r[0], rtol=1e-5, atol=1e-7)
    assert (out_t[1] - out_r[1]).abs().max() < 1e-4 * out_r[1].abs().max()
    assert (out_t[2] - out_r[2]).abs().max() < 1e-4 * out_r[2].abs().max()
    for k in ("h", "g", "V"):
        assert (out_t[3][k] - out_r[3][k]).abs().max() < 1e-4 * out_r[3][
            k
        ].abs().max(), k
    # The binned cost differs from the isotropic one (the bins pick other fields).
    if K == 1 and packed:
        geo = {**geo, "dt_fields": decode_dt(geo_b["dt_fields"])}
    iso = lm_system(base, geo, rows, n, num_pairs, backend="triton", **kw)[0]
    if K > 1:
        assert not torch.isclose(iso, out_t[0])
    else:
        assert torch.isclose(iso, out_t[0])


def test_binned_packed_ext_site_matches_reference():
    """Packed int16 fields with EXT=True, HAS_K2=True, and SITE=True match torch."""
    from test_lm_tangent import _line_site

    torch.set_float32_matmul_precision("highest")
    base, geo, rows, num_pairs = _cuda_problem(
        seed=13, canvas=64, rows_kw={"ext": True}
    )
    base["k1"] = torch.tensor([0.08, -0.05], device="cuda")
    base["k2"] = torch.tensor([-0.06, 0.04], device="cuda")
    base["c"] = geo["k_params"][:, 1:3] + torch.tensor(
        [[0.7, -0.4], [-0.3, 0.5]], device="cuda"
    )
    geo_b = _binned(geo, rows, K=4, seed=7, packed=True)
    geo_b["site"] = _line_site(64, 30.4, base["q"].shape[0]).cuda()
    n = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = dict(need_jac=True, clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)
    out_t = lm_system(base, geo_b, rows, n, num_pairs, backend="triton", **kw)
    out_r = lm_system(base, geo_b, rows, n, num_pairs, backend="torch", **kw)
    assert torch.allclose(out_t[0], out_r[0], rtol=1e-5, atol=1e-7)
    assert (out_t[1] - out_r[1]).abs().max() < 1e-4 * out_r[1].abs().max()
    assert (out_t[2] - out_r[2]).abs().max() < 1e-4 * out_r[2].abs().max()
    for k in ("h", "g", "V"):
        assert (out_t[3][k] - out_r[3][k]).abs().max() < 1e-4 * out_r[3][
            k
        ].abs().max(), k


def _fp32_binned_reference(theta, emap, K, Hc, Wc):
    """FP32 EDT reference for ``_binned_fields(..., polarity=False, tol=1.0)``."""
    import torch.nn.functional as F

    from epo.losses.dt_loss import compute_distance_field
    from epo.triton_dev.losses.dt_loss import distance_transform_l2_triton

    N, H, W = emap.shape
    w_bin = math.pi / K
    centres = (torch.arange(K, device="cuda", dtype=torch.float32) + 0.5) * w_bin
    d = (torch.remainder(theta, math.pi)[:, None] - centres[:, None, None]).abs()
    d = torch.minimum(d, math.pi - d)
    seeds = emap[:, None] & (d <= 0.5 * w_bin)
    flat = seeds.float().reshape(-1, H, W)
    sq_t = distance_transform_l2_triton(flat, squared=True)
    edt_t = distance_transform_l2_triton(flat)
    assert torch.equal(sq_t.sqrt().view(torch.int32), edt_t.view(torch.int32))
    fp32 = compute_distance_field(flat, device="cuda")
    fp32 = torch.nan_to_num(fp32, nan=1e4, posinf=1e4).clamp(max=1e4)
    empty = ~seeds.reshape(-1, H, W).any(dim=(-2, -1))
    fp32 = torch.where(empty[:, None, None], torch.full_like(fp32, 1e4), fp32)
    fp32 = F.pad(fp32.reshape(N, K, H, W), (0, Wc - W, 0, Hc - H), mode="replicate")
    return fp32.reshape(N * K, 1, Hc, Wc).contiguous()


def _packed_vs_fp32_fields(N, H=60, W=62, Hc=64, Wc=64, K=4):
    """Build packed int16 and FP32 EDT oriented-field stacks (including an empty bin)."""
    g = torch.Generator(device="cuda").manual_seed(17)
    emap = torch.rand(N, H, W, generator=g, device="cuda") < 0.04
    theta = (torch.rand(N, H, W, generator=g, device="cuda") * math.pi).clamp(
        0.05 * math.pi, 0.6 * math.pi
    )
    packed = oriented._binned_fields(theta, emap, K, False, 1.0, (Hc, Wc))
    assert packed.dtype == torch.int16
    packed_4d = packed.reshape(N * K, 1, Hc, Wc).contiguous()
    fp32_4d = _fp32_binned_reference(theta, emap, K, Hc, Wc)
    return packed_4d, fp32_4d, g


def _association_inputs(base, geo, rows):
    """Per-image sources, row columns, and relative poses for association checks."""
    src_img = oriented._image_sources(base, geo, rows, MIN_DEPTH)
    cols = {**oriented._association_rows(base, geo, rows), "has_k2": False}
    R = quat_to_rotmat(base["q"])
    src, tgt = rows["src"], rows["tgt"]
    rel = oriented.relative_pose(R[src], base["t"][src], R[tgt], base["t"][tgt])
    return src_img, cols, rel


def test_packed_binned_fields_bit_identical_to_fp32_edt():
    """``_binned_fields`` + Triton decode matches FP32 EDT bit-for-bit."""
    from epo.lm_helpers.oriented import association_diag
    from epo.triton_dev.lm_helpers.oriented import association_terms_triton

    base, geo, rows, num_pairs = _cuda_problem(seed=14, canvas=64)
    N, K = base["q"].shape[0], 4
    packed_4d, fp32_4d, g = _packed_vs_fp32_fields(N, K=K)
    bins = torch.randint(
        0, K, (rows["src"].shape[0], geo["edges"].shape[1]), generator=g, device="cuda"
    ).to(torch.uint8)
    src_img, cols, rel = _association_inputs(base, geo, rows)
    p_res = association_terms_triton(src_img, geo, cols, rel, bins, packed_4d, K, CLAMP)
    f_res = association_terms_triton(src_img, geo, cols, rel, bins, fp32_4d, K, CLAMP)
    for got, want in zip(p_res[:3], f_res[:3], strict=True):
        assert torch.equal(got, want)
    assert torch.equal(
        p_res[3][p_res[0]].view(torch.int32), f_res[3][f_res[0]].view(torch.int32)
    )
    assert association_diag(
        base, geo, rows, bins, packed_4d, K, CLAMP, MIN_DEPTH
    ) == association_diag(base, geo, rows, bins, fp32_4d, K, CLAMP, MIN_DEPTH)
    n = 6 * N + 5 * base["alpha"].shape[0]
    kw = dict(need_jac=False, clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)
    g_p = {**geo, "dt_fields": packed_4d, "dt_bins": bins, "dt_k": K}
    g_f = {**geo, "dt_fields": fp32_4d, "dt_bins": bins, "dt_k": K}
    c_p = lm_system(base, g_p, rows, n, num_pairs, backend="triton", **kw)[0]
    c_f = lm_system(base, g_f, rows, n, num_pairs, backend="triton", **kw)[0]
    torch.testing.assert_close(c_p, c_f, rtol=1e-7, atol=1e-7)


def test_packed_binned_fields_saturation_boundary_cuda():
    """CUDA ``_binned_fields`` is bit-exact through sq=65533 and saturates at 65534."""
    from epo.lm_helpers.layout import DT_PACK_SAT, DT_PACK_SAT_I16

    em_big = torch.zeros(1, 26, 264, dtype=torch.bool, device="cuda")
    em_big[0, 1, 1] = True
    th_big = torch.full((1, 26, 264), 0.1, device="cuda")
    p_big = oriented._binned_fields(th_big, em_big, 2, False, 1.0, (26, 264))[0, 0]
    yy = (torch.arange(26, device="cuda")[:, None] - 1).square()
    xx = (torch.arange(264, device="cuda")[None, :] - 1).square()
    sq_big = yy + xx
    assert torch.equal(
        decode_dt(p_big[sq_big < DT_PACK_SAT]).view(torch.int32),
        sq_big[sq_big < DT_PACK_SAT].float().sqrt().view(torch.int32),
    )
    assert bool((p_big[sq_big >= DT_PACK_SAT] == DT_PACK_SAT_I16).all())


def test_bin_index():
    th = torch.tensor([-math.pi + 1e-6, -math.pi / 2, 0.0, math.pi / 2, math.pi - 1e-6])
    assert bin_index(th, 4, True).tolist() == [0, 1, 2, 3, 3]
    assert bin_index(th, 4, False).tolist() == [0, 2, 0, 2, 3]


def test_transported_angle_identity_warp():
    """Same camera on both sides: the normal angle is preserved."""
    base, geo, rows, _ = _cuda_problem()
    sl = slice(0, 2)
    R, t = quat_to_rotmat(base["q"]), base["t"]
    inputs = _row_inputs(base, geo, rows, sl, R, t)
    xy, z, aa, b = inputs[:4]
    cams = list(inputs[4:12])
    cams[2], cams[3], cams[6], cams[7] = cams[0], cams[1], cams[4], cams[5]
    cams += [*_row_k1(base, rows, sl), *_row_k1(base, rows, sl, "k2")]
    cams += [*_row_aspect(geo, rows, sl)]
    cams[8] = cams[9] = torch.zeros_like(cams[1])  # pinhole on both sides
    if cams[10] is not None:
        cams[10] = cams[11] = torch.zeros_like(cams[1])
    g = torch.Generator(device="cpu").manual_seed(0)
    ang = (torch.rand(xy.shape[:2], generator=g) * 2 * math.pi - math.pi).cuda()
    n = torch.stack([torch.cos(ang), torch.sin(ang)], -1)
    theta, _ = _transported_angle(xy, n, z, aa, b, cams, MIN_DEPTH)
    d = torch.remainder(theta - ang + math.pi, 2 * math.pi) - math.pi
    assert d.abs().max() < 1e-3


@pytest.mark.parametrize("radial", [False, True])
def test_transported_bins_match_per_row_angles(radial):
    """``transported_bins`` (source half once per image) gives the bins of
    the per-row :func:`_transported_angle` bit for bit, level rows included."""
    from test_lm_stack import _level_problem

    for level in (False, True):
        base, geo, rows, _ = _level_problem(1) if level else _cuda_problem()
        geo = {k: v for k, v in geo.items() if k not in ("dt_bins", "dt_k")}
        if radial:  # SIMPLE_RADIAL + a fixed k2 on every camera
            C = base["alpha"].shape[0]
            base = {**base, "k1": torch.full((C,), -0.05, device="cuda")}
            base["k2"] = torch.full((C,), 0.01, device="cuda")
        g = torch.Generator(device="cpu").manual_seed(4)
        ang = torch.rand(geo["edges"].shape[:2], generator=g).cuda() * 2 * math.pi
        normals = torch.stack([torch.cos(ang), torch.sin(ang)], -1)
        R, t = quat_to_rotmat(base["q"]), base["t"]
        M = rows["src"].shape[0]
        ref = torch.zeros(M, geo["edges"].shape[1], dtype=torch.uint8, device="cuda")
        for s0 in range(0, M, 3):  # the reference, per row, 3-row chunks
            sl = slice(s0, min(s0 + 3, M))
            inputs = _row_inputs(base, geo, rows, sl, R, t)
            cams = list(inputs[4:12]) + [*_row_k1(base, rows, sl)]
            cams += [*_row_k1(base, rows, sl, "k2"), *_row_aspect(geo, rows, sl)]
            n = normals[rows["src"][sl]]
            theta, _ = _transported_angle(inputs[0], n, *inputs[1:4], cams, MIN_DEPTH)
            ref[sl] = bin_index(theta, 8, True).to(torch.uint8)
        out = transported_bins(base, geo, rows, normals, 8, True, MIN_DEPTH, chunk=3)
        assert torch.equal(out, ref), (radial, level)


def test_binned_runs_match_per_image(monkeypatch):
    """Batched runs of same-size images (two sizes, short runs) give every
    image the fields it gets alone."""
    monkeypatch.setattr(oriented, "_RUN", 2 * 4)  # 2 images of K = 4 per run
    g = torch.Generator(device="cpu").manual_seed(9)
    sizes = [(40, 60)] * 3 + [(30, 60)] * 2
    ims = [torch.rand(3, h, w, generator=g).cuda() for h, w in sizes]
    emaps = [torch.rand(h, w, generator=g).cuda() < 0.05 for h, w in sizes]
    args = (4, True, 2.0, 1.0, 5, (40, 60))
    runs = list(oriented._binned_runs(ims, emaps, *args))
    assert [r[0] for r in runs] == [slice(0, 2), slice(2, 3), slice(3, 5)]
    fields = torch.cat([f for _, _, f in runs])
    for i, (im, e) in enumerate(zip(ims, emaps, strict=True)):
        theta = oriented.edge_orientation(im, 1.0, 5)
        assert torch.equal(
            fields[i], oriented._binned_fields(theta, e, *args[:3], args[5])
        )


@pytest.mark.parametrize("k2", [False, True])
@pytest.mark.parametrize("aspect", [None, ASPECT])
def test_fused_angles_match_torch(k2, aspect, monkeypatch):
    """``transported_bins``' fused kernel returns its torch path's angles bit
    for bit, every batch, including zero normals (``p``, ``p + eps t`` and
    ``p + eps n`` coincide: the normal is ``(-0, 0)``, whose angle is pi)."""
    base, geo, rows, _ = _cuda_problem(seed=9, canvas=64, aspect=aspect)
    params = {**base, "k1": torch.tensor([-0.2, 0.1], device="cuda")}
    if k2:
        params["k2"] = torch.tensor([0.15, -0.05], device="cuda")
    g = torch.Generator(device="cuda").manual_seed(3)
    ang = 2 * math.pi * torch.rand(geo["edges"].shape[:2], generator=g, device="cuda")
    normals = torch.stack([ang.cos(), ang.sin()], -1)
    normals[:, ::7] = 0.0
    fused, seen = oriented._chunk_angles_fused, []

    def both(*args):
        ref, new = oriented._chunk_angles(*args), fused(*args)
        seen.append((ref, new))
        return new

    monkeypatch.setattr(oriented, "_chunk_angles_fused", both)
    transported_bins(params, geo, rows, normals, 8, True, MIN_DEPTH, chunk=5)
    assert len(seen) > 1
    for ref, new in seen:
        assert torch.equal(ref.view(torch.int32), new.view(torch.int32))
    assert any(bool((ref == math.pi).any()) for ref, _ in seen)


@pytest.mark.parametrize("k2", [False, True])
@pytest.mark.parametrize("aspect", [None, ASPECT])
@pytest.mark.parametrize("packed", [False, True])
def test_fused_association_matches_torch(k2, aspect, packed, monkeypatch):
    """``association_diag``'s fused kernel returns its torch path's per-edge
    terms (masks, and the residual change where scored) bit for bit."""
    from epo.lm_helpers.oriented import association_diag

    base, geo, rows, _ = _cuda_problem(seed=4, canvas=64, aspect=aspect)
    on = _binned(geo, rows, packed=packed)
    params = {**base, "k1": torch.tensor([-0.2, 0.1], device="cuda")}
    if k2:
        params["k2"] = torch.tensor([0.15, -0.05], device="cuda")
    fused, seen = oriented._chunk_association_fused, []

    def both(*args):
        ref, new = oriented._chunk_association(*args), fused(*args)
        seen.append((ref, new))
        return new

    monkeypatch.setattr(oriented, "_chunk_association_fused", both)
    out = association_diag(
        params, geo, rows, on["dt_bins"], on["dt_fields"], on["dt_k"], CLAMP,
        MIN_DEPTH, chunk=5,
    )  # fmt: skip
    assert len(seen) > 1 and 0 < out["on_moved_frac"] < 1
    for (ok0, mv0, nw0, d0), (ok1, mv1, nw1, d1) in seen:
        assert torch.equal(ok0, ok1) and torch.equal(mv0, mv1) and torch.equal(nw0, nw1)
        assert torch.equal(d0[ok0].view(torch.int32), d1[ok1].view(torch.int32))
