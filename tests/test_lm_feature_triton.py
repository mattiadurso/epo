"""The featuremetric term fused into the Triton row kernels vs the torch chain
(needs a GPU).

EPO-LM's feature stage (``EPOLM._feature_stage``) scores the feature points
alone (the pad is emptied) with the Tukey-weighted, whitened featuremetric
residual of ``lm_helpers.residuals._feature_terms``. With ``geo["feat"]`` the
kernels (``triton_dev.lm_helpers.system.common._sample_feat``) must assemble
the same cost, normal equations and landmark terms as ``lm_row_blocks``, in
every layout the stage runs in production: pinhole, radial ``k1`` / ``k2``
with the extended layout, anisotropic pixels, live bounds, half-precision
maps, and rows that sample a pyramid level (no map: masked).
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_lm_jacobian import ASPECT, CLAMP, DELTA, MIN_DEPTH
from test_lm_triton import _cuda_problem

from epo.lm_helpers import lm_system
from epo.lm_helpers.dense_features import normalized, sample_bicubic

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Triton kernels need a GPU"
)


@pytest.fixture(autouse=True)
def _full_fp32_matmul():
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    yield
    torch.set_float32_matmul_precision(prev)


def _smooth_maps(g, n_img, H, W, channels):
    maps = torch.randn(n_img, H, W, channels, generator=g)
    maps = maps.cumsum(1).cumsum(2) / max(H, W)
    return maps - maps.mean(dim=(1, 2), keepdim=True) + 0.3


def _feature_problem(seed=5, channels=8, half=True, cutoff=1.0, n_img=4, **kw):
    """``_cuda_problem`` (per-pixel depth) with feature maps of ``1.5 x
    1.25`` the canvas measuring the pad's edges (the pad is emptied, as in
    the stage). ``half``: the maps in float16, as the stage stores them.
    """
    canvas = 64
    base, geo, rows, num_pairs = _cuda_problem(
        seed=seed, n_img=n_img, n_pts=1024, canvas=canvas, **kw
    )
    g = torch.Generator().manual_seed(seed + 100)
    n_img = base["q"].shape[0]
    sx, sy = 1.5, 1.25
    maps = _smooth_maps(g, n_img, int(canvas * sy), int(canvas * sx), channels)
    maps = maps.cuda()
    if half:
        maps = maps.half()
    scale = torch.tensor([[sx, sy]], device="cuda").expand(n_img, 2).contiguous()
    mask = geo["pad"].clone()
    geo["pad"] = torch.zeros_like(geo["pad"])
    xy = geo["edges"]
    ref = sample_bicubic(
        maps, torch.arange(n_img, device="cuda"), (xy[..., 0] + 0.5) * sx - 0.5,
        (xy[..., 1] + 0.5) * sy - 0.5, grad=False,
    )  # fmt: skip
    ref = ref + 0.2 * torch.randn(ref.shape, generator=g).cuda()  # not a match
    geo["feat"] = {
        "maps": maps, "mask": mask, "src": normalized(ref), "scale": scale,
        "cutoff": cutoff,
    }  # fmt: skip
    return base, geo, rows, num_pairs


def _both(base, geo, rows, num_pairs):
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    kw = {
        "clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH,
        "need_jac": True,
    }  # fmt: skip
    n_c = 6 * N + 5 * C
    ref = lm_system(base, geo, rows, n_c, num_pairs, backend="torch", **kw)
    out = lm_system(base, geo, rows, n_c, num_pairs, backend="triton", **kw)
    return ref, out


def _assert_close(ref, out, tol=1e-4):
    c0, H0, g0, l0 = ref
    c1, H1, g1, l1 = out
    assert float(c0) > 0 and H0.abs().max() > 0, "degenerate problem"
    assert abs(float(c1 - c0)) < tol * abs(float(c0))
    assert (H1 - H0).abs().max() < tol * H0.abs().max()
    assert (g1 - g0).abs().max() < tol * g0.abs().max()
    for k in ("h", "g", "V"):
        assert (l1[k] - l0[k]).abs().max() < tol * l0[k].abs().max(), k


@pytest.mark.parametrize("channels", [4, 8])
def test_pinhole_system_matches_torch(channels):
    """Cost, normal equations and landmark terms, with 4 and 8 channels."""
    prob = _feature_problem(channels=channels)
    _assert_close(*_both(*prob))


@pytest.mark.parametrize("half", [True, False])
def test_map_dtype(half):
    """Half and float maps give the torch chain's numbers either way."""
    prob = _feature_problem(seed=6, half=half)
    _assert_close(*_both(*prob))


@pytest.mark.parametrize("k2", [None, (-0.06, 0.04)])
def test_extended_radial_system_matches_torch(k2):
    """Radial ``k1`` (and ``k2``) with the extended layout: the production
    layout of the SIMPLE_RADIAL datasets."""
    base, geo, rows, num_pairs = _feature_problem(seed=7, rows_kw={"ext": True})
    base["k1"] = torch.tensor((0.05, -0.03), device="cuda")
    if k2 is not None:
        base["k2"] = torch.tensor(k2, device="cuda")
    _assert_close(*_both(base, geo, rows, num_pairs))


def test_aspect_and_live_match_torch():
    """Anisotropic pixels and per-image live bounds (edge blocks skipped)."""
    base, geo, rows, num_pairs = _feature_problem(seed=8, aspect=ASPECT)
    mask = geo["feat"]["mask"]
    idx = torch.arange(mask.shape[1], device="cuda") + 1
    geo["live"] = torch.where(mask, idx, 0).max(1).values.to(torch.int32)
    _assert_close(*_both(base, geo, rows, num_pairs))


def test_tukey_cutoff_matters():
    """Edges past the cutoff cost a constant and pull nothing on both
    backends: a smaller cutoff changes the system the same way."""
    base, geo, rows, num_pairs = _feature_problem(seed=9)
    ref, out = _both(base, geo, rows, num_pairs)
    geo["feat"]["cutoff"] = 0.5
    ref2, out2 = _both(base, geo, rows, num_pairs)
    _assert_close(ref2, out2)
    assert abs(float(ref2[0] - ref[0])) > 1e-3 * abs(float(ref[0]))
    assert abs(float(out2[0] - out[0])) > 1e-3 * abs(float(out[0]))


def test_level_rows_are_masked():
    """A row that samples a pyramid level (``rows["dt_idx"] != tgt``) has no
    feature map: its points count for nothing on both backends."""
    base, geo, rows, num_pairs = _feature_problem(seed=10)
    tgt = rows["tgt"]
    m = tgt.shape[0]
    rows = dict(rows)
    lvl = torch.zeros(m, device="cuda")
    dt_idx = tgt.clone()
    dt_idx[::3] = (tgt[::3] + 1) % base["q"].shape[0]  # every third row: a level
    rows.update(dt_idx=dt_idx, lvl=lvl, hw_t=geo["hw"][tgt])
    ref, out = _both(base, geo, rows, num_pairs)
    _assert_close(ref, out)
    plain = {**rows}
    for k in ("dt_idx", "lvl", "hw_t"):
        del plain[k]
    full = lm_system(
        base, geo, plain, 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0],
        num_pairs, backend="triton", clamp_max=CLAMP, huber_delta=DELTA,
        min_depth=MIN_DEPTH, need_jac=False,
    )[0]  # fmt: skip
    changed = abs(float(full - out[0])) > 1e-3 * abs(float(full))
    assert changed, "masking changed nothing"


def test_pose_only_parity_and_intr_zero_transitions():
    """``pose_only=True`` matches full pose/depth terms, zeroes frozen
    intrinsic ``V`` rows across torch/list/full transitions, and resists
    masked NaN raw depths.
    """
    for ext in (False, True):
        base, geo, rows, num_pairs = _feature_problem(
            seed=11 + int(ext), rows_kw={"ext": ext}
        )
        N, C = base["q"].shape[0], base["alpha"].shape[0]
        n_pose, n_c = 6 * N, 6 * N + 5 * C
        rows = dict(rows, land_buf={})
        kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)

        # Torch full -> Triton pose_only must clear stale intrinsic V rows.
        _, H0, g0, l0 = lm_system(
            base, geo, rows, n_c, num_pairs, backend="torch", **kw
        )
        V0 = l0["V"].clone()
        assert rows["land_buf"]["intr_zero"] is False
        _, H1, g1, l1 = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        assert l1["V"].data_ptr() != V0.data_ptr()
        assert rows["land_buf"]["intr_zero"] is True
        intr = (l1["gidx"] >= n_pose) & (l1["gidx"] < n_c)
        assert float(l1["V"][intr].abs().max()) == 0.0
        assert float(H1[n_pose:, :].abs().max()) == 0.0
        assert float(g1[n_pose:].abs().max()) == 0.0
        pose = l1["gidx"] < n_pose
        assert torch.allclose(
            H1[:n_pose, :n_pose], H0[:n_pose, :n_pose], rtol=1e-4, atol=1e-4
        )
        assert torch.allclose(g1[:n_pose], g0[:n_pose], rtol=1e-4, atol=1e-4)
        assert torch.allclose(l1["h"], l0["h"], rtol=1e-4, atol=1e-5)
        assert torch.allclose(l1["g"], l0["g"], rtol=1e-4, atol=1e-5)
        assert torch.allclose(l1["V"][pose], V0[pose], rtol=1e-4, atol=1e-4)

        # Full Triton -> pose_only -> masked NaN raw depth stays finite.
        geo_nan = dict(geo, depth=geo["depth"].clone(), pad=geo["pad"].clone())
        geo_nan["feat"] = dict(geo["feat"], mask=geo["feat"]["mask"].clone())
        geo_nan["pad"][0, -1] = False
        geo_nan["feat"]["mask"][0, -1] = False
        geo_nan["depth"][0, -1] = float("nan")
        lm_system(base, geo_nan, rows, n_c, num_pairs, backend="triton", **kw)
        _, Hn, gn, ln = lm_system(
            base, geo_nan, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        assert torch.isfinite(Hn).all() and torch.isfinite(gn).all()
        assert torch.isfinite(ln["h"]).all() and torch.isfinite(ln["g"]).all()
        assert torch.isfinite(ln["V"]).all()
        assert float(ln["V"][intr].abs().max()) == 0.0


def test_lm_feat_norms_matches_torch_record():
    """``lm_feat_norms`` matches the torch recording path across full, chunked,
    edge-list (including empty lists and ``n_off``), and level-row inputs.
    """
    from epo.lm_helpers.system import edge_lists, lm_feat_norms

    for ext in (False, True):
        base, geo, rows, num_pairs = _feature_problem(
            seed=21 + int(ext), rows_kw={"ext": ext}
        )
        N, C = base["q"].shape[0], base["alpha"].shape[0]
        n_c = 6 * N + 5 * C
        # Include a pyramid-level row (dt_idx != tgt -> ftgt == -1).
        rows = dict(rows)
        tgt = rows["tgt"]
        dt_idx = tgt.clone()
        dt_idx[0] = (tgt[0] + 1) % N
        rows.update(dt_idx=dt_idx, lvl=torch.zeros_like(tgt), hw_t=geo["hw"][tgt])

        # Torch reference recording pass.
        geo_ref = dict(geo, feat=dict(geo["feat"], record=[], record_full=[]))
        lm_system(
            base, geo_ref, rows, n_c, num_pairs, need_jac=False,
            clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
            chunk_rows=3, backend="torch",
        )  # fmt: skip
        ref_n = torch.cat(geo_ref["feat"]["record"]).float()
        ref_nf, ref_vf = (
            torch.cat(x) for x in zip(*geo_ref["feat"]["record_full"], strict=True)
        )

        # Triton single-chunk and multi-chunk parity (full + compact).
        for ch in (1024, 3):
            out_n, out_full = lm_feat_norms(
                base, geo, rows, min_depth=MIN_DEPTH, chunk_rows=ch, return_full=True
            )
            out_nf, out_vf = (torch.cat(x) for x in zip(*out_full, strict=True))
            assert torch.equal(out_vf, ref_vf)
            assert torch.allclose(out_nf, ref_nf, rtol=1e-4, atol=1e-5)
            assert torch.allclose(out_n, ref_n, rtol=1e-4, atol=1e-5)

        # Active edge list (including an empty row list and unlisted n_off edges).
        listed = ref_vf.clone()
        listed[:, ::2] = False
        listed[-1, :] = False  # empty edge list on last row
        lst = edge_lists(listed, ref_vf, rows)
        geo_lst = dict(geo, feat=dict(geo["feat"], list=lst, record=[]))
        lm_system(
            base, geo_lst, rows, n_c, num_pairs, need_jac=False,
            clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH,
            chunk_rows=3, backend="torch",
        )  # fmt: skip
        ref_ln = torch.cat(geo_lst["feat"]["record"]).float()
        geo_lst_t = dict(geo, feat=dict(geo["feat"], list=lst))
        out_ln, out_full_none = lm_feat_norms(
            base, geo_lst_t, rows, min_depth=MIN_DEPTH, chunk_rows=3, return_full=False
        )
        assert out_full_none is None
        assert out_ln.shape == ref_ln.shape
        assert torch.allclose(out_ln, ref_ln, rtol=1e-4, atol=1e-5)


def test_bias_relu_triton_nhwc_nchw_and_nan():
    """``bias_relu_triton`` matches ``_bias_relu_torch`` bit-for-bit across
    NCHW and ``channels_last`` (NHWC), ``B=1`` and ``B=3``, 1x1 shapes, and
    preserves NaN.
    """
    from epo.lm_helpers.dense_features import _bias_relu_torch
    from epo.triton_dev.lm_helpers.dense_features import bias_relu_triton

    g = torch.Generator(device="cuda").manual_seed(31)
    for B, H, W in ((1, 37, 53), (3, 19, 29), (2, 1, 1)):
        for fmt in (torch.contiguous_format, torch.channels_last):
            y = torch.randn(
                B, 64, H, W, generator=g, device="cuda", dtype=torch.float16
            )
            y = y.contiguous(memory_format=fmt)
            y[0, 3, 0, 0] = float("nan")
            b = torch.randn(64, generator=g, device="cuda", dtype=torch.float32)
            ref = _bias_relu_torch(y.clone(), b)
            out = bias_relu_triton(y.clone(), b)
            assert torch.equal(torch.isnan(ref), torch.isnan(out))
            finite = ~torch.isnan(ref)
            assert torch.equal(ref[finite], out[finite])


@pytest.mark.parametrize("K", [1, 5, 8, 16, 20])
@pytest.mark.parametrize("has_bias", [False, True])
def test_project_store_nhwc_triton_parity(K, has_bias):
    """``project_store_nhwc_triton`` matches ``_project_conv`` across odd and
    power-of-two ``K`` (including ``k_pad=32``), NCHW and NHWC inputs, NaN
    propagation, with and without fused bias+ReLU, leaving padding and other
    slots untouched.
    """
    from epo.lm_helpers.dense_features import _bias_relu_torch, _project_conv
    from epo.triton_dev.lm_helpers.dense_features import project_store_nhwc_triton

    g = torch.Generator(device="cuda").manual_seed(40 + K + int(has_bias))
    for B, H, W, Hc, Wc, fmt in (
        (2, 41, 59, 48, 64, torch.channels_last),
        (1, 17, 23, 24, 32, torch.contiguous_format),
        (1, 1, 1, 4, 4, torch.channels_last),
    ):
        y = torch.randn(B, 64, H, W, generator=g, device="cuda", dtype=torch.float16)
        y = y.contiguous(memory_format=fmt)
        if not has_bias:
            y = torch.relu(y)
        y[0, 5, 0, 0] = float("nan")
        b = (
            torch.randn(64, generator=g, device="cuda", dtype=torch.float32)
            if has_bias
            else None
        )
        U = torch.linalg.qr(torch.randn(64, K, generator=g, device="cuda"))[0].half()
        sentinel = -7.0
        maps_ref = torch.full(
            (4, Hc, Wc, K), sentinel, device="cuda", dtype=torch.float16
        )
        maps_tri = maps_ref.clone()
        idxs = [3, 1][:B]
        y_ref = _bias_relu_torch(y.clone(), b) if has_bias else y
        for bi, idx in enumerate(idxs):
            maps_ref[idx, :H, :W] = _project_conv(y_ref[bi], U)
        project_store_nhwc_triton(
            y, U, maps_tri, torch.tensor(idxs, device="cuda", dtype=torch.int64), bias=b
        )
        assert torch.equal(torch.isnan(maps_ref), torch.isnan(maps_tri))
        finite = ~torch.isnan(maps_ref)
        assert float((maps_ref[finite] - maps_tri[finite]).abs().max()) <= 1e-3
        for slot in set(range(4)) - set(idxs):
            assert float((maps_tri[slot] - sentinel).abs().max()) == 0.0
        for idx in idxs:
            assert float((maps_tri[idx, H:, :, :] - sentinel).abs().max()) == 0.0
            assert float((maps_tri[idx, :, W:, :] - sentinel).abs().max()) == 0.0


def test_project_store_nhwc_triton_preconditions():
    """Wrapper rejects oversized images, out-of-range indices, and bad C."""
    from epo.triton_dev.lm_helpers.dense_features import project_store_nhwc_triton

    y = torch.zeros(1, 64, 8, 8, device="cuda", dtype=torch.float16).contiguous(
        memory_format=torch.channels_last
    )
    U = torch.zeros(64, 8, device="cuda", dtype=torch.float16)
    maps = torch.zeros(2, 4, 8, 8, device="cuda", dtype=torch.float16)
    with pytest.raises(AssertionError):
        project_store_nhwc_triton(y, U, maps, [0])
    maps_ok = torch.zeros(2, 8, 8, 8, device="cuda", dtype=torch.float16)
    with pytest.raises(AssertionError):
        project_store_nhwc_triton(y, U, maps_ok, [2])
    y_bad_c = torch.zeros(1, 48, 4, 4, device="cuda", dtype=torch.float16).contiguous(
        memory_format=torch.channels_last
    )
    with pytest.raises(AssertionError):
        project_store_nhwc_triton(y_bad_c, U[:48], maps_ok, [0])


def test_dense_feature_maps_mixed_sizes_and_fit_cache(monkeypatch):
    """``dense_feature_maps`` handles mixed-resolution CPU uint8 images via
    sparse 5x5 PCA fitting, preserving zero canvas padding and matching both
    the torch CUDA fallback and CPU paths.
    """
    from epo.lm_helpers import dense_features as df

    g = torch.Generator().manual_seed(55)
    shapes = [(48, 64), (60, 44), (48, 64), (52, 60), (48, 64)]
    imgs = [
        torch.randint(0, 256, (3, h, w), generator=g, dtype=torch.uint8)
        for h, w in shapes
    ]
    maps_tri, hw_tri = df.dense_feature_maps(
        imgs, channels=8, fit_images=3, fit_pixels=256, seed=0, device="cuda"
    )
    # Full torch fallback on CUDA (both bias_relu and project_store disabled).
    monkeypatch.setenv("EPO_KERNELS", "torch")
    maps_ref, hw_ref = df.dense_feature_maps(
        imgs, channels=8, fit_images=3, fit_pixels=256, seed=0, device="cuda"
    )
    assert torch.equal(hw_tri, hw_ref)
    assert maps_tri.shape == (len(imgs), 60, 64, 8)
    for i, (h, w) in enumerate(shapes):
        if h < 60:
            assert float(maps_tri[i, h:, :, :].abs().max()) == 0.0
        if w < 64:
            assert float(maps_tri[i, :, w:, :].abs().max()) == 0.0
    assert float((maps_ref.float() - maps_tri.float()).abs().max()) <= 2e-3
    # CPU path produces valid shapes, padding, and finite maps.
    maps_cpu, hw_cpu = df.dense_feature_maps(
        imgs[:2], channels=8, fit_images=2, fit_pixels=64, seed=0, device="cpu"
    )
    assert maps_cpu.device.type == "cpu" and maps_cpu.shape == (2, 60, 64, 8)
    assert torch.equal(hw_cpu, hw_tri[:2].cpu())
    assert torch.isfinite(maps_cpu).all()


def test_feat_pose_tgt_multichunk_live_level_and_outdoor_scale(monkeypatch):
    """Wave 3B target-major pose-only featuremetric path matches ``torch``
    across single-chunk and forced multi-chunk plans, ``ext`` / ``k2``,
    ``live`` bounds (zeroing stale reused ``V`` past ``live``), pyramid-level
    rows (``ftgt < 0``), ``landmarks=False``, and large outdoor ``|t|=200m``.
    """
    from epo.lm_helpers import system as lms

    for ext in (False, True):
        base, geo, rows, num_pairs = _feature_problem(
            seed=61 + int(ext), rows_kw={"ext": ext}, aspect=ASPECT
        )
        N, C = base["q"].shape[0], base["alpha"].shape[0]
        n_pose, n_c = 6 * N, 6 * N + 5 * C
        if ext:
            base["k1"] = torch.tensor((0.04, -0.03), device="cuda")
            base["k2"] = torch.tensor((-0.02, 0.015), device="cuda")
        # Include pyramid-level row (dt_idx != tgt -> ftgt == -1) and live bounds.
        rows = dict(rows, land_buf={})
        tgt = rows["tgt"]
        dt_idx = tgt.clone()
        dt_idx[0] = (tgt[0] + 1) % N
        rows.update(dt_idx=dt_idx, lvl=torch.zeros_like(tgt), hw_t=geo["hw"][tgt])
        mask = geo["feat"]["mask"]
        idx = torch.arange(mask.shape[1], device="cuda") + 1
        live = torch.where(mask, idx, 0).max(1).values.to(torch.int32)
        live[0] = min(int(live[0]), 256)
        geo = dict(geo, live=live)
        geo["feat"] = dict(geo["feat"], mask=mask.clone())
        geo["feat"]["mask"][0, int(live[0]) :] = False

        kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)
        c_ref, H_ref, g_ref, l_ref = lm_system(
            base, geo, rows, n_c, num_pairs, backend="torch", **kw
        )
        V_ref = l_ref["V"].clone()

        # Force multi-chunk target plan (~3 rows per chunk) and poison reused V.
        monkeypatch.setattr(
            lms, "_FEAT_TGT_CAP_BYTES", 3 * 2 * geo["depth"].shape[1] * 4
        )
        rows["land_buf"]["V"].fill_(999.0)
        rows["land_buf"]["pad_zero"] = False
        rows["land_buf"]["intr_zero"] = False

        c_tri, H_tri, g_tri, l_tri = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        assert l_tri["V"].data_ptr() != V_ref.data_ptr()
        assert abs(float(c_tri - c_ref)) < 1e-4 * abs(float(c_ref))
        assert torch.allclose(
            H_tri[:n_pose, :n_pose], H_ref[:n_pose, :n_pose], rtol=1e-4, atol=1e-4
        )
        assert torch.allclose(g_tri[:n_pose], g_ref[:n_pose], rtol=1e-4, atol=1e-4)
        assert float(H_tri[n_pose:, :].abs().max()) == 0.0
        assert float(g_tri[n_pose:].abs().max()) == 0.0
        assert torch.allclose(l_tri["h"], l_ref["h"], rtol=1e-4, atol=1e-5)
        assert torch.allclose(l_tri["g"], l_ref["g"], rtol=1e-4, atol=1e-5)
        pose_v = l_tri["gidx"] < n_pose
        intr_v = (l_tri["gidx"] >= n_pose) & (l_tri["gidx"] < n_c)
        assert torch.allclose(l_tri["V"][pose_v], V_ref[pose_v], rtol=1e-4, atol=1e-4)
        assert float(l_tri["V"][intr_v].abs().max()) == 0.0
        # Verify own pose V rows past live[0] were overwritten with zeros (not 999.0).
        vown0 = int(rows["vown"][0])
        assert float(l_tri["V"][vown0 : vown0 + 6, int(live[0]) :].abs().max()) == 0.0

        # landmarks=False path on target-major pose_only.
        _, H_nl, g_nl, l_nl = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton",
            landmarks=False, pose_only=True, **kw,
        )  # fmt: skip
        assert l_nl is None
        assert torch.allclose(H_nl, H_tri, rtol=1e-5, atol=1e-5)
        assert torch.allclose(g_nl, g_tri, rtol=1e-5, atol=1e-5)

    # Large outdoor scale (|t| ~ 200m, depth ~ 200m) AND large baseline-to-depth
    # ratio (|t| ~ 20x depth) verify FP64 adjoint expansion conditioning.
    for t_scale, d_scale in ((200.0, 200.0), (20.0, 1.0)):
        base, geo, rows, num_pairs = _feature_problem(seed=70, rows_kw={"ext": True})
        base["t"] = base["t"] * t_scale
        geo = dict(geo, depth=geo["depth"] * d_scale)
        N, C = base["q"].shape[0], base["alpha"].shape[0]
        n_pose, n_c = 6 * N, 6 * N + 5 * C
        kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)
        _, H0, g0, l0 = lm_system(
            base, geo, rows, n_c, num_pairs, backend="torch", **kw
        )
        _, H1, g1, l1 = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        assert torch.allclose(
            H1[:n_pose, :n_pose], H0[:n_pose, :n_pose], rtol=1e-3, atol=1e-3
        )
        assert torch.allclose(g1[:n_pose], g0[:n_pose], rtol=1e-3, atol=1e-3)
        pose_v = l1["gidx"] < n_pose
        assert l1["V"].data_ptr() != l0["V"].data_ptr()
        assert torch.allclose(l1["V"][pose_v], l0["V"][pose_v], rtol=1e-3, atol=1e-3)


def test_wave24a_cached_rays_cutoff_buf_and_graph_reuse():
    """Wave 2.4A: stage-wide cached valid SoA rays (leaving mask unmutated and
    handling folded/nonfinite edges), 1-D cutoff_buf in-place updates inside
    captured CUDA graphs (both uniform and per-row varying, dense and list),
    and bit-exact parity against uncached Triton and Torch reference.
    """
    from epo.lm_helpers.graph import ReplayGraph
    from epo.lm_helpers.system import edge_lists, lm_feat_norms, precompute_source_rays

    kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)
    for ext in (False, True):
        base, geo, rows, num_pairs = _feature_problem(
            seed=81 + int(ext), rows_kw={"ext": ext}, aspect=ASPECT
        )
        N, C = base["q"].shape[0], base["alpha"].shape[0]
        M = rows["src"].shape[0]
        n_c = 6 * N + 5 * C
        if ext:
            base["k1"] = torch.tensor((-0.35, 0.04), device="cuda")
            base["k2"] = torch.tensor((-0.25, -0.02), device="cuda")
        else:
            base["k1"] = torch.tensor((-0.05, 0.03), device="cuda")

        cam_idx = torch.zeros(N, device="cuda", dtype=torch.long)
        cam_idx[rows["src"]] = rows["cam_s"]
        cam_idx[rows["tgt"]] = rows["cam_t"]

        # Uncached Triton baseline.
        c0, H0, g0, l0 = lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        n0, _ = lm_feat_norms(base, geo, rows, min_depth=MIN_DEPTH)

        # Cached rays must allocate a fresh ray_valid without mutating feat["mask"].
        mask_orig = geo["feat"]["mask"].clone()
        ray_x, ray_y, ray_v = precompute_source_rays(
            base, geo, cam_idx, mask=geo["feat"]["mask"]
        )
        assert ray_v.data_ptr() != geo["feat"]["mask"].data_ptr()
        assert torch.equal(geo["feat"]["mask"], mask_orig)
        assert torch.isfinite(ray_x).all() and torch.isfinite(ray_y).all()

        # Bit-exact parity between cached rays and uncached _project.
        cbuf = torch.full((M,), float(geo["feat"]["cutoff"]), device="cuda")
        geo_r = {
            **geo,
            "feat": {
                **geo["feat"],
                "cutoff_buf": cbuf,
                "ray_x": ray_x,
                "ray_y": ray_y,
                "ray_valid": ray_v,
            },
        }
        c1, H1, g1, l1 = lm_system(
            base, geo_r, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        n1, _ = lm_feat_norms(base, geo_r, rows, min_depth=MIN_DEPTH)
        assert torch.equal(c1, c0)
        assert torch.equal(H1, H0)
        assert torch.equal(g1, g0)
        assert torch.equal(l1["h"], l0["h"])
        assert torch.equal(l1["g"], l0["g"])
        # Cached rays use 3-component V_s^rot (zero |t_ts| cancellation) -> ~1e-7 vs 6-row.
        assert torch.allclose(l1["V"], l0["V"], rtol=1e-5, atol=1e-6)
        assert torch.equal(n1, n0)

        # Per-row varying cutoffs match Torch reference on both dense and list paths.
        per_row = torch.linspace(0.25, 0.95, M, device="cuda", dtype=torch.float32)
        cbuf.copy_(per_row)
        c_t, H_t, g_t, _ = lm_system(
            base, geo_r, rows, n_c, num_pairs, backend="torch", **kw
        )
        c_r, H_r, g_r, _ = lm_system(
            base, geo_r, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        n_pose = 6 * N
        assert abs(float(c_r - c_t)) < 1e-4 * abs(float(c_t))
        assert torch.allclose(
            H_r[:n_pose, :n_pose], H_t[:n_pose, :n_pose], rtol=1e-4, atol=1e-4
        )
        assert torch.allclose(g_r[:n_pose], g_t[:n_pose], rtol=1e-4, atol=1e-4)

        # List path parity with cached rays and per-row varying cutoffs.
        _, full = lm_feat_norms(
            base, geo_r, rows, min_depth=MIN_DEPTH, return_full=True
        )
        nf, vf = (torch.cat(x) for x in zip(*full, strict=False))
        listed = vf & (nf <= torch.quantile(nf[vf].float(), 0.5))
        geo_l = {
            **geo_r,
            "feat": {**geo_r["feat"], "list": edge_lists(listed, vf, rows)},
        }
        cl_t, Hl_t, gl_t, _ = lm_system(
            base, geo_l, rows, n_c, num_pairs, backend="torch", **kw
        )
        cl_r, Hl_r, gl_r, _ = lm_system(
            base, geo_l, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        assert abs(float(cl_r - cl_t)) < 1e-4 * abs(float(cl_t))
        assert torch.allclose(
            Hl_r[:n_pose, :n_pose], Hl_t[:n_pose, :n_pose], rtol=1e-4, atol=1e-4
        )
        assert torch.allclose(gl_r[:n_pose], gl_t[:n_pose], rtol=1e-4, atol=1e-4)

        # CUDA graph reuse across in-place cutoff_buf.fill_(new_c) updates.
        keys = sorted(base)
        cbuf.fill_(0.8)

        def _cost_fn(*vals, _keys=keys, _geo=geo_r, _rows=rows, _nc=n_c, _np=num_pairs):
            p = dict(zip(_keys, vals, strict=True))
            return (
                lm_system(
                    p, _geo, _rows, _nc, _np, need_jac=False,
                    backend="triton", **kw,
                )[0],
            )  # fmt: skip

        g_cost = ReplayGraph(_cost_fn, [base[k] for k in keys], warmup=1)
        for new_c in (0.8, 0.45, 0.25):
            cbuf.fill_(new_c)
            (cg,) = g_cost(*(base[k] for k in keys))
            ce = lm_system(
                base,
                geo_r,
                rows,
                n_c,
                num_pairs,
                need_jac=False,
                backend="triton",
                **kw,
            )[0]
            assert torch.equal(cg, ce)

        # 0-D scalar tensor cutoff works on both Triton and Torch, and mismatched
        # 1-D shapes raise ValueError rather than reading out of bounds.
        geo_0d = {
            **geo,
            "feat": {**geo["feat"], "cutoff": torch.tensor(0.8, device="cuda")},
        }
        c_0t, _, _, _ = lm_system(
            base, geo_0d, rows, n_c, num_pairs, need_jac=False, backend="torch", **kw
        )
        c_0r, _, _, _ = lm_system(
            base, geo_0d, rows, n_c, num_pairs, need_jac=False, backend="triton", **kw
        )
        assert abs(float(c_0r - c_0t)) < 1e-5 * abs(float(c_0t))
        geo_bad = {
            **geo,
            "feat": {**geo["feat"], "cutoff": torch.ones(M + 1, device="cuda")},
        }
        for bkd in ("torch", "triton"):
            with pytest.raises(ValueError, match="cutoff"):
                lm_system(
                    base, geo_bad, rows, n_c, num_pairs, need_jac=False,
                    backend=bkd, **kw,
                )  # fmt: skip


def test_feature_stage_search_policy():
    """Wave 2.4B: M1 rejection reset, L7 s_min=1/8, and L2 5-fail streak guard."""
    from epo.epolm import EPOLM

    class _Dummy(EPOLM):
        def __init__(self, cost_fn, fstage=None):
            self._cost_fn = cost_fn
            self._fstage = fstage
            self.probed = []

        def _triton_rows(self):
            return False

        def _reads_key(self):
            return ()

        def _direction(self, state, active, depth_active):
            return (torch.zeros(1),)

        def _probe(self, params, delta, scale, cost_kw, graph=None):
            self.probed.append(scale)
            c = torch.tensor(float(self._cost_fn(scale)), dtype=torch.float64)
            return params, c, {}

    def _pstats():
        return {
            "N_initial": 0,
            "N_expand": 0,
            "N_paused": 0,
            "N_shrink": 0,
            "N_discard": 0,
            "N_resolve": 0,
            "N_accepted": 0,
            "N_rejected": 0,
        }

    # 1. L7 + M1 in feature_stage: shrinks stop at 1/8 and rejection resets scale
    #    to min(1.0, prev_scale) rather than leaving 1/8.
    for prev_s, expect_s, expect_shrinks in ((4.0, 1.0, 5), (0.5, 0.5, 2)):
        ps = _pstats()
        d = _Dummy(lambda _s: 10.0, fstage={"s_max": 4.0, "_cur_probe_stats": ps})
        st = {
            "params": {"x": torch.zeros(1)},
            "cost": torch.tensor(5.0, dtype=torch.float64),
            "H": None,
            "g": None,
            "land": None,
            "lam": 0.1,
            "scale": prev_s,
            "probe": None,
        }
        opts = {"line_search": True, "lambda_update": True, "lambda_min": 1e-7}
        acc, _ = d._lm_step(st, None, False, {}, opts)
        assert not acc
        assert st["scale"] == expect_s
        assert st["lam"] == pytest.approx(1.0)
        assert ps["N_shrink"] == expect_shrinks
        assert ps["N_rejected"] == 1
        assert d.probed[-1] == 1 / 8

    # 2. DT (no _fstage) stays untouched: shrinks to 1/64 and keeps 1/64.
    d_dt = _Dummy(lambda _s: 10.0, fstage=None)
    st_dt = {
        "params": {"x": torch.zeros(1)},
        "cost": torch.tensor(5.0, dtype=torch.float64),
        "H": None,
        "g": None,
        "land": None,
        "lam": 0.1,
        "scale": 1.0,
        "probe": None,
    }
    acc_dt, _ = d_dt._lm_step(
        st_dt,
        None,
        False,
        {},
        {"line_search": True, "lambda_update": True, "lambda_min": 1e-7},
    )
    assert not acc_dt
    assert st_dt["scale"] == 1 / 64
    assert d_dt.probed[-1] == 1 / 64

    # 3. L2 5-fail streak guard in feature_stage: pauses after 5 consecutive
    #    failed super-unit expansions, resets on shrink, never blocks sub-unit
    #    recovery (0.5 -> 1.0).
    ps = _pstats()
    fs = {"s_max": 4.0, "_cur_probe_stats": ps, "_exp_fails": 0}
    d_l2 = _Dummy(lambda s: 4.0 if s <= 2.0 else 6.0, fstage=fs)
    c0 = torch.tensor(5.0, dtype=torch.float64)
    for _ in range(5):
        d_l2._line_search({"x": torch.zeros(1)}, (torch.zeros(1),), c0, 2.0, {})
    assert ps["N_expand"] == 5
    assert fs["_exp_fails"] == 5
    # 6th call skips speculative 2.0 -> 4.0 expansion and records N_paused.
    d_l2._line_search({"x": torch.zeros(1)}, (torch.zeros(1),), c0, 2.0, {})
    assert ps["N_expand"] == 5
    assert ps["N_paused"] == 1
    # Sub-unit recovery (0.5 -> 1.0) is never blocked even with _exp_fails == 5,
    # and succeeding resets _exp_fails to 0.
    d_l2._cost_fn = lambda s: 4.5 if s == 0.5 else (4.0 if s == 1.0 else 6.0)
    _, _, s_rec, _, _ = d_l2._line_search(
        {"x": torch.zeros(1)}, (torch.zeros(1),), c0, 0.5, {}
    )
    assert s_rec == 1.0
    assert fs["_exp_fails"] == 0
    # Partial expansion (1->2 improves, 2->4 worsens) must NOT increment _exp_fails.
    d_l2._cost_fn = lambda s: 4.5 if s == 1.0 else (4.0 if s == 2.0 else 6.0)
    _, _, s_part, _, _ = d_l2._line_search(
        {"x": torch.zeros(1)}, (torch.zeros(1),), c0, 1.0, {}
    )
    assert s_part == 2.0
    assert fs["_exp_fails"] == 0
    # Shrink resets _exp_fails back to 0.
    fs["_exp_fails"] = 5
    d_l2._cost_fn = lambda s: 6.0 if s >= 2.0 else 4.0
    _, _, s_sh, _, _ = d_l2._line_search(
        {"x": torch.zeros(1)}, (torch.zeros(1),), c0, 2.0, {}
    )
    assert s_sh == 1.0
    assert fs["_exp_fails"] == 0

    # 4. Deferred-check discard + M1: failed check triggers eager re-solve and
    #    rejection still resets scale to min(1.0, prev_scale).
    ps_def = _pstats()
    d_def = _Dummy(lambda _s: 10.0, fstage={"s_max": 4.0, "_cur_probe_stats": ps_def})
    bad_check = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    st_def = {
        "params": {"x": torch.zeros(1)},
        "cost": torch.tensor(5.0, dtype=torch.float64),
        "H": None,
        "g": None,
        "land": None,
        "lam": 0.1,
        "scale": 4.0,
        "probe": None,
        "check": bad_check,
    }
    acc_def, _ = d_def._lm_step(
        st_def,
        None,
        False,
        {},
        {"line_search": True, "lambda_update": True, "lambda_min": 1e-7},
    )
    assert not acc_def
    assert ps_def["N_discard"] == 1
    assert ps_def["N_resolve"] == 1
    assert st_def["scale"] == 1.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_edge_list_zero_once_v_live_and_m3():
    """Wave 2.5A: zero-once V keyed by list_generation, tight live bound, and M3."""
    from epo.epolm import EPOLM
    from epo.lm_helpers.graph import ReplayGraph
    from epo.lm_helpers.solve import solve_schur
    from epo.lm_helpers.system import edge_lists, lm_feat_norms, lm_system

    base, geo, rows, num_pairs = _feature_problem(seed=77)
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    kw = dict(clamp_max=10.0, huber_delta=1.0, min_depth=MIN_DEPTH, chunk_rows=16)

    # Build a sparse edge list leaving one source image (img 0) with 0 listed edges
    # and another with a tight upper edge index < P.
    _, full = lm_feat_norms(base, geo, rows, min_depth=MIN_DEPTH, return_full=True)
    nf, vf = (torch.cat(x) for x in zip(*full, strict=False))
    listed = vf & (nf <= torch.quantile(nf[vf].float(), 0.4))
    listed[rows["src"] == 0] = False
    listed[:, 256:] = False
    lst = edge_lists(listed, vf, rows)

    assert lst["live"].shape == (N,)
    assert lst["live"].dtype == torch.int32
    assert int(lst["live"][0].item()) == 0
    assert int(lst["live"].max().item()) <= 256

    # 1. Zero-once V parity: poison V with NaN first to verify (list_gen=1,
    #    pose_only=True) triggers V.zero_() on first call, skips V.zero_() on
    #    second call and during CUDA graph capture/replay, and matches reference.
    geo_l = {
        **geo,
        "feat": {**geo["feat"], "list": lst, "list_generation": 1},
    }
    c_ref, H_ref, g_ref, l_ref = lm_system(
        base, geo_l, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
    )
    V_ref = l_ref["V"].clone()

    rows_buf = dict(rows, land_buf={"V": torch.full_like(V_ref, float("nan"))})
    c1, H1, g1, l1 = lm_system(
        base, geo_l, rows_buf, n_c, num_pairs, backend="triton", pose_only=True, **kw
    )
    assert rows_buf["land_buf"]["list_gen"] == (
        (1, lst["csr_p"].data_ptr()),
        True,
    )
    V1 = l1["V"].clone()
    assert torch.isfinite(V1).all() and torch.equal(V1, V_ref)

    # Second call with same list_gen skips V.zero_() -> still bit-exact.
    c2, H2, g2, l2 = lm_system(
        base, geo_l, rows_buf, n_c, num_pairs, backend="triton", pose_only=True, **kw
    )
    assert torch.equal(c1, c2) and torch.equal(H1, H2) and torch.equal(g1, g2)
    assert torch.equal(l2["V"], V_ref)
    assert torch.equal(l2["h"], l1["h"]) and torch.equal(l2["g"], l1["g"])
    assert l2["live"] is lst["live"]

    # CUDA graph capture + replay (no V.zero_() inside graph) remains bit-exact.
    keys = sorted(base)

    def _jac_fn(*vals):
        p = dict(zip(keys, vals, strict=True))
        cg, Hg, gg, lg = lm_system(
            p, geo_l, rows_buf, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        return (cg, Hg, gg, lg["h"], lg["g"], lg["V"])

    g_jac = ReplayGraph(_jac_fn, [base[k] for k in keys], warmup=0, clone=False)
    cg, Hg, gg, hg, gag, Vg = g_jac(*(base[k] for k in keys))
    assert torch.equal(cg, c_ref) and torch.equal(Hg, H_ref)
    assert torch.equal(gg, g_ref) and torch.equal(Vg, V_ref)
    assert torch.equal(hg, l_ref["h"]) and torch.equal(gag, l_ref["g"])

    # Schur solve with tight lst["live"] (including img 0 with live == 0) matches
    # full-P Schur solve (live=None).
    active = torch.ones(n_c, device="cuda", dtype=torch.bool)
    active[:6] = False
    active[6 * N :] = False
    idx = active.nonzero().squeeze(1)
    dc_live = solve_schur(H2, g2, l2, 1e-3, idx, split=True)
    dc_full = solve_schur(H2, g2, {**l2, "live": None}, 1e-3, idx, split=True)
    assert torch.allclose(dc_live[0], dc_full[0], rtol=1e-5, atol=1e-6)
    assert torch.allclose(dc_live[1], dc_full[1], rtol=1e-5, atol=1e-6)
    assert torch.allclose(dc_live[2], dc_full[2], rtol=1e-5, atol=1e-6)

    # Transition from pose_only=False list pass -> dense pose_only=True pass must
    # clear intr_zero so stale intrinsics V entries are re-zeroed, and a later
    # list pass with the same generation must re-zero V again (dense-then-list).
    lm_system(
        base, geo_l, rows_buf, n_c, num_pairs, backend="triton", pose_only=False, **kw
    )
    assert rows_buf["land_buf"]["list_gen"] == (
        (1, lst["csr_p"].data_ptr()),
        False,
    )
    assert rows_buf["land_buf"]["intr_zero"] is False
    _, _, _, l_dense = lm_system(
        base, geo, rows_buf, n_c, num_pairs, backend="triton", pose_only=True, **kw
    )
    assert "list_gen" not in rows_buf["land_buf"]
    assert rows_buf["land_buf"]["intr_zero"] is True
    intr_rows = rows_buf["land_gidx"] >= 6 * N
    assert torch.equal(
        l_dense["V"][intr_rows], torch.zeros_like(l_dense["V"][intr_rows])
    )
    _, _, _, l_after_dense = lm_system(
        base, geo_l, rows_buf, n_c, num_pairs, backend="triton", pose_only=True, **kw
    )
    assert torch.equal(l_after_dense["V"], V_ref)

    # 2. M3 fix: _feature_cutoff clears active list before measuring full-valid norms
    #    (both Triton and Torch paths) and restores it even on exception.
    class _StubCutoff(EPOLM):
        def __init__(self, use_triton=True, fail=False):
            self._rows = rows
            self._fstage = {
                "list": lst,
                "cutoff_buf": torch.empty(rows["src"].shape[0], device="cuda"),
            }
            self.dtype = torch.float32
            self.lm_compiled = False
            self.sampled_depth = type("_D", (), {"min_depth": MIN_DEPTH})()
            self._use_triton = use_triton
            self._fail = fail
            self.seen_lists = []

        def _triton_rows(self):
            return self._use_triton

        def _geo(self):
            self.seen_lists.append(self._fstage.get("list"))
            if self._fail:
                raise RuntimeError("boom")
            return {**geo, "feat": {**geo["feat"], "list": self._fstage.get("list")}}

        def _evaluate(self, params, need_jac, clamp, huber, chunk_rows):
            self.seen_lists.append(self._fstage.get("list"))
            self._fstage["record"].append(nf[vf].clone())
            return (torch.tensor(0.0, device="cuda"), None, None, None)

    stub = _StubCutoff(use_triton=True)
    stub._feature_cutoff(
        base, 10.0, {"huber_delta": 1.0}, {"chunk_rows": 16}, 0.5, None
    )
    assert stub.seen_lists == [None]
    assert stub._fstage["list"] is lst
    expected_q = float(torch.quantile(nf[vf].float(), 0.5))
    assert stub._fstage["cutoff"] == pytest.approx(expected_q, rel=1e-6)

    stub_torch = _StubCutoff(use_triton=False)
    stub_torch._feature_cutoff(
        base, 10.0, {"huber_delta": 1.0}, {"chunk_rows": 16}, 0.5, None
    )
    assert stub_torch.seen_lists == [None]
    assert stub_torch._fstage["list"] is lst
    assert stub_torch._fstage["cutoff"] == pytest.approx(expected_q, rel=1e-6)

    stub_err = _StubCutoff(use_triton=True, fail=True)
    with pytest.raises(RuntimeError, match="boom"):
        stub_err._feature_cutoff(
            base, 10.0, {"huber_delta": 1.0}, {"chunk_rows": 16}, 0.5, None
        )
    assert stub_err._fstage["list"] is lst


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_m2_handoff_parity_and_ownership():
    """Wave 2.5B: M2 handoff FP32/FP16 kernel parity and generation ownership."""
    from epo.epolm import EPOLM
    from epo.lm_helpers.system import lm_system, precompute_source_rays

    base, geo, rows, num_pairs = _feature_problem(seed=91)
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    M, P = rows["src"].shape[0], geo["edges"].shape[1]
    n_c = 6 * N + 5 * C
    base["k1"] = torch.tensor((-0.05, 0.03), device="cuda")
    base["k2"] = torch.tensor((-0.02, 0.01), device="cuda")
    rows = dict(rows, w=torch.linspace(0.5, 1.5, M, device="cuda"))
    cam_idx = torch.zeros(N, device="cuda", dtype=torch.long)
    cam_idx[rows["src"]] = rows["cam_s"]
    cam_idx[rows["tgt"]] = rows["cam_t"]
    rx, ry, rv = precompute_source_rays(base, geo, cam_idx, mask=geo["feat"]["mask"])
    live = torch.full((N,), P // 2, device="cuda", dtype=torch.int32)
    mask_live = geo["feat"]["mask"].clone()
    mask_live[:, P // 2 :] = False
    rv = rv & mask_live
    # Also exercise a pyramid-level row (ftgt < 0 via dt_idx != tgt).
    dt_idx = rows["tgt"].clone()
    dt_idx[0] = N
    rows = dict(
        rows,
        dt_idx=dt_idx,
        lvl=torch.zeros(M, device="cuda", dtype=torch.int32),
        hw_t=geo["hw"][rows["tgt"]].clone(),
    )
    geo = {
        **geo,
        "live": live,
        "feat": {
            **geo["feat"],
            "mask": mask_live,
            "cutoff_buf": torch.full((M,), float(geo["feat"]["cutoff"]), device="cuda"),
            "ray_x": rx,
            "ray_y": ry,
            "ray_valid": rv,
        },
    }
    kw = dict(clamp_max=10.0, huber_delta=1.0, min_depth=MIN_DEPTH, chunk_rows=16)

    for landmarks in (True, False):
        rc_ref = {}
        c_ref, H_ref, g_ref, l_ref = lm_system(
            base, geo, rows, n_c, num_pairs, landmarks=landmarks,
            backend="triton", pose_only=True, row_cost=rc_ref, **kw,
        )  # fmt: skip
        V_ref = l_ref["V"].clone() if landmarks else None

        for dt, rtol in ((torch.float32, 1e-5), (torch.float16, 1e-3)):
            # Poison entire handoff buffer with NaN so any unmasked read of
            # invalid/past-live/ftgt<0 lanes would immediately surface as NaN!
            hbuf = torch.full((5, M, P), float("nan"), device="cuda", dtype=dt)
            geo_w = {**geo, "feat": {**geo["feat"], "handoff_write": hbuf}}
            rc_h = {}
            c_w, _, _, _ = lm_system(
                base, geo_w, rows, n_c, num_pairs, need_jac=False,
                backend="triton", row_cost=rc_h, **kw,
            )  # fmt: skip
            assert torch.equal(c_w, c_ref)
            assert torch.equal(rc_h["c"], rc_ref["c"])
            assert torch.equal(rc_h["cnt"], rc_ref["cnt"])

            geo_r = {**geo, "feat": {**geo["feat"], "handoff_read": hbuf}}
            c_h, H_h, g_h, l_h = lm_system(
                base, geo_r, rows, n_c, num_pairs, landmarks=landmarks,
                backend="triton", pose_only=True, row_cost=rc_h, **kw,
            )  # fmt: skip
            assert torch.isfinite(H_h).all() and torch.isfinite(g_h).all()
            assert torch.equal(c_h, c_ref)
            assert torch.allclose(H_h, H_ref, rtol=rtol, atol=rtol)
            assert torch.allclose(g_h, g_ref, rtol=rtol, atol=rtol)
            if landmarks:
                assert torch.isfinite(l_h["h"]).all() and torch.isfinite(l_h["g"]).all()
                assert torch.isfinite(l_h["V"]).all()
                assert torch.allclose(l_h["h"], l_ref["h"], rtol=rtol, atol=rtol)
                assert torch.allclose(l_h["g"], l_ref["g"], rtol=rtol, atol=rtol)
                assert torch.allclose(l_h["V"], V_ref, rtol=rtol, atol=rtol)

    # FP16 overflow clamp test: near-zero feature map norm clamped at 1e-8 produces
    # huge FP32 gradients (> 65504), which must clamp cleanly to finite FP16 values.
    tiny_maps = geo["feat"]["maps"] * 1e-6
    geo_tiny = {
        **geo,
        "feat": {
            **geo["feat"],
            "maps": tiny_maps,
            "cutoff_buf": torch.full((M,), 10.0, device="cuda"),
        },
    }
    hbuf_ov = torch.full((5, M, P), float("nan"), device="cuda", dtype=torch.float16)
    rc_ov = {}
    lm_system(
        base, {**geo_tiny, "feat": {**geo_tiny["feat"], "handoff_write": hbuf_ov}},
        rows, n_c, num_pairs, need_jac=False, backend="triton", row_cost=rc_ov, **kw,
    )  # fmt: skip
    _, H_ov, g_ov, l_ov = lm_system(
        base, {**geo_tiny, "feat": {**geo_tiny["feat"], "handoff_read": hbuf_ov}},
        rows, n_c, num_pairs, landmarks=True, backend="triton", pose_only=True,
        row_cost=rc_ov, **kw,
    )  # fmt: skip
    assert torch.isfinite(H_ov).all() and torch.isfinite(g_ov).all()
    assert torch.isfinite(l_ov["h"]).all() and torch.isfinite(l_ov["V"]).all()

    # CUDA graph capture + replay across WRITE_H -> READ_H stays finite and exact.
    from epo.lm_helpers.graph import ReplayGraph

    hbuf_g = torch.full((5, M, P), float("nan"), device="cuda", dtype=torch.float16)
    geo_gw = {**geo, "feat": {**geo["feat"], "handoff_write": hbuf_g}}
    geo_gr = {**geo, "feat": {**geo["feat"], "handoff_read": hbuf_g}}
    keys = sorted(base)

    def _probe_fn(*vals):
        p = dict(zip(keys, vals, strict=True))
        rc = {}
        c = lm_system(
            p, geo_gw, rows, n_c, num_pairs, need_jac=False,
            backend="triton", row_cost=rc, **kw,
        )[0]  # fmt: skip
        return (c, rc["c"], rc["cnt"])

    def _jac_fn(*vals):
        p = dict(zip(keys, vals[: len(keys)], strict=True))
        rc = {"c": vals[-2], "cnt": vals[-1]}
        c, H, g, land = lm_system(
            p, geo_gr, rows, n_c, num_pairs, landmarks=True,
            backend="triton", pose_only=True, row_cost=rc, **kw,
        )  # fmt: skip
        return (c, H, g, land["h"], land["g"], land["V"])

    g_pr = ReplayGraph(_probe_fn, [base[k] for k in keys], warmup=1)
    c_p, rc_c, rc_cnt = g_pr(*(base[k] for k in keys))
    g_jc = ReplayGraph(
        _jac_fn, [*(base[k] for k in keys), rc_c, rc_cnt], warmup=0, clone=False
    )
    for _ in range(2):
        c_p, rc_c, rc_cnt = g_pr(*(base[k] for k in keys))
        c_g, H_g, g_g, h_g, ga_g, V_g = g_jc(*(base[k] for k in keys), rc_c, rc_cnt)
        assert torch.isfinite(H_g).all() and torch.isfinite(g_g).all()
        assert torch.allclose(H_g, H_ref, rtol=1e-3, atol=1e-3)
        assert torch.allclose(g_g, g_ref, rtol=1e-3, atol=1e-3)

    # Bad shape rejected cleanly.
    bad = torch.zeros((5, M + 1, P), device="cuda", dtype=torch.float16)
    with pytest.raises(ValueError, match="handoff_write"):
        lm_system(
            base, {**geo, "feat": {**geo["feat"], "handoff_write": bad}}, rows,
            n_c, num_pairs, need_jac=False, backend="triton", **kw,
        )  # fmt: skip
    with pytest.raises(ValueError, match="handoff_read"):
        lm_system(
            base, {**geo, "feat": {**geo["feat"], "handoff_read": bad}}, rows,
            n_c, num_pairs, backend="triton", pose_only=True, **kw,
        )  # fmt: skip

    # Ownership contract state machine (Astra Amendment #2):
    class _DummyHO(EPOLM):
        def __init__(self, cost_fn):
            self._cost_fn = cost_fn
            self._hold_intr = True
            self._rows = {}
            self._fstage = {
                "s_max": 4.0,
                "_exp_fails": 0,
                "_cur_probe_stats": {
                    "N_initial": 0,
                    "N_expand": 0,
                    "N_paused": 0,
                    "N_shrink": 0,
                    "N_discard": 0,
                    "N_resolve": 0,
                    "N_accepted": 0,
                    "N_rejected": 0,
                    "N_handoff_hit": 0,
                    "N_handoff_miss": 0,
                },
                "handoff": {
                    "buf": torch.zeros(1),
                    "next_gen": 1,
                    "buf_gen": -1,
                    "acc_gen": -1,
                    "pass_id": 0,
                    "buf_pass": -1,
                },
            }
            self.seen_hr = []

        def _triton_rows(self):
            return True

        def _graphs_small(self):
            return False

        def _reads_key(self):
            return ()

        def _probe_graph(self, *a, write_handoff=False):
            return "G_W" if write_handoff else "G_R"

        def _direction(self, state, active, depth_active):
            return (torch.zeros(1),)

        def _probe(self, params, delta, scale, cost_kw, graph=None):
            c = torch.tensor(float(self._cost_fn(scale)), dtype=torch.float64)
            return params, c, {"c": c, "cnt": torch.ones(1)}

        def _evaluate(self, params, need_jac, **kw):
            self.seen_hr.append(self._fstage.get("handoff_read") is not None)
            return torch.tensor(0.0), None, None, None

    opts = {"line_search": True, "lambda_update": True, "lambda_min": 1e-7}

    def _st(s=1.0, chk=None):
        st = {
            "params": {"x": torch.zeros(1)},
            "cost": torch.tensor(5.0, dtype=torch.float64),
            "H": None,
            "g": None,
            "land": None,
            "lam": 0.1,
            "scale": s,
            "probe": None,
        }
        if chk is not None:
            st["check"] = chk
        return st

    # Case 1: initial improves, expand fails -> HIT (buf intact), single-use -> 2nd MISS.
    d = _DummyHO(lambda s: 4.0 if s == 1.0 else 6.0)
    st = _st(1.0)
    acc, _ = d._lm_step(st, None, False, {}, opts)
    assert acc
    d._jacobian(st["params"], True, st["probe"], {})
    d._jacobian(st["params"], True, st["probe"], {})
    assert d.seen_hr == [True, False]

    # Case 2: initial improves, expand SUCCEEDS (write_h=False) -> MISS (no stale s=1!).
    d = _DummyHO(lambda s: 4.0 if s == 1.0 else (3.0 if s == 2.0 else 6.0))
    st = _st(1.0)
    acc, _ = d._lm_step(st, None, False, {}, opts)
    assert acc and st["scale"] == 2.0
    d._jacobian(st["params"], True, st["probe"], {})
    assert d.seen_hr == [False]

    # Case 3: initial fails, shrink succeeds (write_h=True) -> HIT!
    d = _DummyHO(lambda s: 6.0 if s >= 1.0 else 4.0)
    st = _st(1.0)
    acc, _ = d._lm_step(st, None, False, {}, opts)
    assert acc and st["scale"] == 0.5
    d._jacobian(st["params"], True, st["probe"], {})
    assert d.seen_hr == [True]

    # Case 4: deferred check fails -> invalidated, eager re-solve succeeds -> HIT!
    d = _DummyHO(lambda s: 4.0 if s == 1.0 else 6.0)
    st = _st(1.0, chk=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64))
    acc, _ = d._lm_step(st, None, False, {}, opts)
    assert acc
    d._jacobian(st["params"], True, st["probe"], {})
    assert d.seen_hr == [True]

    # Case 5: pass_id bump between accept and _jacobian -> MISS!
    d = _DummyHO(lambda s: 4.0 if s == 1.0 else 6.0)
    st = _st(1.0)
    acc, _ = d._lm_step(st, None, False, {}, opts)
    assert acc
    d._fstage["handoff"]["pass_id"] += 1
    d._jacobian(st["params"], True, st["probe"], {})
    assert d.seen_hr == [False]

    # Case 6: rejected step -> invalidated (MISS!).
    d = _DummyHO(lambda _s: 10.0)
    st = _st(1.0)
    acc, _ = d._lm_step(st, None, False, {}, opts)
    assert not acc
    assert d._fstage["handoff"]["acc_gen"] == -1
    assert d._fstage["handoff"]["buf_gen"] == -1
    d._jacobian(st["params"], True, {"c": torch.zeros(1), "cnt": torch.ones(1)}, {})
    assert d.seen_hr == [False]

    # Case 7: legacy 2-D-only edge list (without csr_p) disables handoff cleanly.
    d = _DummyHO(lambda s: 4.0 if s == 1.0 else 6.0)
    d._fstage["list"] = {"idx": torch.zeros(1, 1)}
    st = _st(1.0)
    acc, _ = d._lm_step(st, None, False, {}, opts)
    assert acc
    d._jacobian(st["params"], True, st["probe"], {})
    assert d.seen_hr == [False]

    # Case 8: Wave 2.6B CSR edge list keeps handoff active (HIT!).
    d = _DummyHO(lambda s: 4.0 if s == 1.0 else 6.0)
    d._fstage["list"] = {"csr_p": torch.zeros(1, dtype=torch.int32)}
    st = _st(1.0)
    acc, _ = d._lm_step(st, None, False, {}, opts)
    assert acc
    d._jacobian(st["params"], True, st["probe"], {})
    assert d.seen_hr == [True]


def test_s2a_sparse_pca_and_exact_quantile():
    """Wave 2.6A: S2a 5x5 sparse conv PCA (CPU/CUDA, uint8/fp32, borders) and
    deterministic full-population _exact_quantile (incl. recursive zoom & NaN)."""
    import math

    from epo.epolm import _exact_quantile
    from epo.lm_helpers.dense_features import (
        _conv,
        _model,
        _sparse_conv1_2,
        dense_feature_maps,
    )

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev_str in devices:
        dev = torch.device(dev_str)
        model = _model(dev)
        for kind, H, W in (
            ("u8", 32, 40),
            ("f32", 32, 40),
            ("f16", 32, 40),
            ("bf16", 32, 40),
            ("u8", 1, 1),
            ("u8", 3, 5),
        ):
            g = torch.Generator().manual_seed(123)
            if kind == "u8":
                im = torch.randint(0, 256, (3, H, W), generator=g, dtype=torch.uint8)
                im_f = im.float().div(255.0).to(dev)
            elif kind == "f32":
                im = torch.rand(3, H, W, generator=g, dtype=torch.float32)
                im_f = im.to(dev)
            elif kind == "f16":
                im = torch.rand(3, H, W, generator=g, dtype=torch.float32).half()
                im_f = im.float().to(dev)
            else:
                im = torch.rand(3, H, W, generator=g, dtype=torch.float32).bfloat16()
                im_f = im.float().to(dev)
            idx = torch.arange(H * W, dtype=torch.long)
            ref = _conv(model, im_f).flatten(1).float()
            got = _sparse_conv1_2(model, im, idx, dev).float()
            tol = 1e-5 if dev_str == "cpu" else 3e-2
            assert float((got - ref).abs().max().item()) < tol
        # PCA subspace parity vs full-image _conv at identical pixel indices.
        g_im = torch.Generator().manual_seed(19)
        imgs_pca = [
            torch.randint(0, 256, (3, 36, 44), generator=g_im, dtype=torch.uint8)
            for _ in range(3)
        ]
        gen_new = torch.Generator(device="cpu").manual_seed(0)
        gen_ref = torch.Generator(device="cpu").manual_seed(0)
        s_new, s_ref = [], []
        for im in imgs_pca:
            n_pix = int(im.shape[-2]) * int(im.shape[-1])
            idx_new = torch.randint(n_pix, (256,), generator=gen_new)
            idx_ref = torch.randint(n_pix, (256,), generator=gen_ref)
            s_new.append(
                torch.nn.functional.normalize(
                    _sparse_conv1_2(model, im, idx_new, dev).float(), dim=0
                )
            )
            full_conv = _conv(model, im.float().div(255.0).to(dev)).flatten(1)
            s_ref.append(
                torch.nn.functional.normalize(
                    full_conv[:, idx_ref.to(dev)].float(), dim=0
                )
            )
        S_new = torch.cat(s_new, 1)
        S_ref = torch.cat(s_ref, 1)
        U_new = torch.linalg.svd(S_new @ S_new.T)[0][:, :8]
        U_ref = torch.linalg.svd(S_ref @ S_ref.T)[0][:, :8]
        svals = torch.linalg.svdvals(U_new.T @ U_ref)
        assert float(svals.min().item()) > 0.9999
        # Empty index edge case
        empty_out = _sparse_conv1_2(
            model,
            torch.zeros((3, 8, 8), dtype=torch.uint8),
            torch.empty(0, dtype=torch.long),
            dev,
        )
        assert empty_out.shape == (64, 0)
        # End-to-end dense_feature_maps works on both CPU and CUDA (uint8 + fp32)
        g = torch.Generator().manual_seed(7)
        imgs = [
            torch.randint(0, 256, (3, 32, 40), generator=g, dtype=torch.uint8),
            torch.rand(3, 28, 36, generator=g, dtype=torch.float32),
        ]
        maps, hw = dense_feature_maps(
            imgs, channels=8, fit_images=2, fit_pixels=128, seed=0, device=dev
        )
        assert maps.shape == (2, 32, 40, 8) and maps.dtype == torch.float16
        assert torch.isfinite(maps).all()
        assert hw.tolist() == [[32, 40], [28, 36]]

    # Exact quantile tests (> 2^20 elements to exercise the 2-pass histogram path)
    q_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator().manual_seed(42)
    x = torch.rand(1_200_003, generator=g, dtype=torch.float32).to(q_dev)
    qs = (0.0, 0.25, 0.5, 0.75, 1.0)
    got = _exact_quantile(x, qs)
    ref = torch.quantile(
        x, torch.tensor(qs, device=q_dev, dtype=torch.float32)
    ).tolist()
    for a, b in zip(got, ref, strict=True):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-7)
    assert _exact_quantile(x, 0.5) == pytest.approx(ref[2], rel=1e-6, abs=1e-7)

    # Extreme outlier forcing recursive zoom (99.9999% in bin 0)
    x_out = x.clone()
    x_out[0] = 1e9
    got_o = _exact_quantile(x_out, (0.25, 0.75))
    ref_o = torch.quantile(
        x_out, torch.tensor([0.25, 0.75], device=q_dev, dtype=torch.float32)
    ).tolist()
    for a, b in zip(got_o, ref_o, strict=True):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-7)

    # Duplicate-heavy values (> 2^20) exercising depth>=4 / bin saturation
    x_dup = torch.randint(0, 5, (1_100_005,), generator=g).to(
        device=q_dev, dtype=torch.float32
    )
    got_d = _exact_quantile(x_dup, (0.0, 0.2, 0.5, 0.8, 1.0))
    ref_d = torch.quantile(
        x_dup, torch.tensor([0.0, 0.2, 0.5, 0.8, 1.0], device=q_dev)
    ).tolist()
    for a, b in zip(got_d, ref_d, strict=True):
        assert a == pytest.approx(b, rel=1e-6, abs=1e-7)

    # Negative values, fp16/bf16, float64 wide span, tiny nonzero span
    x_neg = (x - 2.5) * 10.0
    assert _exact_quantile(x_neg, 0.3) == pytest.approx(
        float(torch.quantile(x_neg, 0.3).item()), rel=1e-6, abs=1e-6
    )
    x_small = torch.linspace(-2.0, 3.0, 1025, device=q_dev)
    for dt in (torch.float16, torch.bfloat16):
        assert _exact_quantile(x_small.to(dt), 0.5) == pytest.approx(0.5, abs=2e-2)
    x_wide = torch.linspace(-1.0, 1.0, 1_050_001, device=q_dev, dtype=torch.float64)
    x_wide[0], x_wide[-1] = -1e308, 1e308
    got_w = _exact_quantile(x_wide, (0.0, 0.5, 1.0))
    assert got_w[0] == -1e308 and got_w[2] == 1e308
    assert got_w[1] == pytest.approx(float(x_wide[525_000].item()), abs=1e-15)
    x_tiny = torch.full((1_050_001,), 1.0, device=q_dev, dtype=torch.float64)
    x_tiny[-1] = 1.0 + 1e-15
    assert _exact_quantile(x_tiny, (0.0, 0.5, 1.0)) == [1.0, 1.0, 1.0 + 1e-15]
    x_tinier = torch.zeros(1_050_001, device=q_dev, dtype=torch.float64)
    x_tinier[-1] = 1e-35
    assert _exact_quantile(x_tinier, (0.0, 0.5, 1.0)) == [0.0, 0.0, 1e-35]

    # ±inf handling (no NaN on exact ranks or equal inf neighbors)
    x_inf = x.clone()
    x_inf[:5] = float("-inf")
    x_inf[-5:] = float("inf")
    q_inf = _exact_quantile(x_inf, (0.0, 0.5, 1.0))
    assert q_inf[0] == float("-inf")
    assert q_inf[2] == float("inf")
    assert q_inf[1] == pytest.approx(
        float(torch.quantile(x_inf, 0.5).item()), rel=1e-6, abs=1e-7
    )
    x_allinf = torch.full((1_050_001,), float("inf"), device=q_dev)
    assert _exact_quantile(x_allinf, (0.0, 0.5, 1.0)) == [
        float("inf"),
        float("inf"),
        float("inf"),
    ]

    # Empty, all-equal, NaN, and out-of-range handling
    assert math.isnan(_exact_quantile(torch.empty(0, device=q_dev), 0.5))
    assert all(
        math.isnan(v) for v in _exact_quantile(torch.empty(0, device=q_dev), (0.2, 0.8))
    )
    x_eq = torch.full((1_100_000,), 0.42, device=q_dev, dtype=torch.float32)
    assert _exact_quantile(x_eq, 0.5) == pytest.approx(0.42, abs=1e-7)
    x_nan = x.clone()
    x_nan[123] = float("nan")
    assert math.isnan(_exact_quantile(x_nan, 0.5))
    with pytest.raises(ValueError, match="quantile"):
        _exact_quantile(x, 1.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave26b_csr_r5_3comp_mixed_depth_and_fp64_adjoint(monkeypatch):
    """Wave 2.6B: CSR target-major + R5 contraction + 3-comp V_s^rot Kernel B,
    CSR M2 handoff buffer reuse + CUDA graph replay, mixed free/frozen depth
    (vdst==0 guard), forced CSR FP64 direct fallback, and gauge-projected /
    active damped step validation vs direct FP64 Jacobians + check_ok.
    """
    from epo.lm_helpers.graph import ReplayGraph
    from epo.lm_helpers.solve import check_ok, solve_schur, solve_schur_try
    from epo.lm_helpers.system import (
        edge_lists,
        lm_feat_norms,
        lm_system,
        precompute_source_rays,
    )
    from epo.triton_dev.lm_helpers.system import blocks as tblocks

    kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)

    # 1. Mixed free/frozen depth + CSR + R5 (C=8) + R0 (C=16) + NaN invalid depth
    #    + |t|=200m outdoor translation + pyramid row (ftgt < 0) + empty CSR row.
    for channels, ext in ((8, False), (8, True), (16, False)):
        free_d = torch.tensor([True, False, True, False], dtype=torch.bool)
        base, geo, rows, num_pairs = _feature_problem(
            seed=93 + channels + int(ext),
            channels=channels,
            rows_kw={"ext": ext, "free_depth": free_d},
            aspect=ASPECT,
        )
        N, C_cam = base["q"].shape[0], base["alpha"].shape[0]
        M, P = rows["src"].shape[0], geo["depth"].shape[1]
        n_c = 6 * N + 5 * C_cam
        # Exact 200x scene-scale similarity transform: |t_ts| ~ 200m while
        # keeping all projections in-view (non-zero free-depth V_own & V_tgt).
        base["t"] = base["t"] * 200.0
        geo = dict(geo, depth=geo["depth"].clone() * 200.0)
        if ext:
            base["k1"] = torch.tensor((0.04, -0.03), device="cuda")
            base["k2"] = torch.tensor((-0.02, 0.015), device="cuda")
        # Poison depth with NaN on invalid padded edges to verify NaN-guarded V_s^rot.
        geo["depth"][~geo["feat"]["mask"]] = float("nan")
        # Include pyramid-level row (dt_idx != tgt -> ftgt == -1).
        dt_idx = rows["tgt"].clone()
        dt_idx[0] = (rows["tgt"][0] + 1) % N
        rows = dict(
            rows,
            dt_idx=dt_idx,
            lvl=torch.zeros_like(dt_idx),
            hw_t=geo["hw"][rows["tgt"]],
        )
        cam_idx = torch.zeros(N, device="cuda", dtype=torch.long)
        cam_idx[rows["src"]] = rows["cam_s"]
        cam_idx[rows["tgt"]] = rows["cam_t"]
        ray_x, ray_y, ray_v = precompute_source_rays(
            base, geo, cam_idx, mask=geo["feat"]["mask"]
        )
        _, full = lm_feat_norms(base, geo, rows, min_depth=MIN_DEPTH, return_full=True)
        nf, vf = (torch.cat(x) for x in zip(*full, strict=False))
        listed = vf & (nf <= torch.quantile(nf[vf].float(), 0.55))
        # Empty row list on row 1 (tests zero-tile CSR row).
        listed[1] = False
        lst = edge_lists(listed, vf, rows, csr_only=True)
        assert "idx" not in lst and "csr_p" in lst and "csr_off" in lst

        geo_csr = {
            **geo,
            "feat": {
                **geo["feat"],
                "list": lst,
                "list_generation": 1,
                "ray_x": ray_x,
                "ray_y": ray_y,
                "ray_valid": ray_v,
            },
        }
        c_ref, H_ref, g_ref, l_ref = lm_system(
            base, geo_csr, rows, n_c, num_pairs, backend="torch", **kw
        )
        V_ref = l_ref["V"].clone()
        h_ref, ga_ref = l_ref["h"].clone(), l_ref["g"].clone()
        n_pose = 6 * N
        pose_v = l_ref["gidx"] < n_pose
        # Guard against vacuous all-zero reference fixtures.
        assert H_ref[:n_pose, :n_pose].abs().max().item() > 1e-4
        assert V_ref[pose_v].abs().max().item() > 1e-4
        assert h_ref.abs().max().item() > 1e-4

        c_tri, H_tri, g_tri, l_tri = lm_system(
            base, geo_csr, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )
        assert torch.isfinite(H_tri).all() and torch.isfinite(g_tri).all()
        assert torch.isfinite(l_tri["V"]).all()
        assert torch.allclose(c_tri, c_ref, rtol=1e-5, atol=1e-6)
        assert torch.allclose(
            H_tri[:n_pose, :n_pose], H_ref[:n_pose, :n_pose], rtol=2e-4, atol=2e-5
        )
        assert torch.allclose(g_tri[:n_pose], g_ref[:n_pose], rtol=2e-4, atol=2e-5)
        assert torch.allclose(l_tri["h"], h_ref, rtol=2e-4, atol=2e-5)
        assert torch.allclose(l_tri["g"], ga_ref, rtol=2e-4, atol=2e-5)
        # Only pose V rows are populated when pose_only=True; frozen rows must stay 0.
        pose_v = l_tri["gidx"] < n_pose
        assert torch.allclose(l_tri["V"][pose_v], V_ref[pose_v], rtol=2e-4, atol=2e-5)
        assert torch.all(l_tri["V"][~pose_v] == 0.0)

        # 2. CSR M2 handoff reusing dense (5, M, P) buffer as (5, NNZ) + NaN poison + graph.
        if channels == 8 and not ext:
            for ho_dtype, tol_r in ((torch.float32, 2e-4), (torch.float16, 3e-3)):
                hbuf = torch.full(
                    (5, M, P), float("nan"), device="cuda", dtype=ho_dtype
                )
                rc = {}
                geo_w = {**geo_csr, "feat": {**geo_csr["feat"], "handoff_write": hbuf}}
                c_w, _, _, _ = lm_system(
                    base,
                    geo_w,
                    rows,
                    n_c,
                    num_pairs,
                    need_jac=False,
                    backend="triton",
                    row_cost=rc,
                    **kw,
                )
                assert torch.allclose(c_w, c_ref, rtol=1e-5, atol=1e-6)
                geo_r = {**geo_csr, "feat": {**geo_csr["feat"], "handoff_read": hbuf}}
                c_h, H_h, g_h, l_h = lm_system(
                    base,
                    geo_r,
                    rows,
                    n_c,
                    num_pairs,
                    backend="triton",
                    pose_only=True,
                    row_cost=rc,
                    **kw,
                )
                assert torch.isfinite(H_h).all() and torch.isfinite(l_h["V"]).all()
                assert torch.allclose(
                    H_h[:n_pose, :n_pose],
                    H_tri[:n_pose, :n_pose],
                    rtol=tol_r,
                    atol=1e-4,
                )
                assert torch.allclose(
                    g_h[:n_pose], g_tri[:n_pose], rtol=tol_r, atol=1e-4
                )
                assert torch.allclose(
                    l_h["V"][pose_v], l_tri["V"][pose_v], rtol=tol_r, atol=1e-4
                )

            # CUDA graph capture + replay on CSR handoff write & read.
            hbuf_g = torch.zeros((5, M, P), device="cuda", dtype=torch.float16)
            geo_gw = {**geo_csr, "feat": {**geo_csr["feat"], "handoff_write": hbuf_g}}
            geo_gr = {**geo_csr, "feat": {**geo_csr["feat"], "handoff_read": hbuf_g}}

            def _run_csr_probe(
                q_in,
                t_in,
                a_in,
                _base=base,
                _geo=geo_gw,
                _rows=rows,
                _nc=n_c,
                _np=num_pairs,
            ):
                p_in = {**_base, "q": q_in, "t": t_in, "a": a_in}
                rc_g = {}
                cost_g = lm_system(
                    p_in,
                    _geo,
                    _rows,
                    _nc,
                    _np,
                    need_jac=False,
                    backend="triton",
                    row_cost=rc_g,
                    **kw,
                )[0]
                return cost_g, rc_g["c"], rc_g["cnt"]

            g_probe = ReplayGraph(
                _run_csr_probe, [base["q"], base["t"], base["a"]], warmup=1
            )
            c_gp, rc_c, rc_cnt = g_probe(base["q"], base["t"], base["a"])
            assert torch.allclose(c_gp, c_ref, rtol=1e-5, atol=1e-6)

            rows_g = dict(rows, land_buf={})
            # Eager iter 0 populates tile_cache & zero-once V before graph capture.
            lm_system(
                base,
                geo_gr,
                rows_g,
                n_c,
                num_pairs,
                backend="triton",
                pose_only=True,
                row_cost={"c": rc_c, "cnt": rc_cnt},
                **kw,
            )

            def _run_csr_jac(
                q_in,
                t_in,
                a_in,
                rc_c_in,
                rc_cnt_in,
                _base=base,
                _geo=geo_gr,
                _rows=rows_g,
                _nc=n_c,
                _np=num_pairs,
            ):
                p_in = {**_base, "q": q_in, "t": t_in, "a": a_in}
                _, H_g, g_g, l_g = lm_system(
                    p_in,
                    _geo,
                    _rows,
                    _nc,
                    _np,
                    backend="triton",
                    pose_only=True,
                    row_cost={"c": rc_c_in, "cnt": rc_cnt_in},
                    **kw,
                )
                return H_g, g_g, l_g["h"], l_g["g"], l_g["V"]

            g_jac = ReplayGraph(
                _run_csr_jac,
                [base["q"], base["t"], base["a"], rc_c, rc_cnt],
                warmup=0,
                clone=False,
            )
            H_gp, g_gp, _, _, V_gp = g_jac(
                base["q"], base["t"], base["a"], rc_c, rc_cnt
            )
            assert torch.allclose(
                H_gp[:n_pose, :n_pose], H_tri[:n_pose, :n_pose], rtol=3e-3, atol=1e-4
            )
            assert torch.allclose(
                V_gp[pose_v], l_tri["V"][pose_v], rtol=3e-3, atol=1e-4
            )

            # 3. Active damped Schur step & check_ok vs Torch FP64 reference.
            active = torch.zeros(n_c, device="cuda", dtype=torch.bool)
            active[6:n_pose] = True  # gauge-fixed (image 0 pose fixed, intrinsics held)
            idx_act = active.nonzero().squeeze(1)
            dc_ref, dl_ref = solve_schur(H_ref, g_ref, l_ref, 1e-2, active)
            dc_tri, dl_tri, chk = solve_schur_try(
                H_tri,
                g_tri,
                l_tri,
                torch.tensor(1e-2, dtype=torch.float64, device="cuda"),
                idx_act,
            )
            assert check_ok(chk)
            assert torch.allclose(dc_tri, dc_ref, rtol=3e-3, atol=1e-4)
            assert torch.allclose(dl_tri, dl_ref, rtol=3e-3, atol=1e-4)

            # 4. Forced CSR FP64 direct fallback (bad_u8 all 1) with mixed free/frozen depth:
            #    (a) parity vs Torch ref AND exact dense fallback on equivalent mask,
            #    (b) joint (pose, depth) PSD consistency with FP16 handoff (READ_H=True).
            orig_bad = tblocks._adjoint_bad_rows
            monkeypatch.setattr(
                tblocks,
                "_adjoint_bad_rows",
                lambda Htt, Hss, tts, tol=5e-6: torch.ones(
                    Htt.shape[0], device=Htt.device, dtype=torch.uint8
                ),
            )
            try:
                c_fb, H_fb, g_fb, l_fb = lm_system(
                    base,
                    geo_csr,
                    rows,
                    n_c,
                    num_pairs,
                    backend="triton",
                    pose_only=True,
                    **kw,
                )
                # Equivalent full-index CSR list (same 8-wide reduction order -> bit-exact
                # torch.equal) and valid-only CSR list (compacted order -> 1-ULP allclose).
                all_ones = torch.ones((M, P), device="cuda", dtype=torch.bool)
                lst_full = edge_lists(all_ones, vf, rows, csr_only=True)
                geo_all_csr = {
                    **geo_csr,
                    "feat": {
                        **geo_csr["feat"],
                        "list": lst_full,
                        "list_generation": 2,
                    },
                }
                geo_all_dense = {
                    **geo_csr,
                    "feat": {
                        k: v
                        for k, v in geo_csr["feat"].items()
                        if k not in ("list", "list_generation")
                    },
                }
                _, H_fb_csr, g_fb_csr, l_fb_csr = lm_system(
                    base,
                    geo_all_csr,
                    rows,
                    n_c,
                    num_pairs,
                    backend="triton",
                    pose_only=True,
                    **kw,
                )
                _, H_fb_dns, g_fb_dns, l_fb_dns = lm_system(
                    base,
                    geo_all_dense,
                    rows,
                    n_c,
                    num_pairs,
                    backend="triton",
                    pose_only=True,
                    **kw,
                )
                # FP16 handoff + forced fallback: joint (pose, depth) must stay PSD.
                hbuf_fb = torch.full(
                    (5, M, P), float("nan"), device="cuda", dtype=torch.float16
                )
                rc_fb = {}
                lm_system(
                    base,
                    {**geo_csr, "feat": {**geo_csr["feat"], "handoff_write": hbuf_fb}},
                    rows,
                    n_c,
                    num_pairs,
                    need_jac=False,
                    backend="triton",
                    row_cost=rc_fb,
                    **kw,
                )
                _, H_fb_h, g_fb_h, l_fb_h = lm_system(
                    base,
                    {**geo_csr, "feat": {**geo_csr["feat"], "handoff_read": hbuf_fb}},
                    rows,
                    n_c,
                    num_pairs,
                    backend="triton",
                    pose_only=True,
                    row_cost=rc_fb,
                    **kw,
                )
            finally:
                monkeypatch.setattr(tblocks, "_adjoint_bad_rows", orig_bad)
            assert torch.allclose(c_fb, c_ref, rtol=1e-5, atol=1e-6)
            assert torch.allclose(
                H_fb[:n_pose, :n_pose], H_ref[:n_pose, :n_pose], rtol=1e-4, atol=1e-5
            )
            assert torch.allclose(g_fb[:n_pose], g_ref[:n_pose], rtol=1e-4, atol=1e-5)
            assert torch.allclose(
                l_fb["V"][pose_v], V_ref[pose_v], rtol=1e-4, atol=1e-5
            )
            assert torch.all(l_fb["V"][~pose_v] == 0.0)
            assert torch.equal(H_fb_csr[:n_pose, :n_pose], H_fb_dns[:n_pose, :n_pose])
            assert torch.equal(g_fb_csr[:n_pose], g_fb_dns[:n_pose])
            assert torch.equal(l_fb_csr["V"][pose_v], l_fb_dns["V"][pose_v])
            assert torch.equal(l_fb_csr["h"], l_fb_dns["h"])
            assert torch.equal(l_fb_csr["g"], l_fb_dns["g"])
            # Prove forced fallback consumes handoff samples (never resamples maps)
            # in BOTH dense and CSR modes by zeroing maps after handoff_write.
            zero_maps = torch.zeros_like(geo["feat"]["maps"])
            monkeypatch.setattr(
                tblocks,
                "_adjoint_bad_rows",
                lambda Htt, Hss, tts, tol=5e-6: torch.ones(
                    Htt.shape[0], device=Htt.device, dtype=torch.uint8
                ),
            )
            try:
                for geo_mode in (geo_all_dense, geo_csr):
                    hb_z = torch.full(
                        (5, M, P), float("nan"), device="cuda", dtype=torch.float16
                    )
                    rc_z = {}
                    lm_system(
                        base,
                        {
                            **geo_mode,
                            "feat": {**geo_mode["feat"], "handoff_write": hb_z},
                        },
                        rows,
                        n_c,
                        num_pairs,
                        need_jac=False,
                        backend="triton",
                        row_cost=rc_z,
                        **kw,
                    )
                    _, H_a, g_a, l_a = lm_system(
                        base,
                        {
                            **geo_mode,
                            "feat": {**geo_mode["feat"], "handoff_read": hb_z},
                        },
                        rows,
                        n_c,
                        num_pairs,
                        backend="triton",
                        pose_only=True,
                        row_cost=rc_z,
                        **kw,
                    )
                    _, H_b, g_b, l_b = lm_system(
                        base,
                        {
                            **geo_mode,
                            "feat": {
                                **geo_mode["feat"],
                                "handoff_read": hb_z,
                                "maps": zero_maps,
                            },
                        },
                        rows,
                        n_c,
                        num_pairs,
                        backend="triton",
                        pose_only=True,
                        row_cost=rc_z,
                        **kw,
                    )
                    assert torch.equal(H_a[:n_pose, :n_pose], H_b[:n_pose, :n_pose])
                    assert torch.equal(g_a[:n_pose], g_b[:n_pose])
                    assert torch.equal(l_a["V"][pose_v], l_b["V"][pose_v])
                    assert torch.equal(l_a["h"], l_b["h"])
                    assert torch.equal(l_a["g"], l_b["g"])
            finally:
                monkeypatch.setattr(tblocks, "_adjoint_bad_rows", orig_bad)
            # Check diagonally normalized min eigenvalue of joint (pose, depth_p) Hessian.
            h_img0 = l_fb_h["h"][0]
            p_nz = int(torch.argmax(h_img0).item())
            assert h_img0[p_nz].item() > 1e-4
            v_ok = l_fb_h["gidx"] < n_pose
            # Assemble the exact (n_pose + 1) x (n_pose + 1) joint block for (img 0, p_nz).
            # Note: rows["vown"] maps image 0 -> local landmark row 0.
            own0 = int(rows["vown"][0].item())
            v_mask = v_ok & (l_fb_h["gidx"] < n_pose)
            # Filter to V rows belonging to image 0's own landmark block (own0 .. own0+5)
            # plus target rows whose source image is 0.
            src0_rows = (rows["src"] == 0).nonzero().squeeze(1)
            vdst0 = rows["vdst"][src0_rows, :6].reshape(-1)
            row_sel = torch.cat(
                [
                    torch.arange(own0, own0 + 6, device="cuda"),
                    vdst0,
                ]
            ).unique()
            coupl = torch.zeros(n_pose, device="cuda", dtype=torch.float64)
            sel_gidx = l_fb_h["gidx"][row_sel]
            sel_ok = sel_gidx < n_pose
            coupl.index_add_(
                0,
                sel_gidx[sel_ok],
                l_fb_h["V"][row_sel[sel_ok], p_nz].double() / num_pairs,
            )
            assert v_mask.any() and coupl.abs().max().item() > 1e-6
            jmat = torch.zeros(
                (n_pose + 1, n_pose + 1), device="cuda", dtype=torch.float64
            )
            jmat[:n_pose, :n_pose] = H_fb_h[:n_pose, :n_pose].double()
            jmat[:n_pose, n_pose] = coupl
            jmat[n_pose, :n_pose] = coupl
            jmat[n_pose, n_pose] = h_img0[p_nz].double()
            diag_s = jmat.diag().clamp(min=1e-30).rsqrt()
            jnorm = jmat * diag_s[:, None] * diag_s[None, :]
            eigs = torch.linalg.eigvalsh(jnorm)
            assert (eigs[0] / eigs[-1]).item() > -1e-5
            _, _, chk_fb = solve_schur_try(
                H_fb_h,
                g_fb_h,
                l_fb_h,
                torch.tensor(1e-2, dtype=torch.float64, device="cuda"),
                idx_act,
            )
            assert check_ok(chk_fb)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wave26b_empty_valid_nan_cutoff_and_cutoff_exception_safety(monkeypatch):
    """Empty valid population with NaN cutoff must return 0.0 (not NaN) across
    CSR, legacy-list, and Torch cost paths; exceptions during _feature_cutoff
    quantile/list build must leave cutoff, cutoff_buf, and prev_list intact.
    """
    from types import SimpleNamespace

    import epo.epolm as epolm_mod
    from epo.lm_helpers.system import edge_lists, lm_system

    base, geo, rows, num_pairs = _feature_problem(seed=131, channels=8, aspect=ASPECT)
    M, P = rows["src"].shape[0], geo["depth"].shape[1]
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH)

    # Empty valid set -> n_off == 0 everywhere, cutoff == NaN (scalar and 1-D tensor).
    empty_mask = torch.zeros((M, P), device="cuda", dtype=torch.bool)
    lst_csr = edge_lists(empty_mask, empty_mask, rows, csr_only=True)
    # Strip CSR keys so the legacy fixture actually dispatches to _cost_kernel.
    lst_leg = {
        k: v
        for k, v in edge_lists(empty_mask, empty_mask, rows, csr_only=False).items()
        if k not in ("csr_p", "csr_off", "tile_cache")
    }
    for cut in (float("nan"), torch.full((M,), float("nan"), device="cuda")):
        for lst, backend in (
            (lst_csr, "triton"),
            (lst_leg, "triton"),
            (lst_csr, "torch"),
        ):
            geo_nan = {
                **geo,
                "feat": {
                    **geo["feat"],
                    "list": lst,
                    "cutoff": cut,
                    "cutoff_buf": cut if torch.is_tensor(cut) else None,
                },
            }
            if geo_nan["feat"]["cutoff_buf"] is None:
                geo_nan["feat"].pop("cutoff_buf")
            c_val = lm_system(
                base,
                geo_nan,
                rows,
                n_c,
                num_pairs,
                need_jac=False,
                backend=backend,
                **kw,
            )[0]
            assert torch.isfinite(c_val).all() and c_val.item() == 0.0

    # Atomic exception safety in EPOLM._feature_cutoff when edge_lists raises.
    dummy = object.__new__(epolm_mod.EPOLM)
    prev_list = {"sentinel": True}
    cbuf = torch.full((M,), 0.42, device="cuda", dtype=torch.float32)
    dummy._rows = rows
    dummy._geo = lambda: geo
    dummy._triton_rows = lambda: True
    dummy._hold_intr = True
    dummy.dtype = torch.float32
    dummy.sampled_depth = SimpleNamespace(min_depth=MIN_DEPTH)
    dummy._fstage = {
        "cutoff": 0.42,
        "cutoff_buf": cbuf,
        "list": prev_list,
        "list_generation": 7,
    }

    def _boom(*args, **kwargs):
        raise RuntimeError("injected edge_lists OOM")

    monkeypatch.setattr(epolm_mod, "edge_lists", _boom)
    with pytest.raises(RuntimeError, match="injected edge_lists OOM"):
        dummy._feature_cutoff(
            base,
            CLAMP,
            {"huber_delta": DELTA},
            {"chunk_rows": 2048},
            0.25,
            None,
            compact_gamma=1.25,
        )
    assert dummy._fstage["list"] is prev_list
    assert dummy._fstage["cutoff"] == pytest.approx(0.42)
    assert torch.allclose(cbuf, torch.full_like(cbuf, 0.42))
    assert dummy._fstage["list_generation"] == 7


@pytest.mark.parametrize("K", [1, 5, 8, 16])
@pytest.mark.parametrize("has_bias", [False, True])
def test_project_store_affine_nhwc_triton_parity(K, has_bias):
    """Affine ``project_store_nhwc_triton(..., proj_bias=...)`` matches
    ``_project_conv(..., proj_bias=...)`` across odd/even shapes and large
    whitened weights without intermediate FP16 overflow.
    """
    from epo.lm_helpers.dense_features import _bias_relu_torch, _project_conv
    from epo.triton_dev.lm_helpers.dense_features import project_store_nhwc_triton

    g = torch.Generator(device="cuda").manual_seed(700 + K * 10 + int(has_bias))
    B, C, H, W = 2, 64, 17, 23
    N, Hc, Wc = 3, 21, 29
    # Large responses + 4x whitened columns test FP32 accumulation without overflow.
    y = (
        torch.randn(B, C, H, W, generator=g, device="cuda", dtype=torch.float16) * 20.0
    ).to(memory_format=torch.channels_last)
    if not has_bias:
        y = torch.relu(y)
    conv_bias = (
        torch.randn(C, generator=g, device="cuda", dtype=torch.float16) * 2.0
        if has_bias
        else None
    )
    U = (
        torch.randn(C, K, generator=g, device="cuda", dtype=torch.float32) * 3.5
    ).half()
    proj_bias = torch.randn(K, generator=g, device="cuda", dtype=torch.float32) * 0.5
    maps_ref = torch.zeros(N, Hc, Wc, K, device="cuda", dtype=torch.float16)
    maps_tri = torch.zeros_like(maps_ref)
    img_idx = [2, 0]
    y_ref = _bias_relu_torch(y.clone(), conv_bias) if has_bias else y
    for bi, idx in enumerate(img_idx):
        maps_ref[idx, :H, :W] = _project_conv(y_ref[bi], U, proj_bias=proj_bias)
    project_store_nhwc_triton(
        y, U, maps_tri, img_idx, bias=conv_bias, proj_bias=proj_bias
    )
    assert torch.isfinite(maps_tri).all()
    assert (maps_tri - maps_ref).abs().max().item() <= 2e-2
    # Untouched canvas image and zero-padding stay exact zero.
    assert (maps_tri[1] == 0).all()
    assert (maps_tri[:, H:, :, :] == 0).all()
    assert (maps_tri[:, :, W:, :] == 0).all()


def test_project_store_affine_nhwc_avoids_intermediate_fp16_overflow():
    """Deterministic aligned input whose raw dot product ``d @ u = 128,000``
    exceeds ``FP16_MAX = 65,504`` stays finite because the affine kernel
    divides by ``|d|`` and adds ``proj_bias`` in float32 before storing half.
    """
    from epo.lm_helpers.dense_features import _project_conv
    from epo.triton_dev.lm_helpers.dense_features import project_store_nhwc_triton

    C, K, H, W = 64, 8, 4, 4
    # d = 500 on all 64 channels -> |d| = 4000; u = 4 -> d @ u = 128000 > 65504.
    y = torch.full((1, C, H, W), 500.0, device="cuda", dtype=torch.float16).to(
        memory_format=torch.channels_last
    )
    U = torch.full((C, K), 4.0, device="cuda", dtype=torch.float16)
    pb = torch.linspace(-1.0, 1.0, K, device="cuda", dtype=torch.float32)
    maps_tri = torch.zeros(1, H, W, K, device="cuda", dtype=torch.float16)
    maps_ref = torch.zeros_like(maps_tri)
    maps_ref[0] = _project_conv(y[0], U, proj_bias=pb)
    project_store_nhwc_triton(y, U, maps_tri, [0], bias=None, proj_bias=pb)
    # Exact analytical value: 128000 / 4000 + pb = 32.0 + pb.
    expected = (32.0 + pb).half().view(1, 1, 1, K).expand(1, H, W, K)
    assert torch.isfinite(maps_tri).all()
    assert torch.allclose(maps_tri, expected, atol=1e-1)
    assert torch.allclose(maps_tri, maps_ref, atol=1e-1)


def test_dense_feature_maps_centered_whitened_and_edge_cases(monkeypatch):
    """Centered power-whitened PCA handles mixed sizes, CPU/GPU parity,
    constant scenes, 1x1/rank-deficient inputs, and argument validation.
    """
    from epo.lm_helpers import dense_features as df

    g = torch.Generator().manual_seed(3301)
    imgs = [
        torch.randint(0, 256, (3, 29, 37), generator=g, dtype=torch.uint8),
        torch.randint(0, 256, (3, 35, 25), generator=g, dtype=torch.uint8),
    ]
    maps_tri, hw_tri = df.dense_feature_maps(
        imgs, channels=8, fit_images=2, fit_pixels=256, seed=0,
        device="cuda", pca_center=True, pca_whiten=0.75,
    )  # fmt: skip
    assert maps_tri.shape == (2, 35, 37, 8)
    assert torch.isfinite(maps_tri).all()
    assert hw_tri.tolist() == [[29, 37], [35, 25]]
    # Zero padding stays exact zero outside real (H, W).
    assert (maps_tri[0, 29:, :, :] == 0).all()
    assert (maps_tri[1, :, 25:, :] == 0).all()

    # Torch fallback parity on CUDA matches fused Triton affine projection.
    monkeypatch.setattr(df, "on_triton", lambda *a, **kw: False)
    maps_ref, hw_ref = df.dense_feature_maps(
        imgs, channels=8, fit_images=2, fit_pixels=256, seed=0,
        device="cuda", pca_center=True, pca_whiten=0.75,
    )  # fmt: skip
    assert torch.equal(hw_tri, hw_ref)
    assert (maps_tri - maps_ref).abs().max().item() <= 3e-2
    monkeypatch.undo()

    # CPU path also runs cleanly with centered power-whitened PCA.
    maps_cpu, hw_cpu = df.dense_feature_maps(
        imgs, channels=8, fit_images=2, fit_pixels=256, seed=0,
        device="cpu", pca_center=True, pca_whiten=0.75,
    )  # fmt: skip
    assert maps_cpu.shape == (2, 35, 37, 8) and torch.isfinite(maps_cpu).all()
    assert hw_cpu.tolist() == [[29, 37], [35, 25]]

    # Constant (zero-variance) image falls back cleanly without NaNs.
    const_imgs = [torch.full((3, 16, 16), 128, dtype=torch.uint8)]
    maps_c, hw_c = df.dense_feature_maps(
        const_imgs, channels=8, fit_images=1, fit_pixels=64, seed=0,
        device="cuda", pca_center=True, pca_whiten=0.75,
    )  # fmt: skip
    assert maps_c.shape == (1, 16, 16, 8) and torch.isfinite(maps_c).all()
    assert maps_c.abs().max().item() > 0.0

    # 1x1 tiny image (strictly rank-1 sample -> null variance -> safe fallback).
    tiny = [torch.tensor([[[100]], [[150]], [[200]]], dtype=torch.uint8)]
    maps_t, hw_t = df.dense_feature_maps(
        tiny, channels=8, fit_images=1, fit_pixels=4, seed=0,
        device="cuda", pca_center=True, pca_whiten=0.75,
    )  # fmt: skip
    assert maps_t.shape == (1, 1, 1, 8) and torch.isfinite(maps_t).all()
    assert hw_t.tolist() == [[1, 1]]

    # Analytical rank-1 centered PCA (fit_pixels=2): only 1 nonzero direction;
    # channels 1..7 must be exact zero (no FP32 rounding-noise amplification).
    rank1_imgs = [torch.randint(0, 256, (3, 32, 32), generator=g, dtype=torch.uint8)]
    maps_r1, _ = df.dense_feature_maps(
        rank1_imgs, channels=8, fit_images=1, fit_pixels=2, seed=0,
        device="cpu", pca_center=True, pca_whiten=0.75,
    )  # fmt: skip
    assert torch.isfinite(maps_r1).all()
    assert maps_r1[..., 0].abs().max().item() > 0.0
    assert maps_r1[..., 1:].abs().max().item() == 0.0

    # Nonfinite image pixels must not crash PCA fitting (eigh/svd).
    bad_img = torch.rand(3, 16, 16, generator=g, dtype=torch.float32)
    bad_img[:, 0, 0] = float("nan")
    bad_img[:, 1, 1] = float("inf")
    maps_bad, _ = df.dense_feature_maps(
        [bad_img], channels=8, fit_images=1, fit_pixels=64, seed=0,
        device="cpu", pca_center=True, pca_whiten=0.75,
    )  # fmt: skip
    assert maps_bad.shape == (1, 16, 16, 8)
    assert torch.isfinite(maps_bad[:, 4:, 4:, :]).all()

    # Validation guards.
    with pytest.raises(ValueError, match="channels"):
        df.dense_feature_maps(imgs, channels=65, device="cuda")
    with pytest.raises(ValueError, match="channels"):
        df.dense_feature_maps(imgs, channels=0, device="cuda")
    with pytest.raises(ValueError, match="pca_whiten"):
        df.dense_feature_maps(imgs, pca_whiten=-0.5, device="cuda")
    with pytest.raises(ValueError, match="non-empty"):
        df.dense_feature_maps([], device="cuda")


def test_downsample_feature_maps_mixed_and_odd():
    """``downsample_feature_maps`` resizes each real image independently,
    handles odd and 1x1 dimensions, and never bleeds zero padding into borders.
    """
    from epo.lm_helpers.dense_features import downsample_feature_maps

    # Image 0: constant 1.0 on (17, 23) inside a (35, 37) zero-padded canvas.
    # Image 1: constant -0.5 on (35, 25). Image 2: tiny (1, 1) value 0.75.
    maps = torch.zeros(3, 35, 37, 8, device="cuda", dtype=torch.float16)
    maps[0, :17, :23, :] = 1.0
    maps[1, :35, :25, :] = -0.5
    maps[2, :1, :1, :] = 0.75
    hw = torch.tensor([[17, 23], [35, 25], [1, 1]], device="cuda", dtype=torch.int64)
    coarse, hw_c = downsample_feature_maps(maps, hw, factor=0.5)
    assert hw_c.tolist() == [[8, 11], [17, 12], [1, 1]]
    assert coarse.shape == (3, 17, 12, 8)
    assert coarse.dtype == torch.float16
    # Real interiors + borders stay exact constants (zero padding did not bleed).
    assert torch.allclose(
        coarse[0, :8, :11],
        torch.ones(8, 11, 8, device="cuda", dtype=torch.float16),
        atol=1e-3,
    )
    assert torch.allclose(
        coarse[1, :17, :12],
        torch.full((17, 12, 8), -0.5, device="cuda", dtype=torch.float16),
        atol=1e-3,
    )
    assert torch.allclose(
        coarse[2, :1, :1],
        torch.full((1, 1, 8), 0.75, device="cuda", dtype=torch.float16),
        atol=1e-3,
    )
    # Canvas padding outside real resized bounds stays exact zero.
    assert (coarse[0, 8:, :, :] == 0).all()
    assert (coarse[0, :, 11:, :] == 0).all()
    assert (coarse[2, 1:, :, :] == 0).all()
    assert (coarse[2, :, 1:, :] == 0).all()

    # Non-constant vertical ramps with output width == 1 on BOTH CPU and CUDA
    # (guards against PyTorch CPU antialiased bilinear single-column bug).
    for dev in ("cpu", "cuda"):
        for wi in (1, 2, 3):
            ramp = (
                torch.arange(9, device=dev, dtype=torch.float16)
                .view(1, 9, 1, 1)
                .expand(1, 9, wi, 8)
                .contiguous()
            )
            hw_r = torch.tensor([[9, wi]], device=dev, dtype=torch.int64)
            c_r, hw_cr = downsample_feature_maps(ramp, hw_r, factor=0.5)
            assert hw_cr.tolist() == [[4, 1]]
            vals = c_r[0, :, 0, 0].float().cpu()
            # Must be strictly increasing along height (not stuck at row 0).
            assert (vals[1:] - vals[:-1] > 1.5).all(), (dev, wi, vals.tolist())
            assert abs(vals[0].item() - 0.83) < 0.2
            assert abs(vals[-1].item() - 7.17) < 0.2


def test_wave33_helpers_and_row_quantiles():
    """Validate ``_normalize_scale_q``, ``_parse_pair_cutoff``, and
    ``_row_quantiles`` (including empty rows and sub-chunk boundaries).
    """
    from epo import epolm as epolm_mod

    assert epolm_mod._normalize_scale_q(0.0) == [0.0]
    assert epolm_mod._normalize_scale_q(0.5) == [0.5]
    assert epolm_mod._normalize_scale_q((0.75, 0.5, 0.25)) == [0.75, 0.5, 0.25]
    with pytest.raises(ValueError):
        epolm_mod._normalize_scale_q(())
    with pytest.raises(ValueError):
        epolm_mod._normalize_scale_q(True)
    with pytest.raises(ValueError):
        epolm_mod._normalize_scale_q((-0.1,))

    assert epolm_mod._parse_pair_cutoff(None) is None
    assert epolm_mod._parse_pair_cutoff(False) is None
    assert epolm_mod._parse_pair_cutoff({"alpha": 0.0}) is None
    pc = epolm_mod._parse_pair_cutoff({"alpha": 0.6, "gmin": 0.6, "gmax": 1.4})
    assert pc["alpha"] == 0.6 and pc["n0"] == 200.0 and pc["final_global"] is True
    with pytest.raises(ValueError):
        epolm_mod._parse_pair_cutoff({"unknown_key": 1})
    with pytest.raises(ValueError):
        epolm_mod._parse_pair_cutoff({"gmin": 1.5, "gmax": 1.0})

    # _row_quantiles across >256 rows (multi-chunk + sub-chunk) + completely empty rows.
    g = torch.Generator(device="cuda").manual_seed(3302)
    M1, M2, P = 300, 70, 64
    nf1 = torch.rand(M1, P, generator=g, device="cuda") * 2.0
    vf1 = torch.rand(M1, P, generator=g, device="cuda") > 0.3
    vf1[0] = False  # empty row
    vf1[255] = False  # empty row at sub-chunk boundary
    nf2 = torch.rand(M2, P, generator=g, device="cuda") * 2.0
    vf2 = torch.rand(M2, P, generator=g, device="cuda") > 0.4
    vf2[-1] = False

    for q in (0.25, 0.5, 0.75):
        q_row, cnt_row = epolm_mod._row_quantiles([(nf1, vf1), (nf2, vf2)], q)
        assert q_row.shape == (M1 + M2,) and cnt_row.shape == (M1 + M2,)
        nf_all = torch.cat([nf1, nf2], dim=0)
        vf_all = torch.cat([vf1, vf2], dim=0)
        for i in range(M1 + M2):
            vals = nf_all[i][vf_all[i]]
            assert int(cnt_row[i].item()) == vals.numel()
            if vals.numel() == 0:
                assert torch.isnan(q_row[i])
            else:
                ref = torch.quantile(vals, q, interpolation="linear").item()
                assert abs(float(q_row[i].item()) - ref) < 1e-5


def test_wave33_feature_stage_lifecycle_reloc_vram_and_rollback(monkeypatch):
    """End-to-end ``EPOLM._feature_stage`` lifecycle checks:
    - coarse (0.5x) -> full (1.0x) transitions with ``pair_cutoff`` (Pass 0/1
      per-row, Pass 2 uniform), ``keep`` rebuild across level change, and graph
      invalidation;
    - scalar & singleton ``scale_q=0.5`` (relocalization) stays full-res + global;
    - deterministic VRAM fallback skips ``coarse_pass0`` cleanly;
    - injected setup/cutoff exception restores all mutated EPOLM state so a
      subsequent solve succeeds cleanly.
    """
    from types import SimpleNamespace

    from epo import epolm as epolm_mod
    from epo.lm_helpers.dense_features import dense_feature_maps as real_dfm

    base, geo, rows, _ = _feature_problem(seed=3303, half=True, cutoff=0.8)
    N, P = geo["edges"].shape[:2]
    M = rows["src"].shape[0]
    g = torch.Generator().manual_seed(3304)
    fake_imgs = [
        torch.randint(0, 256, (3, 48, 64), generator=g, dtype=torch.uint8)
        for _ in range(N)
    ]

    def _make_dummy():
        d = object.__new__(epolm_mod.EPOLM)
        d.device = torch.device("cuda")
        d.dtype = torch.float32
        d.num_images = N
        d.images = {}
        d.lm_backend = "triton"
        d.lm_compiled = False
        d._rows = {k: v for k, v in rows.items()}
        d._rows["groups"] = [(slice(0, M), 0, N, True)]
        d.images_hw = SimpleNamespace(params=geo["hw"].clone())
        d.edges_padded = SimpleNamespace(params=geo["edges"].clone())
        d.pad_masks = SimpleNamespace(params=geo["feat"]["mask"].clone())
        d.images_cams_ids = torch.stack(
            [
                torch.arange(N, device="cuda"),
                torch.zeros(N, device="cuda", dtype=torch.long),
            ],
            dim=1,
        )
        d.sampled_depth = SimpleNamespace(min_depth=MIN_DEPTH)
        d._on = d._site = d._ph = d._pw = d._ph_ctx = None
        d._prior_on = False
        d._prior_ref = None
        d._prior_sigma = 1.0
        d._hold_intr = False
        d._fstage = None
        d._fprefetch = None
        d.last_stage_info = {}
        d._sync = lambda: None
        d._drop_graphs = lambda: None
        d._triton_rows = lambda: True
        d._geo = lambda: {**geo, "feat": d._fstage}
        return d

    monkeypatch.setattr(epolm_mod, "_feature_images", lambda _e, _sz: fake_imgs)
    # Fast deterministic synthetic maps matching dense_feature_maps contract.
    maps_cache, hw_cache = real_dfm(
        fake_imgs, channels=8, fit_images=2, fit_pixels=128, seed=0,
        device="cuda", pca_center=True, pca_whiten=0.75,
    )  # fmt: skip
    monkeypatch.setattr(
        epolm_mod,
        "dense_feature_maps",
        lambda *a, **kw: (maps_cache.clone(), hw_cache.clone()),
    )

    # 1. Full 3-pass coarse -> full -> full with pair_cutoff + keep rebuild +
    #    analytical empirical-Bayes & per-row compact_gamma verification.
    d = _make_dummy()
    seen = []

    def _spy_run(self_d, params, clamp, stage, step, iters, auc, **o):
        fs = self_d._fstage
        cb = fs["cutoff_buf"].clone()
        seen.append(
            {
                "shape": tuple(fs["maps"].shape[1:3]),
                "cb": cb,
                "cutoff": float(fs["cutoff"]),
                "uniform": bool((cb.max() - cb.min()).item() < 1e-6),
                "has_list": fs.get("list") is not None,
                "list_gen": fs.get("list_generation", 0),
                "ho_pass": fs["handoff"]["pass_id"] if "handoff" in fs else None,
            }
        )
        return params, step + 1, 0.0

    monkeypatch.setattr(epolm_mod.EPOLM, "_run_stage", _spy_run)
    w33_cfg = dict(
        epolm_mod.FEATURE_STAGE,
        pca_center=True,
        pca_whiten=0.75,
        coarse_pass0=0.5,
        pair_cutoff=True,
        corners=None,
    )
    cfg = dict(w33_cfg, keep=0.6)
    d._feature_stage(base, cfg, CLAMP, 0, 0, 5, None, {"huber_delta": DELTA})
    assert len(seen) == 3
    assert seen[0]["shape"] == (24, 32)  # Pass 0 at 0.5x
    assert seen[1]["shape"] == (48, 64)  # Pass 1 at 1.0x
    assert seen[2]["shape"] == (48, 64)  # Pass 2 at 1.0x
    assert not seen[0]["uniform"] and not seen[1]["uniform"]
    assert seen[2]["uniform"]  # final_global=True on Pass 2
    assert [s["ho_pass"] for s in seen] == [1, 2, 3]
    # keep list was built on Pass 0, REBUILT on Pass 1 (level change), kept on Pass 2.
    assert seen[0]["has_list"] and seen[1]["has_list"] and seen[2]["has_list"]
    assert seen[1]["list_gen"] > seen[0]["list_gen"]
    assert seen[2]["list_gen"] == seen[1]["list_gen"]
    assert d._fstage is None and not d._hold_intr

    # 1b. Analytical empirical-Bayes formula, per-row compact_gamma CSR list &
    #     nonfinite residual resilience (one NaN never poisons other rows).
    d_eb = _make_dummy()
    cbuf_eb = torch.zeros(M, device="cuda", dtype=torch.float32)
    ho_eb = {"pass_id": 5, "buf_gen": 9, "acc_gen": 9}
    d_eb._fstage = {
        "maps": maps_cache,
        "mask": d_eb.pad_masks.params,
        "src": geo["feat"]["src"],
        "scale": geo["feat"]["scale"],
        "pad": torch.zeros_like(d_eb.pad_masks.params),
        "cutoff_buf": cbuf_eb,
        "handoff": ho_eb,
        "rule_q": 0.25,
    }
    nf_syn = torch.linspace(0.05, 1.5, M * P, device="cuda").view(M, P)
    # Give each row distinct residual distribution + inject 1 NaN in row 0.
    nf_syn = nf_syn * torch.linspace(0.3, 2.0, M, device="cuda")[:, None]
    vf_syn = torch.ones((M, P), device="cuda", dtype=torch.bool)
    vf_syn[0, 10:] = False
    nf_syn[0, 0] = float("nan")  # 1 NaN must not poison global or per-row cutoffs!
    vf_syn[-1] = False  # completely empty row -> shrinks to c_glob
    n_syn = nf_syn[vf_syn]
    monkeypatch.setattr(
        epolm_mod,
        "lm_feat_norms",
        lambda *a, **kw: (n_syn, [(nf_syn, vf_syn)]),
    )
    pc_cfg = {"alpha": 0.8, "gmin": 0.5, "gmax": 1.5, "n0": 200.0, "final_global": True}
    d_eb._feature_cutoff(
        base, CLAMP, {"huber_delta": DELTA}, {"chunk_rows": 32},
        0.5, None, compact_gamma=1.25, pair_cutoff=pc_cfg,
    )  # fmt: skip
    assert torch.isfinite(cbuf_eb).all()
    c_glob_ref = float(
        torch.quantile(n_syn[torch.isfinite(n_syn)], 0.5, interpolation="linear").item()
    )
    assert abs(d_eb._fstage["cutoff"] - c_glob_ref) < 1e-5
    for ri in range(M):
        fin_vals = nf_syn[ri][vf_syn[ri] & torch.isfinite(nf_syn[ri])]
        cnt_i = fin_vals.numel()
        if cnt_i == 0:
            exp_c = c_glob_ref
        else:
            q_i = float(torch.quantile(fin_vals, 0.5, interpolation="linear").item())
            q_cl = min(max(q_i, 0.5 * c_glob_ref), 1.5 * c_glob_ref)
            wt_i = cnt_i / (cnt_i + 200.0)
            exp_c = max((1.0 - 0.8 * wt_i) * c_glob_ref + 0.8 * wt_i * q_cl, 1e-6)
        assert abs(float(cbuf_eb[ri].item()) - exp_c) < 1e-5
    # Verify per-row compact_gamma membership and n_off counts.
    lst_eb = d_eb._fstage["list"]
    exp_lc = vf_syn & torch.isfinite(nf_syn) & (nf_syn <= 1.25 * cbuf_eb[:, None])
    exp_n_off = (vf_syn & ~exp_lc).sum(dim=1, dtype=torch.int32)
    assert torch.equal(lst_eb["n_off"], exp_n_off)
    assert torch.equal(lst_eb["nidx"], exp_lc.sum(dim=1, dtype=torch.int32))
    # Atomic rollback of rule + handoff state when edge_lists fails mid-cutoff.
    prev_rule = d_eb._fstage.pop("rule")
    d_eb._fstage["cutoff"] = 0.33
    cbuf_eb.fill_(0.33)
    ho_eb.update(pass_id=7, buf_gen=11, acc_gen=11)
    monkeypatch.setattr(
        epolm_mod,
        "edge_lists",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(RuntimeError, match="boom"):
        d_eb._feature_cutoff(
            base, CLAMP, {"huber_delta": DELTA}, {"chunk_rows": 32},
            0.5, None, compact_gamma=1.25, pair_cutoff=pc_cfg,
        )  # fmt: skip
    assert "rule" not in d_eb._fstage
    assert d_eb._fstage["cutoff"] == pytest.approx(0.33)
    assert (ho_eb["pass_id"], ho_eb["buf_gen"], ho_eb["acc_gen"]) == (7, 11, 11)
    assert prev_rule > 0.0
    monkeypatch.undo()
    monkeypatch.setattr(epolm_mod, "_feature_images", lambda _e, _sz: fake_imgs)
    monkeypatch.setattr(
        epolm_mod,
        "dense_feature_maps",
        lambda *a, **kw: (maps_cache.clone(), hw_cache.clone()),
    )
    monkeypatch.setattr(epolm_mod.EPOLM, "_run_stage", _spy_run)

    # 1c. Early setup exception (invalid s_max) is NOT masked by AttributeError
    #     and restores previous _hold_intr cleanly.
    d_early = _make_dummy()
    d_early.__dict__.pop("_fstage", None)
    d_early._hold_intr = True
    with pytest.raises(ValueError):
        d_early._feature_stage(
            base,
            dict(epolm_mod.FEATURE_STAGE, s_max="not-a-float"),
            CLAMP,
            0,
            0,
            5,
            None,
            {"huber_delta": DELTA},
        )
    assert d_early._hold_intr is True
    assert d_early._fstage is None

    # 1d. Non-power-of-two channels=5 cleanly switches _triton_rows() -> False
    #     so _feature_stage falls back to Torch instead of KeyError('c').
    d_ch5 = _make_dummy()
    d_ch5.depth_mode = "pixel"
    d_ch5._triton_rows = epolm_mod.EPOLM._triton_rows.__get__(d_ch5, epolm_mod.EPOLM)
    maps5, hw5 = real_dfm(
        fake_imgs, channels=5, fit_images=2, fit_pixels=128, seed=0,
        device="cuda", pca_center=True, pca_whiten=0.75,
    )  # fmt: skip
    monkeypatch.setattr(
        epolm_mod, "dense_feature_maps", lambda *a, **kw: (maps5.clone(), hw5.clone())
    )
    d_ch5._fstage = {"maps": maps5}
    assert d_ch5._triton_rows() is False
    d_ch5._fstage = None
    monkeypatch.setattr(
        epolm_mod,
        "dense_feature_maps",
        lambda *a, **kw: (maps_cache.clone(), hw_cache.clone()),
    )

    # 2. Relocalization scalar & singleton scale_q=0.5 stays 1.0x and global.
    for sq in (0.5, (0.5,)):
        seen.clear()
        cfg_r = dict(w33_cfg, scale_q=sq)
        d._feature_stage(base, cfg_r, CLAMP, 0, 0, 5, None, {"huber_delta": DELTA})
        assert len(seen) == 1
        assert seen[0]["shape"] == (48, 64)
        assert seen[0]["uniform"]

    # 3. Deterministic VRAM fallback skips coarse_pass0 cleanly.
    seen.clear()
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(total_memory=1024),
    )
    d._feature_stage(
        base,
        dict(w33_cfg),
        CLAMP,
        0,
        0,
        5,
        None,
        {"huber_delta": DELTA},
    )
    assert [s["shape"] for s in seen] == [(48, 64), (48, 64), (48, 64)]
    monkeypatch.undo()

    # 4. Injected Pass-1 exception restores all EPOLM state; next solve succeeds.
    monkeypatch.setattr(epolm_mod, "_feature_images", lambda _e, _sz: fake_imgs)
    monkeypatch.setattr(
        epolm_mod,
        "dense_feature_maps",
        lambda *a, **kw: (maps_cache.clone(), hw_cache.clone()),
    )
    monkeypatch.setattr(epolm_mod.EPOLM, "_run_stage", _spy_run)
    orig_fc = epolm_mod.EPOLM._feature_cutoff
    calls = {"n": 0}

    def _boom_pass1(self_d, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("injected pass-1 cutoff failure")
        return orig_fc(self_d, *a, **kw)

    monkeypatch.setattr(epolm_mod.EPOLM, "_feature_cutoff", _boom_pass1)
    d2 = _make_dummy()
    orig_groups = d2._rows["groups"]
    with pytest.raises(RuntimeError, match="injected pass-1 cutoff failure"):
        d2._feature_stage(
            base,
            dict(w33_cfg),
            CLAMP,
            0,
            0,
            5,
            None,
            {"huber_delta": DELTA},
        )
    assert d2._fstage is None
    assert d2._hold_intr is False
    assert d2.lm_backend == "triton"
    assert d2._rows["groups"] is orig_groups
    assert d2._prior_on is False
    # Subsequent solve on the same instance succeeds cleanly.
    monkeypatch.setattr(epolm_mod.EPOLM, "_feature_cutoff", orig_fc)
    seen.clear()
    d2._feature_stage(
        base,
        dict(w33_cfg),
        CLAMP,
        0,
        0,
        5,
        None,
        {"huber_delta": DELTA},
    )
    assert len(seen) == 3
    assert seen[0]["shape"] == (24, 32) and seen[1]["shape"] == (48, 64)


def test_wave33_real_cuda_end_to_end_graph_handoff_and_ch5():
    """Real CUDA end-to-end ``_feature_stage`` (real ``_run_stage``, real CUDA
    ``ReplayGraph`` capture/replay, real FP16 handoff, real coarse->full level
    change, real ``pair_cutoff``, plus ``channels=5`` Torch fallback & legacy
    all-switches-off mode).
    """
    import numpy as np

    from epo.reloc.solve import _QueryEPOLM

    # Build a small 4-view textured scene on a fronto-parallel plane at z=3.0.
    H, W = 96, 128
    K = torch.tensor([[110.0, 0.0, W / 2.0], [0.0, 110.0, H / 2.0], [0.0, 0.0, 1.0]])
    xs = [-0.25, -0.08, 0.08, 0.25]
    entries = {}
    frames = []
    for i, cx_cam in enumerate(xs):
        u = torch.arange(W, dtype=torch.float32)[None, :].expand(H, W)
        v = torch.arange(H, dtype=torch.float32)[:, None].expand(H, W)
        Xw = (u - W / 2.0) / 110.0 * 3.0 + cx_cam
        Yw = (v - H / 2.0) / 110.0 * 3.0
        r = 0.5 + 0.45 * torch.sin(6.0 * Xw) * torch.cos(5.0 * Yw)
        g_ch = 0.5 + 0.45 * torch.cos(7.0 * Xw + 3.0 * Yw)
        b_ch = 0.5 + 0.45 * torch.sin(4.0 * Xw - 8.0 * Yw)
        chk = (((Xw * 3.0).floor() + (Yw * 3.0).floor()) % 2 == 0).float()
        rgb = torch.stack([r, g_ch, b_ch], dim=0).clamp(0.0, 1.0) * (0.5 + 0.5 * chk)
        frames.append(rgb.clone())
        t_pert = -cx_cam + (0.04 * ((-1) ** i) if i > 0 else 0.0)
        pose = torch.eye(4, dtype=torch.float32)
        pose[0, 3] = t_pert
        entries[f"im{i}.png"] = {
            "image": rgb,
            "depth": torch.full((H, W), 3.0, dtype=torch.float32),
            "confidence": torch.ones((H, W), dtype=torch.float32),
            "pose": pose[:3],
            "intrinsic": K.clone(),
            "scale": 1.0,
        }

    def _run_cfg(fcfg):
        epo = _QueryEPOLM.from_ff(
            entries,
            device="cuda",
            detector="canny",
            backend="triton",
            fuse_reduction=True,
            use_amp=True,
            verbose=False,
            log_granular_time=False,
            camera_model="SIMPLE_PINHOLE",
            single_camera_per_folder=True,
            warm_start_steps=0,
            canonical_frame=False,
            min_points=50,
            max_edges_points=512,
            f={"value": None, "optim": False},
            cx={"value": None, "optim": False},
            cy={"value": None, "optim": False},
        )
        epo.frames = [im.clone() for im in frames]
        epo(
            clamp_max=(3.0,),
            huber_delta=0.5,
            max_num_iterations=6,
            photometric=False,
            restart_last=0,
            fine_edges=None,
            anneal=0,
            feature_stage=fcfg,
        )
        return epo

    # 1. Explicit Wave 3.3 switches (real CUDA graphs + FP16 handoff + 0.5x->1.0x + A5a).
    epo_w33 = _run_cfg(
        {
            "max_iters": 6,
            "pca_center": True,
            "pca_whiten": 0.75,
            "coarse_pass0": 0.5,
            "pair_cutoff": True,
            "corners": None,
        }
    )
    info = epo_w33.last_stage_info
    assert info["feature_handoff"] == "fp16"
    assert len(info["probe_stats_by_pass"]) == 3
    assert info["probe_stats"]["N_accepted"] > 0
    assert info["probe_stats"]["N_handoff_hit"] > 0
    assert epo_w33._fstage is None
    assert np.isfinite(epo_w33.lm_params["q"].detach().cpu().numpy()).all()
    assert np.isfinite(epo_w33.lm_params["t"].detach().cpu().numpy()).all()
    del epo_w33

    # 1b. Current default FEATURE_STAGE (corners ON + scale_q=(0.75, 0.5, 0.5))
    #     runs end-to-end on real CUDA with build_rows() and restores cleanly.
    epo_def = _run_cfg({"max_iters": 6})
    assert epo_def._fstage is None
    assert epo_def.last_stage_info["probe_stats"]["N_accepted"] > 0
    assert epo_def.last_stage_info["feature_corners_swapped"] > 0.0
    assert np.isfinite(epo_def.lm_params["q"].detach().cpu().numpy()).all()
    assert np.isfinite(epo_def.lm_params["t"].detach().cpu().numpy()).all()
    del epo_def

    # 2. Non-power-of-two channels=5 falls back cleanly to Torch (no KeyError 'c').
    epo_ch5 = _run_cfg({"channels": 5, "max_iters": 2})
    assert epo_ch5._fstage is None
    assert epo_ch5.lm_backend == "triton"  # restored by finally
    assert np.isfinite(epo_ch5.lm_params["q"].detach().cpu().numpy()).all()
    del epo_ch5

    # 3. All Wave 3.3 switches disabled (legacy mode) runs cleanly end-to-end.
    epo_leg = _run_cfg(
        {
            "pca_center": False,
            "pca_whiten": 0.0,
            "coarse_pass0": None,
            "pair_cutoff": None,
            "max_iters": 3,
        }
    )
    assert epo_leg._fstage is None
    assert epo_leg.last_stage_info["probe_stats"]["N_accepted"] > 0
    del epo_leg
    torch.cuda.empty_cache()


@pytest.mark.parametrize("all_nan", [False, True])
def test_torch_feature_jacobian_masks_nonfinite_maps_and_gradients(all_nan):
    """Nonfinite feature-map pixels (both partial NaN contamination and an
    entirely nonfinite population, including non-power-of-two ``channels=5``)
    must never leak ``0 * NaN`` into Torch ``cost``, ``H``, ``g``, or landmarks.
    """
    base, geo, rows, num_pairs = _feature_problem(
        seed=3310 + int(all_nan), channels=5, half=False, cutoff=0.8
    )
    maps_bad = geo["feat"]["maps"].clone()
    if all_nan:
        maps_bad.fill_(float("nan"))
        cut = float("nan")
    else:
        maps_bad[0, 10:20, 10:20, :] = float("nan")
        maps_bad[1, 5, 5, 0] = float("inf")
        cut = 0.8
    geo_bad = {
        **geo,
        "feat": {**geo["feat"], "maps": maps_bad, "cutoff": cut},
    }
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    cost, H, g, land = lm_system(
        base,
        geo_bad,
        rows,
        n_c,
        num_pairs,
        clamp_max=CLAMP,
        huber_delta=DELTA,
        min_depth=MIN_DEPTH,
        need_jac=True,
        backend="torch",
    )
    assert torch.isfinite(cost).all()
    assert torch.isfinite(H).all()
    assert torch.isfinite(g).all()
    for k in ("h", "g", "V"):
        assert torch.isfinite(land[k]).all(), k
    if all_nan:
        assert float(cost) == 0.0
        assert H.abs().max().item() == 0.0 and g.abs().max().item() == 0.0
    else:
        assert float(cost) > 0.0 and H.abs().max().item() > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize("all_nan", [False, True])
def test_triton_feature_jacobian_masks_nonfinite_maps_and_gradients(all_nan):
    """Triton featuremetric cost, Jacobian, and norm kernels mask non-finite
    samples identically to Torch without poisoning ``cnt``, ``cost``, or ``H``.
    """
    base, geo, rows, num_pairs = _feature_problem(
        seed=3320 + int(all_nan), channels=8, half=True, cutoff=0.8
    )
    maps_bad = geo["feat"]["maps"].clone()
    if all_nan:
        maps_bad.fill_(float("nan"))
        cut = float("nan")
    else:
        maps_bad[0, 10:20, 10:20, :] = float("nan")
        maps_bad[1, 5, 5, 0] = float("inf")
        cut = 0.8
    geo_bad = {
        **geo,
        "feat": {**geo["feat"], "maps": maps_bad, "cutoff": cut},
    }
    N, C = base["q"].shape[0], base["alpha"].shape[0]
    n_c = 6 * N + 5 * C
    kw = dict(clamp_max=CLAMP, huber_delta=DELTA, min_depth=MIN_DEPTH, need_jac=True)
    c_ref, H_ref, g_ref, l_ref = lm_system(
        base, geo_bad, rows, n_c, num_pairs, backend="torch", **kw
    )
    c_tri, H_tri, g_tri, l_tri = lm_system(
        base, geo_bad, rows, n_c, num_pairs, backend="triton", **kw
    )
    for t in (c_tri, H_tri, g_tri, l_tri["h"], l_tri["g"], l_tri["V"]):
        assert torch.isfinite(t).all()
    if all_nan:
        assert float(c_tri) == 0.0
        assert H_tri.abs().max().item() == 0.0
        assert g_tri.abs().max().item() == 0.0
    else:
        assert torch.allclose(c_tri, c_ref, rtol=1e-4, atol=1e-5)
        assert torch.allclose(H_tri, H_ref, rtol=1e-3, atol=1e-4)
        assert torch.allclose(g_tri, g_ref, rtol=1e-3, atol=1e-4)


def test_compact_list_fallback_repeats(monkeypatch):
    """The per-source direct fallback adds several rows into the same ``V``
    entries; a compact list hands one edge to a different thread in each row.
    Without a barrier between rows, updates are lost at random."""
    from epo.lm_helpers.system import edge_lists, lm_feat_norms
    from epo.triton_dev.lm_helpers.system import blocks

    base, geo, rows, num_pairs = _feature_problem(seed=21, n_img=16)
    monkeypatch.setattr(
        blocks,
        "_adjoint_bad_rows",
        lambda H_tt, H_ss, t_ts, tol=5e-6: torch.ones(
            H_tt.shape[0], device=H_tt.device, dtype=torch.uint8
        ),
    )
    _, full = lm_feat_norms(base, geo, rows, min_depth=MIN_DEPTH, return_full=True)
    valid = torch.cat([v for _, v in full])
    g = torch.Generator().manual_seed(3)
    listed = valid & (torch.rand(valid.shape, generator=g).cuda() < 0.3)
    geo["feat"]["list"] = edge_lists(listed, valid, rows, csr_only=True)
    geo["feat"]["list_generation"] = 1
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    kw = {"clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH}
    runs = [
        lm_system(
            base, geo, rows, n_c, num_pairs, backend="triton", pose_only=True, **kw
        )[3]["V"].clone()
        for _ in range(8)
    ]
    assert runs[0].abs().max() > 0
    assert all(torch.equal(runs[0], v) for v in runs[1:])
