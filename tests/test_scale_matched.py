"""Unit tests for domain-agnostic scale-matched geometry:
1. Exact 2^-k target principal-point Jacobian parity (Torch vs FD, Triton vs Torch,
   including both lm_rows_blocks_triton and lm_rows_dt_tgt_triton).
2. Matched-scale feature maps (slot_map, shared PCA invariance, replicate-padded
   Catmull-Rom border safety, Torch vs Triton parity).
3. Safe pyramid level cap & generalized bidirectional scale-matched attachment.
"""

import pytest
import torch

from epo.epolm import EPOLM
from epo.lm_helpers.dense_features import (
    dense_feature_maps,
    fit_feature_projection,
    project_feature_images,
    sample_bicubic,
)
from epo.lm_helpers.rows import build_rows
from epo.lm_helpers.system import lm_feat_norms, lm_system

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _synthetic_problem(device, dtype=torch.float32, levels=(0, 1, 2)):
    g = torch.Generator(device="cpu").manual_seed(17)
    N, P, Hc, Wc = 4, 48, 64, 64
    angles = torch.tensor([0.0, 0.04, -0.05, 0.03], dtype=dtype)
    q = torch.stack(
        [
            torch.cos(0.5 * angles),
            torch.zeros_like(angles),
            torch.sin(0.5 * angles),
            torch.zeros_like(angles),
        ],
        dim=-1,
    ).to(device)
    t = torch.tensor(
        [[0.0, 0.0, 0.0], [0.15, -0.05, 0.1], [-0.12, 0.08, 0.05], [0.05, 0.1, -0.1]],
        dtype=dtype,
        device=device,
    )
    # Smooth quadratic distance fields for clean finite differences.
    ys = torch.linspace(-1.0, 1.0, Hc, dtype=dtype, device=device)
    xs = torch.linspace(-1.0, 1.0, Wc, dtype=dtype, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    n_slots = N + len(levels)
    dt = torch.empty((n_slots, 1, Hc, Wc), dtype=dtype, device=device)
    for s in range(n_slots):
        ox = 0.1 * ((s % 3) - 1)
        oy = 0.1 * ((s // 3) - 1)
        dt[s, 0] = 2.5 * ((xx - ox) ** 2 + (yy - oy) ** 2) + 0.3 * xx - 0.2 * yy + 0.5
    edges = torch.empty((N, P, 2), dtype=dtype, device=device)
    edges[..., 0] = (14.0 + 36.0 * torch.rand((N, P), generator=g)).to(device, dtype)
    edges[..., 1] = (14.0 + 36.0 * torch.rand((N, P), generator=g)).to(device, dtype)
    depth = (2.5 + 1.5 * torch.rand((N, P), generator=g)).to(device, dtype)
    pad = torch.ones((N, P), dtype=torch.bool, device=device)
    a = torch.zeros((N, P), dtype=dtype, device=device)
    k_params = torch.tensor(
        [[80.0, 31.5, 31.5], [160.0, 32.0, 31.0]], dtype=dtype, device=device
    )
    hw = torch.full((N, 2), Hc, dtype=torch.long, device=device)
    vg = torch.tensor(
        [[0, 1, 0, 1], [1, 2, 1, 0], [2, 3, 0, 1]], dtype=torch.long, device=device
    )
    rows = build_rows(
        vg,
        N,
        2,
        device,
        free_depth=torch.ones(N, dtype=torch.bool, device=device),
        ext=True,
    )
    M = rows["src"].shape[0]
    lvl = torch.tensor(
        [levels[i % len(levels)] for i in range(M)], dtype=torch.long, device=device
    )
    dt_idx = rows["tgt"].clone()
    hw_t = hw[rows["tgt"]].clone()
    for r in range(M):
        k = int(lvl[r].item())
        if k > 0:
            dt_idx[r] = N + (r % len(levels))
            hw_t[r] = torch.tensor([Hc >> k, Wc >> k], dtype=torch.long, device=device)
    rows.update(lvl=lvl, dt_idx=dt_idx, hw_t=hw_t)
    params = {
        "q": q,
        "t": t,
        "alpha": torch.zeros(2, dtype=dtype, device=device),
        "k1": torch.tensor([0.02, -0.015], dtype=dtype, device=device),
        "k2": torch.tensor([0.005, -0.004], dtype=dtype, device=device),
        "c": k_params[:, 1:].clone(),
        "a": a,
    }
    geo = {
        "edges": edges,
        "depth": depth,
        "pad": pad,
        "k_params": k_params,
        "hw": hw,
        "dt_fields": dt,
    }
    return params, geo, rows, n_slots


def test_level_row_target_pp_jacobian_matches_finite_difference():
    """Analytic target PP Jacobian on lvl=0,1,2 rows must match 2^-k finite diff."""
    params, geo, rows, _ = _synthetic_problem(
        "cpu", dtype=torch.float64, levels=(0, 1, 2)
    )
    eps = 1e-6
    _, _, g_an, _ = lm_system(
        params,
        geo,
        rows,
        n_params=6 * 4 + 2 * 5,
        num_pairs=float(rows["src"].shape[0]),
        clamp_max=50.0,
        huber_delta=50.0,
        backend="torch",
        landmarks=False,
    )
    # Camera intrinsics in layout order: [alpha(2), k1(2), k2(2), cx(2), cy(2)].
    base = 6 * 4
    for cam in range(2):
        for axis, slot in ((0, base + 2 * 3 + cam), (1, base + 2 * 4 + cam)):
            p_plus = {k: v.clone() for k, v in params.items()}
            p_minus = {k: v.clone() for k, v in params.items()}
            p_plus["c"][cam, axis] += eps
            p_minus["c"][cam, axis] -= eps
            c_plus = float(
                lm_system(
                    p_plus,
                    geo,
                    rows,
                    n_params=6 * 4 + 2 * 5,
                    num_pairs=float(rows["src"].shape[0]),
                    clamp_max=50.0,
                    huber_delta=50.0,
                    backend="torch",
                    need_jac=False,
                )[0]
            )
            c_minus = float(
                lm_system(
                    p_minus,
                    geo,
                    rows,
                    n_params=6 * 4 + 2 * 5,
                    num_pairs=float(rows["src"].shape[0]),
                    clamp_max=50.0,
                    huber_delta=50.0,
                    backend="torch",
                    need_jac=False,
                )[0]
            )
            # Cost is 0.5 * r^2 in quadratic Huber zone; gradient g = d(0.5 r^2)/dx.
            fd = (c_plus - c_minus) / (2.0 * eps)
            assert float(g_an[slot]) == pytest.approx(fd, rel=1e-4, abs=1e-5)


@CUDA
@pytest.mark.parametrize("path", ["blocks", "dt_tgt", "dt_fallback"])
def test_level_row_target_pp_triton_matches_torch(monkeypatch, path):
    """All Triton EXT kernels (blocks, DT target-major, and FP64 fallback) match Torch on lvl > 0."""
    params, geo, rows, _ = _synthetic_problem(
        "cuda", dtype=torch.float32, levels=(0, 1, 2)
    )
    if path == "dt_fallback":
        # Large outdoor translation triggers _adjoint_bad_rows -> _dt_direct_fallback_kernel.
        params["t"] = params["t"].clone()
        params["t"][:, 0] += 200.0
    n_params = 6 * 4 + 2 * 5
    npairs = float(rows["src"].shape[0])
    c_t, H_t, g_t, l_t = lm_system(
        params,
        geo,
        rows,
        n_params=n_params,
        num_pairs=npairs,
        clamp_max=50.0,
        huber_delta=50.0,
        backend="torch",
        landmarks=True,
    )
    V_t = l_t["V"].clone()
    if path == "blocks":
        # Exercise lm_rows_blocks_triton directly (non-dt_tgt path) via _group_triton.
        from epo.lm_helpers.system import (
            _assemble,
            _group_triton,
            _new_landmarks,
            _triton_cost,
            quat_to_rotmat,
            relative_pose,
            with_principal_point,
        )

        geo_pp = with_principal_point(params, geo)
        R = quat_to_rotmat(params["q"])
        t_vec = params["t"]
        rel = relative_pose(
            R[rows["src"]], t_vec[rows["src"]], R[rows["tgt"]], t_vec[rows["tgt"]]
        )
        rc = _triton_cost(params, geo_pp, rows, rel, None, 50.0, 50.0, 1e-3)
        land = _new_landmarks(
            rows, 4, 48, n_params, params["t"].device, torch.float32, overwrite=True
        )
        blocks = []
        for grp in rows["groups"]:
            blocks.append(
                _group_triton(
                    params, geo_pp, rows, grp, rel, land, rc, 50.0, 50.0, 1e-3
                )
            )
        H_k, g_k = _assemble(
            rows, blocks, True, (n_params, params["t"].device, torch.float32), npairs
        )
        land["h"].div_(npairs)
        land["g"].div_(npairs)
        c_k, l_k = rc["c"].sum() / npairs, land
    else:
        from epo.lm_helpers import system as lms
        from epo.triton_dev.lm_helpers.system import blocks as tblocks

        monkeypatch.setattr(lms, "_DT_TGT_MIN_TARGET_BYTES", 0)
        dt_calls = 0
        orig_dt = lms.lm_rows_dt_tgt_triton

        def spy_dt(*a, **k):
            nonlocal dt_calls
            dt_calls += 1
            return orig_dt(*a, **k)

        monkeypatch.setattr(lms, "lm_rows_dt_tgt_triton", spy_dt)
        bad_any = []
        orig_bad = tblocks._adjoint_bad_rows

        def spy_bad(*a, **k):
            out = orig_bad(*a, **k)
            bad_any.append(bool(out.any()))
            return out

        monkeypatch.setattr(tblocks, "_adjoint_bad_rows", spy_bad)
        c_k, H_k, g_k, l_k = lm_system(
            params,
            geo,
            rows,
            n_params=n_params,
            num_pairs=npairs,
            clamp_max=50.0,
            huber_delta=50.0,
            backend="triton",
            landmarks=True,
        )
        assert dt_calls == 1
        if path == "dt_fallback":
            assert any(bad_any)
        else:
            assert not any(bad_any)
    assert float(c_k) == pytest.approx(float(c_t), rel=1e-5, abs=1e-5)
    assert torch.allclose(g_k, g_t, rtol=1e-4, atol=1e-4)
    assert torch.allclose(H_k, H_t, rtol=1e-4, atol=1e-4)
    assert torch.allclose(l_k["h"], l_t["h"], rtol=1e-4, atol=1e-4)
    assert torch.allclose(l_k["g"], l_t["g"], rtol=1e-4, atol=1e-4)
    assert torch.allclose(l_k["V"], V_t, rtol=1e-4, atol=1e-4)


@CUDA
def test_matched_scale_feature_slot_map_triton_matches_torch():
    """Feature stage slot_map routes lvl > 0 rows to matched-scale maps in Torch & Triton."""
    params, geo, rows, n_slots = _synthetic_problem(
        "cuda", dtype=torch.float32, levels=(0, 1, 2)
    )
    N, P, Hc, Wc, C = 4, 48, 64, 64, 8
    g = torch.Generator(device="cuda").manual_seed(99)
    maps = torch.randn(
        (n_slots, Hc, Wc, C), generator=g, device="cuda", dtype=torch.float16
    )
    # Replicate-pad level slots beyond their physical pooled extent to verify border safety.
    for s in range(N, n_slots):
        h_s, w_s = 16, 16
        maps[s, :h_s, w_s:] = maps[s, :h_s, w_s - 1 : w_s]
        maps[s, h_s:, :] = maps[s, h_s - 1 : h_s, :]
    src_f = torch.nn.functional.normalize(
        torch.randn((N, P, C), generator=g, device="cuda", dtype=torch.float32), dim=-1
    )
    # Map slot N -> N, slot N+1 -> N+1, leave slot N+2 unmapped (-1) to verify mixed active/masked.
    slot_map = torch.tensor([0, 1, 2, 3, 4, 5, -1], device="cuda", dtype=torch.int32)
    scale = torch.ones((N, 2), device="cuda", dtype=torch.float32)
    geo["pad"] = torch.zeros_like(geo["pad"])
    geo["feat"] = {
        "maps": maps,
        "mask": torch.ones((N, P), dtype=torch.bool, device="cuda"),
        "src": src_f,
        "scale": scale,
        "cutoff": 1.2,
        "slot_map": slot_map,
    }
    n_params = 6 * 4 + 2 * 5
    npairs = float(rows["src"].shape[0])
    c_t, H_t, g_t, l_t = lm_system(
        params,
        geo,
        rows,
        n_params=n_params,
        num_pairs=npairs,
        clamp_max=10.0,
        huber_delta=1.0,
        backend="torch",
        landmarks=True,
    )
    V_t = l_t["V"].clone()
    c_k, H_k, g_k, l_k = lm_system(
        params,
        geo,
        rows,
        n_params=n_params,
        num_pairs=npairs,
        clamp_max=10.0,
        huber_delta=1.0,
        backend="triton",
        landmarks=True,
    )
    assert float(c_k) > 0.0
    assert float(c_k) == pytest.approx(float(c_t), rel=1e-4, abs=1e-4)
    assert torch.allclose(g_k, g_t, rtol=5e-4, atol=5e-4)
    assert torch.allclose(H_k, H_t, rtol=5e-4, atol=5e-4)
    assert torch.allclose(l_k["h"], l_t["h"], rtol=5e-4, atol=5e-4)
    assert torch.allclose(l_k["g"], l_t["g"], rtol=5e-4, atol=5e-4)
    assert torch.allclose(l_k["V"], V_t, rtol=5e-4, atol=5e-4)
    norms, _ = lm_feat_norms(params, geo, rows)
    assert norms.numel() > 0
    assert torch.isfinite(norms).all()


def test_replicate_pad_prevents_bicubic_border_gradient_spike():
    """Replicate-padded small level map avoids Catmull-Rom zero-pad gradient blowup."""
    Hc, Wc, C = 64, 64, 8
    h_real, w_real = 16, 16
    g = torch.Generator().manual_seed(7)
    base = torch.randn((1, Hc, Wc, C), generator=g, dtype=torch.float32) * 0.1 + 1.0
    zero_pad = torch.zeros_like(base)
    zero_pad[0, :h_real, :w_real] = base[0, :h_real, :w_real]
    rep_pad = zero_pad.clone()
    rep_pad[0, :h_real, w_real:] = rep_pad[0, :h_real, w_real - 1 : w_real]
    rep_pad[0, h_real:, :] = rep_pad[0, h_real - 1 : h_real, :]

    idx = torch.tensor([0])
    x = torch.tensor([[w_real - 0.6, w_real - 0.1]])
    y = torch.tensor([[h_real / 2.0, h_real / 2.0]])
    val_r, gx_r, gy_r = sample_bicubic(rep_pad, idx, x, y, grad=True)
    # Near border, replicate-padded map remains well-normed with bounded gradient.
    assert float(val_r.norm(dim=-1).min()) > 0.5
    assert float(gx_r.abs().max()) < 5.0
    assert float(gy_r.abs().max()) < 5.0


def test_shared_pca_projection_leaves_base_maps_identical():
    """Fitting PCA on original images and projecting extra pooled images keeps [:N] bit-identical."""
    g = torch.Generator().manual_seed(11)
    imgs = [torch.rand((3, 32, 32), generator=g) for _ in range(3)]
    maps_ref, hw_ref = dense_feature_maps(imgs, channels=8, device="cpu")
    maps_ret, hw_ret, (U_cast, proj_bias) = dense_feature_maps(
        imgs, channels=8, device="cpu", return_projection=True
    )
    assert torch.equal(maps_ref, maps_ret)
    assert torch.equal(hw_ref, hw_ret)
    pooled = [torch.nn.functional.avg_pool2d(imgs[0][None], 2)[0]]
    lvl_maps, lvl_hw = project_feature_images(
        pooled,
        U_cast,
        proj_bias=proj_bias,
        device="cpu",
        canvas_hw=(32, 32),
        replicate_pad=True,
    )
    assert lvl_maps.shape == (1, 32, 32, 8)
    assert lvl_hw.tolist() == [[16, 16]]
    assert torch.equal(lvl_maps[0, :16, 16:], lvl_maps[0, :16, 15:16].expand(16, 16, 8))
    assert torch.equal(lvl_maps[0, 16:, :], lvl_maps[0, 15:16, :].expand(16, 32, 8))
    U2, b2 = fit_feature_projection(imgs, channels=8, device="cpu")
    assert torch.equal(U_cast, U2)
    assert (proj_bias is None) == (b2 is None)


def test_safe_pyramid_level_caps_extreme_magnification():
    """_safe_pyramid_level never produces a level smaller than min_side."""
    assert EPOLM._safe_pyramid_level(416, 234, 4.0) == 2  # 234 // 4 = 58 >= 32
    assert (
        EPOLM._safe_pyramid_level(416, 234, 16.0) == 2
    )  # 234 // 8 = 29 < 32 -> capped at 2
    assert EPOLM._safe_pyramid_level(128, 64, 8.0) == 1  # 64 // 2 = 32 >= 32
    assert EPOLM._safe_pyramid_level(48, 48, 4.0) == 0  # 48 // 2 = 24 < 32 -> 0


def test_project_feature_images_validates_out_contract():
    """project_feature_images rejects mismatched out batch, channels, dtype, or canvas."""
    g = torch.Generator().manual_seed(13)
    imgs = [torch.rand((3, 32, 32), generator=g) for _ in range(2)]
    U_cast, proj_bias = fit_feature_projection(imgs, channels=8, device="cpu")
    with pytest.raises(ValueError, match="out batch"):
        project_feature_images(
            imgs,
            U_cast,
            proj_bias=proj_bias,
            device="cpu",
            out=torch.zeros(1, 32, 32, 8, dtype=torch.float16),
        )
    with pytest.raises(ValueError, match="out channels"):
        project_feature_images(
            imgs,
            U_cast,
            proj_bias=proj_bias,
            device="cpu",
            out=torch.zeros(2, 32, 32, 4, dtype=torch.float16),
        )
    with pytest.raises(ValueError, match="exceeds out canvas"):
        project_feature_images(
            imgs,
            U_cast,
            proj_bias=proj_bias,
            device="cpu",
            out=torch.zeros(2, 16, 32, 8, dtype=torch.float16),
        )
    if torch.cuda.is_available():
        U_gpu, b_gpu = fit_feature_projection(imgs, channels=8, device="cuda")
        out_gpu = torch.zeros(2, 32, 32, 8, dtype=torch.float16, device="cuda:0")
        maps_gpu, _ = project_feature_images(
            imgs, U_gpu, proj_bias=b_gpu, device="cuda", out=out_gpu
        )
        assert maps_gpu.data_ptr() == out_gpu.data_ptr()


def test_attached_rows_respect_max_pairs_dropped_images_and_repeated_forward():
    """Attached rows obey max_pairs cap, dropped_images, and repeated fine forward."""
    n = 192
    img = torch.rand(3, n, n)
    depth = torch.full((n, n), 3.0)
    entries = {}
    for i, f in enumerate((100.0, 100.0, 100.0, 300.0, 300.0, 300.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i
        entries[f"{i}/im.png"] = {
            "image": img,
            "depth": depth,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
            ),
        }
    lm = EPOLM.from_ff(
        entries,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    opts = dict(
        clamp_max=(10.0, 3.0),
        schedule="joint",
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=(),
    )
    lm(max_pairs=0, **opts)  # 0 means unlimited (must not drop ordinary pairs)
    assert lm.pairs_drawn > 0
    lm(max_pairs=1, **opts)
    assert len(lm._rows["src"]) <= 2
    lm(dropped_images=["5/im.png"], **opts)
    r = lm._rows
    idx5 = lm.image_id_map["5/im.png"]
    assert int(((r["src"] == idx5) | (r["tgt"] == idx5)).sum()) == 0
    # Second forward with fixed_images=[] and fine_edges enabled must not KeyError('row_tag').
    lm(
        fixed_images=[],
        clamp_max=(3.0,),
        schedule="joint",
        max_num_iterations=1,
        fine_edges={"low_threshold": 0.05, "high_threshold": 0.1},
        fine_size=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=(),
    )
    # Clamping level DTs at low resolution (48x48) must NOT permanently overwrite
    # requested levels in _mag["pairs"] when rebuilding at higher resolution (256x256).
    req_before = [k for _, _, k in lm._mag["pairs"]]
    assert max(req_before) >= 2
    for v in lm.images.values():
        v["image"] = torch.rand(3, 48, 48)
    lm._build_level_dts()
    assert all(k == 0 for k in lm._lvl_pair_k)
    assert [k for _, _, k in lm._mag["pairs"]] == req_before
    for v in lm.images.values():
        v["image"] = torch.rand(3, 256, 256)
    lm.dt_fields.params = torch.zeros(
        lm.num_images, 1, 256, 256, dtype=lm.dt_fields.params.dtype
    )
    lm._build_level_dts()
    assert lm._lvl_pair_k == req_before


def test_all_magnified_viewgraph_and_disabled_magnified_attach():
    """All-magnified scenes complete without compute_mre() IndexError, and
    magnified_attach=None leaves two-image components excluded as before."""
    n = 192
    img = torch.rand(3, n, n)
    depth = torch.full((n, n), 3.0)

    def _make_entries(fs):
        entries = {}
        for i, f in enumerate(fs):
            pose = torch.eye(4)
            pose[0, 3] = 0.005 * i
            entries[f"{i}/im.png"] = {
                "image": img,
                "depth": depth,
                "pose": pose,
                "intrinsic": torch.tensor(
                    [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
                ),
            }
        return entries

    # 1. Every pair exceeds 2x magnification -> ordinary viewgraph is empty;
    #    forward() must complete cleanly via matched-scale rows without crashing
    #    in compute_mre(), and _cam_scale must already be active on the first call.
    lm_all_mag = EPOLM.from_ff(
        _make_entries((900.0, 300.0, 100.0)),
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    assert lm_all_mag.len_viewgraph == 0
    lm_all_mag(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=(),
    )
    assert lm_all_mag._cam_scale is True
    assert lm_all_mag._img_lens is not None

    # 2. Standalone 2-image scene (< 3-image connected component) must NOT create
    #    magnified attach rows.
    lm_two = EPOLM.from_ff(
        _make_entries((100.0, 300.0)),
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    assert lm_two.len_viewgraph == 0
    assert lm_two._mag is None

    # 3. With magnified_attach=None, a 2-image high-mag component must stay dropped.
    lm_off = EPOLM.from_ff(
        _make_entries((100.0, 100.0, 100.0, 300.0, 300.0)),
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
        magnified_attach=None,
    )
    assert lm_off._mag is None
    assert ("3/im.png", "4/im.png") not in lm_off.viewgraph
    assert ("4/im.png", "3/im.png") not in lm_off.viewgraph

    # 4. Mixed components: valid (100, 100, 300) + disconnected (300, 100) pair.
    #    Neither construction nor default "last" retest may attach the isolated 2-image pair.
    mixed = {}
    for i, f in enumerate((100.0, 100.0, 300.0, 300.0, 100.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i + (50.0 if i >= 3 else 0.0)
        mixed[f"{i}/im.png"] = {
            "image": img,
            "depth": depth,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
            ),
        }
    lm_mix = EPOLM.from_ff(
        mixed,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    lm_mix(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
    )
    row_pairs = set(
        zip(lm_mix._rows["src"].tolist(), lm_mix._rows["tgt"].tolist(), strict=True)
    )
    assert (3, 4) not in row_pairs and (4, 3) not in row_pairs
    assert lm_mix.regate_info["last"].get("added_magnified", 0) == 0

    # 5. Ineligible (> 32x) links must not inflate component size in either
    #    construction or retesting: (12000, 300, 100) has 40x/120x links discarded,
    #    leaving only a 2-image (300, 100) pair that must stay dropped.
    lm_gt32 = EPOLM.from_ff(
        _make_entries((12000.0, 300.0, 100.0)),
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    assert lm_gt32.len_viewgraph == 0
    assert lm_gt32._mag is None

    mixed_gt32 = {}
    for i, f in enumerate((100.0, 100.0, 300.0, 12000.0, 300.0, 100.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i + (50.0 if i >= 3 else 0.0)
        mixed_gt32[f"{i}/im.png"] = {
            "image": img,
            "depth": depth,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
            ),
        }
    lm_mix32 = EPOLM.from_ff(
        mixed_gt32,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    lm_mix32(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
    )
    row_pairs32 = set(
        zip(lm_mix32._rows["src"].tolist(), lm_mix32._rows["tgt"].tolist(), strict=True)
    )
    assert (4, 5) not in row_pairs32 and (5, 4) not in row_pairs32
    assert lm_mix32.regate_info["last"].get("added_magnified", 0) == 0

    # 6. When _mag is None (e.g., (100,100,100) + disconnected (12000,300,100)),
    #    default "last" retest must keep magnification filtering on so 40x/120x
    #    links are never restored as ordinary rows.
    mixed_no_mag = {}
    for i, f in enumerate((100.0, 100.0, 100.0, 12000.0, 300.0, 100.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i + (50.0 if i >= 3 else 0.0)
        mixed_no_mag[f"{i}/im.png"] = {
            "image": img,
            "depth": depth,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
            ),
        }
    lm_nomag = EPOLM.from_ff(
        mixed_no_mag,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    assert lm_nomag._mag is None
    lm_nomag(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
    )
    assert lm_nomag.regate_info["last"].get("added", 0) == 0
    vg_nomag = {tuple(sorted(p)) for p in lm_nomag.viewgraph}
    assert ("3/im.png", "4/im.png") not in vg_nomag
    assert ("3/im.png", "5/im.png") not in vg_nomag
    assert ("4/im.png", "5/im.png") not in vg_nomag

    # 7. Newly verified 3-image chain during retest with one ordinary link and
    #    one eligible 3x magnified link must keep both links via joint connectivity.
    chain_entries = {}
    for i, f in enumerate((100.0, 100.0, 300.0, 100.0, 100.0, 300.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i + (50.0 if i >= 3 else 0.0)
        chain_entries[f"{i}/im.png"] = {
            "image": img,
            "depth": depth,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
            ),
        }
    lm_chain = EPOLM.from_ff(
        chain_entries,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    # Remove the second component from init so retesting must rediscover the
    # 3-image chain: (3, 4) ordinary + (4, 5) 3x magnified.
    lm_chain.viewgraph = [("0/im.png", "1/im.png")]
    lm_chain.len_viewgraph = 1
    lm_chain._mag["pairs"] = [p for p in lm_chain._mag["pairs"] if max(p[0], p[1]) < 3]
    lm_chain._mag["kept"] = [False] * len(lm_chain._mag["pairs"])
    lm_chain(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=(),
    )
    orig_counts = lm_chain._retest_counts

    def _fake_chain_counts(pairs, camera):
        found = [("3/im.png", "4/im.png"), ("4/im.png", "5/im.png")]
        return found, {p: lm_chain.min_points + 10 for p in found}

    lm_chain._retest_counts = _fake_chain_counts
    try:
        info_c = lm_chain.retest_pairs(
            lm_chain.lm_params,
            {"min_degree": 10, "promote": False},
            magnification=True,
        )
    finally:
        lm_chain._retest_counts = orig_counts
    assert info_c["added"] == 1
    assert info_c.get("added_magnified", 0) == 2
    assert ("3/im.png", "4/im.png") in lm_chain.viewgraph
    row_pairs_c = set(
        zip(lm_chain._rows["src"].tolist(), lm_chain._rows["tgt"].tolist(), strict=True)
    )
    assert (4, 5) in row_pairs_c and (5, 4) in row_pairs_c

    # 8. Reversed filename ordering (wide name < 12000-focal tele name) must NOT
    #    bypass the 32x cutoff at construction or "last" retest.
    rev_entries = {}
    for i, f in enumerate((100.0, 100.0, 100.0, 100.0, 300.0, 12000.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i + (50.0 if i >= 3 else 0.0)
        rev_entries[f"{i}/im.png"] = {
            "image": img,
            "depth": depth,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
            ),
        }
    lm_rev = EPOLM.from_ff(
        rev_entries,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    assert lm_rev._mag is None
    vg_rev0 = {tuple(sorted(p)) for p in lm_rev.viewgraph}
    assert ("3/im.png", "5/im.png") not in vg_rev0
    assert ("4/im.png", "5/im.png") not in vg_rev0
    lm_rev(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
    )
    vg_rev1 = {tuple(sorted(p)) for p in lm_rev.viewgraph}
    assert ("3/im.png", "5/im.png") not in vg_rev1
    assert ("4/im.png", "5/im.png") not in vg_rev1

    # 9. Even with viewgraph_max_magnification=64.0, a 40x link rejected at
    #    construction must stay excluded during "warm" retest.
    hi_entries = {}
    for i, f in enumerate((100.0, 100.0, 100.0, 4000.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i
        hi_entries[f"{i}/im.png"] = {
            "image": img,
            "depth": depth,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
            ),
        }
    lm_hi = EPOLM.from_ff(
        hi_entries,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=64.0,
    )
    assert all("3/im.png" not in p for p in lm_hi.viewgraph)
    lm_hi(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=("warm", "last"),
    )
    assert all("3/im.png" not in p for p in lm_hi.viewgraph)

    # 10. Default viewgraph_top_up must also enforce bidirectional + <= 32x
    #     magnification filtering (140x140 images, (100,100,100,4000) with
    #     min_points=750 so default top-up interval [400, 750) actually runs).
    n140 = 140
    img140 = torch.rand(3, n140, n140)
    dep140 = torch.full((n140, n140), 3.0)
    for max_mag in (2.0, 64.0):
        top_entries = {}
        for i, f in enumerate((100.0, 100.0, 100.0, 4000.0)):
            pose = torch.eye(4)
            pose[0, 3] = 0.005 * i
            top_entries[f"{i}/im.png"] = {
                "image": img140,
                "depth": dep140,
                "pose": pose,
                "intrinsic": torch.tensor(
                    [[f, 0.0, n140 / 2], [0.0, f, n140 / 2], [0.0, 0.0, 1.0]]
                ),
            }
        lm_top = EPOLM.from_ff(
            top_entries,
            device="cpu",
            min_points=750,
            max_edges_points=32,
            warm_start_steps=0,
            edge_gate=None,
            edge_boost=None,
            viewgraph_max_magnification=max_mag,
        )
        assert any(
            400 <= c < 750 and "3/im.png" in p
            for p, c in (lm_top.valid_points_per_pair or {}).items()
        )
        assert lm_top._top_up is None or all(
            "3/im.png" not in p for p, _ in lm_top._top_up
        )
        lm_top(
            clamp_max=(10.0, 3.0),
            schedule="depth_last",
            camera_depth_scale=True,
            multi_start=False,
            max_num_iterations=1,
            fine_edges=None,
            mutual_check=None,
            oriented=None,
            tangent=None,
            anneal=0,
            restart_last=0,
            top_up_at=("warm", "last"),
        )
        assert all("3/im.png" not in p for p in lm_top.viewgraph)

    # 11. Retesting must be able to create the very first magnified attachment
    #     pool when _mag starts as None and newly verified 3x links connect an
    #     image to an existing >= 3-image component.
    first_entries = {}
    for i, f in enumerate((100.0, 100.0, 100.0, 300.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i + (50.0 if i == 3 else 0.0)
        first_entries[f"{i}/im.png"] = {
            "image": img,
            "depth": depth,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
            ),
        }
    lm_first = EPOLM.from_ff(
        first_entries,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    assert lm_first._mag is None
    # Move image 3 into view so retesting discovers the 3x links to images 0..2.
    with torch.no_grad():
        lm_first.lm_params["t"][3, 0] = 0.015
    lm_first(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=("warm", "last"),
    )
    assert lm_first._mag is not None
    assert lm_first.regate_info["warm"].get("added_magnified", 0) >= 2
    row_pairs_f = set(
        zip(lm_first._rows["src"].tolist(), lm_first._rows["tgt"].tolist(), strict=True)
    )
    assert any(3 in p for p in row_pairs_f)

    # 12. Existing attachment pool must also accept newly verified 3x links
    #     during "warm" retesting (before _attached turns True).
    warm_entries = {}
    for i, f in enumerate((100.0, 100.0, 100.0, 300.0, 300.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i + (50.0 if i == 4 else 0.0)
        warm_entries[f"{i}/im.png"] = {
            "image": img,
            "depth": depth,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, n / 2], [0.0, f, n / 2], [0.0, 0.0, 1.0]]
            ),
        }
    lm_warm = EPOLM.from_ff(
        warm_entries,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    assert lm_warm._mag is not None
    with torch.no_grad():
        lm_warm.lm_params["t"][4, 0] = 0.020
    lm_warm(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=("warm",),
    )
    assert lm_warm.regate_info["warm"].get("added_magnified", 0) >= 2
    row_pairs_w = set(
        zip(lm_warm._rows["src"].tolist(), lm_warm._rows["tgt"].tolist(), strict=True)
    )
    assert any(4 in p for p in row_pairs_w)

    # 13. Fine-stage reload (60x160 -> 120x320) when coarse effective levels were
    #     all clamped to 0 (_lvl_dt is None) must still rebuild level DTs and
    #     update row target hw_t and lvl to the new resolution.
    img60 = torch.rand(3, 60, 160)
    dep60 = torch.full((60, 160), 3.0)
    img120 = torch.rand(3, 120, 320)
    dep120 = torch.full((120, 320), 3.0)
    fine_entries = {}
    for i, f in enumerate((100.0, 100.0, 100.0, 300.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i + (50.0 if i == 3 else 0.0)
        fine_entries[f"{i}/im.png"] = {
            "image": img60,
            "depth": dep60,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, 80.0], [0.0, f, 30.0], [0.0, 0.0, 1.0]]
            ),
        }
    lm_fine = EPOLM.from_ff(
        fine_entries,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    orig_meta = {
        n_: {k: v for k, v in d.items() if k not in ("image", "depth", "hw")}
        for n_, d in lm_fine.images.items()
    }
    lm_fine._fine_loader = lambda _epo, _size: {
        f"{i}/im.png": {
            **orig_meta[f"{i}/im.png"],
            "image": img120,
            "depth": dep120,
            "hw": (120, 320),
            "coords": (0, 0, 320, 120, 160, 60),
        }
        for i in range(4)
    }
    with torch.no_grad():
        lm_fine.lm_params["t"][3, 0] = 0.015
    lm_fine(
        clamp_max=(10.0, 3.0),
        schedule="depth_last",
        camera_depth_scale=True,
        multi_start=False,
        max_num_iterations=1,
        fine_edges={"low_threshold": 0.05, "high_threshold": 0.15},
        fine_size=320,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=("warm",),
    )
    assert lm_fine._lvl_dt is not None
    assert int(lm_fine._rows["lvl"].max().item()) >= 1
    assert int(lm_fine._rows["hw_t"].max().item()) == 320

    # 14. Pair normalization: num_pairs counts unique undirected pairs, not each
    #     magnified direction separately (3 all-magnified pairs -> num_pairs == 3.0).
    assert lm_all_mag.num_pairs == pytest.approx(3.0)
    # 1 ordinary pair + 2 bidirectional magnified pairs -> num_pairs == 3.0.
    lm_three = EPOLM.from_ff(
        _make_entries((100.0, 100.0, 300.0)),
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    lm_three(
        clamp_max=(3.0,),
        schedule="joint",
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=(),
    )
    assert lm_three.num_pairs == pytest.approx(3.0)

    # 15. Warm retest connectivity when dropped_mag is empty must still include
    #     existing _mag pairs before activation: a newly verified ordinary pair
    #     touching an existing magnified component must be accepted.
    lm_wconn = EPOLM.from_ff(
        _make_entries((100.0, 100.0, 300.0, 300.0)),
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    lm_wconn.viewgraph = [("0/im.png", "1/im.png")]
    lm_wconn.len_viewgraph = 1
    lm_wconn._mag["pairs"] = [p for p in lm_wconn._mag["pairs"] if max(p[0], p[1]) <= 2]
    lm_wconn._mag["kept"] = [False] * len(lm_wconn._mag["pairs"])
    orig_wc = lm_wconn._retest_counts

    def _fake_ord_counts(pairs, camera):
        found = [("2/im.png", "3/im.png")]
        return found, {p: lm_wconn.min_points + 10 for p in found}

    lm_wconn._retest_counts = _fake_ord_counts
    try:
        lm_wconn(
            clamp_max=(3.0,),
            schedule="joint",
            max_num_iterations=1,
            fine_edges=None,
            mutual_check=None,
            oriented=None,
            tangent=None,
            anneal=0,
            restart_last=0,
            top_up_at=("warm",),
        )
    finally:
        lm_wconn._retest_counts = orig_wc
    assert lm_wconn.regate_info["warm"]["added"] == 1
    assert ("2/im.png", "3/im.png") in lm_wconn.viewgraph

    # 16. Repeated-forward fine reload: coarse 60x160 (_lvl_dt=None via warm
    #     first-attach, _attached=True), then disabled-attach fine reload to
    #     120x320 must clear _attached so a third attached call rebuilds level
    #     DTs with lvl >= 1.
    fine_rep = {}
    for i, f in enumerate((100.0, 100.0, 100.0, 300.0)):
        pose = torch.eye(4)
        pose[0, 3] = 0.005 * i + (50.0 if i == 3 else 0.0)
        fine_rep[f"{i}/im.png"] = {
            "image": img60,
            "depth": dep60,
            "pose": pose,
            "intrinsic": torch.tensor(
                [[f, 0.0, 80.0], [0.0, f, 30.0], [0.0, 0.0, 1.0]]
            ),
        }
    lm_rep = EPOLM.from_ff(
        fine_rep,
        device="cpu",
        min_points=1,
        max_edges_points=32,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
        viewgraph_max_magnification=2.0,
    )
    rep_meta = {
        n_: {k: v for k, v in d.items() if k not in ("image", "depth", "hw")}
        for n_, d in lm_rep.images.items()
    }
    lm_rep._fine_loader = lambda _epo, _size: {
        f"{i}/im.png": {
            **rep_meta[f"{i}/im.png"],
            "image": img120,
            "depth": dep120,
            "hw": (120, 320),
            "coords": (0, 0, 320, 120, 160, 60),
        }
        for i in range(4)
    }
    # Call 1: warm retest creates first attachment pool at 60x160 -> all k_eff=0,
    # _lvl_dt=None, _attached=True.
    with torch.no_grad():
        lm_rep.lm_params["t"][3, 0] = 0.015
    lm_rep(
        clamp_max=(3.0,),
        schedule="joint",
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=("warm",),
    )
    assert lm_rep._attached is True and getattr(lm_rep, "_lvl_dt", None) is None
    # Call 2: attach disabled (fixed_images=[]) + fine reload to 120x320 -> must clear _attached.
    lm_rep(
        clamp_max=(3.0,),
        depth="pixel",
        fixed_images=[],
        schedule="joint",
        max_num_iterations=1,
        fine_edges={"low_threshold": 0.05, "high_threshold": 0.15},
        fine_size=320,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=(),
    )
    assert lm_rep._attached is False
    # Call 3: re-enable attach at 120x320 -> must rebuild level DTs with lvl >= 1.
    lm_rep(
        clamp_max=(3.0,),
        depth="pixel",
        schedule="joint",
        max_num_iterations=1,
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        anneal=0,
        restart_last=0,
        top_up_at=(),
    )
    assert lm_rep._lvl_dt is not None
    assert int(lm_rep._rows["lvl"].max().item()) >= 1

    # 17. Capped all-magnified sampling: set_pairs(max_pairs=k) must sample
    #     undirected attachment pairs together (retaining both directions) and
    #     never exceed max_pairs unique undirected pairs.
    for cap in (1, 2):
        lm_all_mag.set_pairs(cap)
        assert lm_all_mag.num_pairs == pytest.approx(float(cap))
        assert lm_all_mag.pairs_drawn == cap
        assert lm_all_mag._drawn_pairs.shape == (cap, 2)
        rp = list(
            zip(
                lm_all_mag._rows["src"].tolist(),
                lm_all_mag._rows["tgt"].tolist(),
                strict=True,
            )
        )
        assert len(rp) == 2 * cap
        assert all((b, a) in rp for a, b in rp)
        drawn_set = {
            (a, b) if a < b else (b, a) for a, b in lm_all_mag._drawn_pairs.tolist()
        }
        assert drawn_set == {(a, b) if a < b else (b, a) for a, b in rp}
    lm_all_mag.set_pairs(None)
    assert lm_all_mag.pairs_drawn == 3
    assert lm_all_mag._drawn_pairs.shape == (3, 2)
