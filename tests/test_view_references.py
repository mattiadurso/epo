"""CPU and GPU-marked tests for view-redrawn references and coarse-to-fine levels."""

from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch

_SRC = os.path.join(os.path.dirname(__file__), "..", "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.append(_SRC)

from epo.epolm import (  # noqa: E402
    _RTOL,
    EPOLM,
    FEATURE_STAGE,
    SolverConfig,
    _feature_pyramid,
    _parse_feature_levels,
)
from epo.lm_helpers import dense_features as df  # noqa: E402
from epo.lm_helpers import view_references as vr  # noqa: E402
from epo.lm_helpers.residuals import _reproject_from, relative_pose  # noqa: E402
from epo.lm_helpers.rotations import quat_to_rotmat, rotmat_to_quat  # noqa: E402
from epo.lm_helpers.rows import build_rows  # noqa: E402
from epo.lm_helpers.system import (  # noqa: E402
    _image_sources,
    edge_lists,
    lm_feat_norms,
    lm_system,
    precompute_source_rays,
    row_cameras,
    with_principal_point,
)

W, H, FOCAL, MAP_SCALE, N_PTS = 128, 96, 150.0, 2, 200
CPU = torch.device("cpu")
_RUN_CFG = SolverConfig(
    clamp_max=(3.0,),
    max_num_iterations=1,
    warm_start=False,
    fine_edges=None,
    anneal=0,
    restart_last=0,
    oriented=None,
    tangent=None,
    photometric=False,
    depth_field=None,
    mutual_check=None,
)


def _turn(axis, deg):
    """Elementary 3 x 3 rotation matrix about ``axis`` by ``deg`` degrees."""
    v = torch.zeros(3, 3)
    a, b = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[axis]
    rad = math.radians(deg)
    v[b, a], v[a, b] = rad, -rad
    return torch.linalg.matrix_exp(v)


def _camera(rot, distance):
    """Camera ``(R, t)`` whose optical axis passes through ``(0, 0, 3)``."""
    return rot, torch.tensor([0.0, 0.0, distance]) - rot @ torch.tensor([0.0, 0.0, 3.0])


CAMERAS = {
    "source": _camera(torch.eye(3), 3.0),
    "same view": _camera(torch.eye(3), 3.0),
    "rolled": _camera(_turn("z", 90), 3.0),
    "from the side": _camera(_turn("y", 40), 3.0),
    "closer, turned": _camera(_turn("z", 30) @ _turn("y", 20), 2.2),
}


def _render_plane(rot, t_vec, w, h, f_px, cx=None, cy=None, tilt_deg=25.0):
    """Render ``(3, h, w)`` RGB texture and ``(h, w)`` depth of a slanted plane."""
    gen = torch.Generator().manual_seed(0)
    freq = 28.0 * torch.randn(3, 40, 2, generator=gen)
    phase = 6.3 * torch.rand(3, 40, 1, 1, generator=gen)
    axes = _turn("x", tilt_deg)
    cx_p = w / 2.0 if cx is None else cx
    cy_p = h / 2.0 if cy is None else cy
    v, u = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    ray = torch.stack([(u - cx_p) / f_px, (v - cy_p) / f_px, torch.ones(h, w)], -1)
    ray = ray @ rot
    at = torch.tensor([0.0, 0.0, 3.0])
    depth = ((at + rot.T @ t_vec) @ axes[:, 2]) / (ray @ axes[:, 2])
    x = (ray * depth[..., None] - rot.T @ t_vec - at) @ axes[:, :2]
    wave = torch.sin(torch.einsum("cki,hwi->ckhw", freq, x) + phase)
    return (0.5 + 0.06 * wave.sum(1)).clamp(0.0, 1.0), depth


def _install_stub_net(monkeypatch):
    """Install a deterministic two-layer Conv2d feature trunk on CPU."""
    gen = torch.Generator().manual_seed(0)
    c1 = torch.nn.Conv2d(3, 64, 3, padding=1)
    c2 = torch.nn.Conv2d(64, 64, 3, padding=1)
    for layer in (c1, c2):
        layer.weight.data.normal_(0.0, 0.2, generator=gen)
        layer.bias.data.normal_(0.0, 0.05, generator=gen)
    net = torch.nn.Sequential(c1, torch.nn.ReLU(), c2, torch.nn.ReLU())
    net.requires_grad_(False)
    monkeypatch.setitem(df._MODELS, CPU, net)
    return net


def _make_scene(monkeypatch, pp_offset=(0.0, 0.0), extra_cams=None):
    """Build synthetic slanted-plane solver namespace and rendered images."""
    _install_stub_net(monkeypatch)
    cams = list(CAMERAS.values()) + list(extra_cams or ())
    n_img = len(cams)
    cx_col, cy_col = W / 2.0 + pp_offset[0], H / 2.0 + pp_offset[1]
    images = [
        _render_plane(
            *c,
            W * MAP_SCALE,
            H * MAP_SCALE,
            FOCAL * MAP_SCALE,
            cx_col * MAP_SCALE,
            cy_col * MAP_SCALE,
        )[0]
        for c in cams
    ]
    depths = [_render_plane(*c, W, H, FOCAL, cx_col, cy_col)[1] for c in cams]
    gen = torch.Generator().manual_seed(1)
    xy = torch.stack(
        [torch.randint(20, d - 20, (n_img, N_PTS), generator=gen) for d in (W, H)], -1
    ).float()
    depth = torch.stack(
        [d[p[:, 1].long(), p[:, 0].long()] for d, p in zip(depths, xy, strict=True)]
    )
    hw = torch.tensor([[H, W]] * n_img)
    k = torch.tensor([[FOCAL, (W - 1) / 2.0, (H - 1) / 2.0]])
    pad = torch.ones(n_img, N_PTS, dtype=torch.bool)
    pad[:, :10] = False
    geo = {
        "k_params": k,
        "aspect": torch.ones(1),
        "edges": xy,
        "depth": depth,
        "hw": hw.float(),
        "pad": pad,
    }
    zero = torch.zeros(n_img - 1, dtype=torch.long)
    rows = {
        "src": zero,
        "tgt": torch.arange(1, n_img),
        "cam_s": zero,
        "cam_t": zero,
        "starts": [0] + [n_img - 1] * n_img,
    }
    cam_ids = torch.stack([torch.arange(n_img), torch.zeros(n_img).long()], 1)
    epo = SimpleNamespace(
        _rows=rows,
        _geo=lambda: dict(geo),
        sampled_depth=SimpleNamespace(min_depth=1e-3),
        images_hw=SimpleNamespace(params=hw),
        intrinsics=SimpleNamespace(k_params=k),
        images_cams_ids=cam_ids,
        image_id_map={str(i): i for i in range(n_img)},
        images={str(i): {"depth": d} for i, d in enumerate(depths)},
    )
    rot, t_vec = torch.stack([c[0] for c in cams]), torch.stack([c[1] for c in cams])
    params = {
        "q": rotmat_to_quat(rot),
        "t": t_vec,
        "a": torch.zeros(n_img, N_PTS),
        "alpha": torch.zeros(1),
        "c": torch.tensor([[cx_col - 0.5, cy_col - 0.5]]),
    }
    return epo, params, images


def _sample_plain(maps, xy):
    """Sample unit dense features at working pixels ``xy``."""
    return df.normalized(
        df.sample_bicubic(
            maps,
            torch.arange(maps.shape[0]),
            (xy[..., 0] + 0.5) * MAP_SCALE - 0.5,
            (xy[..., 1] + 0.5) * MAP_SCALE - 0.5,
            grad=False,
        )
    )


def _target_errors(maps, geo, params, plain, out, r_idx, name, c_xy):
    """Return ``(n_seen, own_err, redrawn_err)`` on target camera ``name``."""
    f_px = geo["k_params"][0, 0]
    ray = torch.cat([(geo["edges"][0] - c_xy) / f_px, torch.ones(N_PTS, 1)], 1)
    world = ray * geo["depth"][0][:, None] - params["t"][0]
    rot, t_vec = CAMERAS[name]
    x = world @ rot.T + t_vec
    uv = x[:, :2] / x[:, 2:] * f_px + c_xy
    seen = ((uv > 4.0) & (uv < torch.tensor([W - 5.0, H - 5.0]))).all(1)
    seen[:10] = False
    true = df.normalized(
        df.sample_bicubic(
            maps,
            torch.tensor([r_idx]),
            (uv[:, 0:1].T + 0.5) * MAP_SCALE - 0.5,
            (uv[:, 1:2].T + 0.5) * MAP_SCALE - 0.5,
            grad=False,
        )[0]
    )
    own = float((plain[0] - true).norm(dim=1)[seen].median())
    redrawn = float((out[r_idx - 1] - true).norm(dim=1)[seen].median())
    return int(seen.sum()), own, redrawn


@pytest.mark.parametrize("pp_offset", [(0.0, 0.0), (22.0, -16.0)])
def test_redrawn_reference_matches_target_feature_map(monkeypatch, pp_offset):
    """Slanted plane matches target dense features, including shifted ``c``."""
    epo, params, images = _make_scene(monkeypatch, pp_offset=pp_offset)
    maps, _, proj = df.dense_feature_maps(
        images, channels=8, device=CPU, return_projection=True
    )
    geo, n_img = epo._geo(), len(images)
    plain = _sample_plain(maps, geo["edges"])
    scale = torch.full((n_img, 2), float(MAP_SCALE))
    out = vr.redrawn_references(epo, params, plain, images, scale, proj)
    assert torch.equal(out[0], plain[0])
    assert torch.equal(out[:, :10], plain[0, :10].expand(n_img - 1, -1, -1))
    if pp_offset != (0.0, 0.0):
        out_ctr = vr.redrawn_references(
            epo,
            dict(params, c=geo["k_params"][:, 1:3].clone()),
            plain,
            images,
            scale,
            proj,
        )
        assert float((out[2] - out_ctr[2]).abs().max()) > 1e-2
    c_xy = params["c"][0] if pp_offset != (0.0, 0.0) else geo["k_params"][0, 1:3]
    for r_idx, name in list(enumerate(CAMERAS))[2:]:
        n_seen, own_err, redrawn_err = _target_errors(
            maps, geo, params, plain, out, r_idx, name, c_xy
        )
        assert n_seen > 50, name
        assert redrawn_err < 0.05, (name, redrawn_err)
        assert redrawn_err < 0.25 * own_err, (name, own_err, redrawn_err)


def test_analytic_warp_matches_finite_difference_with_distortion(monkeypatch):
    """Closed-form Jacobian in ``_row_warps`` matches 3-call reprojection."""
    epo, params, _ = _make_scene(monkeypatch, pp_offset=(10.0, -8.0))
    params.update(
        alpha=torch.tensor([0.12]),
        k1=torch.tensor([0.08]),
        k2=torch.tensor([-0.03]),
    )
    geo0 = epo._geo()
    geo0["aspect"] = torch.tensor([1.08])
    epo._geo = lambda: dict(geo0)
    geo = with_principal_point(params, epo._geo())
    rows = epo._rows
    src_pts = vr._moved_sources(epo, params, geo)
    sc = torch.tensor([[2.0, 2.2]] * len(CAMERAS))
    rot = quat_to_rotmat(params["q"])
    src, tgt = rows["src"], rows["tgt"]
    r_all, t_all = relative_pose(rot[src], params["t"][src], rot[tgt], params["t"][tgt])
    cam = row_cameras(params, geo, rows)
    ctx = (r_all, t_all, cam["k_t"], cam["c_t"], geo["hw"][tgt], sc, tgt)
    inv_ana, ok_ana = vr._row_warps(ctx, src_pts, 0, slice(0, len(src)))

    # Reference central finite difference (h = 0.5 px) via _reproject_from.
    zmin = float(epo.sampled_depth.min_depth)
    xy, slope = geo["edges"], vr.surface_slopes(epo, params, geo["edges"], geo)
    h_step, cols = 0.5, []
    for axis in ((1.0, 0.0), (0.0, 1.0)):
        pair = []
        for sgn in (h_step, -h_step):
            d = xy.new_tensor(axis) * sgn
            g = dict(geo, depth=geo["depth"] * torch.exp((slope * d).sum(-1)))
            s_i = _image_sources(params, g, rows, zmin, xy=xy + d)
            s_r = {k: v[src] for k, v in s_i.items()}
            c = cam["c_t"]
            out = _reproject_from(
                s_r, r_all, t_all, cam["k_t"], c[:, 0], c[:, 1], c[:, 2], c[:, 3]
            )
            pair.append(torch.stack([out["u"], out["v"]], -1) * sc[tgt][:, None, :])
        cols.append((pair[0] - pair[1]) / (2.0 * h_step))
    a_fd = torch.stack(cols, -1) / sc[0]
    det = a_fd[..., 0, 0] * a_fd[..., 1, 1] - a_fd[..., 0, 1] * a_fd[..., 1, 0]
    safe = torch.where(det > 1e-6, det, 1.0)
    inv_fd = (
        torch.stack(
            [a_fd[..., 1, 1], -a_fd[..., 0, 1], -a_fd[..., 1, 0], a_fd[..., 0, 0]], -1
        ).unflatten(-1, (2, 2))
        / safe[..., None, None]
    )
    assert int(ok_ana.sum()) > 400
    assert float((inv_ana[ok_ana] - inv_fd[ok_ana]).abs().max()) < 1e-3


def test_unusable_patch_and_min_change_keep_plain(monkeypatch):
    """Unusable warps and high ``min_change`` keep ``plain`` unchanged."""
    extra = [
        _camera(torch.eye(3), 0.7),
        _camera(_turn("y", 110), 3.0),
        (_turn("y", 110), torch.zeros(3)),
    ]
    epo, params, images = _make_scene(monkeypatch, extra_cams=extra)
    maps, _, proj = df.dense_feature_maps(
        images, channels=8, device=CPU, return_projection=True
    )
    n_img = len(images)
    plain = _sample_plain(maps, epo._geo()["edges"])
    sc = torch.full((n_img, 2), float(MAP_SCALE))
    out_01 = vr.redrawn_references(epo, params, plain, images, sc, proj, min_change=0.1)
    # Close-up (>2.5x), back-facing (det<0), and looking away all keep plain.
    assert torch.equal(out_01[4, 10:], plain[0, 10:])
    assert torch.equal(out_01[5, 10:], plain[0, 10:])
    assert torch.equal(out_01[6, 10:], plain[0, 10:])

    out_05 = vr.redrawn_references(epo, params, plain, images, sc, proj, min_change=0.5)
    out_hi = vr.redrawn_references(
        epo, params, plain, images, sc, proj, min_change=100.0
    )
    changed_01 = int((out_01[:4] != plain[0]).any(-1).sum())
    changed_05 = int((out_05[:4] != plain[0]).any(-1).sum())
    assert changed_01 >= changed_05 > 0
    assert torch.equal(out_hi, plain[epo._rows["src"]])


def _eval_slope(depth_map, xy, f0, alpha_val):
    """Evaluate ``surface_slopes`` on one synthetic depth map."""
    h, w = depth_map.shape
    k = torch.tensor([[f0, (w - 1) / 2.0, (h - 1) / 2.0]])
    geo = {"k_params": k, "aspect": torch.ones(1), "edges": xy}
    epo = SimpleNamespace(
        _geo=lambda: dict(geo),
        image_id_map={"0": 0},
        images={"0": {"depth": depth_map}},
        images_hw=SimpleNamespace(params=torch.tensor([[h, w]])),
        images_cams_ids=torch.tensor([[0, 0]]),
        sampled_depth=SimpleNamespace(min_depth=1e-3),
    )
    return vr.surface_slopes(
        epo, {"alpha": torch.tensor([alpha_val]), "c": k[:, 1:3].clone()}, xy, geo
    )


def test_surface_slopes_alpha():
    """``surface_slopes`` respects ``1 + alpha``."""
    h, w, f0 = 256, 256, 400.0
    x_grid = torch.arange(w, dtype=torch.float32)
    steep = (2.0 * torch.exp((4.5 / f0) * (x_grid - w / 2.0))).expand(h, w).clone()
    xs = torch.linspace(40.0, 210.0, 24)
    xy = torch.stack([xs, torch.full_like(xs, 128.0)], dim=-1)[None]
    s0 = float(_eval_slope(steep, xy, f0, 0.0)[0, :, 0].median())
    s1 = float(_eval_slope(steep, xy, f0, 1.0)[0, :, 0].median())
    assert abs(s0 - vr.MAX_SLANT / f0) < 1e-6
    assert abs(s1 - vr.MAX_SLANT / (2.0 * f0)) < 1e-6


def _make_torch_system_problem(device=CPU, n_img=3, p_pts=32, c_ch=8, sz=32):
    """Synthetic multi-view featuremetric system on ``device``."""
    gen = torch.Generator().manual_seed(11)
    vg = torch.tensor([[0, 1, 0, 0], [1, 2, 0, 0], [0, 2, 0, 0]], dtype=torch.long)
    rows = build_rows(vg.to(device), n_img, 1, device, ext=False)
    rots = torch.stack([torch.eye(3), _turn("y", 6), _turn("z", 8)]).to(device)
    params = {
        "q": rotmat_to_quat(rots),
        "t": torch.tensor(
            [[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.0, 0.15, 0.0]], device=device
        ),
        "alpha": torch.zeros(1, device=device),
        "c": torch.tensor([[sz / 2 - 0.5, sz / 2 - 0.5]], device=device),
        "a": torch.zeros(n_img, p_pts, device=device),
    }
    edges = (torch.rand(n_img, p_pts, 2, generator=gen) * (sz - 12) + 6.0).to(device)
    pad = torch.ones(n_img, p_pts, dtype=torch.bool, device=device)
    maps = torch.randn(n_img, sz, sz, c_ch, generator=gen).to(device)
    maps = maps.cumsum(1).cumsum(2) / sz
    plain = df.normalized(torch.randn(n_img, p_pts, c_ch, generator=gen).to(device))
    geo = {
        "k_params": torch.tensor([[40.0, sz / 2 - 0.5, sz / 2 - 0.5]], device=device),
        "aspect": torch.ones(1, device=device),
        "edges": edges,
        "depth": torch.full((n_img, p_pts), 3.0, device=device),
        "pad": torch.zeros_like(pad),
        "hw": torch.tensor([[sz, sz]] * n_img, dtype=torch.float32, device=device),
        "dt_fields": torch.zeros(n_img, 1, sz, sz, device=device),
    }
    return params, geo, rows, pad, maps, plain


def test_row_src_matches_torch_cpu():
    """``row_src=True`` on torch backend matches ``row_src=False`` bit for bit."""
    params, geo, rows, pad, maps, plain = _make_torch_system_problem(p_pts=24, c_ch=4)
    feat_img = {
        "maps": maps,
        "mask": pad,
        "src": plain,
        "scale": torch.ones(3, 2),
        "cutoff": 0.5,
    }
    feat_row = dict(feat_img, src=plain[rows["src"]].clone(), row_src=True)
    n_p = 6 * 3 + 5
    r1 = lm_system(
        params, dict(geo, feat=feat_img), rows, n_p, 3, chunk_rows=2, backend="torch"
    )
    r2 = lm_system(
        params, dict(geo, feat=feat_row), rows, n_p, 3, chunk_rows=2, backend="torch"
    )
    assert torch.equal(r1[0], r2[0])
    assert torch.equal(r1[1], r2[1]) and torch.equal(r1[2], r2[2])
    assert torch.equal(r1[3]["h"], r2[3]["h"]) and torch.equal(r1[3]["g"], r2[3]["g"])
    assert torch.equal(r1[3]["V"], r2[3]["V"])


def _assert_triton_close(ref, out, n_pose, pose_only, tol=1e-4):
    """Compare Triton and torch ``lm_system`` outputs (respecting ``pose_only``)."""
    c0, h0, g0, l0 = ref
    c1, h1, g1, l1 = out
    assert abs(float(c1 - c0)) < tol * max(abs(float(c0)), 1e-6)
    sl = slice(0, n_pose) if pose_only else slice(None)
    assert (h1[sl, sl] - h0[sl, sl]).abs().max() < tol * h0[sl, sl].abs().max()
    assert (g1[sl] - g0[sl]).abs().max() < tol * g0[sl].abs().max()
    for k in ("h", "g"):
        assert (l1[k] - l0[k]).abs().max() < tol * l0[k].abs().max()
    if pose_only:
        assert float(h1[n_pose:, :].abs().max()) == 0.0
        assert float(g1[n_pose:].abs().max()) == 0.0
        pose = l1["gidx"] < n_pose
        intr = (l1["gidx"] >= n_pose) & (l1["gidx"] < h0.shape[0])
        assert float(l1["V"][intr].abs().max()) == 0.0
        v0, v1 = l0["V"][pose], l1["V"][pose]
        assert (v1 - v0).abs().max() < tol * v0.abs().max()
    else:
        assert (l1["V"] - l0["V"]).abs().max() < tol * l0["V"].abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need a GPU")
@pytest.mark.parametrize(
    "mode",
    ["dense", "list", "pose_only", "pose_only_csr", "pose_only_fb", "pose_only_csr_fb"],
)
def test_triton_row_src_matches_torch_gpu(monkeypatch, mode):
    """GPU Triton ``ROW_SRC=True`` matches torch across modes and fallbacks."""
    from test_visible_edges import _all_bad

    from epo.triton_dev.lm_helpers.system import blocks as tblocks

    base_mode = mode[:-3] if mode.endswith("_fb") else mode
    if mode.endswith("_fb"):
        monkeypatch.setattr(tblocks, "_adjoint_bad_rows", _all_bad)
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        dev = torch.device("cuda")
        params, geo, rows, pad, maps, _ = _make_torch_system_problem(
            device=dev, n_img=3, p_pts=128, c_ch=8, sz=64
        )
        m_rows, n_pose, n_p = rows["src"].shape[0], 18, 23
        gen = torch.Generator().manual_seed(99)
        row_ref = df.normalized(
            torch.randn(m_rows, 128, 8, generator=gen).to(dev)
        ).half()
        feat = {
            "maps": maps.half(),
            "mask": pad,
            "src": row_ref,
            "scale": torch.ones(3, 2, device=dev),
            "cutoff": 1.2,
            "row_src": True,
        }
        pose_only = base_mode in ("pose_only", "pose_only_csr")
        if pose_only:
            rx, ry, rv = precompute_source_rays(
                params, geo, torch.zeros(3, dtype=torch.long, device=dev), mask=pad
            )
            feat.update(ray_x=rx, ray_y=ry, ray_valid=rv)
        if base_mode in ("list", "pose_only_csr"):
            listed = torch.zeros(m_rows, 128, dtype=torch.bool, device=dev)
            listed[:, :96] = True
            feat["list"] = edge_lists(
                listed, pad[rows["src"]], rows, csr_only=(base_mode == "pose_only_csr")
            )
        g_feat = dict(geo, feat=feat)
        ref = lm_system(params, g_feat, rows, n_p, 3, backend="torch")
        out = lm_system(
            params, g_feat, rows, n_p, 3, pose_only=pose_only, backend="triton"
        )
        _assert_triton_close(ref, out, n_pose, pose_only)
        if base_mode != "pose_only_csr":
            norms_t, _ = lm_feat_norms(params, g_feat, rows)
            rec = []
            lm_system(
                params,
                dict(geo, feat=dict(feat, record=rec)),
                rows,
                n_p,
                3,
                need_jac=False,
                backend="torch",
            )
            assert (norms_t - torch.cat(rec)).abs().max() < 1e-4
    finally:
        torch.set_float32_matmul_precision(prev)


class _MemoryFeatureEPOLM(EPOLM):
    """In-memory EPOLM subclass that hands its frames to the feature stage."""

    frames = None

    def _feature_stage(self, params, cfg, *args):
        """Inject in-memory frames before running ``EPOLM._feature_stage``."""
        self._fprefetch = SimpleNamespace(result=lambda: self.frames)
        return super()._feature_stage(params, cfg, *args)


def _tiny_epolm():
    """Construct a tiny 3-view 64 x 64 CPU EPOLM instance."""
    size, f_px = 64, 75.0
    cams = [
        _camera(torch.eye(3), 3.0),
        _camera(_turn("y", 12), 3.0),
        _camera(_turn("z", 15) @ _turn("y", -10), 2.8),
    ]
    k_mat = torch.tensor(
        [[f_px, 0.0, size / 2.0], [0.0, f_px, size / 2.0], [0.0, 0.0, 1.0]]
    )
    data = {}
    for i, (rot, t_vec) in enumerate(cams):
        rgb, depth = _render_plane(rot, t_vec, size, size, f_px)
        pose = torch.eye(4)
        pose[:3, :3], pose[:3, 3] = rot, t_vec
        if i == 2:
            pose[:3, 3] = t_vec + torch.tensor([0.04, -0.03, 0.02])
        data[f"0/{i}.png"] = {
            "image": (rgb * 255.0).round().to(torch.uint8),
            "depth": depth,
            "pose": pose,
            "intrinsic": k_mat.clone(),
        }
    epo = _MemoryFeatureEPOLM.from_ff(
        data,
        device="cpu",
        warm_start_steps=0,
        backend="torch",
        fuse_reduction=False,
        edge_gate=None,
        edge_boost=None,
        min_points=10,
        images_size=64,
        max_edges_points=256,
        verbose=False,
    )
    epo.frames = [
        data[n]["image"] for n in sorted(epo.image_id_map, key=epo.image_id_map.get)
    ]
    return epo


def test_levels_off(monkeypatch):
    """``levels=()`` takes the single-level path and matches the default."""
    _install_stub_net(monkeypatch)
    assert FEATURE_STAGE["levels"] == ()
    for bad in (True, 0.0, 1.0, -0.5, (0.5, 0.5), (0.5, 0.25)):
        with pytest.raises(ValueError):
            _parse_feature_levels(bad)

    epo_spy = _tiny_epolm()
    calls = []
    orig_single = EPOLM._feature_stage_single

    def _spy(self, *args, **kwargs):
        calls.append((args, kwargs))
        return orig_single(self, *args, **kwargs)

    monkeypatch.setattr(EPOLM, "_feature_stage_single", _spy)
    cfg = {"max_edge": 64, "channels": 8, "scale_q": (0.75, 0.5), "max_iters": 2}
    loss_empty = epo_spy(_RUN_CFG, feature_stage=dict(cfg, levels=()))
    assert len(calls) == 1 and len(calls[0][0]) == 8 and calls[0][1] == {}

    monkeypatch.setattr(EPOLM, "_feature_stage_single", orig_single)
    epo_def = _tiny_epolm()
    loss_def = epo_def(_RUN_CFG, feature_stage=dict(cfg))
    assert loss_empty == loss_def and epo_spy.loss_list == epo_def.loss_list
    for k in epo_def.lm_params:
        assert torch.equal(epo_spy.lm_params[k], epo_def.lm_params[k])


def test_coarse_level_args_pyramid_and_reads_key(monkeypatch):
    """Coarse levels get shrunk photos, median, redraw; ``_reads_key`` keeps tail."""
    _install_stub_net(monkeypatch)
    # Mixed-shape batched top-down pyramid.
    imgs = [
        torch.randint(0, 256, (3, 64, 96), dtype=torch.uint8),
        torch.randint(0, 256, (3, 96, 64), dtype=torch.uint8),
        torch.randint(0, 256, (3, 64, 96), dtype=torch.uint8),
    ]
    pyr = _feature_pyramid(imgs, (0.25, 0.5), CPU)
    assert [tuple(im.shape[-2:]) for im in pyr[0.5]] == [(32, 48), (48, 32), (32, 48)]
    assert [tuple(im.shape[-2:]) for im in pyr[0.25]] == [(16, 24), (24, 16), (16, 24)]
    for i, im in enumerate(imgs):
        y = torch.nn.functional.interpolate(
            im[None].float(), (32, 48) if i != 1 else (48, 32),
            mode="bicubic", align_corners=False, antialias=True,
        )[0].clamp(0, 255).round().to(torch.uint8)  # fmt: skip
        assert torch.equal(pyr[0.5][i], y)

    epo = _tiny_epolm()
    seen = []
    orig_single = EPOLM._feature_stage_single

    def _spy(self, params, cfg, clamp, stage, step, iters, auc, opts, lvl=None):
        imgs_l, redraw = lvl
        seen.append(
            (
                tuple(imgs_l[0].shape[-2:]),
                cfg["scale_q"],
                redraw,
                cfg["s_max"],
                _RTOL,
            )
        )
        return orig_single(self, params, cfg, clamp, stage, step, iters, auc, opts, lvl)

    monkeypatch.setattr(EPOLM, "_feature_stage_single", _spy)
    cfg = {
        "max_edge": 64,
        "channels": 8,
        "scale_q": (0.75, 0.5),
        "max_iters": 2,
        "levels": (0.25, 0.5),
    }
    loss = epo(_RUN_CFG, feature_stage=cfg)
    assert math.isfinite(loss)
    assert seen == [
        ((16, 16), 0.5, True, FEATURE_STAGE["s_max"], 1e-4),
        ((32, 32), 0.5, True, FEATURE_STAGE["s_max"], 1e-4),
        ((64, 64), (0.75, 0.5), False, FEATURE_STAGE["s_max"], 1e-4),
    ]

    # _reads_key places row_src before the final dt_tgt_eligible flag.
    epo._pp_prior = None
    rk_edge = epo._reads_key()
    assert isinstance(rk_edge[1][-1], bool) and rk_edge[1][-2] is False
    epo._fstage = {
        "maps": torch.zeros(3, 8, 8, 4),
        "mask": epo.pad_masks.params,
        "src": torch.zeros(3, 4, 4),
        "scale": torch.ones(3, 2),
        "pad": torch.zeros_like(epo.pad_masks.params),
        "row_src": True,
    }
    rk_feat = epo._reads_key()
    epo._fstage = None
    assert rk_feat[1][-1] is False and rk_feat[1][-2] is True


def test_moved_sources_checks_neighbor_distortion_fold(monkeypatch):
    """Shifted-ray fold failures under ``k2`` mask the source point."""
    epo, params, images = _make_scene(monkeypatch)
    params.update(k1=torch.tensor([-0.6]), k2=torch.tensor([-0.6]))
    geo = epo._geo()
    # Place edge 0 near the fold so s0 succeeds while x+1 crosses the fold.
    xs = torch.linspace(0.0, 127.0, 200)
    geo["edges"][0, :, 0] = xs
    geo["edges"][0, :, 1] = 48.0
    epo._geo = lambda: dict(geo)
    s0 = _image_sources(params, geo, epo._rows, 1e-3)["src_ok"][0]
    s1 = _image_sources(
        params, geo, epo._rows, 1e-3, xy=geo["edges"] + torch.tensor((1.0, 0.0))
    )["src_ok"][0]
    _, _, _, ok = vr._moved_sources(epo, params, geo)
    assert bool((s0 & ~s1).any())
    assert not bool((ok[0] & ~s1).any())

    # float64 images do not crash _redraw.
    maps, _, proj = df.dense_feature_maps(
        images, channels=8, device=CPU, return_projection=True
    )
    plain = _sample_plain(maps, geo["edges"])
    sc = torch.full((len(images), 2), float(MAP_SCALE))
    out = vr.redrawn_references(
        epo, params, plain, [im.double() for im in images], sc, proj
    )
    assert out.shape == (len(images) - 1, N_PTS, 8)
