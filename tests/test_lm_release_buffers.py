"""Solver buffer lifetimes on a small in-memory CPU scene."""

import math
import os
import weakref

import pytest
import torch

from epo.epolm import EPOLM
from epo.lm_helpers.fallback import _release_gpu
from epo.lm_helpers.solve import solve_schur
from epo.lm_helpers.system import _segments


def _scene():
    axis = torch.arange(32) // 8
    image = ((axis[:, None] + axis) % 2).float().expand(3, -1, -1).contiguous()
    depth = torch.full((32, 32), 3.0)
    intrinsic = torch.tensor([[28.0, 0, 16], [0, 28.0, 16], [0, 0, 1]])
    entries = {}
    for i in range(3):
        pose = torch.eye(4)
        pose[0, 3] = 0.02 * i
        entries[f"cam/{i}.png"] = dict(
            image=image, depth=depth, pose=pose, intrinsic=intrinsic
        )
    return EPOLM.from_ff(
        entries,
        device="cpu",
        min_points=1,
        max_edges_points=64,
        warm_start_steps=0,
        edge_gate=None,
        edge_boost=None,
        viewgraph_top_up=None,
    )


def _run_forward(epo):
    return epo(
        clamp_max=3.0,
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


def test_forward_releases_buffers_and_rebuilds_them_on_demand(tmp_path, monkeypatch):
    epo = _scene()
    # Exercise the lazy concatenation used by magnified attachment.
    epo._lvl_dt = epo.dt_fields.params[:1].clone()
    set_pairs = epo.set_pairs

    def populate_segments(*args, **kwargs):
        set_pairs(*args, **kwargs)
        _segments(epo._rows, slice(0, epo._rows["src"].shape[0]))
        assert epo._rows["segments"]

    monkeypatch.setattr(epo, "set_pairs", populate_segments)
    loss = _run_forward(epo)
    assert math.isfinite(loss)
    assert not epo._rows["land_buf"]
    assert "plans" not in epo._rows
    assert "segments" not in epo._rows
    assert epo._geo_cache is None
    assert torch.equal(epo.compute_edges_3D(), epo.edges_3D.params)
    reconstruction = epo.to_colmap(tmp_path / "sparse", save_points=True)
    assert reconstruction.num_reg_images() == 3
    assert reconstruction.num_points3D() > 0
    assert epo.retest_pairs()["pairs"] == 3
    assert not epo._rows["land_buf"] and "plans" not in epo._rows

    with torch.no_grad():
        _, H, g, land = epo._evaluate(epo.lm_params, True, 3.0, 0.5, 512)
        active = epo._active_mask(depth=True, fix_first_pose=True)
        dc, dl = solve_schur(H, g, land, 0.1, active)
    assert torch.isfinite(dc).all() and torch.isfinite(dl).all()
    assert epo._rows["land_buf"]["V"] is land["V"]
    assert epo._rows["plans"] is land["plans"]
    assert ("schur", epo.n_cam_params) in land["plans"]
    assert _segments(epo._rows, slice(0, epo._rows["src"].shape[0])).numel() > 1
    assert torch.equal(
        epo._geo_cache[1], torch.cat([epo.dt_fields.params, epo._lvl_dt])
    )


def test_fallback_release_clears_buffers_and_child_tensors():
    epo = _scene()
    land_buf = epo._rows["land_buf"]
    land_buf["V"] = torch.ones(2, 4)
    dt_ref = weakref.ref(epo.dt_fields.params)
    depth_ref = weakref.ref(epo.sampled_depth.depth)

    _release_gpu(epo)

    assert not land_buf
    assert not epo._rows
    assert not epo._modules
    assert dt_ref() is None
    assert depth_ref() is None


@pytest.mark.parametrize("start_prec", ["highest", "medium"])
@pytest.mark.parametrize("mode", ["inference", "debug"])
def test_cpu_fix_seed_leaves_cuda_globals_untouched(monkeypatch, mode, start_prec):
    """A CPU instance must not touch CUDA seeds, TF32, or cuDNN on a GPU host."""
    outer_prec = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn
    prev = (cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32)
    had_pyhash = "PYTHONHASHSEED" in os.environ
    old_pyhash = os.environ.get("PYTHONHASHSEED")
    monkeypatch.delenv("CUDA_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda idx=0: "NVIDIA GeForce RTX 4090"
    )
    for name in ("set_device", "manual_seed", "manual_seed_all"):
        monkeypatch.setattr(
            torch.cuda, name, lambda *_, n=name: pytest.fail(f"cuda.{n} called")
        )
    epo = object.__new__(EPOLM)
    epo.device, epo.seed = "cpu", 42
    try:
        torch.set_float32_matmul_precision(start_prec)
        epo.fix_seed(mode)
        assert torch.get_float32_matmul_precision() == start_prec
        assert (cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32) == prev
        assert "CUDA_LAUNCH_BLOCKING" not in os.environ
    finally:
        torch.set_float32_matmul_precision(outer_prec)
        cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32 = prev
        if had_pyhash:
            os.environ["PYTHONHASHSEED"] = old_pyhash
        else:
            os.environ.pop("PYTHONHASHSEED", None)
        os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
    assert torch.get_float32_matmul_precision() == outer_prec
