"""Tests for :class:`epo.SolverConfig`, presets, loaders, and ``EPOLM.forward``."""

from __future__ import annotations

import dataclasses
import inspect
import os
import sys
from pathlib import Path
from types import MappingProxyType

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo import EPOLM, SolverConfig
from epo.epolm import FINE_EDGES, FINE_SIZE, ORIENTED, PHOTOMETRIC, TANGENT


def _mini_scene(n_views: int = 5) -> EPOLM:
    """Build a small CPU ``EPOLM`` scene with free principal point for config tests."""
    h, w, f = 48, 48, 60.0
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    K = torch.tensor([[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]])
    offsets = ((0.0, 0.0), (-0.12, 0.0), (-0.08, -0.10), (0.10, -0.06), (-0.04, 0.11))
    entries = {}
    for i, (tx, ty) in enumerate(offsets[:n_views]):
        img = torch.full((3, h, w), 0.15)
        bx = xx - int(round(tx * f / 6.0))
        by = yy - int(round(ty * f / 6.0))
        img[:, ((bx // 8) + (by // 8)) % 2 == 0] = 0.8
        pose = torch.eye(4)
        pose[0, 3], pose[1, 3] = tx, ty
        entries[f"v{i}.png"] = {
            "image": img,
            "depth": torch.full((h, w), 6.0),
            "pose": pose,
            "intrinsic": K,
        }
    return EPOLM.from_ff(
        entries,
        device="cpu",
        backend="torch",
        fuse_reduction=False,
        use_amp=False,
        warm_start_steps=0,
        min_points=1,
        max_edges_points=128,
        edge_gate=None,
        edge_boost=None,
    )


def _fast_cfg(**overrides) -> SolverConfig:
    """Return a minimal fast ``SolverConfig`` for CPU tests."""
    return SolverConfig(
        clamp_max=(3.0,),
        fine_edges=None,
        mutual_check=None,
        oriented=None,
        tangent=None,
        photometric=False,
        depth_field=None,
        anneal=0,
        restart_last=0,
        max_num_iterations=1,
        max_coarse_iterations=1,
        max_total_iterations=2,
    ).replace(**overrides)


def test_defaults_and_reexports():
    """Default ``SolverConfig`` fields and module re-exports match specification."""
    cfg = SolverConfig()
    assert len(dataclasses.fields(SolverConfig)) == 24
    assert cfg.clamp_max == (25.0, 10.0, 3.0)
    assert cfg.huber_delta == 0.5
    assert cfg.schedule == "depth_last"
    assert cfg.max_pairs == 4096
    assert cfg.warm_start is True
    assert cfg.oriented == ORIENTED
    assert cfg.mutual_check is True
    assert cfg.fine_edges == FINE_EDGES
    assert cfg.fine_size == FINE_SIZE == 1024
    assert cfg.anneal == 2
    assert cfg.tangent == TANGENT
    assert cfg.photometric is True
    assert cfg.depth_field == "affine"
    assert cfg.restart_last == 30
    assert cfg.distortion is True
    assert cfg.principal_point is True
    assert cfg.principal_point_sigma == 30.0
    assert cfg.scaled_floor is False
    assert cfg.max_coarse_iterations == 45
    assert cfg.max_total_iterations == 150
    assert cfg.max_num_iterations == 100
    assert cfg.split_depth_step is True
    assert cfg.visible_only is False
    assert cfg.carry_depth is False
    assert isinstance(PHOTOMETRIC, MappingProxyType)


def test_immutability_and_nested_mapping_freezing():
    """Frozen dataclass and nested mappings reject mutation and detach caller dicts."""
    raw_fine = {"sigma": 1.2, "nested": {"k": [1, 2]}}
    raw_on = {"bins": 8, "polarity": True}
    cfg = SolverConfig(fine_edges=raw_fine, oriented=raw_on)
    raw_fine["sigma"] = 9.9
    raw_fine["nested"]["k"].append(3)
    raw_on["bins"] = 16
    assert cfg.fine_edges["sigma"] == 1.2
    assert cfg.fine_edges["nested"]["k"] == (1, 2)
    assert cfg.oriented["bins"] == 8
    assert isinstance(cfg.fine_edges, MappingProxyType)
    assert isinstance(cfg.fine_edges["nested"], MappingProxyType)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.anneal = 5
    with pytest.raises(TypeError):
        cfg.fine_edges["sigma"] = 2.0
    with pytest.raises(TypeError):
        cfg.oriented["bins"] = 4


def test_clamp_max_normalization_and_validation():
    """``clamp_max`` normalizes scalars/sequences and rejects invalid inputs."""
    assert SolverConfig(clamp_max=10).clamp_max == (10.0,)
    assert SolverConfig(clamp_max=3.5).clamp_max == (3.5,)
    assert SolverConfig(clamp_max=[25, 10, 3]).clamp_max == (25.0, 10.0, 3.0)
    assert SolverConfig(clamp_max=(5,)).clamp_max == (5.0,)
    with pytest.raises(ValueError, match="non-empty"):
        SolverConfig(clamp_max=())
    with pytest.raises(ValueError, match="non-empty"):
        SolverConfig(clamp_max=[])
    with pytest.raises(ValueError, match="bool"):
        SolverConfig(clamp_max=True)
    with pytest.raises(ValueError, match="bool"):
        SolverConfig(clamp_max=(10.0, False))
    with pytest.raises(TypeError):
        SolverConfig(clamp_max="10.0")
    with pytest.raises(ValueError, match="schedule"):
        SolverConfig(schedule="unknown")


def test_named_presets_offline_and_online():
    """``offline`` and ``online`` presets match exact pipeline settings."""
    off = SolverConfig.offline()
    assert off == SolverConfig(
        visible_only=True,
        carry_depth=True,
        max_num_iterations=300,
        max_total_iterations=300,
    )
    on = SolverConfig.online()
    assert on == SolverConfig(
        depth_field=None,
        restart_last=0,
        mutual_check={"soft": False},
        photometric={
            "half": 8,
            "search": 0.5,
            "step": 0.1,
            "ncc_min": 0.6,
            "weight": None,
        },
        split_depth_step=False,
    )
    assert isinstance(on.mutual_check, MappingProxyType)
    assert isinstance(on.photometric, MappingProxyType)


def test_named_presets_reloc_map_and_query():
    """``reloc_map`` and ``reloc_query`` presets match exact reloc settings."""
    common = dict(
        clamp_max=(10.0, 3.0),
        huber_delta=0.5,
        max_pairs=None,
        max_coarse_iterations=None,
        max_total_iterations=None,
        warm_start=False,
        distortion=False,
        principal_point=False,
        fine_edges=None,
        fine_size=None,
        anneal=0,
        tangent=None,
        photometric=False,
        restart_last=0,
    )
    assert SolverConfig.reloc_map() == SolverConfig(
        schedule="joint",
        max_num_iterations=4,
        oriented=None,
        mutual_check=None,
        **common,
    )
    assert SolverConfig.reloc_query() == SolverConfig(
        schedule="depth_last",
        max_num_iterations=100,
        oriented=ORIENTED,
        mutual_check=True,
        **common,
    )


def test_replace_and_from_dict():
    """``.replace`` and ``.from_dict`` handle presets, overrides, and invalid keys."""
    base = SolverConfig.offline()
    free_pp = base.replace(scaled_floor=True, principal_point_sigma=None)
    assert free_pp.scaled_floor is True
    assert free_pp.principal_point_sigma is None
    assert free_pp.visible_only is True and base.scaled_floor is False
    with pytest.raises(TypeError):
        base.replace(nonexistent_field=1)

    d = SolverConfig.from_dict({"clamp_max": [15, 5], "anneal": 1})
    assert d.clamp_max == (15.0, 5.0) and d.anneal == 1
    assert SolverConfig.from_dict({"preset": "default"}) == SolverConfig()
    assert SolverConfig.from_dict({"preset": "offline"}) == SolverConfig.offline()
    assert SolverConfig.from_dict({"preset": "online"}) == SolverConfig.online()
    assert SolverConfig.from_dict({"preset": "reloc_map"}) == SolverConfig.reloc_map()
    assert (
        SolverConfig.from_dict({"preset": "reloc_query"}) == SolverConfig.reloc_query()
    )
    over = SolverConfig.from_dict(
        {"preset": "offline", "scaled_floor": True, "principal_point_sigma": None}
    )
    assert over == free_pp

    with pytest.raises(ValueError, match="unknown preset"):
        SolverConfig.from_dict({"preset": "bogus"})
    with pytest.raises(TypeError):
        SolverConfig.from_dict({"preset": "offline", "bad_key": 123})
    with pytest.raises(TypeError):
        SolverConfig.from_dict(["not", "a", "mapping"])


def test_from_toml_top_level(tmp_path: Path):
    """``from_toml`` loads top-level keys, presets, and null sentinels."""
    top = tmp_path / "top.toml"
    top.write_text(
        'preset = "offline"\n'
        "clamp_max = [12, 4]\n"
        'principal_point_sigma = "none"\n'
        "scaled_floor = true\n"
        "fine_edges = false\n"
        'fine_size = "NONE"\n'
        "max_pairs = 0\n"
        "mutual_check = false\n"
        "photometric = false\n"
    )
    cfg = SolverConfig.from_toml(top)
    assert cfg.visible_only is True and cfg.clamp_max == (12.0, 4.0)
    assert cfg.principal_point_sigma is None and cfg.scaled_floor is True
    assert cfg.fine_edges is None and cfg.fine_size is None
    assert cfg.max_pairs == 0 and cfg.mutual_check is False and cfg.photometric is False


def test_from_toml_solver_table_and_unknown_key(tmp_path: Path):
    """``from_toml`` unwraps a sole ``[solver]`` table and rejects unknown keys."""
    tbl = tmp_path / "table.toml"
    tbl.write_text(
        "[solver]\n"
        'preset = "online"\n'
        'depth_field = "none"\n'
        "oriented = false\n"
        'mutual_check = "none"\n'
        "max_total_iterations = false\n"
    )
    cfg = SolverConfig.from_toml(str(tbl))
    assert cfg.split_depth_step is False and cfg.depth_field is None
    assert cfg.oriented is None and cfg.mutual_check is None
    assert cfg.max_total_iterations is None

    bad = tmp_path / "bad.toml"
    bad.write_text("[solver]\nunknown_option = 42\n")
    with pytest.raises(TypeError):
        SolverConfig.from_toml(bad)


def test_forward_signature_and_rejections():
    """``EPOLM.forward`` exposes 9 parameters (no ``**kwargs``) and rejects bad calls."""
    sig = inspect.signature(EPOLM.forward)
    params = [p for p in sig.parameters.values() if p.name != "self"]
    assert [p.name for p in params] == [
        "config",
        "feature_stage",
        "fixed_images",
        "fixed_poses",
        "dropped_images",
        "query_depth",
        "gt_path",
        "opt",
        "auc_every",
    ]
    assert not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

    lm = _mini_scene(3)
    with pytest.raises(TypeError):
        lm.forward(12345)
    with pytest.raises(TypeError):
        lm.forward(_fast_cfg(), unknown_kwarg=True)


def test_forward_accepts_config_mapping_and_toml_paths(tmp_path: Path):
    """``EPOLM.forward`` accepts ``SolverConfig``, ``dict``, ``Path``, and ``str``."""
    toml_path = tmp_path / "fast.toml"
    toml_path.write_text(
        "[solver]\n"
        "clamp_max = [3.0]\n"
        "fine_edges = false\n"
        'mutual_check = "none"\n'
        "oriented = false\n"
        "tangent = false\n"
        "photometric = false\n"
        "depth_field = false\n"
        "anneal = 0\n"
        "restart_last = 0\n"
        "max_num_iterations = 1\n"
        "max_coarse_iterations = 1\n"
        "max_total_iterations = 2\n"
    )
    cfg = _fast_cfg()
    for config_arg in (cfg, dataclasses.asdict(cfg), toml_path, str(toml_path)):
        loss = _mini_scene(3).forward(config_arg)
        assert isinstance(loss, float)


def test_forward_none_config_resolves_defaults(monkeypatch):
    """``EPOLM.forward(None)`` runs with ``SolverConfig()`` defaults."""
    lm = _mini_scene(3)
    seen = []

    def stub_stage(params, clamp, stage, step, iters, auc, **o):
        seen.append((clamp, lm._scaled_floor, lm._pp_prior is not None))
        lm.loss_list.append(0.0)
        return params, step + 1, 0.0

    monkeypatch.setattr(lm, "_run_stage", stub_stage)
    monkeypatch.setattr(
        lm, "_fine_stage", lambda p, _d, step, *_a, **_k: (p, step, 0.0)
    )
    lm.forward(None)
    assert seen[:3] == [(25.0, False, True), (10.0, False, True), (3.0, False, True)]


def test_auto_smooth_subspace_and_free_pp_config(monkeypatch):
    """Auto smooth subspace (>4 free views) and free-PP config fields propagate."""
    lm = _mini_scene(5)
    stage_flags = []
    orig_stage = lm._run_stage

    def spy_stage(params, clamp, stage, step, iters, auc, **o):
        stage_flags.append(
            (
                clamp,
                stage,
                lm._smooth_Q is not None,
                lm._scaled_floor,
                lm._pp_prior is not None,
            )
        )
        return orig_stage(params, clamp, stage, step, iters, auc, **o)

    monkeypatch.setattr(lm, "_run_stage", spy_stage)
    cfg = _fast_cfg(
        clamp_max=(25.0, 10.0, 3.0),
        schedule="depth_last",
        max_coarse_iterations=4,
        max_total_iterations=10,
        scaled_floor=True,
        principal_point_sigma=None,
    )
    lm.forward(cfg)
    assert stage_flags == [
        (25.0, 0, True, True, False),
        (10.0, 1, False, True, False),
        (3.0, 2, False, True, False),
    ]
