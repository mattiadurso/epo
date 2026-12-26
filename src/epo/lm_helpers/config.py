"""Frozen solver configuration and named presets for :class:`epo.EPOLM`."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

# Default fine-stage Canny overrides over EPO's construction detector
# (sigma 2, kernel 9). Read-only shared default.
FINE_EDGES = MappingProxyType({"sigma": 1.33, "kernel_size": 7})

# Default fine-stage working resolution (px): 2x EPOLM's 512 px base size.
FINE_SIZE = 1024

# Default oriented nearest-neighbour field settings (lm_helpers.oriented).
ORIENTED = MappingProxyType({"bins": 8, "polarity": True, "tol": 2.0})

# Default sub-pixel point-to-tangent settings (lm_helpers.tangent).
TANGENT = MappingProxyType({"stages": "anneal", "source": True})

# Default photometric site-refinement settings (lm_helpers.photo).
PHOTOMETRIC = MappingProxyType(
    {
        "half": 8,
        "search": 0.75,
        "step": 0.1,
        "ncc_min": 0.6,
        "block": 1 << 20,
        "weight": "half",
    }
)

_SCHEDULES = ("joint", "pose_then_depth", "pose", "depth_last")
_PRESETS = ("default", "offline", "online", "reloc_map", "reloc_query")
_MAPPING_FIELDS = ("oriented", "mutual_check", "fine_edges", "tangent", "photometric")
_TOML_NULLABLE = frozenset(
    {
        "max_pairs",
        "oriented",
        "mutual_check",
        "fine_edges",
        "fine_size",
        "tangent",
        "photometric",
        "depth_field",
        "principal_point_sigma",
        "max_coarse_iterations",
        "max_total_iterations",
    }
)
_TOML_FALSE_AS_NONE = frozenset(
    {
        "max_pairs",
        "oriented",
        "fine_edges",
        "fine_size",
        "tangent",
        "depth_field",
        "principal_point_sigma",
        "max_coarse_iterations",
        "max_total_iterations",
    }
)


def _freeze_value(value: Any) -> Any:
    """Recursively freeze nested mappings and lists."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze_value(v) for v in value)
    return value


def _normalize_clamp_max(raw: Any) -> tuple[float, ...]:
    """Normalize a scalar or sequence ``clamp_max`` into a non-empty float tuple."""
    if isinstance(raw, bool):
        raise ValueError(f"clamp_max cannot be bool, got {raw!r}")
    if isinstance(raw, int | float):
        return (float(raw),)
    if isinstance(raw, str | bytes) or not isinstance(raw, Iterable):
        raise TypeError(f"clamp_max must be a number or sequence, got {raw!r}")
    vals = []
    for item in raw:
        if isinstance(item, bool):
            raise ValueError(f"clamp_max entries cannot be bool, got {item!r}")
        vals.append(float(item))
    if not vals:
        raise ValueError("clamp_max must be non-empty")
    return tuple(vals)


def _normalize_toml_value(key: str, val: Any) -> Any:
    """Convert TOML ``'none'`` / ``false`` sentinels on nullable config fields."""
    if key in _TOML_NULLABLE and isinstance(val, str) and val.lower() == "none":
        return None
    if key in _TOML_FALSE_AS_NONE and val is False:
        return None
    return val


@dataclass(frozen=True)
class SolverConfig:
    """Immutable stage and pipeline configuration for :meth:`epo.EPOLM.forward`.

    Use the default constructor for standard single-scene / chunked solves,
    named classmethod presets (:meth:`offline`, :meth:`online`,
    :meth:`reloc_map`, :meth:`reloc_query`) for pipeline defaults, and
    :meth:`replace`, :meth:`from_dict`, or :meth:`from_toml` for overrides.
    """

    clamp_max: tuple[float, ...] = (25.0, 10.0, 3.0)
    huber_delta: float = 0.5
    schedule: str = "depth_last"
    max_pairs: int | None = 4096
    warm_start: bool = True
    oriented: Mapping[str, Any] | None = ORIENTED
    mutual_check: bool | Mapping[str, Any] | None = True
    fine_edges: Mapping[str, Any] | None = FINE_EDGES
    fine_size: int | None = FINE_SIZE
    anneal: int = 2
    tangent: Mapping[str, Any] | None = TANGENT
    photometric: bool | Mapping[str, Any] | None = True
    depth_field: str | None = "affine"
    restart_last: int = 30
    distortion: bool = True
    principal_point: bool = True
    principal_point_sigma: float | None = 30.0
    scaled_floor: bool = False
    max_coarse_iterations: int | None = 45
    max_total_iterations: int | None = 150
    max_num_iterations: int = 100
    split_depth_step: bool = True
    visible_only: bool = False
    carry_depth: bool = False

    def __post_init__(self) -> None:
        """Validate and freeze fields after construction."""
        object.__setattr__(self, "clamp_max", _normalize_clamp_max(self.clamp_max))
        if self.schedule not in _SCHEDULES:
            raise ValueError(
                f"schedule must be one of {_SCHEDULES}, got {self.schedule!r}"
            )
        for name in _MAPPING_FIELDS:
            val = getattr(self, name)
            if isinstance(val, Mapping):
                object.__setattr__(self, name, _freeze_value(val))

    def replace(self, **overrides: Any) -> SolverConfig:
        """Return a copy with ``overrides`` applied (unknown keys raise TypeError)."""
        return replace(self, **overrides)

    @classmethod
    def offline(cls) -> SolverConfig:
        """Preset for ``epo_offline.py`` single-pass solves."""
        return cls(
            visible_only=True,
            carry_depth=True,
            max_num_iterations=300,
            max_total_iterations=300,
        )

    @classmethod
    def online(cls) -> SolverConfig:
        """Preset for :mod:`epo.online` sliding-window and loop-closure solves."""
        return cls(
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

    @classmethod
    def reloc_map(cls) -> SolverConfig:
        """Preset for fitting local-map depths at known poses in relocalization."""
        return cls(
            clamp_max=(10.0, 3.0),
            huber_delta=0.5,
            schedule="joint",
            max_pairs=None,
            max_num_iterations=4,
            max_coarse_iterations=None,
            max_total_iterations=None,
            warm_start=False,
            distortion=False,
            principal_point=False,
            fine_edges=None,
            fine_size=None,
            oriented=None,
            mutual_check=None,
            anneal=0,
            tangent=None,
            photometric=False,
            restart_last=0,
        )

    @classmethod
    def reloc_query(cls) -> SolverConfig:
        """Preset for solving a query against a fixed local map in relocalization."""
        return cls(
            clamp_max=(10.0, 3.0),
            huber_delta=0.5,
            schedule="depth_last",
            max_pairs=None,
            max_num_iterations=100,
            max_coarse_iterations=None,
            max_total_iterations=None,
            warm_start=False,
            distortion=False,
            principal_point=False,
            fine_edges=None,
            fine_size=None,
            oriented=ORIENTED,
            mutual_check=True,
            anneal=0,
            tangent=None,
            photometric=False,
            restart_last=0,
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SolverConfig:
        """Build a :class:`SolverConfig` from a mapping and optional ``preset``."""
        if not isinstance(data, Mapping):
            raise TypeError(f"expected a mapping, got {type(data).__name__}")
        overrides = dict(data)
        preset = overrides.pop("preset", "default")
        if preset == "default":
            base = cls()
        elif preset == "offline":
            base = cls.offline()
        elif preset == "online":
            base = cls.online()
        elif preset == "reloc_map":
            base = cls.reloc_map()
        elif preset == "reloc_query":
            base = cls.reloc_query()
        else:
            raise ValueError(f"unknown preset {preset!r}; expected one of {_PRESETS}")
        return base.replace(**overrides) if overrides else base

    @classmethod
    def from_toml(cls, path: str | os.PathLike[str]) -> SolverConfig:
        """Load a :class:`SolverConfig` from a TOML file (top-level or ``[solver]``)."""
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
        if set(raw) == {"solver"} and isinstance(raw["solver"], Mapping):
            raw = raw["solver"]
        normalized = {k: _normalize_toml_value(k, v) for k, v in raw.items()}
        return cls.from_dict(normalized)


def resolve_config(
    config: SolverConfig | Mapping[str, Any] | str | os.PathLike[str] | None,
) -> SolverConfig:
    """Resolve ``None``, a ``SolverConfig``, mapping, or TOML path."""
    if config is None:
        return SolverConfig()
    if isinstance(config, SolverConfig):
        return config
    if isinstance(config, Mapping):
        return SolverConfig.from_dict(config)
    if isinstance(config, str | os.PathLike):
        return SolverConfig.from_toml(config)
    raise TypeError(
        "config must be None, SolverConfig, Mapping, or TOML path, "
        f"got {type(config).__name__}"
    )
