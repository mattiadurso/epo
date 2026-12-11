"""Shared registry for the wrapper/ 3D foundation model wrappers.

Selecting a model (``vggt``, ``vggt_omega``, ...) resolves to a (module,
class, default weights path or URL — downloaded/cached on first load) triple;
the module is imported lazily via ``load_wrapper_class`` so only the selected
backend's dependencies are needed, and those are fetched on first use (its
third_party/ submodules + pyproject's ``[<model>]`` extra, see ``deps.py``).
Every wrapper must expose the ``VGGTWrapper`` interface: ``ctor(model_path,
cuda_id=..., oom_safe=...)`` and ``forward(images_path, output_path, ...)``.
"""

import importlib
import logging

from .deps import ensure_deps

# Third-party libraries the wrappers pull in log a lot at INFO (model loading,
# DINO internals, HF Hub HTTP requests, …). They show up because EPO calls
# ``logging.basicConfig(level=INFO)``, so these child loggers inherit the root
# INFO level. Silencing the top-level names here — once, before any wrapper is
# imported — raises every descendant (e.g. ``dvlt.model.base`` under ``dvlt``)
# to WARNING. EPO's own loggers are untouched. Append a name if a new model's
# INFO chatter leaks through.
_NOISY_LOGGERS = (
    "httpx",
    "httpcore",
    "urllib3",
    "filelock",
    "huggingface_hub",
    "transformers",
    "timm",
    "accelerate",
    "dinov2",
    "dinov3",
    "dvlt",
    "mapanything",
    "depth_anything_3",
    "pi3",
    "vggt_omega",
)


def _quiet_third_party_logging(level: int = logging.WARNING) -> None:
    """Raise the noisy model-library loggers to ``level`` (default WARNING)."""
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(level)


_quiet_third_party_logging()

WRAPPERS = {
    "vggt": (
        "vggt_wrapper",
        "VGGTWrapper",
        "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt",
    ),
    "vggt_omega": (
        "vggt_omega_wrapper",
        "VGGTOmegaWrapper",
        # Gated checkpoint: request access on HF or pass a local --model_path.
        "https://huggingface.co/facebook/VGGT-Omega/resolve/main/vggt_omega_1b_512.pt",
    ),
    "vggt_omega_416": (
        "vggt_omega_wrapper",
        "VGGTOmega416Wrapper",
        # Upstream's benchmark reference since Sep 2026 (gated, as above).
        "https://huggingface.co/facebook/VGGT-Omega/resolve/main/vggt_omega_1b_416_reproduce.pt",
    ),
    "vggt_omega_416_r512": (
        "vggt_omega_wrapper",
        "VGGTOmega416At512Wrapper",
        "https://huggingface.co/facebook/VGGT-Omega/resolve/main/vggt_omega_1b_416_reproduce.pt",
    ),
    "dvlt": (
        "dvlt_wrapper",
        "DVLTWrapper",
        # HF Hub repo id; resolved via huggingface_hub inside the wrapper.
        "nvidia/dvlt",
    ),
    "da3": (
        "da3_wrapper",
        "DA3Wrapper",
        # HF repo id resolved via DepthAnything3.from_pretrained (a local
        # directory with model.safetensors + config.json also works).
        "depth-anything/DA3-LARGE",
    ),
    "da3_giant": (
        "da3_wrapper",
        "DA3Wrapper",
        # DA3's 1.15B model, through the same wrapper (DepthAnything3.from_pretrained).
        "depth-anything/DA3-GIANT",
    ),
    "mapanything": (
        "mapanything_wrapper",
        "MapAnythingWrapper",
        # HF repo id resolved via MapAnything.from_pretrained.
        "facebook/map-anything",
    ),
    "pi3x": (
        "pi3x_wrapper",
        "Pi3XWrapper",
        # HF repo id resolved via Pi3X.from_pretrained.
        "yyfz233/Pi3X",
    ),
    "loopmap": (
        "loopmap_wrapper",
        "LoopMapWrapper",
        # Gated HF repo id (FAIR Noncommercial Research License), resolved via
        # LoopMapper.from_pretrained; a local directory or .safetensors works too.
        "facebook/loopmap",
    ),
}


def load_wrapper_class(name: str):
    """Fetch ``name``'s dependencies, then import and return its wrapper class."""
    module_name, class_name, _ = WRAPPERS[name]
    ensure_deps(name)
    module = importlib.import_module(f".{module_name}", __name__)
    return getattr(module, class_name)
