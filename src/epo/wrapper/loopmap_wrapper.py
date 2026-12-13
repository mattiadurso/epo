"""LoopMap (facebookresearch/loopmap) wrapper for EPO.

LoopMap loops VGGT-Omega's aggregator at test time with the same weights,
re-injecting the image tokens each pass, and stops when the latent tokens
settle (adaptive stopping, ``K=AUTO``, at most 32 passes by default). Drop-in
replacement for the other wrappers, backed by the pristine clone at
``third_party/loopmap``:

    from epo.wrapper.loopmap_wrapper import LoopMapWrapper

    model = LoopMapWrapper("facebook/loopmap")
    ff_data, reconstruction, depths = model.forward(images_path, output_path)

The images enter the network through the shared loader
(:meth:`BaseWrapper._load_inputs`); what is specific to LoopMap:

- ``PATCH = 16``, ``ASPECT_LONG_SIDE = 512``, ``ASPECT_FIT = "stretch"``,
  ``SQUARE_SIDE = 512`` (matching ``loopmap.inference.inference_size_hw`` on
  uniform scenes and falling back to 512x512 black pad on mixed-aspect
  scenes);
- adaptive stopping with the upstream config (``max_steps=None``, i.e.
  ``K=AUTO``); pass an int to cap the passes, and ``adaptive=False`` to run
  exactly that many;
- poses camera-to-world in OpenCV axes, inverted here to world-to-camera;
  pinhole intrinsics with the principal point at the frame centre
  (``CENTRED_PRINCIPAL_POINT = True``);
- on CUDA, patches ``model.aggregator`` with VGGT-Omega's fused blocks and
  SageAttention (:func:`_use_fused_blocks`, :func:`_use_sage_attention`).

LoopMap has no confidence head: ``depth_conf`` is ``None`` (omitted from
``depths.pth`` and ``ff_data`` so downstream dense refitting and confidence
filtering keep every finite, positive depth).

Weights: a Hugging Face repo id (default ``facebook/loopmap``, gated: accept
the FAIR Noncommercial Research License first), a local directory with
``model.safetensors``, or a ``.safetensors`` file.
"""

import os
import sys

from epo import REPO_ROOT

# Make the pristine LoopMap clone importable as ``loopmap``, regardless of CWD.
_p = os.path.join(REPO_ROOT, "third_party", "loopmap")
if _p not in sys.path:
    sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from loopmap import LoopMapper  # noqa: E402

from epo.triton_dev.dispatch import on_triton  # noqa: E402
from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402
from epo.wrapper.vggt_omega_wrapper import (  # noqa: E402
    _use_fused_blocks,
    _use_sage_attention,
)


class LoopMapWrapper(BaseWrapper):
    """LoopMap on EPO's shared input framing."""

    PATCH = 16
    ASPECT_LONG_SIDE = 512
    ASPECT_FIT = "stretch"
    SQUARE_SIDE = 512
    CENTRED_PRINCIPAL_POINT = True
    CONF_THRES = 0.0
    FRAMING = {"uniform": "aspect", "mixed": "square"}

    def __init__(
        self,
        model_path: str = "facebook/loopmap",
        cuda_id: int = 0,
        seed: int = 42,
        oom_safe: bool = False,
        max_steps: int | None = None,
        long_side: int = 512,
        adaptive: bool = True,
        framing: str = "auto",
        use_fused: bool = True,
    ):
        """Initialize the LoopMap wrapper.

        Args:
            model_path: Hugging Face repo id, local directory, or
                ``.safetensors`` file.
            cuda_id: CUDA device index (CPU fallback if unavailable).
            seed: Random seed for reproducibility.
            oom_safe: Unused (no BA path); kept for interface parity.
            max_steps: Cap on refinement passes; ``None`` keeps the upstream
                adaptive-stopping config (``K=AUTO``).
            long_side: Inference long side (upstream default 512).
            adaptive: Upstream adaptive stopping; ``False`` runs exactly
                ``max_steps`` passes.
            framing: ``"auto"``, ``"square"``, or ``"aspect"``.
            use_fused: If True (default), patch ``model.aggregator`` with
                VGGT-Omega's fused blocks / SageAttention on CUDA.
        """
        self.model_path = model_path
        self.seed = seed
        self._set_seed(seed)
        self.oom_safe = oom_safe
        self.max_steps = max_steps
        self.ASPECT_LONG_SIDE = long_side
        self.SQUARE_SIDE = long_side
        self.adaptive = adaptive
        self.use_fused = use_fused
        self._set_framing(framing)

        self.device = torch.device(
            f"cuda:{cuda_id}" if torch.cuda.is_available() else "cpu"
        )

        self.model = self._load_model(self.model_path)
        self.last_steps = None

        print(f"LoopMapWrapper initialized on {self.device}")

    def _load_model(self, model_path: str) -> LoopMapper:
        """Load LoopMap from a checkpoint file, a local directory or a repo id."""
        self._announce_weights(model_path)
        if os.path.isfile(model_path):
            mapper = LoopMapper.from_checkpoint(model_path, device=self.device)
        else:
            mapper = LoopMapper.from_pretrained(model_path, device=self.device)
        if self.use_fused and self.device.type == "cuda":
            if on_triton(torch.empty(0, device=self.device)):
                _use_fused_blocks(
                    mapper.model, sage=True, layers_pkg="loopmap.models.layers"
                )
            else:
                _use_sage_attention(mapper.model.aggregator)
        return mapper

    def _run_model(self, images: torch.Tensor) -> dict:
        """Run LoopMap on a ``(N, 3, H, W)`` tensor; numpy outputs on the canvas."""
        result = self.model.loop(
            images.to(self.device),
            max_steps=self.max_steps,
            adaptive_stopping=None if self.adaptive else False,
        )
        rec = result.primary
        self.last_steps = rec.refinement_steps
        print(f"LoopMap stopped at pass {self.last_steps}")

        extrinsic = torch.linalg.inv(rec.camera_to_world.double())[:, :3, :4]
        intrinsic = rec.intrinsics.double()
        depth = rec.depth.float()

        out = {
            "extrinsic": extrinsic.float().cpu().numpy(),
            "intrinsic": intrinsic.float().cpu().numpy(),
            "depth_map": depth.cpu().numpy(),
            "depth_conf": None,
        }
        del result, rec, depth
        torch.cuda.empty_cache()
        return out

    def _conf_mask(self, preds: dict, conf_thres: float) -> np.ndarray:
        """Finite, positive depth (LoopMap has no confidence)."""
        depth_map = preds["depth_map"]
        return np.isfinite(depth_map) & (depth_map > 0)


if __name__ == "__main__":
    LoopMapWrapper._cli_main(default_model_path="facebook/loopmap")
