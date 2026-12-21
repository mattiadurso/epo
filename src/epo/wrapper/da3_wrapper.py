"""Standalone Depth Anything 3 wrapper for EPO.

Drop-in replacement for ``VGGTWrapper`` backed by the pristine
ByteDance-Seed/Depth-Anything-3 clone at ``third_party/depth_anything_3``.
Same ``forward()`` signature and ``(ff_data, reconstruction, depths)``
return, so the two wrappers swap 1:1:

    from epo.wrapper.da3_wrapper import DA3Wrapper

    model = DA3Wrapper("depth-anything/DA3-LARGE")
    ff_data, reconstruction, depths = model.forward(images_path, output_path)

The images are loaded and framed by :meth:`BaseWrapper._load_inputs`; this
wrapper only runs the network on the framed batch (:meth:`DA3Wrapper._run_model`)
with DA3's own normalisation and mixed precision. Differences from VGGT worth
knowing:

- DA3's own input keeps the aspect ratio: the long side is resized to
  ``process_res`` (504) and each side rounded to the nearest multiple of 14
  (``upper_bound_resize``), which the ``"aspect"`` framing reproduces
  (:meth:`DA3Wrapper._aspect_canvas`).
- Extrinsics are OpenCV/COLMAP world-to-camera (same convention as VGGT);
  intrinsics are PINHOLE in input pixels, decoded from a field of view with
  the principal point at the input's centre.
- Confidence is thresholded by percentile (DA3's own convention) rather
  than by absolute value.
- Only the feed-forward path exists: ``use_ba=True`` raises
  ``NotImplementedError`` (DA3 ships no track-based BA pipeline).

Weights resolve via ``DepthAnything3.from_pretrained``: pass a Hugging Face
repo id (e.g. ``depth-anything/DA3-LARGE``, cached under
``~/.cache/huggingface``) or a local directory containing
``model.safetensors`` + ``config.json``.
"""

import os
import sys

from epo import REPO_ROOT

# Make the pristine Depth-Anything-3 clone importable as
# ``depth_anything_3``, regardless of caller CWD.
_p = os.path.join(REPO_ROOT, "third_party", "depth_anything_3", "src")
if _p not in sys.path:
    sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from depth_anything_3.api import DepthAnything3  # noqa: E402

from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402
from epo.wrapper.sparse_attention import setup_sparse  # noqa: E402

# DA3's input normalisation (``InputProcessor.NORMALIZE``, ImageNet statistics).
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


class DA3Wrapper(BaseWrapper):
    """Wrapper class for Depth Anything 3 to perform 3D reconstruction.

    Its input (:meth:`BaseWrapper._load_inputs`): ``"aspect"`` is DA3's own
    ``upper_bound_resize`` shape (aspect ratio kept, long side 504, sides
    rounded to multiples of 14); ``"square"`` a black-padded 504 square.
    """

    PATCH = 14
    # DA3's ``process_res``: the long side of its input.
    ASPECT_LONG_SIDE = 504
    SQUARE_SIDE = 504
    # ``upper_bound_resize`` resizes without cropping.
    ASPECT_FIT = "stretch"
    # The intrinsics are decoded from a field of view about the input's centre.
    CENTRED_PRINCIPAL_POINT = True
    # A percentile of the confidence (see _conf_mask).
    CONF_THRES = 40.0
    FRAMING = {"uniform": "aspect", "mixed": "square"}

    def __init__(
        self,
        model_path: str = "depth-anything/DA3-LARGE",
        cuda_id: int = 0,
        seed: int = 42,
        oom_safe: bool = False,
        framing: str = "auto",
        inference: str = "triton",
        sparse=None,
    ):
        """Initialize the DA3 wrapper.

        Args:
            model_path: Hugging Face repo id (e.g. ``depth-anything/DA3-LARGE``)
                or local directory with ``model.safetensors`` + ``config.json``,
                resolved via ``DepthAnything3.from_pretrained``.
            cuda_id: CUDA device index (CPU fallback if unavailable).
            seed: Random seed for reproducibility.
            oom_safe: Unused (no BA path); kept for interface parity.
            framing: The input: ``"aspect"``, ``"square"`` or ``"auto"``
                (by the scene's aspect ratios, ``FRAMING``); see
                :meth:`BaseWrapper._load_inputs`.
            inference: ``"triton_fast"``: the global layers above
                ``sparse.min_tokens`` tokens attend sparsely (each query
                reads a selection of the keys, approximate;
                :mod:`wrapper.sparse_attention`). ``"triton"`` / ``"torch"``:
                the model's own attention everywhere (this wrapper has no
                exact kernels of its own).
            sparse: :class:`wrapper.sparse_attention.SparseAttention`
                settings of ``"triton_fast"``; its defaults when ``None``.
        """
        self.model_path = model_path
        self.seed = seed
        self._set_seed(seed)
        self.oom_safe = oom_safe
        self._set_framing(framing)

        self.device = torch.device(
            f"cuda:{cuda_id}" if torch.cuda.is_available() else "cpu"
        )

        self.model = self._load_model(self.model_path)
        # DA3's backbone attends over all views in its odd blocks from
        # alt_start on; every view starts with its camera (cls) token and
        # registers.
        vit = self.model.model.backbone.pretrained
        self.sparse = setup_sparse(
            inference, sparse,
            [
                blk.attn
                for i, blk in enumerate(vit.blocks)
                if vit.alt_start != -1 and i >= vit.alt_start and i % 2 == 1
            ],
            1 + vit.num_register_tokens,
        )  # fmt: skip

        print(f"DA3Wrapper initialized on {self.device}")

    def _load_model(self, model_path: str) -> DepthAnything3:
        """Load DA3 from a Hugging Face repo id or a local weights directory."""
        self._announce_weights(model_path)
        model = DepthAnything3.from_pretrained(model_path)
        model.eval()
        model = model.to(self.device)
        return model

    def _aspect_canvas(self, width: int, height: int) -> tuple[int, int]:
        """DA3's ``upper_bound_resize`` shape for a ``width x height`` image.

        The long side scaled to ``ASPECT_LONG_SIDE`` and each side rounded to
        whole pixels, then to the nearest multiple of ``PATCH`` (ties round
        up), as ``InputProcessor._resize_longest_side`` +
        ``_make_divisible_by_resize``. The generic rule rounds once, half to
        even, and differs on some short sides.
        """
        scale = self.ASPECT_LONG_SIDE / max(width, height)
        p = self.PATCH

        def nearest_multiple(x: int) -> int:
            down = (x // p) * p
            up = down + p
            return max(p, up if up - x <= x - down else down)

        new_w = max(1, int(round(width * scale)))
        new_h = max(1, int(round(height * scale)))
        return nearest_multiple(new_h), nearest_multiple(new_w)

    def _run_model(self, images: torch.Tensor) -> dict:
        """DA3 on the input batch: numpy extrinsic (S, 3, 4) world-to-camera,
        intrinsic (S, 3, 3), depth (S, H, W) and confidence (S, H, W), all on
        the input's pixel grid.

        Reproduces ``DepthAnything3.inference`` after its resize: ImageNet
        normalisation, one ``(1, S, 3, H, W)`` batch, then
        ``DepthAnything3.forward`` (the network under DA3's own autocast).
        """
        mean = torch.tensor(_MEAN, device=images.device).view(1, 3, 1, 1)
        std = torch.tensor(_STD, device=images.device).view(1, 3, 1, 1)
        x = ((images.float() - mean) / std)[None]
        with torch.no_grad():
            output = self.model.forward(x, None, None, [], False)
        # DA3's OutputProcessor: drop the batch axis (and the depth's channel).
        extrinsic = output["extrinsics"].squeeze(0)[:, :3, :4]
        out = {
            "extrinsic": extrinsic.float().cpu().numpy(),
            "intrinsic": output["intrinsics"].squeeze(0).float().cpu().numpy(),
            "depth_map": output["depth"].squeeze(0).squeeze(-1).float().cpu().numpy(),
            "depth_conf": output["depth_conf"].squeeze(0).float().cpu().numpy(),
        }
        assert out["depth_map"].shape[-2:] == tuple(images.shape[-2:]), (
            f"DA3 depth {out['depth_map'].shape[-2:]} is not on the input's "
            f"grid {tuple(images.shape[-2:])}"
        )
        del output, x
        torch.cuda.empty_cache()
        return out

    def _conf_mask(self, preds: dict, conf_thres: float) -> np.ndarray:
        """Depth validity + a confidence *percentile* (DA3's own convention)."""
        depth_map = preds["depth_map"]
        conf_thresh = np.percentile(preds["depth_conf"], conf_thres)
        mask = np.isfinite(depth_map) & (depth_map > 0)
        return mask & (preds["depth_conf"] >= conf_thresh)


if __name__ == "__main__":
    DA3Wrapper._cli_main(default_model_path="depth-anything/DA3-LARGE")
