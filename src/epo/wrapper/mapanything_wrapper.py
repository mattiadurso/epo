"""Standalone MapAnything wrapper for EPO.

Backed by the pristine facebookresearch/map-anything checkout at
``third_party/mapanything``. Same ``forward()`` signature and
``(ff_data, reconstruction, depths)`` return as every wrapper:

    from epo.wrapper.mapanything_wrapper import MapAnythingWrapper

    model = MapAnythingWrapper("facebook/map-anything")
    ff_data, reconstruction, depths = model.forward(images_path, output_path)

The images are loaded and framed by :meth:`BaseWrapper._load_inputs`; this
module normalises the framed batch as MapAnything's own loader does and runs
``MapAnything.infer``. Notes:

- ``"aspect"`` reproduces MapAnything's ``fixed_mapping`` preprocessing: the
  canvas is the library's 518-set size for the closest aspect-ratio bucket
  and the image covers it (isotropic resize, centred crop).
- Poses come out camera-to-world (OpenCV) and are inverted to
  world-to-camera. Outputs are metric; the principal point is predicted.
- Dense depth is kept raw (``apply_mask=False``); the sparse cloud is
  filtered by the model's non-ambiguous mask and a confidence percentile.
- Only the feed-forward path exists: ``use_ba=True`` raises
  ``NotImplementedError``.

Weights resolve via ``MapAnything.from_pretrained``: pass a Hugging Face
repo id (default ``facebook/map-anything``; the Apache-licensed variant is
``facebook/map-anything-apache``).
"""

import os
import sys

from epo import REPO_ROOT
from epo.wrapper.deps import ensure_deps

# epo.online and epo.reloc may import this module directly: a clone without
# --recursive gets the submodule before it is imported.
ensure_deps("mapanything")

# EPO's own submodule must be the ``mapanything`` imported, ahead of any other
# install in the environment (e.g. an editable install of another checkout).
# A copy imported from elsewhere before this module is dropped so the import
# below resolves to the submodule.
_MAPANYTHING_ROOT = os.path.join(REPO_ROOT, "third_party", "mapanything")
if _MAPANYTHING_ROOT in sys.path:
    sys.path.remove(_MAPANYTHING_ROOT)
sys.path.insert(0, _MAPANYTHING_ROOT)
_loaded = getattr(sys.modules.get("mapanything"), "__file__", None)
if _loaded and not os.path.abspath(_loaded).startswith(_MAPANYTHING_ROOT + os.sep):
    for _name in [n for n in sys.modules if n.split(".")[0] == "mapanything"]:
        del sys.modules[_name]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mapanything.models import MapAnything  # noqa: E402

from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402
from epo.wrapper.sparse_attention import setup_sparse  # noqa: E402


class MapAnythingWrapper(BaseWrapper):
    """Wrapper class for MapAnything to perform 3D reconstruction.

    Its input (:meth:`BaseWrapper._load_inputs`): ``"aspect"`` is
    MapAnything's own ``fixed_mapping`` size for the image's aspect ratio
    (518 x 336 for 3:2), covered and centre-cropped; ``"square"`` a
    black-padded 518 square.
    """

    PATCH = 14
    SQUARE_SIDE = 518
    ASPECT_FIT = "crop"
    # MapAnything's resolution set of the "fixed_mapping" sizes.
    RESOLUTION_SET = 518
    FRAMING = {"uniform": "aspect", "mixed": "square"}
    # Percentile of the confidence below which pixels leave the sparse cloud
    # (MapAnything's README filtering default).
    CONF_THRES = 10.0

    def __init__(
        self,
        model_path: str = "facebook/map-anything",
        cuda_id: int = 0,
        seed: int = 42,
        oom_safe: bool = False,
        framing: str = "auto",
        inference: str = "triton",
        sparse=None,
    ):
        """Initialize the MapAnything wrapper.

        Args:
            model_path: Hugging Face repo id (e.g. ``facebook/map-anything``)
                resolved via ``MapAnything.from_pretrained``.
            cuda_id: CUDA device index (CPU fallback if unavailable).
            seed: Random seed for reproducibility.
            oom_safe: Part of the shared wrapper interface; inert here.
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
        import mapanything

        self._set_framing(framing)
        self.model_path = model_path
        self.seed = seed
        self._set_seed(seed)
        self.oom_safe = oom_safe

        self.device = torch.device(
            f"cuda:{cuda_id}" if torch.cuda.is_available() else "cpu"
        )

        self.model = self._load_model(self.model_path)
        self.sparse = self._sparse_attention(inference, sparse)

        print(
            f"MapAnythingWrapper initialized on {self.device} "
            f"(mapanything from {os.path.dirname(mapanything.__file__)})"
        )

    def _sparse_attention(self, inference, sparse):
        """:func:`wrapper.sparse_attention.setup_sparse` for MapAnything.

        Its information-sharing transformer takes every view's patches
        followed by the view's encoder registers, then the scale token(s)
        after all views; it alternates global (even) and frame (odd) blocks.
        The registers and scale tokens are the special tokens; their counts
        are read from the transformer's input at every forward.
        """
        info = self.model.info_sharing
        counts = {}

        def note(module, args):
            inp = args[0]
            per_view = inp.additional_input_tokens_per_view
            extra = inp.additional_input_tokens
            counts["view"] = 0 if per_view is None else per_view[0].shape[2]
            counts["extra"] = 0 if extra is None else extra.shape[2]

        def layout(n, frames, device):
            if "view" not in counts or frames is None:
                raise LookupError("the token layout is unknown")
            t, e = counts["view"], counts["extra"]
            if (n - e) % frames:
                raise LookupError("the token layout is unknown")
            per = (n - e) // frames
            start = torch.arange(frames, device=device)[:, None] * per + per - t
            regs = (start + torch.arange(t, device=device)).flatten()
            return torch.cat((regs, torch.arange(n - e, n, device=device)))

        blocks = info.self_attention_blocks
        alternating = "Alternating" in type(info).__name__
        modules = [
            b.attn for i, b in enumerate(blocks) if not alternating or i % 2 == 0
        ]
        info.register_forward_pre_hook(note)
        return setup_sparse(inference, sparse, modules, layout)

    def _load_model(self, model_path: str) -> MapAnything:
        """Load MapAnything from a Hugging Face repo id."""
        self._announce_weights(model_path)
        model = MapAnything.from_pretrained(model_path)
        model = model.to(self.device)
        model.eval()
        return model

    def _aspect_canvas(self, width: int, height: int) -> tuple[int, int]:
        """MapAnything's ``fixed_mapping`` size for a ``width x height`` image:
        the ``RESOLUTION_SET`` size of the closest aspect-ratio bucket
        (``find_closest_aspect_ratio`` of ``mapanything.utils.image``).
        """
        from mapanything.utils.image import find_closest_aspect_ratio

        w, h = find_closest_aspect_ratio(width / height, self.RESOLUTION_SET)
        return int(h), int(w)

    def _run_model(self, images: torch.Tensor) -> dict:
        """MapAnything on the input batch, one view per image.

        The views are built as ``mapanything.utils.image.load_images`` builds
        them after its resize: the image normalised with the encoder's
        ``data_norm_type`` statistics, plus ``true_shape``, ``idx`` and
        ``instance``. Returns numpy ``extrinsic`` (S, 3, 4) world-to-camera,
        ``intrinsic`` (S, 3, 3), ``depth_map`` (z-depth) / ``depth_conf``
        (S, H, W), ``points`` (S, H, W, 3) world points and ``valid_mask``
        (S, H, W), the non-ambiguous mask :meth:`_conf_mask` reads.
        """
        from uniception.models.encoders.image_normalizations import (
            IMAGE_NORMALIZATION_DICT,
        )

        norm_type = getattr(self.model.encoder, "data_norm_type", "dinov2")
        stats = IMAGE_NORMALIZATION_DICT[norm_type]
        mean = stats.mean.to(images.device).view(1, 3, 1, 1)
        std = stats.std.to(images.device).view(1, 3, 1, 1)
        normalised = (images.float() - mean) / std
        true_shape = np.int32([images.shape[-2:]])
        views = [
            {
                "img": normalised[i : i + 1],
                "true_shape": true_shape,
                "idx": i,
                "instance": str(i),
                "data_norm_type": [norm_type],
            }
            for i in range(len(images))
        ]
        with torch.no_grad():
            predictions = self.model.infer(
                views,
                memory_efficient_inference=True,
                use_amp=True,
                amp_dtype="bf16",
                apply_mask=False,  # keep dense depth raw; mask only the cloud
                apply_confidence_mask=False,
            )

        def stack(key, index=(0,)):
            arrays = [p[key][index].float().cpu().numpy() for p in predictions]
            return np.stack(arrays).astype(np.float32)

        c2w = stack("camera_poses")
        r_wc = c2w[:, :3, :3].transpose(0, 2, 1)
        t_wc = -np.einsum("sij,sj->si", r_wc, c2w[:, :3, 3])
        out = {
            "extrinsic": np.concatenate([r_wc, t_wc[..., None]], axis=2),
            "intrinsic": stack("intrinsics"),
            "depth_map": stack("depth_z", (0, ..., 0)),
            "depth_conf": stack("conf"),
            "valid_mask": stack("non_ambiguous_mask") > 0,
            "points": stack("pts3d"),
        }
        del normalised
        torch.cuda.empty_cache()
        return out

    def _conf_mask(self, preds: dict, conf_thres: float) -> np.ndarray:
        """Depth validity + the model's non-ambiguous mask + a confidence percentile."""
        depth_map = preds["depth_map"]
        conf_thresh = np.percentile(preds["depth_conf"], conf_thres)
        mask = np.isfinite(depth_map) & (depth_map > 0)
        mask &= preds["valid_mask"]
        return mask & (preds["depth_conf"] >= conf_thresh)


if __name__ == "__main__":
    MapAnythingWrapper._cli_main(default_model_path="facebook/map-anything")
