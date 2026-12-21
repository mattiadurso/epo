"""Standalone Pi3X (π³-X) wrapper for EPO.

Drop-in replacement for ``VGGTWrapper`` backed by the pristine yyfz/Pi3
clone at ``third_party/pi3``. Same ``forward()`` signature and
``(ff_data, reconstruction, depths)`` return, so the two wrappers swap 1:1:

    from epo.wrapper.pi3x_wrapper import Pi3XWrapper

    model = Pi3XWrapper("yyfz233/Pi3X")
    ff_data, reconstruction, depths = model.forward(images_path, output_path)

The images enter the network through the shared loader
(:meth:`BaseWrapper._load_inputs`). Differences from VGGT worth knowing:

- The ``"aspect"`` canvas is Pi3's own size rule
  (``pi3.utils.basic.load_images_as_tensor``): the area scaled to about
  255k pixels, each side a multiple of 14, shrunk until it fits the budget;
  the image is resized to it without cropping. The ``"square"`` canvas is a
  504-pixel square of about the same budget.
- The model predicts metric-scaled camera-to-world poses (OpenCV); the
  wrapper inverts them to world-to-camera for EPO/COLMAP.
- There is no depth head: z-depth comes from the metric-scaled per-pixel
  camera-frame points (``local_points``). Intrinsics are recovered from
  the point-ray field with a centred principal point.
- Confidence is a logit map; the wrapper stores ``sigmoid(conf)`` and the
  sparse cloud keeps pixels with probability > ``CONF_THRES`` (0.1, the
  repo demo's threshold) that also survive the repo's depth/normal edge
  filter.
- Only the feed-forward path exists: ``use_ba=True`` raises
  ``NotImplementedError``.

Weights resolve via ``Pi3X.from_pretrained``: pass a Hugging Face repo id
(default ``yyfz233/Pi3X``, cached under ``~/.cache/huggingface``).
"""

import os
import sys

from epo import REPO_ROOT

# Make the pristine Pi3 clone importable as ``pi3``, regardless of CWD.
_p = os.path.join(REPO_ROOT, "third_party", "pi3")
if _p not in sys.path:
    sys.path.insert(0, _p)

import contextlib  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from pi3.models.pi3x import Pi3X  # noqa: E402
from pi3.utils.geometry import (  # noqa: E402
    depth_normal_edge,
    recover_intrinsic_from_rays_d,
    se3_inverse,
)

from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402
from epo.wrapper.sparse_attention import setup_sparse  # noqa: E402


class Pi3XWrapper(BaseWrapper):
    """Wrapper class for Pi3X to perform 3D reconstruction.

    Its input (:meth:`BaseWrapper._load_inputs`): ``"aspect"`` is Pi3's own
    uniform size (aspect ratio kept, about 255k pixels in 14-pixel patches,
    the image stretched to it); ``"square"`` a black-padded 504-pixel square.
    """

    PATCH = 14
    # Pi3's pixel budget (``load_images_as_tensor`` PIXEL_LIMIT).
    ASPECT_PIXELS = 255_000
    # The largest multiple of PATCH whose square fits ASPECT_PIXELS.
    SQUARE_SIDE = 504
    ASPECT_FIT = "stretch"
    # Intrinsics are recovered with the principal point forced to the centre.
    CENTRED_PRINCIPAL_POINT = True
    # Sigmoid-probability threshold of the sparse cloud (the repo demo's).
    CONF_THRES = 0.1
    FRAMING = {"uniform": "aspect", "mixed": "square"}

    def __init__(
        self,
        model_path: str = "yyfz233/Pi3X",
        cuda_id: int = 0,
        seed: int = 42,
        oom_safe: bool = False,
        framing: str = "auto",
        inference: str = "triton",
        sparse=None,
    ):
        """Initialize the Pi3X wrapper.

        Args:
            model_path: Hugging Face repo id (e.g. ``yyfz233/Pi3X``) resolved
                via ``Pi3X.from_pretrained``.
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
        self._set_framing(framing)
        self.model_path = model_path
        self.seed = seed
        self._set_seed(seed)
        self.oom_safe = oom_safe

        self.device = torch.device(
            f"cuda:{cuda_id}" if torch.cuda.is_available() else "cpu"
        )

        self.model = self._load_model(self.model_path)
        # Pi3X's decoder alternates frame (even) and global (odd) blocks.
        self.sparse = setup_sparse(
            inference, sparse,
            [blk.attn for i, blk in enumerate(self.model.decoder) if i % 2 == 1],
            self.model.patch_start_idx,
        )  # fmt: skip

        print(f"Pi3XWrapper initialized on {self.device}")

    def _load_model(self, model_path: str) -> Pi3X:
        """Load Pi3X from a Hugging Face repo id (image-only branch)."""
        self._announce_weights(model_path)
        model = Pi3X.from_pretrained(model_path).eval()
        # No pose/depth/intrinsic conditions are ever fed, so drop the
        # multimodal branch to save memory (repo demo does the same).
        model.disable_multimodal()
        model = model.to(self.device)
        return model

    def _aspect_canvas(self, width: int, height: int) -> tuple[int, int]:
        """``(h, w)`` of Pi3's own uniform size for a ``width x height`` image.

        ``pi3.utils.basic.load_images_as_tensor``: scale the area to
        ``ASPECT_PIXELS``, round each side to a multiple of ``PATCH``, then
        shrink one side (the one rounding stretched more) until the area fits
        the budget again.
        """
        patch = self.PATCH
        area = width * height
        scale = (self.ASPECT_PIXELS / area) ** 0.5 if area > 0 else 1.0
        w_target, h_target = width * scale, height * scale
        k, m = round(w_target / patch), round(h_target / patch)
        while (k * patch) * (m * patch) > self.ASPECT_PIXELS:
            if k / m > w_target / h_target:
                k -= 1
            else:
                m -= 1
        return max(1, m) * patch, max(1, k) * patch

    def _run_model(self, images: torch.Tensor) -> dict:
        """Pi3X on the ``(S, 3, H, W)`` input batch (values in ``[0, 1]``).

        The model normalises the images itself; it runs under the repo demo's
        autocast (bfloat16 from Ampere on, else float16). Returns numpy arrays
        on the canvas grid: ``extrinsic`` (S, 3, 4) world-to-camera,
        ``intrinsic`` (S, 3, 3), ``depth_map`` / ``depth_conf`` (S, H, W),
        ``points`` (S, H, W, 3) world coordinates and ``edge_mask`` (S, H, W),
        True at depth/normal discontinuities.
        """
        autocast = contextlib.nullcontext()
        if self.device.type == "cuda":
            major = torch.cuda.get_device_capability(self.device)[0]
            dtype = torch.bfloat16 if major >= 8 else torch.float16
            autocast = torch.amp.autocast("cuda", dtype=dtype)
        with torch.no_grad(), autocast:
            res = self.model(imgs=images[None])

        local_points = res["local_points"].float()  # (1, S, H, W, 3), metric
        conf_prob = torch.sigmoid(res["conf"][0, ..., 0].float())  # (S, H, W)

        # Repo-demo mask: drop depth/normal discontinuities (used only for
        # the sparse cloud; the dense depth map stays untouched).
        edge_mask = depth_normal_edge(
            local_points, rtol=0.03, mask=(conf_prob > self.CONF_THRES)[None]
        )[0]

        # Intrinsics from the point-ray field, centred principal point
        # (mirrors example_mm.py).
        intrinsic = recover_intrinsic_from_rays_d(
            F.normalize(local_points, dim=-1), force_center_principal_point=True
        )[0]
        extrinsic = se3_inverse(res["camera_poses"][0].float())[:, :3, :4]

        out = {
            "extrinsic": extrinsic.cpu().numpy().astype(np.float32),
            "intrinsic": intrinsic.cpu().numpy().astype(np.float32),
            "depth_map": local_points[0, ..., 2].cpu().numpy().astype(np.float32),
            "depth_conf": conf_prob.cpu().numpy().astype(np.float32),
            "points": res["points"][0].float().cpu().numpy().astype(np.float32),
            "edge_mask": edge_mask.cpu().numpy(),
        }
        del res, local_points, conf_prob, edge_mask
        torch.cuda.empty_cache()
        return out

    def _conf_mask(self, preds: dict, conf_thres: float) -> np.ndarray:
        """Depth validity + sigmoid probability + Pi3X's depth/normal edge filter."""
        depth_map = preds["depth_map"]
        mask = np.isfinite(depth_map) & (depth_map > 0)
        mask &= preds["depth_conf"] > conf_thres
        return mask & ~preds["edge_mask"]


if __name__ == "__main__":
    Pi3XWrapper._cli_main(default_model_path="yyfz233/Pi3X")
