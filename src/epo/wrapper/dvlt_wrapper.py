"""DVLT (Déjà View) wrapper for EPO.

Runs against the unmodified ``third_party/dvlt`` checkout (nv-tlabs/dvlt).
The images enter the network through the shared loader
(:meth:`BaseWrapper._load_inputs`); this module holds what is specific to
DVLT:

- Its input: patch 14 and a 504 px long side. The ``"aspect"`` canvas is
  DVLT's own (``dvlt.util.preprocess.preprocess_images``): the long side
  resized to 504, each side centre-cropped down to a multiple of 14.
- The pose comes out camera-to-world and is inverted to COLMAP's
  world-to-camera; the principal point is the one DVLT fits to its rays.
- DVLT has a strong landscape prior: portrait input breaks its intrinsics
  and pose fit (AUC@5 1.3 vs 68.3 on terrasky3D's munich_frauenkirche).
  Portrait frames are therefore rotated 90 degrees counter-clockwise for the
  network and every prediction is rotated back (:meth:`DVLTWrapper._run_model`).
- No bundle adjustment (``use_ba=True`` raises).

Used via ``from epo.wrapper.dvlt_wrapper import DVLTWrapper``.
"""

import os
import sys

from epo import REPO_ROOT

# Make the pristine dvlt checkout importable as ``dvlt``, regardless of caller
# CWD.
_p = os.path.join(REPO_ROOT, "third_party", "dvlt", "src")
if _p not in sys.path:
    sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from accelerate import PartialState  # noqa: E402
from dvlt.common.constants import DataField, PredictionField  # noqa: E402
from dvlt.model.dvlt.model import DVLT  # noqa: E402

from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402
from epo.wrapper.sparse_attention import setup_sparse  # noqa: E402

# In-plane camera rotation of a 90 degree counter-clockwise image rotation:
# pixel (x, y) of a W-wide image goes to (y, W - x), so the virtual camera's
# axes are X' = Y, Y' = -X, Z' = Z, i.e. x'_c = A @ x_c.
_ROT90_CCW = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


class DVLTWrapper(BaseWrapper):
    """DVLT on EPO's shared input framing.

    ``"aspect"`` is DVLT's own input (504 px long side, each side cropped to
    a multiple of 14); ``"square"`` a black-padded 504 px square.
    """

    PATCH = 14
    ASPECT_LONG_SIDE = 504
    ASPECT_FIT = "crop"
    SQUARE_SIDE = 504
    CENTRED_PRINCIPAL_POINT = False
    CONF_THRES = 2.5
    FRAMING = {"uniform": "aspect", "mixed": "square"}

    def __init__(
        self,
        model_path: str,
        cuda_id: int = 0,
        seed: int = 42,
        oom_safe: bool = False,
        framing: str = "auto",
        inference: str = "triton",
        sparse=None,
    ):
        """Initialize the DVLT wrapper.

        Args:
            model_path: DVLT weights: a local file/directory, a URL, or a
                Hugging Face Hub repo id (the release checkpoint is
                ``"nvidia/dvlt"``).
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
        self._set_framing(framing)
        self.model_path = model_path
        self.seed = seed
        self._set_seed(seed)
        self.oom_safe = oom_safe

        self.device = torch.device(
            f"cuda:{cuda_id}" if torch.cuda.is_available() else "cpu"
        )
        self.dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
            else torch.float16
        )

        if torch.cuda.is_available():
            torch.backends.cudnn.enabled = True
            # benchmark stays off: cuDNN re-tunes per distinct batch size S and
            # measured no steady-state gain, only ~1.4 s on the first forward.
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False

        # dvlt logs through accelerate's logger, which requires the accelerate
        # state to exist; a bare PartialState() is enough (no Accelerator).
        PartialState()

        self.model = self._load_model(self.model_path)
        net = self.model.model  # the network inside DVLT's pipeline object
        self.sparse = setup_sparse(
            inference, sparse,
            [blk.global_attn.attn for blk in net.recurrent_blocks],
            net.patch_start_idx,
        )  # fmt: skip
        print(f"DVLTWrapper initialized on {self.device} with dtype {self.dtype}")

    def _load_model(self, model_path: str) -> DVLT:
        """Load the DVLT model from a local path, URL, or HF Hub repo id."""
        self._announce_weights(model_path)
        # The release checkpoint carries the DINOv2 patch-embed weights
        # (load_pretrained is strict), so the separate hub download is skipped.
        # decode_chunk_size: frames decoded per chunk in the fp32 ray/depth
        # heads (results are identical); the default 128 runs out of memory
        # on a 24 GB GPU with 150 4:3 frames.
        model = DVLT(
            img_size=self.ASPECT_LONG_SIDE,
            patch_size=self.PATCH,
            load_patch_embed_weights=False,
            decode_chunk_size=32,
        )
        model.load_pretrained(model_path, strict=True)
        model.model.eval()
        model.model.to(self.device)
        return model

    def _aspect_canvas(self, width: int, height: int) -> tuple[int, int]:
        """DVLT's input shape for a ``width x height`` image.

        As ``preprocess_images``: the long side resized to
        ``ASPECT_LONG_SIDE`` (sides rounded to whole pixels), then each side
        floored to a multiple of ``PATCH``.
        """
        scale = self.ASPECT_LONG_SIDE / max(width, height)
        h = max(self.PATCH, int(round(height * scale)) // self.PATCH * self.PATCH)
        w = max(self.PATCH, int(round(width * scale)) // self.PATCH * self.PATCH)
        return h, w

    def _load_inputs(self, image_paths: list[str], device=None):
        """:meth:`BaseWrapper._load_inputs`, keeping the frames' ``coords``
        for :meth:`_run_model`'s per-frame rotation on a square canvas.
        """
        images, coords, canvas, framing = super()._load_inputs(image_paths, device)
        self._input_coords = coords
        return images, coords, canvas, framing

    def _portrait_frames(self, num_frames: int, canvas_hw) -> np.ndarray:
        """Which frames the network sees rotated to landscape.

        On a portrait canvas every frame (the batch shares one shape); on a
        square canvas each frame whose image is portrait inside it; on a
        landscape canvas none.
        """
        H, W = canvas_hw
        if H > W:
            return np.ones(num_frames, dtype=bool)
        coords = getattr(self, "_input_coords", None)
        if H < W or coords is None or len(coords) != num_frames:
            return np.zeros(num_frames, dtype=bool)
        x1, y1, x2, y2 = (np.asarray(coords)[:, k] for k in range(4))
        return (np.minimum(y2, H) - np.maximum(y1, 0)) > (
            np.minimum(x2, W) - np.maximum(x1, 0)
        )

    def _run_model(self, images: torch.Tensor) -> dict:
        """DVLT on the input batch.

        ``images`` is ``(S, 3, H, W)`` in ``[0, 1]``, the network's own input
        range (its ImageNet normalisation is internal). Portrait frames
        (:meth:`_portrait_frames`) are rotated 90 degrees counter-clockwise
        first; the predictions are rotated back, so every output is on the
        canvas grid: extrinsic (S, 3, 4) world-to-camera, intrinsic (S, 3, 3),
        depth and confidence (S, H, W).
        """
        S, _, H, W = images.shape
        rotated = self._portrait_frames(S, (H, W))
        net_in = images
        if rotated.all():
            net_in = torch.rot90(images, k=1, dims=(-2, -1))
        elif rotated.any():  # square canvas: per frame, the shape is kept
            idx = torch.as_tensor(np.flatnonzero(rotated), device=images.device)
            net_in = images.clone()
            net_in[idx] = torch.rot90(images[idx], k=1, dims=(-2, -1))

        batch = {DataField.IMAGES: net_in[None]}
        with torch.no_grad():
            with torch.amp.autocast(device_type=self.device.type, dtype=self.dtype):
                predictions = self.model.predict(batch, accelerator=None)
        cameras = predictions[PredictionField.CAMERAS][0]
        c2w = cameras.camera_to_worlds.float().cpu().numpy()
        intrinsic = cameras.get_intrinsics_matrices().float().cpu().numpy()
        depth = predictions[PredictionField.DEPTHS][0].float()
        conf = predictions[PredictionField.DEPTHS_CONF][0].float()
        del predictions, batch, net_in

        # Maps back to the canvas' orientation (inverse rotation: clockwise).
        if rotated.all():
            depth = torch.rot90(depth, k=-1, dims=(-2, -1))
            conf = torch.rot90(conf, k=-1, dims=(-2, -1))
        elif rotated.any():
            idx = torch.as_tensor(np.flatnonzero(rotated), device=depth.device)
            depth[idx] = torch.rot90(depth[idx], k=-1, dims=(-2, -1))
            conf[idx] = torch.rot90(conf[idx], k=-1, dims=(-2, -1))
        depth_map = depth.cpu().numpy()
        depth_conf = conf.cpu().numpy()
        del depth, conf

        # c2w -> w2c (T_cw): R' = R^T, t' = -R^T t.
        R_T = c2w[:, :3, :3].transpose(0, 2, 1)
        extrinsic = np.concatenate(
            [R_T, -np.einsum("sij,sj->si", R_T, c2w[:, :3, 3])[..., None]], axis=-1
        )

        # A rotated frame's camera is the virtual landscape one: R = A^T R',
        # t = A^T t' (the world frame is untouched); fx = fy', fy = fx',
        # cx = W - cy', cy = cx'.
        for i in np.flatnonzero(rotated):
            extrinsic[i] = _ROT90_CCW.T @ extrinsic[i]
            fx, fy = intrinsic[i, 0, 0], intrinsic[i, 1, 1]
            cx, cy = intrinsic[i, 0, 2], intrinsic[i, 1, 2]
            intrinsic[i, 0, 0], intrinsic[i, 1, 1] = fy, fx
            intrinsic[i, 0, 2], intrinsic[i, 1, 2] = W - cy, cx

        torch.cuda.empty_cache()
        return {
            "extrinsic": extrinsic,
            "intrinsic": intrinsic,
            "depth_map": depth_map,
            "depth_conf": depth_conf,
        }

    def _conf_mask(self, preds: dict, conf_thres: float) -> np.ndarray:
        """Absolute confidence threshold, inside each frame's image.

        Pixels of a framed input's black padding (outside its ``coords``
        box) give no points.
        """
        mask = preds["depth_conf"] >= conf_thres
        H, W = mask.shape[-2:]
        coords = np.asarray(preds["coords"])
        ys = np.arange(H)[None, :] + 0.5
        xs = np.arange(W)[None, :] + 0.5
        in_y = (ys >= coords[:, 1:2]) & (ys <= coords[:, 3:4])
        in_x = (xs >= coords[:, 0:1]) & (xs <= coords[:, 2:3])
        return mask & in_y[:, :, None] & in_x[:, None, :]


if __name__ == "__main__":
    DVLTWrapper._cli_main(default_model_path="nvidia/dvlt")
