"""VGGT wrapper for EPO.

Runs against the unmodified facebookresearch/vggt submodule: the model, heads,
geometry and tracker come from the ``vggt`` package; the image loading
(:meth:`BaseWrapper._load_inputs`) and the NumPy to pycolmap conversion
(``to_colmap``) are EPO's own.

Imported as ``from epo.wrapper.vggt_wrapper import VGGTWrapper``.
"""

import os
import sys

from epo import REPO_ROOT

# Make the pristine vggt submodule importable as ``vggt``, regardless of caller
# CWD.
_p = os.path.join(REPO_ROOT, "third_party", "vggt")
if _p not in sys.path:
    sys.path.insert(0, _p)

import gc  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pycolmap  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

from epo.helpers.load import load_frames  # noqa: E402
from epo.wrapper.base_wrapper import BaseWrapper  # noqa: E402
from epo.wrapper.sparse_attention import setup_sparse  # noqa: E402
from epo.wrapper.to_colmap import build_with_tracks  # noqa: E402

# NOTE: `predict_tracks` (the only user of lightglue, via vggt.dependency.
# vggsfm_utils) is imported lazily inside `_reconstruct_with_ba` so the default
# non-BA / EPO path — and importing this module — never requires lightglue.


class VGGTWrapper(BaseWrapper):
    """Wrapper class for VGGT model to perform 3D reconstruction from images.

    Its input (:meth:`BaseWrapper._load_inputs`): ``"square"`` is VGGT's own
    black-padded 518 px square; ``"aspect"`` keeps the aspect ratio with a
    518 px long side (VGGT's ``"crop"`` loader without the crop).
    """

    SQUARE_SIDE = 518
    ASPECT_LONG_SIDE = 518
    CENTRED_PRINCIPAL_POINT = True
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
        """Initialize the VGGT wrapper.

        Args:
            model_path: Path to the VGGT weights (a local ``.pt`` checkpoint).
                A URL is also accepted and downloaded/cached via ``torch.hub``.
            cuda_id: CUDA device index (CPU fallback if unavailable).
            seed: Random seed for reproducibility.
            oom_safe: Free the model after track prediction (BA path) to save VRAM.
            framing: The input: ``"square"``, ``"aspect"`` or ``"auto"`` (by
                the scene's aspect ratios, ``FRAMING``); the BA path is
                always square.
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

        # Setup device and dtype
        self.device = torch.device(
            f"cuda:{cuda_id}" if torch.cuda.is_available() else "cpu"
        )

        self.dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
            else torch.float16
        )

        # Configure CUDA
        if torch.cuda.is_available():
            torch.backends.cudnn.enabled = True
            # benchmark stays off: cuDNN re-tunes per distinct batch size S (so
            # a batch run pays it per scene) and measured no steady-state gain —
            # only cost, ~5.7s on the first forward here (48 imgs: 13.8 -> 8.2s).
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = False

        # Load model
        self.model = self._load_model(self.model_path)
        agg = self.model.aggregator
        self.sparse = setup_sparse(
            inference, sparse, [blk.attn for blk in agg.global_blocks],
            agg.patch_start_idx,
        )  # fmt: skip

        # Fixed resolutions
        self.vggt_fixed_resolution = 518
        self.img_load_resolution = 768

        print(f"VGGTWrapper initialized on {self.device} with dtype {self.dtype}")

    def _load_model(self, model_path: str) -> VGGT:
        """Load the VGGT model from a local checkpoint file or a URL."""
        self._announce_weights(model_path)
        model = VGGT()
        # mmap reads the tensors straight from the file instead of copying the
        # whole checkpoint through host memory (1.40s -> 0.06s here). It needs a
        # path, so weights that are not on disk yet are downloaded first.
        local_file = self._resolve_weights_file(model_path)
        if local_file is None:
            local_file = self._download_weights(model_path)
        state_dict = torch.load(local_file, map_location="cpu", mmap=True)
        model.load_state_dict(state_dict)
        model.eval()
        model = model.to(self.device)
        return model

    def _run_model(self, images: torch.Tensor) -> dict:
        """VGGT on the input batch: numpy extrinsic (S, 3, 4), intrinsic
        (S, 3, 3), depth (S, H, W) and confidence (S, H, W), on its grid.
        """
        assert len(images.shape) == 4 and images.shape[1] == 3
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=self.dtype):
                images_batch = images[None]
                aggregated_tokens_list, ps_idx = self.model.aggregator(images_batch)
            pose_enc = self.model.camera_head(aggregated_tokens_list)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(
                pose_enc, images_batch.shape[-2:]
            )
            depth_map, depth_conf = self.model.depth_head(
                aggregated_tokens_list, images_batch, ps_idx
            )
        out = {
            "extrinsic": extrinsic.squeeze(0).cpu().numpy(),
            "intrinsic": intrinsic.squeeze(0).cpu().numpy(),
            "depth_map": depth_map.squeeze(0).cpu().numpy().squeeze(-1),
            "depth_conf": depth_conf.squeeze(0).cpu().numpy(),
        }
        del aggregated_tokens_list, ps_idx, pose_enc
        torch.cuda.empty_cache()
        return out

    @torch.no_grad()
    def _reconstruct_with_ba(
        self,
        images: torch.Tensor,
        extrinsic: np.ndarray,
        intrinsic: np.ndarray,
        depth_map: np.ndarray,
        depth_conf: np.ndarray,
        points_3d: np.ndarray,
        max_query_pts: int,
        query_frame_num: int,
        vis_thresh: float,
        max_reproj_error: float,
        shared_camera: bool,
        camera_type: str,
        fine_tracking: bool,
        image_names: list[str] | None = None,
    ):
        """Reconstruct with bundle adjustment."""
        # Lazy import: pulls in lightglue (via vggt.dependency.vggsfm_utils),
        # which is only needed for this BA path.
        from vggt.dependency.track_predict import predict_tracks

        image_size = np.array(images.shape[-2:])
        scale = self.img_load_resolution / self.vggt_fixed_resolution

        # Track establishment timing
        t_track_start = time.time()
        with torch.amp.autocast(device_type="cuda", dtype=self.dtype):
            # Predicting Tracks
            # Using VGGSfM tracker instead of VGGT tracker for efficiency
            # VGGT tracker requires multiple backbone runs to query different frames (this is a problem caused by the training process)
            # Will be fixed in VGGT v2

            # You can also change the pred_tracks to tracks from any other methods
            # e.g., from COLMAP, from CoTracker, or by chaining 2D matches from Lightglue/LoFTR.
            pred_tracks, pred_vis_scores, pred_confs, points_3d, points_rgb = (
                predict_tracks(
                    images,
                    conf=depth_conf,
                    points_3d=points_3d,
                    masks=None,
                    max_query_pts=max_query_pts,
                    query_frame_num=min(query_frame_num, len(images)),
                    keypoint_extractor="aliked+sp",
                    fine_tracking=fine_tracking,
                )
            )
            torch.cuda.empty_cache()
        track_time = time.time() - t_track_start

        # rescale the intrinsic matrix from 518 to 1024
        intrinsic[:, :2, :] *= scale
        track_mask = pred_vis_scores > vis_thresh

        # Reconstruction timing (BA only)
        t_ba_start = time.time()
        reconstruction, valid_track_mask = build_with_tracks(
            points_3d,
            extrinsic,
            intrinsic,
            pred_tracks,
            image_size,
            masks=track_mask,
            max_reproj_error=max_reproj_error,
            shared_camera=shared_camera,
            camera_type=camera_type,
            points_rgb=points_rgb,
            image_names=image_names,
        )

        if reconstruction is None:
            return None, None, track_time, 0.0

        ba_options = pycolmap.BundleAdjustmentOptions()
        ba_options.refine_principal_point = True
        pycolmap.bundle_adjustment(reconstruction, ba_options)
        print("Bundle adjustment skipped (run it later from CLI.)")

        ba_time = time.time() - t_ba_start

        reconstruction_resolution = self.img_load_resolution

        return reconstruction, reconstruction_resolution, track_time, ba_time

    def _rescale_reconstruction(
        self,
        reconstruction,
        base_image_paths: list[str],
        original_coords: np.ndarray,
        img_size: int,
        shift_point2d: bool,
        shared_camera: bool,
    ):
        """Rescale and rename reconstruction to match original images.

        VGGT is the only wrapper with a BA path, so unlike
        ``BaseWrapper._rescale_reconstruction`` this variant also shifts the 2D
        observations BA produced (``shift_point2d``) and can share one camera
        across images. The camera math itself is the shared
        :meth:`_rescale_camera_params` (square/letterboxed convention).
        """
        rescale_camera = {
            camera_id: True for camera_id in reconstruction.cameras.keys()
        }  # rescale all cameras but only once each

        for pyimageid in reconstruction.images:
            pyimage = reconstruction.images[pyimageid]
            pycamera = reconstruction.cameras[pyimage.camera_id]
            pyimage.name = base_image_paths[pyimageid - 1]

            real_image_size = original_coords[pyimageid - 1, -2:]
            resize_ratio = max(real_image_size) / img_size

            if rescale_camera[pyimage.camera_id]:
                pycamera.params = self._rescale_camera_params(
                    pycamera.params, tuple(real_image_size), (img_size, img_size)
                )
                pycamera.width = real_image_size[0]
                pycamera.height = real_image_size[1]

            if shift_point2d:
                top_left = original_coords[pyimageid - 1, :2]
                for point2D in pyimage.points2D:
                    point2D.xy = (point2D.xy - top_left) * resize_ratio

            if shared_camera:
                rescale_camera[pyimage.camera_id] = False

        return reconstruction

    @staticmethod
    def _build_depths(
        depth_map: np.ndarray,
        depth_conf: np.ndarray,
        original_coords: np.ndarray,
        base_image_paths: list[str],
    ) -> dict:
        """Build the ``depths.pth`` dict, recording each frame's letterbox box."""
        from epo.helpers.load import letterbox_content_box

        depths = {}
        for i, img_path in enumerate(base_image_paths):
            stem = Path(img_path).with_suffix("").as_posix()
            depth_hw = torch.from_numpy(np.asarray(depth_map[i]).squeeze()).float()
            conf_hw = torch.from_numpy(np.asarray(depth_conf[i]).squeeze()).float()
            orig_w, orig_h = (int(round(float(v))) for v in original_coords[i, -2:])
            depths[stem] = {
                "depth": depth_hw,
                "confidence": conf_hw,
                "letterbox_box": letterbox_content_box(
                    orig_w, orig_h, depth_hw.shape[-1]
                ),
            }
        return depths

    @torch.no_grad()
    def forward(
        self,
        images_path: str,
        output_path: str,
        max_images: int = 150,
        use_ba: bool = False,
        save_depth: bool = True,
        save: bool | str = True,
        # BA-specific parameters
        max_reproj_error: float = 10.0,
        shared_camera: bool = False,
        camera_type: str = "SIMPLE_PINHOLE",
        vis_thresh: float = 0.3,
        query_frame_num: int = 30,
        max_query_pts: int = 4096,
        fine_tracking: bool = False,
        # Non-BA parameters
        conf_thres_value: float = 2.5,
        max_points_for_colmap: int = 100_000,
        build_ff_data: bool = True,
        intrinsics: dict | None = None,
        prefetch_sizes: tuple[int, ...] = (),
    ):
        """Run VGGT reconstruction on images and save results.

        Args:
            images_path: Path to directory containing images.
            output_path: Path where to save COLMAP reconstruction (text format).
            max_images: Maximum number of images to process (randomly sampled if exceeded).
            use_ba: Whether to use bundle adjustment.
            save_depth: Whether to write ``depths.pth`` (only when ``save``).
            save: Whether to write the reconstruction / depths / timings to disk.
                Set ``False`` to skip all disk I/O for clean benchmarking; the
                returned ``(ff_data, reconstruction, depths)`` can be written by
                the caller afterwards.
            one_camera_per_folder: Whether to assume one camera per folder.
            max_reproj_error: Maximum reprojection error for BA.
            shared_camera: Whether to use shared camera for all images.
            camera_type: Camera type for reconstruction.
            vis_thresh: Visibility threshold for tracks.
            query_frame_num: Number of frames to query for tracking.
            max_query_pts: Maximum number of query points.
            fine_tracking: Use fine tracking (slower but more accurate).
            conf_thres_value: Confidence threshold for depth filtering (without BA).
            max_points_for_colmap: Maximum 3D points for COLMAP (without BA).
            build_ff_data: Whether to build feed-forward data for EPO-LM.
            intrinsics: The known ``3x3`` calibration of every image, in its
                own pixels, by relative image path: the poses and depth are
                then solved again for it (:meth:`_fit_calibration`). Only
                supported with ``use_ba=False``.
            prefetch_sizes: Optional ``(working_size, *also_sizes)`` resized
                from the same decode on background CPU threads.
        """
        if not use_ba:
            return super().forward(
                images_path,
                output_path,
                max_images=max_images,
                save_depth=save_depth,
                save=save,
                conf_thres_value=conf_thres_value,
                max_points_for_colmap=max_points_for_colmap,
                build_ff_data=build_ff_data,
                intrinsics=intrinsics,
                prefetch_sizes=prefetch_sizes,
            )
        if intrinsics is not None:
            raise NotImplementedError(
                f"{type(self).__name__}.forward(use_ba=True) does not support "
                "known intrinsics; use use_ba=False"
            )
        if self.model is None:
            self.__init__(self.model_path)
        os.makedirs(output_path, exist_ok=True)
        timings = {}
        t_total_start = time.time()
        image_paths = self._sample_images(self._find_images(images_path), max_images)
        base_image_paths = [os.path.relpath(path, images_path) for path in image_paths]

        # The tracker reads a larger square than the network's.
        print(f"Loading {len(image_paths)} images...")
        t_start = time.time()
        side = self.img_load_resolution
        images, original_coords = load_frames(
            image_paths, (side, side), "pad", device=self.device
        )
        timings["load_and_preprocess"] = time.time() - t_start

        print("Running VGGT model...")
        t_start = time.time()
        from epo.wrapper.sparse_attention import frames

        res = self.vggt_fixed_resolution
        with frames(len(images)):
            preds = self._run_model(
                F.interpolate(
                    images, size=(res, res), mode="bilinear", align_corners=False
                )
            )
        extrinsic, intrinsic = preds["extrinsic"], preds["intrinsic"]
        depth_map, depth_conf = preds["depth_map"][..., None], preds["depth_conf"]
        points_3d = unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic)
        timings["run_vggt"] = time.time() - t_start

        if self.oom_safe:
            print("OOM-safe mode enabled: freeing VGGT model from memory...")
            del self.model
            gc.collect()
            torch.cuda.empty_cache()
            self.model = None

        print("Running reconstruction with Bundle Adjustment...")
        t_start = time.time()
        reconstruction, recon_resolution, track_time, ba_time = (
            self._reconstruct_with_ba(
                images,
                extrinsic,
                intrinsic,
                depth_map,
                depth_conf,
                points_3d,
                max_query_pts,
                query_frame_num,
                vis_thresh,
                max_reproj_error,
                shared_camera,
                camera_type,
                fine_tracking,
                image_names=base_image_paths,
            )
        )
        timings["track_establishment"] = track_time
        timings["bundle_adjustment"] = ba_time
        timings["reconstruction_with_ba"] = time.time() - t_start
        depths = self._build_depths(
            depth_map, depth_conf, original_coords, base_image_paths
        )
        del images
        torch.cuda.empty_cache()

        if reconstruction is not None:
            reconstruction = self._rescale_reconstruction(
                reconstruction,
                base_image_paths,
                original_coords,
                recon_resolution,
                shift_point2d=True,
                shared_camera=shared_camera,
            )
            if save:
                self._write_model(reconstruction, output_path)
                if save_depth:
                    torch.save(depths, os.path.join(output_path, "depths.pth"))
                print(f"Reconstruction saved to {output_path}")
        else:
            print("No reconstruction could be built.")
        timings["total"] = time.time() - t_total_start
        print(", ".join(f"{k} {v:.2f} s" for k, v in timings.items()))
        if save:
            with open(os.path.join(output_path, "timings.txt"), "w") as f:
                f.writelines(f"{k}: {v:.4f} s\n" for k, v in timings.items())
        self.last_timings = timings
        return None, reconstruction, depths


if __name__ == "__main__":
    VGGTWrapper._cli_main(
        default_model_path="https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    )
