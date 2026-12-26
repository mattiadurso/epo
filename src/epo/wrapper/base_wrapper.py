"""Shared base class for the wrapper/ 3D foundation model wrappers.

Holds everything the 3DFM wrappers do identically:

- seeding, image discovery/sampling, boolean-mask thinning;
- ``_build_ff_data``: THE EPO feed-forward dict builder (image decode + resize
  + crop + tensor packing, threaded). There is exactly one implementation; a
  wrapper never overrides it. What differs per model is only *where its outputs
  sit relative to the original image*, and that is expressed by ``_ff_entries``
  (see below);
- ``_reconstruct``: THE track-less COLMAP builder (select pixels → thin →
  unproject → convert). Also a single implementation; what differs per model is
  only *which pixels are trustworthy*, expressed by ``_conf_mask``;
- ``_rescale_reconstruction``: cameras back to original resolution, with the
  per-model camera convention behind the ``_rescale_camera_params`` hook.

So each wrapper's ``forward()`` runs its model, packs the raw outputs into a
plain ``preds`` dict, and calls the shared builders. Only three small hooks are
model-specific:

- ``_ff_entries``: where the model's outputs sit relative to the original image
  — letterbox (VGGT family), aspect-preserving resize (DA3/Pi3X), cover-resize
  + centered crop (MapAnything), padded/rotated model space (DVLT);
- ``_conf_mask``: which pixels become 3D points — absolute threshold (default),
  percentile (DA3, MapAnything), sigmoid probability (Pi3X), plus per-model
  validity masks;
- ``_rescale_camera_params``: how the camera maps back to the original image.

What stays per-model: ``__init__``, ``_load_model``, the inference call, those
three hooks, and ``forward()``. See ``epo/wrapper/__init__.py``'s ``WRAPPERS``
registry for the interface every wrapper must satisfy.
"""

import getpass
import glob
import os
import random
import sys
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F


def _ask_hf_token(repo_id: str) -> bool:
    """Ask for a Hugging Face token on the terminal and store it.

    The token is typed without echo and saved by ``huggingface_hub.login``
    (its token file), so a machine is asked once; it is never printed. Returns
    ``False`` without a terminal (a script or a GUI sets ``HF_TOKEN``) or
    when the answer is empty.
    """
    if not sys.stdin.isatty():
        return False
    print(
        f"{repo_id} has gated weights. Accept its terms at "
        f"https://huggingface.co/{repo_id}, then paste a read token from "
        "https://huggingface.co/settings/tokens."
    )
    token = getpass.getpass("Hugging Face token (hidden, empty to skip): ").strip()
    if not token:
        return False
    from huggingface_hub import login

    login(token=token)  # checks the token and stores it
    return True


class BaseWrapper:
    """Helpers shared by every 3DFM wrapper."""

    # The format ``forward(save=True)`` writes the model in: COLMAP's text
    # (the default), or its binary files when True, which large models want: at
    # tens of millions of points the text takes ~50 s to write, the binary ~8 s
    # (the values are the same; COLMAP and pycolmap read either).
    colmap_binary = False

    def _write_model(self, reconstruction, output_path):
        """Write ``reconstruction`` into ``output_path`` as ``colmap_binary`` says."""
        if self.colmap_binary:
            reconstruction.write(output_path)
        else:
            reconstruction.write_text(output_path)

    @staticmethod
    def _resolve_weights_file(model_path: str) -> str | None:
        """Local path of ``model_path``'s weights, if they are already on disk.

        Covers a local file and a URL whose download ``torch.hub`` has already
        cached (the cache path is derived exactly as ``torch.hub`` derives it).
        Returns None when the weights still have to be fetched, or when
        ``model_path`` is a Hugging Face repo id — those load through their own
        library.

        Having the path lets ``_load_model`` read the checkpoint with
        ``torch.load(..., mmap=True)`` instead of going through
        ``load_state_dict_from_url``, which has no mmap option and so copies
        the whole file through host memory first.
        """
        if os.path.isfile(model_path):
            return model_path
        if model_path.startswith("http://") or model_path.startswith("https://"):
            filename = os.path.basename(urlparse(model_path).path)
            cached = os.path.join(torch.hub.get_dir(), "checkpoints", filename)
            return cached if os.path.exists(cached) else None
        return None

    @staticmethod
    def _download_weights(url: str) -> str:
        """Download ``url`` to where ``_resolve_weights_file`` looks; return the path.

        Hugging Face URLs go through ``hf_hub_download``, which sends the
        user's HF token (``hf auth login`` or ``HF_TOKEN``): gated checkpoints
        such as VGGT-Omega's only get a 401 from ``torch.hub``. Without a
        token that opens the repo, a terminal run asks for one once
        (:func:`_ask_hf_token`) and downloads.
        """
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise FileNotFoundError(f"Weights not found: {url}")
        cache_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
        os.makedirs(cache_dir, exist_ok=True)
        parts = parsed.path.strip("/").split("/")
        if parsed.netloc != "huggingface.co" or "resolve" not in parts:
            cached = os.path.join(cache_dir, os.path.basename(parsed.path))
            torch.hub.download_url_to_file(url, cached)
            return cached

        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError

        i = parts.index("resolve")  # <repo_id>/resolve/<revision>/<filename>
        repo_id = "/".join(parts[:i])
        for ask in (True, False):  # one more try with a token typed in
            try:
                return hf_hub_download(
                    repo_id,
                    "/".join(parts[i + 2 :]),
                    revision=parts[i + 1],
                    local_dir=cache_dir,
                )
            except GatedRepoError as err:
                if ask and _ask_hf_token(repo_id):
                    continue
                raise RuntimeError(
                    f"{repo_id} is gated: request access at "
                    f"https://huggingface.co/{repo_id}, log in with `hf auth "
                    "login` (or set HF_TOKEN) and rerun. Alternatives: pass a "
                    "local checkpoint as --model_path, or use a model with "
                    "public weights (e.g. --model vggt)."
                ) from err

    def _announce_weights(self, model_path: str) -> None:
        """Print whether ``model_path`` is local, cached, or about to download.

        Every wrapper's ``_load_model`` resolves a local file, a URL
        (``torch.hub``-cached), or a Hugging Face Hub repo id — this covers
        all three so the (possibly multi-GB, first-run-only) download isn't
        silent.
        """
        if os.path.isfile(model_path):
            print(f"✅ Using local weights: {model_path}")
            return

        if model_path.startswith("http://") or model_path.startswith("https://"):
            cached_file = self._resolve_weights_file(model_path)
            if cached_file is not None:
                print(f"✅ Found cached weights: {cached_file}")
            else:
                print(f"⏳ Weights not cached, downloading from {model_path} ...")
            return

        try:
            from huggingface_hub import scan_cache_dir

            cached_repo_ids = {repo.repo_id for repo in scan_cache_dir().repos}
        except Exception:
            cached_repo_ids = set()
        if model_path in cached_repo_ids:
            print(f"✅ Found cached weights: {model_path}")
        else:
            print(f"⏳ Weights not cached, downloading repo {model_path} ...")

    def _set_seed(self, seed: int):
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

    def _find_images(self, images_path: str) -> list[str]:
        """Find all images in the given path, including subdirectories.

        Args:
            images_path: Path to directory containing images.

        Returns:
            List of image file paths.

        Raises:
            ValueError: If no images are found.
        """
        valid_extensions = ["jpg", "jpeg", "png", "JPG", "JPEG", "PNG"]
        image_paths = []

        for ext in valid_extensions:
            # Search in root and one level deep
            root = glob.escape(images_path)  # "[" in a folder's name is no pattern
            image_paths.extend(glob.glob(os.path.join(root, f"*.{ext}")))
            image_paths.extend(glob.glob(os.path.join(root, "*", f"*.{ext}")))

        # Remove duplicates and sort
        image_paths = sorted(list(set(image_paths)))

        if len(image_paths) == 0:
            raise ValueError(
                f"No images found in {images_path}. Path {images_path} is invalid or empty."
            )

        print(f"Found {len(image_paths)} images in {images_path}")
        return image_paths

    def _sample_images(
        self, image_paths: list[str], max_images: int | None = None
    ) -> list[str]:
        """Randomly sample images if needed.

        Args:
            image_paths: List of all image paths.
            max_images: Maximum number of images to use. None means use all.

        Returns:
            Sampled list of image paths.
        """
        max_images = max_images if max_images and max_images > 0 else 100_000
        if max_images is not None and len(image_paths) > max_images:
            sampled_paths = random.sample(image_paths, max_images)
            sampled_paths = sorted(sampled_paths)  # Keep sorted order
            print(f"Randomly sampled {max_images} images from {len(image_paths)}")
            return sampled_paths
        return image_paths

    @staticmethod
    def _randomly_limit_trues(mask: np.ndarray, max_trues: int) -> np.ndarray:
        """Keep a uniform random sample of at most ``max_trues`` True entries.

        Used to limit the number of 3D points written for COLMAP.
        """
        true_indices = np.flatnonzero(mask)
        if true_indices.size <= max_trues:
            return mask
        # Draw the kept indices directly (Floyd's sampling in Generator.choice)
        # instead of the legacy np.random.choice, which permutes every
        # candidate (~1 s for the millions of confident pixels of 150 images).
        # Seeded from the already-seeded legacy stream: deterministic across
        # processes, but a different random subset than before.
        rng = np.random.default_rng(np.random.randint(2**31))
        picks = rng.choice(
            true_indices.size, size=max_trues, replace=False, shuffle=False
        )
        sampled = true_indices[picks]
        limited = np.zeros(mask.size, dtype=bool)
        limited[sampled] = True
        return limited.reshape(mask.shape)

    def _ff_entries(
        self,
        preds: dict,
        base_image_paths: list[str],
        image_paths: list[str],
    ) -> list[dict]:
        """Normalize this model's outputs into per-image ff_data entries.

        It says where the model's depth/pose/intrinsic sit relative to the
        original image, as plain dicts with keys:

            ``key``: ff_data key (the relative image path);
            ``image_path``: absolute path of the original image;
            ``resize_hw``: ``(h, w)`` the decoded image is resized to;
            ``crop_box``: ``(top, left, h, w)`` crop applied to the resized
                image afterwards, or ``None``;
            ``depth`` / ``confidence``: final ``(H, W)`` numpy maps,
                pixel-aligned with the (cropped) resized image;
            ``pose``: ``(3, 4)`` world-to-camera numpy matrix;
            ``intrinsic``: ``(3, 3)`` numpy matrix in the same frame;
            ``scale`` / ``coords`` (optional): the isotropic resize factor
                and the disk loader's ``[x1, y1, x2, y2, orig_w, orig_h]``
                (``helpers/load.py``), which let ``to_colmap`` write the
                camera at the *original* resolution instead of the model's.
                Omit them when the model's frame is not a pure isotropic
                resize of the original image (a crop, or per-axis scales);
                supply ``file_wh`` instead.
            ``file_wh`` (optional): ``(orig_w, orig_h)`` of the original image
                file for per-axis resize (and optionally cropped) models.
                ``_build_ff_data`` forwards ``file_wh``, ``resize_hw`` and any
                non-zero ``crop_offset`` so ``EPO.from_ff`` preserves the
                per-axis aspect ratio and exports in original file pixels.

        The default places a framed input (:meth:`_load_inputs`): ``preds``
        carries the batch's ``coords`` and ``canvas_hw``
        (:meth:`_ff_entries_framed`).
        """
        return self._ff_entries_framed(
            preds, base_image_paths, image_paths, preds["coords"], preds["canvas_hw"]
        )

    @staticmethod
    def _load_ff_image(
        image_path: str,
        resize_hw: tuple[int, int],
        crop_box: tuple[int, int, int, int] | None,
    ) -> torch.Tensor:
        """Decode one original image to EPO's (3, H, W) float tensor in [0, 1].

        The pixel-exact half of the feed-forward path: the same decoder
        (:func:`epo.helpers.load.decode_rgb`) and antialiased BICUBIC resize as EPO's disk loader
        (``helpers/load.py``:``_process_single_image`` with
        ``load_with_pad=False``). Called either inline by
        :meth:`_build_ff_data` or ahead of time by
        :meth:`_prefetch_ff_images`; both produce the identical tensor.

        Args:
            image_path: Absolute path of the original image.
            resize_hw: ``(h, w)`` the decoded image is resized to.
            crop_box: ``(top, left, h, w)`` applied after the resize, or None.

        Returns:
            Float CHW tensor scaled to [0, 1].
        """
        from torchvision.transforms.v2 import InterpolationMode
        from torchvision.transforms.v2.functional import resize as tv_resize

        from epo.helpers.load import decode_rgb

        new_h, new_w = resize_hw
        rgb = decode_rgb(image_path)
        img_t = tv_resize(
            rgb,
            [new_h, new_w],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        if crop_box is not None:
            top, left, crop_h, crop_w = crop_box
            img_t = img_t[:, top : top + crop_h, left : left + crop_w]
        return img_t.float().div_(255.0)

    def _prefetch_ff_images(
        self,
        executor,
        image_paths: list[str],
        geometry: list[tuple[tuple[int, int], tuple[int, int, int, int] | None]],
    ) -> list[tuple]:
        """Start the ff_data image decode/resize ahead of the model forward.

        The decode + antialiased downscale is ~2 s of pure CPU work for 150
        6 MP images, and it depends only on the original pixels and the target
        geometry — never on the model's outputs. Submitting it before the
        (GPU-bound, tens of seconds) inference call hides it entirely; the
        work itself is unchanged, so ff_data stays bit-exact.

        Args:
            executor: A ``ThreadPoolExecutor`` that must outlive the matching
                ``_build_ff_data`` call.
            image_paths: Absolute image paths, in ff_data key order.
            geometry: Per image, the ``(resize_hw, crop_box)`` that
                ``_ff_entries`` will report. Re-checked in
                :meth:`_build_ff_data`.

        Returns:
            Per-image ``(future, resize_hw, crop_box)`` for ``prefetched=``.
        """
        return [
            (executor.submit(self._load_ff_image, path, hw, crop), hw, crop)
            for path, (hw, crop) in zip(image_paths, geometry, strict=False)
        ]

    def _build_ff_data(
        self,
        preds: dict,
        base_image_paths: list[str],
        image_paths: list[str],
        prefetched: list | None = None,
    ) -> dict:
        """Build EPO's feed-forward dict. Shared by every wrapper; never overridden.

        Mirrors EPO's disk loaders step for step (``helpers/load.py``:
        ``_process_single_image`` with ``load_with_pad=False``), so
        ``EPO.from_ff`` sees the same inputs as a save-to-disk round-trip:
        the *original* sharp pixels (torchvision decode, PIL fallback,
        antialiased BICUBIC resize) feed the edge detector, while depth /
        confidence / pose / intrinsic come from the model, placed by the
        wrapper's :meth:`_ff_entries`.

        Args:
            preds: The model's raw outputs, as assembled by ``forward()``.
            base_image_paths: Relative image paths (the ff_data keys).
            image_paths: Absolute paths of the original images.
            prefetched: Optional per-image ``(future, resize_hw, crop_box)``
                from :meth:`_prefetch_ff_images`, in ``base_image_paths``
                order. The futures carry exactly what :meth:`_load_ff_image`
                would return here, so passing them only moves *when* the
                decode runs (during the model forward), never what it
                produces.

        Returns:
            Dict mapping each relative image path to EPO's per-image tensors.
        """
        from concurrent.futures import ThreadPoolExecutor

        entries = self._ff_entries(preds, base_image_paths, image_paths)

        if prefetched is not None and len(prefetched) != len(entries):
            raise ValueError(
                f"prefetched has {len(prefetched)} items, expected {len(entries)}"
            )

        def _process_one(index_entry):
            """Build one image's ff_data entry (independent per image)."""
            i, entry = index_entry

            if prefetched is None:
                img_t = self._load_ff_image(
                    entry["image_path"], entry["resize_hw"], entry["crop_box"]
                )
            else:
                # The prefetch ran before the model, off the same geometry;
                # assert it rather than trusting it (a silent mismatch here
                # would be a parity break, not a crash).
                future, hw, crop = prefetched[i]
                if tuple(hw) != tuple(entry["resize_hw"]) or crop != entry["crop_box"]:
                    raise RuntimeError(
                        f"prefetch geometry mismatch for {entry['image_path']}: "
                        f"prefetched {(hw, crop)}, entry "
                        f"{(entry['resize_hw'], entry['crop_box'])}"
                    )
                img_t = future.result()

            ff_entry = {
                "image": img_t,
                "depth": torch.from_numpy(entry["depth"]).float(),
                "pose": torch.from_numpy(entry["pose"]).float(),
                "intrinsic": torch.from_numpy(entry["intrinsic"]).float(),
            }
            if entry.get("confidence") is not None:
                ff_entry["confidence"] = torch.from_numpy(entry["confidence"]).float()
            if "coords" in entry:
                ff_entry["scale"] = entry["scale"]
                ff_entry["coords"] = torch.from_numpy(entry["coords"])
            elif "file_wh" in entry:
                ff_entry["file_wh"] = tuple(int(v) for v in entry["file_wh"])
                ff_entry["resize_hw"] = tuple(int(v) for v in entry["resize_hw"])
                if entry["crop_box"] is not None:
                    top, left = entry["crop_box"][:2]
                    if left or top:
                        ff_entry["crop_offset"] = (int(left), int(top))
            return entry["key"], ff_entry

        # Decode + resize is the bottleneck and releases the GIL, so thread it.
        # `map` preserves input order, so the result is identical to the
        # sequential loop (bit-exact ff_data parity is required).
        max_workers = min(8, os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(_process_one, enumerate(entries)))

        result = {key: entry for key, entry in results}
        # sort the dict by key to make the ff_data deterministic (the thread pool
        # returns results in arbitrary order).
        return dict(sorted(result.items(), key=lambda item: item[0]))

    def _rescale_camera_params(
        self,
        params: np.ndarray,
        orig_wh: tuple[int, int],
        proc_hw: tuple[int, int],
    ) -> np.ndarray:
        """Map PINHOLE ``params`` from the processed frame to the original image.

        Default convention (VGGT-family): the model saw a *square*, letterboxed
        frame, so a single max-side ratio rescales the focals and the principal
        point is forced back to the image centre. Wrappers whose processed frame
        keeps the image's aspect ratio override this with
        :meth:`_rescale_camera_params_per_axis`.

        Args:
            params: PINHOLE ``[fx, fy, cx, cy]`` in processed-pixel space.
            orig_wh: Original image ``(width, height)``.
            proc_hw: Processed frame ``(height, width)``.

        Returns:
            Rescaled ``[fx, fy, cx, cy]``.
        """
        orig = np.asarray(orig_wh, dtype=np.float64)
        ratio = max(orig) / max(proc_hw)
        rescaled = np.asarray(params, dtype=np.float64) * ratio
        rescaled[-2:] = orig / 2  # principal point at the image centre
        return rescaled

    def _rescale_camera_params_per_axis(
        self,
        params: np.ndarray,
        orig_wh: tuple[int, int],
        frame_hw: tuple[int, int],
        crop_offset: tuple[int, int] = (0, 0),
    ) -> np.ndarray:
        """Rescale PINHOLE ``params`` by independent per-axis ratios.

        For models whose processed frame preserves the image aspect ratio: fx/cx
        and fy/cy scale by their own ratios and the *predicted* principal point
        is kept (not re-centred).

        Args:
            params: PINHOLE ``[fx, fy, cx, cy]`` in processed-pixel space.
            orig_wh: Original image ``(width, height)``.
            frame_hw: The ``(height, width)`` the params live in *before* any
                centered crop the model applied — i.e. the uncropped resized
                frame. Equal to the processed size when the model never crops.
            crop_offset: ``(left, top)`` of the model's centered crop, added to
                the principal point to lift it back into ``frame_hw``.
        """
        orig_w, orig_h = orig_wh
        frame_h, frame_w = frame_hw
        left, top = crop_offset
        fx, fy, cx, cy = np.asarray(params, dtype=np.float64)
        scale_x = orig_w / frame_w
        scale_y = orig_h / frame_h
        return np.array(
            [
                fx * scale_x,
                fy * scale_y,
                (cx + left) * scale_x,
                (cy + top) * scale_y,
            ]
        )

    # ------------------------------------------------------------------ #
    # The feed-forward run, shared by every wrapper                      #
    # ------------------------------------------------------------------ #
    def _run_model(self, images: torch.Tensor) -> dict:
        """The network on the ``(S, 3, H, W)`` input batch (values in ``[0, 1]``).

        The one model-specific step of :meth:`forward`. Returns numpy arrays
        on the canvas' pixel grid: ``extrinsic`` (S, 3, 4) world-to-camera,
        ``intrinsic`` (S, 3, 3), ``depth_map`` and ``depth_conf`` (S, H, W),
        and optionally ``points`` (S, H, W, 3) world points and any arrays
        :meth:`_conf_mask` reads.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement _run_model()")

    def _cameras_reconstruction(self, preds, base_image_paths, coords, canvas):
        """Cameras-and-poses-only pycolmap model (no 3D points), in original pixels."""
        from epo.wrapper.to_colmap import build_without_tracks

        empty = np.zeros((0, 3), dtype=np.float64)
        rec = build_without_tracks(
            empty,
            empty,
            np.zeros((0, 3), dtype=np.uint8),
            preds["extrinsic"],
            preds["intrinsic"],
            np.array([canvas[1], canvas[0]]),
            shared_camera=False,
            camera_type="PINHOLE",
        )
        return self._framed_reconstruction(
            rec, base_image_paths, coords, preds["centred"]
        )

    @staticmethod
    def _sample_flat_indices(mask: np.ndarray, max_trues: int, seed: int) -> np.ndarray:
        """Uniformly sample up to ``max_trues`` flat indices where ``mask`` is True."""
        if max_trues <= 0:
            return np.empty(0, dtype=np.int64)
        flat = mask.ravel()
        n = flat.size
        rng = np.random.default_rng(seed)
        if n > 8 * max_trues:
            probe = rng.integers(0, n, size=min(n, 4 * max_trues))
            hits = probe[flat[probe]]
            if hits.size >= max_trues:
                hits.sort()
                uniq = hits[np.r_[True, hits[1:] != hits[:-1]]]
                if uniq.size >= max_trues:
                    picks = rng.choice(
                        uniq.size, size=max_trues, replace=False, shuffle=False
                    )
                    return np.sort(uniq[picks])
        idx = np.flatnonzero(flat)
        if idx.size <= max_trues:
            return idx
        picks = rng.choice(idx.size, size=max_trues, replace=False, shuffle=False)
        return np.sort(idx[picks])

    @staticmethod
    def _unproject_flat(preds: dict, shape: tuple[int, int, int], idx: np.ndarray):
        """Vectorized world points, ``(x, y, f)`` and RGB at flat pixel ``idx``."""
        if idx.size == 0:
            empty = np.zeros((0, 3), dtype=np.float64)
            return empty, empty, np.zeros((0, 3), dtype=np.uint8)
        _, height, width = shape
        hw = height * width
        f = idx // hw
        rem = idx - f * hw
        v, u = rem // width, rem % width
        if "points" in preds:
            xyz = preds["points"][f, v, u].astype(np.float64)
        else:
            z = (
                np.asarray(preds["depth_map"])
                .reshape(shape)[f, v, u]
                .astype(np.float64)
            )
            k = preds["intrinsic"][f].astype(np.float64)
            cam = np.empty((idx.size, 3), dtype=np.float64)
            cam[:, 0] = (u - k[:, 0, 2]) / k[:, 0, 0] * z
            cam[:, 1] = (v - k[:, 1, 2]) / k[:, 1, 1] * z
            cam[:, 2] = z
            ext = preds["extrinsic"][f].astype(np.float64)
            xyz = np.einsum("pi,pij->pj", cam - ext[:, :3, 3], ext[:, :3, :3])
        xyf = np.column_stack((u, v, f)).astype(np.float64)
        return xyz, xyf, preds["points_rgb"][f, v, u]

    @staticmethod
    def _clip_points_mask(xyz: np.ndarray, extrinsics: np.ndarray):
        """Boolean mask keeping points within ``POINT_RADIUS_FACTOR`` of the rig."""
        from epo.helpers.reconstruction import POINT_RADIUS_FACTOR

        if len(xyz) == 0 or len(extrinsics) < 2:
            return None
        ext = np.asarray(extrinsics, dtype=np.float64)
        centres = -np.einsum("nji,nj->ni", ext[:, :3, :3], ext[:, :3, 3])
        origin = centres.mean(0)
        radius = float(np.linalg.norm(centres - origin, axis=1).max())
        if radius <= 0:
            return None
        dist = np.linalg.norm(xyz - origin, axis=1)
        bound = POINT_RADIUS_FACTOR * max(radius, float(np.median(dist)))
        keep = dist <= bound
        return None if keep.all() else keep

    def _write_async_output(
        self, base_image_paths, bg_preds, size, conf_thres, max_points, seed,
        depths, out_path, save_depth, timings,
    ):  # fmt: skip
        """Build 3D points on CPU and write the COLMAP model, depths and timings."""
        from epo.wrapper.to_colmap import build_without_tracks

        mask = self._conf_mask(bg_preds, conf_thres)
        idx = BaseWrapper._sample_flat_indices(mask, max_points, seed)
        xyz, xyf, rgb_pts = BaseWrapper._unproject_flat(bg_preds, mask.shape, idx)
        keep = BaseWrapper._clip_points_mask(xyz, bg_preds["extrinsic"])
        if keep is not None:
            xyz, xyf, rgb_pts = xyz[keep], xyf[keep], rgb_pts[keep]
        rec = build_without_tracks(
            xyz, xyf, rgb_pts, bg_preds["extrinsic"], bg_preds["intrinsic"],
            np.array([size[1], size[0]]), shared_camera=False, camera_type="PINHOLE",
        )  # fmt: skip
        self._framed_reconstruction(
            rec, base_image_paths, bg_preds["coords"], bg_preds["centred"]
        )
        os.makedirs(out_path, exist_ok=True)
        self._write_model(rec, out_path)
        if save_depth:
            torch.save(depths, os.path.join(out_path, "depths.pth"))
        with open(os.path.join(out_path, "timings.txt"), "w") as f:
            f.writelines(f"{k}: {v:.4f} s\n" for k, v in timings.items())

    def _make_async_writer(
        self, base_image_paths, preds, images, canvas, conf_thres, max_points,
        depths, out_path, save_depth, timings,
    ):  # fmt: skip
        """Return a closure writing ``sparse_<model>`` without the GPU."""
        from functools import partial

        # Only ``colmap_binary`` is copied onto the lightweight shell, so
        # ``_conf_mask``, ``_write_model`` and ``_camera_to_original`` must not
        # rely on other instance attributes.
        shell = object.__new__(type(self))
        shell.colmap_binary = self.colmap_binary
        size = tuple(canvas)
        rgb = (
            images
            if tuple(images.shape[-2:]) == size
            else F.interpolate(images, size=size, mode="bilinear", align_corners=False)
        )
        pts_rgb = (rgb.float() * 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        bg_preds = {**preds, "points_rgb": pts_rgb}
        seed = int(np.random.randint(2**31))
        return partial(
            shell._write_async_output, base_image_paths, bg_preds, size,
            conf_thres, max_points, seed, dict(depths), out_path, save_depth, timings,
        )  # fmt: skip

    @torch.no_grad()
    def forward(
        self,
        images_path: str,
        output_path: str,
        max_images: int = 150,
        use_ba: bool = False,
        save_depth: bool = True,
        save: bool | str = True,
        conf_thres_value: float | None = None,
        max_points_for_colmap: int = 100_000,
        build_ff_data: bool = True,
        intrinsics: dict | None = None,
        prefetch_sizes: tuple[int, ...] = (),
        **unused,
    ):
        """Run the model on a folder of images; write its cameras and depths.

        Args:
            images_path: Folder of images (and of one level of subfolders).
            output_path: Where the COLMAP model, ``depths.pth`` and
                ``timings.txt`` go.
            max_images: At most this many images, a random subset (-1: all).
            use_ba: Not supported by the feed-forward path; must stay False.
            save_depth: Write ``depths.pth`` (only when ``save``).
            save: Write the files; ``False`` returns the objects only;
                ``"async"`` returns cameras + depths immediately and exposes a
                zero-GPU writer callable on ``self.last_writer``.
            conf_thres_value: Confidence threshold of the 3D points
                (:meth:`_conf_mask`); ``CONF_THRES`` by default.
            max_points_for_colmap: Cap on the 3D points written.
            build_ff_data: Build EPO's in-memory input (its image decode runs
                under the network); ``ff_data`` is ``None`` otherwise.
            intrinsics: The known ``3x3`` calibration of every image, in its
                own pixels, by relative image path: the poses and depth are
                then solved again for it (:meth:`_fit_calibration`).
            prefetch_sizes: Optional ``(working_size, *also_sizes)`` resized
                from the same decode on background CPU threads (exposed on
                ``self.last_preloaded``).
            **unused: Bundle-adjustment options of other drivers, ignored.

        Returns:
            ``(ff_data, reconstruction, depths)``: EPO's input, the
            ``pycolmap.Reconstruction`` at the original resolution (``None``
            when no point passed the threshold) and the ``depths.pth`` dict.
        """
        import time
        from concurrent.futures import ThreadPoolExecutor

        if use_ba:
            raise NotImplementedError(
                f"{type(self).__name__} has no bundle-adjustment path; use use_ba=False"
            )
        t_total = time.time()
        self.last_preloaded = self.last_writer = None
        image_paths = self._sample_images(self._find_images(images_path), max_images)
        base_image_paths = [os.path.relpath(p, images_path) for p in image_paths]
        print(f"Loading {len(image_paths)} images...")
        preloader = None
        if prefetch_sizes:
            from epo.helpers.load import ImagePreloader

            workers = max(1, min(8, (os.cpu_count() or 2) // 2))
            preloader = ImagePreloader(
                images_path, prefetch_sizes[0], prefetch_sizes[1:], max_workers=workers
            )
            self._on_decode = preloader.submit
        try:
            t0 = time.time()
            images, coords, canvas, _ = self._load_inputs(image_paths)
            timings = {"load_and_preprocess": time.time() - t0}
        except Exception:
            if preloader is not None:
                preloader.close()
            raise
        finally:
            self._on_decode = None
        self.last_preloaded = preloader

        # EPO's sharp images depend on the geometry only: decode them under
        # the network.
        ff_prefetch = None
        if build_ff_data:
            pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1))
            geometry = [(self._framed_hw(row), None) for row in coords]
            ff_prefetch = self._prefetch_ff_images(pool, image_paths, geometry)
            pool.shutdown(wait=False)

        from epo.wrapper.sparse_attention import frames

        try:
            t0 = time.time()
            with frames(len(images)):
                preds = self._run_model(images)
            timings["run_model"] = time.time() - t0
        except Exception:
            if preloader is not None:
                preloader.close()
            raise
        preds["coords"], preds["canvas_hw"] = coords, tuple(canvas)
        preds["centred"] = self.CENTRED_PRINCIPAL_POINT and intrinsics is None
        if intrinsics is not None:
            self._fit_calibration(preds, intrinsics, base_image_paths)

        t0 = time.time()
        conf_thres = self.CONF_THRES if conf_thres_value is None else conf_thres_value
        depths = self._framed_depths(
            preds["depth_map"], preds["depth_conf"], coords, canvas, base_image_paths
        )
        if save == "async":
            reconstruction = self._cameras_reconstruction(
                preds, base_image_paths, coords, canvas
            )
            self.last_writer = self._make_async_writer(
                base_image_paths, preds, images, canvas, conf_thres,
                max_points_for_colmap, depths, output_path, save_depth, timings,
            )  # fmt: skip
            timings["reconstruction"] = time.time() - t0
            ff_data = (
                self._build_ff_data(
                    preds, base_image_paths, image_paths, prefetched=ff_prefetch
                )
                if build_ff_data
                else None
            )
            del images
            torch.cuda.empty_cache()
            timings["total"] = time.time() - t_total
            print(", ".join(f"{k} {v:.2f} s" for k, v in timings.items()))
            self.last_timings = timings
            return ff_data, reconstruction, depths

        reconstruction = self._reconstruct(
            {**preds, "images": images, "rgb_size": tuple(canvas)},
            conf_thres,
            max_points_for_colmap,
        )
        timings["reconstruction"] = time.time() - t0
        ff_data = None
        if build_ff_data:
            t0 = time.time()
            ff_data = self._build_ff_data(
                preds, base_image_paths, image_paths, prefetched=ff_prefetch
            )
            timings["build_ff_data"] = time.time() - t0
        del images
        torch.cuda.empty_cache()

        if reconstruction is not None:
            self._framed_reconstruction(
                reconstruction, base_image_paths, coords, preds["centred"]
            )
            if save:
                os.makedirs(output_path, exist_ok=True)
                self._write_model(reconstruction, output_path)
                if save_depth:
                    torch.save(depths, os.path.join(output_path, "depths.pth"))
        else:
            print("No reconstruction could be built.")
        timings["total"] = time.time() - t_total
        if save:
            os.makedirs(output_path, exist_ok=True)
            with open(os.path.join(output_path, "timings.txt"), "w") as f:
                f.writelines(f"{k}: {v:.4f} s\n" for k, v in timings.items())
        print(", ".join(f"{k} {v:.2f} s" for k, v in timings.items()))
        self.last_timings = timings
        return ff_data, reconstruction, depths

    # ------------------------------------------------------------------ #
    # Input framing: how the images enter the network                    #
    # ------------------------------------------------------------------ #
    # "square": padded with black to a SQUARE_SIDE square. "aspect": the
    # aspect ratio kept on a canvas of PATCH multiples of about ASPECT_PIXELS
    # pixels (:meth:`_aspect_canvas`), the image resized to it ("stretch",
    # at most ASPECT_TOL of aspect change) or covering it ("crop"), as
    # ASPECT_FIT says; in a scene of mixed aspect ratios the canvas follows
    # the most common one and the other images are padded into it. "auto" takes
    # FRAMING["uniform"] or FRAMING["mixed"] by the scene's aspect ratios.
    # A wrapper sets these to its model's input and measured best framing.
    FRAMINGS = ("auto", "square", "aspect")
    PATCH = 14
    SQUARE_SIDE = 518
    ASPECT_PIXELS = 518 * 518
    # Or a fixed long side instead of the pixel budget.
    ASPECT_LONG_SIDE = None
    ASPECT_FIT = "stretch"
    # The largest relative aspect-ratio change a stretch may make.
    ASPECT_TOL = 0.05
    FRAMING = {"uniform": "aspect", "mixed": "square"}
    # forward()'s default confidence threshold (see _conf_mask).
    CONF_THRES = 2.5
    # The model predicts no principal point (it assumes the input's centre):
    # the cameras get the original image's centre.
    CENTRED_PRINCIPAL_POINT = False

    def _set_framing(self, framing: str) -> None:
        """Validate and store the ``framing`` constructor argument."""
        if framing not in self.FRAMINGS:
            raise ValueError(f"framing must be one of {self.FRAMINGS}, got {framing!r}")
        self.framing = framing

    def _scene_framing(self, sizes) -> str:
        """``"square"`` or ``"aspect"`` for a scene of ``(w, h)`` ``sizes``."""
        from epo.helpers.load import is_mixed_aspect

        framing = getattr(self, "framing", "auto")
        if framing == "auto":
            framing = self.FRAMING["mixed" if is_mixed_aspect(sizes) else "uniform"]
        return framing

    def _square_side(self) -> int:
        """Side of the square canvas."""
        return self.SQUARE_SIDE

    def _aspect_canvas(self, width: int, height: int) -> tuple[int, int]:
        """``(h, w)`` of the aspect canvas for a ``width x height`` image.

        The image's aspect ratio with an ``ASPECT_LONG_SIDE`` long side, or
        else at about ``ASPECT_PIXELS`` pixels, each side rounded to a
        multiple of ``PATCH``.
        """
        if self.ASPECT_LONG_SIDE:
            scale = self.ASPECT_LONG_SIDE / max(width, height)
        else:
            scale = (self.ASPECT_PIXELS / (width * height)) ** 0.5
        h = max(self.PATCH, round(height * scale / self.PATCH) * self.PATCH)
        w = max(self.PATCH, round(width * scale / self.PATCH) * self.PATCH)
        return h, w

    def _input_geometry(self, sizes):
        """The scene's input: ``(framing, canvas_hw, fits)``, one fit per image."""
        from collections import Counter

        framing = self._scene_framing(sizes)
        if framing == "square":
            side = self._square_side()
            return framing, (side, side), ["pad"] * len(sizes)
        # The canvas follows the most common aspect ratio (ties: first seen).
        ratio = Counter(round(w / h, 2) for w, h in sizes).most_common(1)[0][0]
        width, height = next((w, h) for w, h in sizes if round(w / h, 2) == ratio)
        canvas = self._aspect_canvas(width, height)
        # An image whose aspect ratio is not the canvas' (another orientation,
        # or one the model's canvas rule clamps) is padded, never distorted.
        canvas_ratio = canvas[1] / canvas[0]
        fits = []
        for w, h in sizes:
            close = abs(w / h / canvas_ratio - 1) <= self.ASPECT_TOL
            fits.append(self.ASPECT_FIT if close else "pad")
        return framing, canvas, fits

    def _load_inputs(self, image_paths: list[str], device=None):
        """Load the model's input batch with the scene's framing.

        Returns ``(images, coords, canvas_hw, framing)``: the ``(N, 3, H, W)``
        float images in ``[0, 1]`` on ``device`` (the wrapper's by default),
        the ``(N, 6)`` :func:`epo.helpers.load.frame_image` coords, the
        canvas and the framing used.
        """
        from epo.helpers.load import image_file_sizes, load_frames

        sizes = image_file_sizes(image_paths)
        framing, canvas, fits = self._input_geometry(sizes)
        device = self.device if device is None else device
        images, coords = load_frames(
            image_paths,
            canvas,
            fits,
            device=device,
            on_decode=getattr(self, "_on_decode", None),
        )
        print(f"Input: {framing}, {canvas[1]}x{canvas[0]}")
        return images, coords, canvas, framing

    def _fit_calibration(self, preds, intrinsics, base_image_paths):
        """Solve ``preds`` again for the images' known calibration, in place.

        See :func:`epo.helpers.calibration.fit_to_calibration`; ``intrinsics``
        as in :meth:`forward`, moved here to the canvas the network saw.
        Assumes zero-skew, undistorted ``K`` and runs in FP64 on ``self.device``
        (~1 GB GPU memory for 150 images at 512x512).
        """
        from epo.helpers.calibration import fit_to_calibration

        x1, y1, x2, y2, w, h = np.asarray(preds["coords"], dtype=np.float64).T
        K = np.stack([np.asarray(intrinsics[n], float) for n in base_image_paths])
        K[:, 0] *= ((x2 - x1) / w)[:, None]
        K[:, 1] *= ((y2 - y1) / h)[:, None]
        K[:, 0, 2] += x1
        K[:, 1, 2] += y1
        d = np.asarray(preds["depth_map"])
        depth = d.squeeze(tuple(i for i in range(1, d.ndim) if d.shape[i] == 1))
        to_map = np.ones((1, 3, 1))
        to_map[0, :2, 0] = np.array(depth.shape[-2:])[::-1] / preds["canvas_hw"][::-1]
        ys = (np.arange(depth.shape[-2]) + 0.5) / to_map[0, 1, 0]
        xs = (np.arange(depth.shape[-1]) + 0.5) / to_map[0, 0, 0]
        box = ((ys >= y1[:, None]) & (ys <= y2[:, None]))[:, :, None] & (
            (xs >= x1[:, None]) & (xs <= x2[:, None])
        )[:, None, :]
        args = (
            np.where(box, depth, depth.dtype.type(np.nan)),
            preds["intrinsic"] * to_map,
            np.asarray(preds["extrinsic"])[:, :3],
            K * to_map,
        )
        depth, poses = fit_to_calibration(
            *(torch.from_numpy(np.asarray(x)).to(self.device) for x in args)
        )
        depth_np, conf = depth.cpu().numpy(), preds.get("depth_conf")
        preds.update(depth_map=depth_np, extrinsic=poses.cpu().numpy(), intrinsic=K)
        if conf is not None:
            conf = np.asarray(conf)
            ok = np.isfinite(depth_np).reshape(conf.shape)
            preds["depth_conf"] = np.where(ok, conf, conf.dtype.type(0))

    def _camera_to_original(
        self, params: np.ndarray, coords: np.ndarray, centred: bool | None = None
    ) -> np.ndarray:
        """PINHOLE ``[fx, fy, cx, cy]`` from canvas pixels to the original image.

        ``coords`` is the image's :func:`epo.helpers.load.frame_image` row:
        the original spans ``[x1, x2] x [y1, y2]`` of the canvas, so each axis
        scales by ``w / (x2 - x1)`` (``h / (y2 - y1)``) after shifting by the
        box's corner. Pad, stretch and crop are the same map. With ``centred``
        (``CENTRED_PRINCIPAL_POINT`` by default) the principal point is the
        image centre.
        """
        x1, y1, x2, y2, w, h = (float(v) for v in coords)
        fx, fy, cx, cy = np.asarray(params, dtype=np.float64)
        if self.CENTRED_PRINCIPAL_POINT if centred is None else centred:
            cx, cy = w / 2.0, h / 2.0
        else:
            cx, cy = (cx - x1) * w / (x2 - x1), (cy - y1) * h / (y2 - y1)
        return np.array([fx * w / (x2 - x1), fy * h / (y2 - y1), cx, cy])

    @staticmethod
    def _framed_hw(coords) -> tuple[int, int]:
        """``(h, w)`` of EPO's image of a framed input: the original at the
        canvas' scales, truncated as EPO's disk loader truncates (the epsilon
        keeps a whole number computed in floating point whole).
        """
        x1, y1, x2, y2 = (float(v) for v in coords[:4])
        return int(y2 - y1 + 1e-6), int(x2 - x1 + 1e-6)

    def _framed_reconstruction(
        self, reconstruction, base_image_paths, coords, centred=None
    ):
        """Cameras of a framed input back at the original images; renamed."""
        for image_id in reconstruction.images:
            pyimage = reconstruction.images[image_id]
            pycamera = reconstruction.cameras[pyimage.camera_id]
            pyimage.name = base_image_paths[image_id - 1]
            row = coords[image_id - 1]
            pycamera.params = self._camera_to_original(pycamera.params, row, centred)
            pycamera.width, pycamera.height = int(row[4]), int(row[5])
        return reconstruction

    @staticmethod
    def _framed_depths(depth_map, depth_conf, coords, canvas_hw, base_image_paths):
        """``depths.pth`` of a framed input: each map with the original's window.

        ``letterbox_box`` is where the whole image lies in the map's pixels
        (``coords`` rescaled from the canvas to the map), which EPO's depth
        loader crops, NaN past the map.
        """
        from pathlib import Path

        depths = {}
        for i, name in enumerate(base_image_paths):
            depth = torch.from_numpy(np.asarray(depth_map[i]).squeeze()).float()
            sy = depth.shape[-2] / canvas_hw[0]
            sx = depth.shape[-1] / canvas_hw[1]
            x1, y1, x2, y2 = (float(v) for v in coords[i, :4])
            item = {
                "depth": depth,
                "letterbox_box": (x1 * sx, y1 * sy, x2 * sx, y2 * sy),
            }
            if depth_conf is not None:
                item["confidence"] = torch.from_numpy(
                    np.asarray(depth_conf[i]).squeeze()
                ).float()
            depths[Path(name).with_suffix("").as_posix()] = item
        return depths

    def _ff_entries_framed(
        self, preds, base_image_paths, image_paths, coords, canvas_hw
    ):
        """``_ff_entries`` of a framed input (any fit).

        EPO's image is the whole original, resized by the canvas' scales
        (``int`` of the scaled size, as EPO's disk loader); depth and
        confidence are the map's window of it (NaN / 0 where the input was
        cropped off); the intrinsic moves from the canvas to that image.
        """
        from epo.helpers.load import crop_letterbox_map

        entries = []
        for i, key in enumerate(base_image_paths):
            x1, y1, x2, y2, w, h = (float(v) for v in coords[i])
            sx, sy = (x2 - x1) / w, (y2 - y1) / h
            new_h, new_w = self._framed_hw(coords[i])
            depth = torch.from_numpy(
                np.ascontiguousarray(
                    np.asarray(preds["depth_map"][i]).squeeze(), np.float32
                )
            )[None, None]
            depth_conf = preds.get("depth_conf")
            my, mx = depth.shape[-2] / canvas_hw[0], depth.shape[-1] / canvas_hw[1]
            box = (x1 * mx, y1 * my, x2 * mx, y2 * my)
            intr = preds["intrinsic"][i].astype(np.float64).copy()
            kx, ky = new_w / (x2 - x1), new_h / (y2 - y1)
            intr[0, 0], intr[0, 2] = intr[0, 0] * kx, (intr[0, 2] - x1) * kx
            intr[1, 1], intr[1, 2] = intr[1, 1] * ky, (intr[1, 2] - y1) * ky
            if preds.get("centred", self.CENTRED_PRINCIPAL_POINT):
                intr[0, 2], intr[1, 2] = new_w / 2.0, new_h / 2.0
            entry = {
                "key": key,
                "image_path": image_paths[i],
                "resize_hw": (new_h, new_w),
                "crop_box": None,
                "depth": crop_letterbox_map(depth, box, (new_h, new_w))[0, 0].numpy(),
                "pose": np.asarray(preds["extrinsic"][i])[:3, :4],
                "intrinsic": intr,
            }
            if depth_conf is not None:
                conf = torch.from_numpy(
                    np.ascontiguousarray(
                        np.asarray(depth_conf[i]).squeeze(), np.float32
                    )
                )[None, None]
                entry["confidence"] = crop_letterbox_map(
                    conf, box, (new_h, new_w), fill=0.0
                )[0, 0].numpy()
            if abs(sx - sy) <= 1e-9 * max(sx, sy):
                entry["scale"] = float(sx)
                entry["coords"] = np.array([0, 0, w * sx, h * sy, w, h])
            else:
                entry["file_wh"] = (int(w), int(h))
            entries.append(entry)
        return entries

    def _rescale_reconstruction(
        self,
        reconstruction,
        base_image_paths: list[str],
        original_sizes,
        proc_hw: tuple[int, int],
    ):
        """Rescale cameras to original resolutions and rename images.

        The feed-forward path builds one camera per image and carries no 2D
        observations, so each camera is rescaled exactly once and nothing needs
        shifting. The per-model camera convention lives in
        :meth:`_rescale_camera_params`.

        Args:
            reconstruction: pycolmap model in processed-pixel space.
            base_image_paths: Relative image paths, indexed by ``image_id - 1``.
            original_sizes: Per-image original ``(width, height)``.
            proc_hw: Processed frame ``(height, width)``.
        """
        for image_id in reconstruction.images:
            pyimage = reconstruction.images[image_id]
            pycamera = reconstruction.cameras[pyimage.camera_id]
            pyimage.name = base_image_paths[image_id - 1]

            # int(): callers pass (w, h) as python ints, np.float32 (VGGT's
            # original_coords) or np.int64 — pycolmap's width/height setters
            # only accept an integral type.
            orig_w = int(original_sizes[image_id - 1][0])
            orig_h = int(original_sizes[image_id - 1][1])
            pycamera.params = self._rescale_camera_params(
                pycamera.params, (orig_w, orig_h), proc_hw
            )
            pycamera.width = orig_w
            pycamera.height = orig_h

        return reconstruction

    @staticmethod
    def _letterbox_resize_hw(width, height, res: int) -> tuple[int, int]:
        """``(new_h, new_w)`` the original image occupies inside the square frame.

        The single source of truth for the letterbox family's image geometry:
        :meth:`_ff_entries_letterbox` places depth with it, and a wrapper's
        ``forward()`` uses it to prefetch the decode before inference. Keeping
        one implementation is what makes the prefetch safe — re-deriving
        ``int(width * scale)`` at the call site risks a different dtype
        promotion and a silent off-by-one against the depth crop.

        Args:
            width: Original image width (numpy scalar or int).
            height: Original image height.
            res: Side of the square frame the model infers on.

        Returns:
            ``(new_h, new_w)`` in pixels.
        """
        scale = res / max(width, height)
        return int(height * scale), int(width * scale)

    def _ff_entries_letterbox(
        self,
        preds: dict,
        base_image_paths: list[str],
        image_paths: list[str],
        res: int,
        exact_crop: bool = True,
    ) -> list[dict]:
        """``_ff_entries`` for models that infer on a square, letterboxed frame.

        Shared by the VGGT family (VGGT, VGGT-Omega), which pad the image to a
        square of side ``res`` before inference. Mirrors EPO's disk loaders
        (``helpers/load.py`` with ``load_with_pad=False``):

        - image: antialiased BICUBIC resize to ``(int(h*s), int(w*s))`` with
          ``s = res / max(w, h)`` — no crop, the *model* padded, not the image;
        - depth/confidence: extracted over the exact fractional letterbox
          content window (:func:`helpers.load.crop_letterbox_map`, nearest
          sampling, bit-exact slice when integral) when ``exact_crop`` is True,
          or the legacy centered ``//2`` integer slice when False;
        - intrinsic: square-space focals with the principal point moved to the
          float image centre ``(w*s/2, h*s/2)``;
        - scale/coords: ``s`` and the disk loader's ``coords``, so the
          exported camera lands back at the original resolution.

        Expects ``preds`` with ``extrinsic``, ``intrinsic``, ``depth_map``,
        ``depth_conf`` and ``original_coords`` (whose last two columns are the
        original ``(width, height)``).
        """
        from epo.helpers.load import crop_letterbox_map, letterbox_content_box

        entries = []
        depth_conf = preds.get("depth_conf")

        for i, key in enumerate(base_image_paths):
            width, height = preds["original_coords"][i, -2:]
            scale = res / max(width, height)
            new_h, new_w = self._letterbox_resize_hw(width, height, res)

            depth = np.asarray(preds["depth_map"][i]).squeeze()
            conf = None if depth_conf is None else np.asarray(depth_conf[i]).squeeze()
            if exact_crop:
                box = letterbox_content_box(
                    int(round(float(width))), int(round(float(height))), res
                )
                depth_t = torch.from_numpy(
                    np.ascontiguousarray(depth, dtype=np.float32)
                )[None, None]
                depth_out = crop_letterbox_map(depth_t, box, (new_h, new_w))[
                    0, 0
                ].numpy()
                if conf is not None:
                    conf_t = torch.from_numpy(
                        np.ascontiguousarray(conf, dtype=np.float32)
                    )[None, None]
                    conf_out = crop_letterbox_map(conf_t, box, (new_h, new_w))[
                        0, 0
                    ].numpy()
                else:
                    conf_out = None
            else:
                top = max((res - new_h) // 2, 0)
                left = max((res - new_w) // 2, 0)
                depth_out = depth[top : top + new_h, left : left + new_w]
                conf_out = (
                    None
                    if conf is None
                    else conf[top : top + new_h, left : left + new_w]
                )

            intr = preds["intrinsic"][i].copy()
            intr[0, 2] = width * scale / 2.0
            intr[1, 2] = height * scale / 2.0

            entry = {
                "key": key,
                "image_path": image_paths[i],
                "resize_hw": (new_h, new_w),
                "crop_box": None,
                "depth": depth_out,
                "pose": preds["extrinsic"][i][:3, :4],
                "intrinsic": intr,
                "scale": float(scale),
                "coords": np.array(
                    [0, 0, width * scale, height * scale, width, height]
                ),
            }
            if conf_out is not None:
                entry["confidence"] = conf_out
            entries.append(entry)

        return entries

    @staticmethod
    def _gather_masked_points(
        conf_mask: np.ndarray, points_map: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gather world points and pixel coordinates at masked locations.

        Args:
            conf_mask: (S, H, W) boolean selection.
            points_map: (S, H, W, 3) per-pixel world points.

        Returns:
            points_3d (P, 3) and points_xyf (P, 3) with per-point
            ``(x, y, frame_idx)``, in frame-major row-major order (the same
            order boolean indexing ``points_map[conf_mask]`` produces).
        """
        points_3d, points_xyf = [], []
        for i in range(conf_mask.shape[0]):
            v, u = np.nonzero(conf_mask[i])
            if v.size == 0:
                continue
            points_3d.append(points_map[i, v, u])
            points_xyf.append(
                np.stack([u, v, np.full_like(u, i)], axis=-1).astype(np.float64)
            )
        return np.concatenate(points_3d, axis=0), np.concatenate(points_xyf, axis=0)

    def _masked_points_to_colmap(
        self,
        points_3d: np.ndarray,
        points_xyf: np.ndarray,
        points_rgb: np.ndarray,
        extrinsic: np.ndarray,
        intrinsic: np.ndarray,
        image_size: np.ndarray,
    ):
        """Convert gathered points + cameras to a track-less reconstruction."""
        from epo.helpers.reconstruction import clip_points_to_cameras
        from epo.wrapper.to_colmap import build_without_tracks

        reconstruction = build_without_tracks(
            points_3d,
            points_xyf,
            points_rgb,
            extrinsic,
            intrinsic,
            image_size,
            shared_camera=False,
            camera_type="PINHOLE",
        )
        # The model holds exactly these points, with ids 1..P: reading them
        # back from it costs ~0.1 s per 100k points.
        ids = np.arange(1, len(points_3d) + 1)
        clip_points_to_cameras(
            reconstruction, points=(ids, np.asarray(points_3d, dtype=np.float64))
        )
        return reconstruction

    @staticmethod
    def _points_rgb(
        images: torch.Tensor, size: tuple[int, int] | None = None
    ) -> np.ndarray:
        """Model-input batch → per-pixel colors for the sparse cloud.

        Args:
            images: (S, 3, H, W) float tensor in [0, 1] (the model's input).
            size: Optional ``(h, w)`` to resize to first — needed when the model
                infers at a different size than the batch was loaded at.

        Returns:
            (S, H, W, 3) uint8 colors.
        """
        if size is not None:
            images = F.interpolate(
                images, size=size, mode="bilinear", align_corners=False
            )
        rgb = (images.cpu().numpy() * 255).astype(np.uint8)
        return rgb.transpose(0, 2, 3, 1)

    @staticmethod
    def _masked_rgb(
        images: torch.Tensor, size: tuple[int, int], mask: np.ndarray
    ) -> np.ndarray:
        """:meth:`_points_rgb` at the masked pixels only, same values.

        The resize runs on the device as in :meth:`_points_rgb`; only the
        selected pixels are gathered, scaled and cast (``(x * 255)`` in float32
        then truncated to uint8, as numpy's ``astype`` does), so the colours
        equal ``_points_rgb(images, size)[mask]`` without materialising the
        (S, H, W, 3) image.

        Args:
            images: (S, 3, H, W) float tensor in [0, 1] (the model's input).
            size: ``(h, w)`` the colours are sampled at (the mask's shape).
            mask: (S, h, w) boolean selection.

        Returns:
            (P, 3) uint8 colours in the mask's frame-major row-major order.
        """
        resized = F.interpolate(images, size=size, mode="bilinear", align_corners=False)
        idx = np.nonzero(mask)
        f, v, u = (torch.as_tensor(a, device=resized.device) for a in idx)
        rgb = resized[f, :, v, u].float() * 255  # (P, 3), float32 as numpy would
        return rgb.to(torch.uint8).cpu().numpy()

    @staticmethod
    def _unproject_masked(
        depth_map: np.ndarray,
        intrinsic: np.ndarray,
        extrinsic: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Unproject masked depth pixels to world points.

        Used for models that predict depth but no pointmap, so only the selected
        pixels are ever unprojected.

        Args:
            depth_map: (S, H, W) depth.
            intrinsic: (S, 3, 3) pinhole intrinsics (processed-pixel space).
            extrinsic: (S, 3, 4) world-to-camera.
            mask: (S, H, W) boolean selection.

        Returns:
            points_3d (P, 3) world points and points_xyf (P, 3) with per-point
            ``(x, y, frame_idx)`` in processed-pixel coordinates.
        """
        points, xyf = [], []
        for i in range(len(depth_map)):
            v, u = np.nonzero(mask[i])
            if v.size == 0:
                continue
            z = depth_map[i, v, u]
            fx, fy = intrinsic[i, 0, 0], intrinsic[i, 1, 1]
            cx, cy = intrinsic[i, 0, 2], intrinsic[i, 1, 2]
            x_cam = (u - cx) / fx * z
            y_cam = (v - cy) / fy * z
            pts_cam = np.stack([x_cam, y_cam, z], axis=-1)
            r_cw = extrinsic[i, :3, :3]
            t_cw = extrinsic[i, :3, 3]
            points.append((pts_cam - t_cw) @ r_cw)  # R^T (Xc - t)
            xyf.append(np.stack([u, v, np.full_like(u, i)], axis=-1).astype(np.float64))
        return np.concatenate(points, axis=0), np.concatenate(xyf, axis=0)

    def _conf_mask(self, preds: dict, conf_thres: float) -> np.ndarray:
        """Select the pixels that become 3D points. The per-model policy.

        Default (VGGT family): an absolute threshold on the model's confidence.
        Wrappers whose confidence means something else — a percentile (DA3,
        MapAnything), a sigmoid probability (Pi3X) — or that carry extra
        validity masks (DVLT's pad pixels, MapAnything's ambiguity mask, Pi3X's
        depth-discontinuity mask) override this.

        Args:
            preds: The model's raw outputs, as assembled by ``forward()``.
            conf_thres: The wrapper's confidence threshold, whatever it means.

        Returns:
            (S, H, W) boolean mask.
        """
        if preds.get("depth_conf") is None:
            depth_map = preds["depth_map"]
            return np.isfinite(depth_map) & (depth_map > 0)
        return preds["depth_conf"] >= conf_thres

    def _reconstruct(
        self,
        preds: dict,
        conf_thres: float,
        max_points_for_colmap: int,
    ):
        """Build the track-less COLMAP model. Shared by every wrapper.

        Selects pixels with :meth:`_conf_mask` (the only model-specific step),
        thins them to ``max_points_for_colmap``, then unprojects and converts.
        World points come from ``preds["points"]`` when the model predicts a
        pointmap, otherwise from unprojecting ``preds["depth_map"]``.

        Args:
            preds: Model outputs; needs ``extrinsic``, ``intrinsic``,
                ``depth_conf``, ``points_rgb`` (S, H, W, 3) uint8, and either
                ``points`` (S, H, W, 3) or ``depth_map`` (S, H, W).
            conf_thres: Confidence threshold, passed to :meth:`_conf_mask`.
            max_points_for_colmap: Cap on the points kept across all images.

        Returns:
            The ``pycolmap.Reconstruction`` in processed-pixel space, or
            ``None`` when no pixel passes :meth:`_conf_mask`.
        """
        conf_mask = self._conf_mask(preds, conf_thres)
        if not conf_mask.any():
            return None
        conf_mask = self._randomly_limit_trues(conf_mask, max_points_for_colmap)
        height, width = conf_mask.shape[-2:]

        if "points" in preds:
            points_3d, points_xyf = self._gather_masked_points(
                conf_mask, preds["points"]
            )
        else:
            points_3d, points_xyf = self._unproject_masked(
                preds["depth_map"], preds["intrinsic"], preds["extrinsic"], conf_mask
            )

        if "points_rgb" in preds:
            points_rgb = preds["points_rgb"][conf_mask]
        else:  # colours of the selected pixels only (``images`` + ``rgb_size``)
            points_rgb = self._masked_rgb(preds["images"], preds["rgb_size"], conf_mask)
        return self._masked_points_to_colmap(
            points_3d,
            points_xyf,
            points_rgb,
            preds["extrinsic"],
            preds["intrinsic"],
            image_size=np.array([width, height]),
        )

    @classmethod
    def _cli_main(cls, default_model_path: str | None = None) -> None:
        """Minimal standalone CLI so a single wrapper can be smoke-tested.

        Runs the wrapper on one folder of images and writes a COLMAP model +
        ``depths.pth``, e.g. ``python -m epo.wrapper.vggt_wrapper --images_path
        scene/images/1 --output_path /tmp/out/sparse``. For batch runs across
        benchmark datasets use ``epo.wrapper.run_for_dataset``.

        Args:
            default_model_path: Weights path/URL/HF repo id used when
                ``--model_path`` is omitted; ``None`` falls back to the
                wrapper's ``__init__`` default.
        """
        import argparse

        parser = argparse.ArgumentParser(description=cls.__doc__)
        parser.add_argument(
            "--images_path", required=True, help="Folder of input images."
        )
        parser.add_argument(
            "--output_path", required=True, help="Where to write the COLMAP model."
        )
        parser.add_argument(
            "--model_path",
            default=default_model_path,
            help="Weights path/URL/HF repo id; defaults to the wrapper's checkpoint.",
        )
        parser.add_argument("--cuda_id", type=int, default=0)
        parser.add_argument(
            "--max_images", type=int, default=150, help="Cap on images (-1 for all)."
        )
        parser.add_argument(
            "--ba", action="store_true", help="Bundle adjustment (VGGT only)."
        )
        args = parser.parse_args()

        kwargs = {"cuda_id": args.cuda_id}
        if args.model_path is not None:
            kwargs["model_path"] = args.model_path
        wrapper = cls(**kwargs)
        wrapper.forward(
            args.images_path,
            args.output_path,
            max_images=args.max_images,
            use_ba=args.ba,
        )
