"""Mixin: the COLMAP export of the optimised reconstruction.

Bound onto :class:`epo.EPO`; functions assume ``self`` is an EPO instance
(uses ``self.images``, ``self.viewgraph``, ``self.verbose`` and the
learnable submodules).
"""

import json
import logging
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pycolmap
import torch

from epo.helpers.load import load_and_preprocess_depths
from epo.helpers.reconstruction import build_reconstruction

logger = logging.getLogger(__name__)


class ReconstructModule:
    """Mixin: reconstruction export for :class:`epo.EPO`."""

    def to_colmap(
        self,
        output_path: str = "optimized_reconstruction",
        save_points: bool = True,
        verbose: bool = False,
        max_points_per_image: int = 100_000,
        final_dbscan_filtering: bool = False,
        dbscan_eps: float = 0.05,
        dbscan_min_samples: int = 5,
        gt_path: str | None = None,
        save_depth: bool = False,
        depth_refit: str = "none",
        fill_depth: bool = False,
    ):
        """Export the optimized reconstruction (and optionally depth maps) to COLMAP format.

        The model is in the input's world frame, moved rigidly so that the
        input's reference view (the camera closest to ``[I|0]`` before
        optimization, ``self.anchor_image``) is at exactly ``[I|0]``.

        Args:
            output_path: Destination folder. Existing contents are removed.
            save_points: If True, unproject edge points and write them as
                a sparse point cloud.
            verbose: If True, log per-step progress from the underlying
                build / DBSCAN passes.
            max_points_per_image: Cap on points exported per image.
            final_dbscan_filtering: If True, run a final DBSCAN pass that
                keeps only the largest cluster of 3D points.
            dbscan_eps: DBSCAN ``eps`` (max neighbour distance).
            dbscan_min_samples: DBSCAN ``min_samples`` (core-point threshold).
            gt_path: If given, align the exported reconstruction to this GT
                model with ``colmap model_aligner`` (the GT frame then
                replaces the centring on ``self.anchor_image``). Not with
                ``save_depth``: the depths would stay in the model's units.
            save_depth: If True, write refined depth maps as a single
                ``depths.pth`` dict (``{image_stem: {"depth": tensor}}``).
            depth_refit: What ``save_depth`` writes. ``"none"``: the refined
                depths at the edge pixels, 0 elsewhere. ``"lstsq"``: the
                input's dense depth maps, refit onto the refined edge depths
                with one robust affine per image. ``"field"``: the same with
                a smooth, image-guided scale field
                (:mod:`lm_helpers.depth_refit`). Both dense modes leave
                invalid and low-confidence pixels at 0 unless ``fill_depth``
                is True; they also write ``"edges"`` (a boolean map of the
                edge pixels) and, when present in the input, ``"confidence"``,
                which tells which pixels the network trusted. Only the depth
                file depends on it.
            fill_depth: If True (dense ``depth_refit`` only), fill missing and
                low-confidence pixels from their surroundings so every pixel
                has a depth; False (default) leaves them 0.

        After a solve, ``pairs.json`` lists the image-name pairs it used
        (``[[name_a, name_b], ...]``, :meth:`_solved_pairs`).

        Raises:
            ValueError: If ``output_path`` would delete an input folder or
                ``gt_path``, if ``gt_path`` comes with ``save_depth``, if
                ``depth_refit`` is unknown, if it is not ``"none"`` while
                ``save_depth`` is False, or if ``fill_depth`` is True while
                ``depth_refit`` is ``"none"``.
        """
        if gt_path is not None and save_depth:
            raise ValueError(
                "to_colmap: gt_path with save_depth: the model is aligned to the "
                "ground truth's frame and units, the depth maps would stay in the "
                "model's own; export the depths without gt_path"
            )
        if fill_depth and depth_refit == "none":
            raise ValueError("fill_depth=True needs a dense depth_refit")
        if depth_refit != "none":  # checked before the output folder is cleared
            from epo.lm_helpers.depth_refit import MODES  # noqa: PLC0415

            if depth_refit not in MODES:
                raise ValueError(f"depth_refit: one of {MODES}, got {depth_refit!r}")
            if not save_depth:
                raise ValueError(f"depth_refit={depth_refit!r} needs save_depth=True")
        # Clear any previous export. shutil instead of `rm -rf {path}/*` shell
        # interpolation, which breaks on spaces and is dangerous on odd paths.
        # Never wipe one of the input folders (e.g. `to_colmap(reconstruction_path)`),
        # nor the ground truth it is then aligned to.
        out_real = os.path.realpath(output_path)
        inputs = (self.reconstruction_path, self.images_path, self.depths_path)
        for src in (*inputs, gt_path):
            if not isinstance(src, str | os.PathLike):
                continue
            src_real = os.path.realpath(src)
            if os.path.isfile(src_real):
                src_real = os.path.dirname(src_real)
            if out_real == src_real or src_real.startswith(out_real + os.sep):
                raise ValueError(
                    f"to_colmap output_path {output_path!r} would delete the "
                    f"input folder {src!r}; choose a different output path."
                )
        if os.path.isdir(output_path):
            shutil.rmtree(output_path)
        os.makedirs(output_path, exist_ok=True)
        recon = build_reconstruction(
            self,
            output_path=output_path,
            save_points=save_points,
            verbose=verbose,
            max_points_per_image=max_points_per_image,
            final_dbscan_filtering=final_dbscan_filtering,
            dbscan_eps=dbscan_eps,
            dbscan_min_samples=dbscan_min_samples,
            bin=True,
        )

        if gt_path is not None:
            # Align to GT. A silently failed alignment corrupts every AUC
            # measurement downstream, so check the exit code and warn.
            result = subprocess.run(
                [
                    "colmap",
                    "model_aligner",
                    "--input_path",
                    output_path,
                    "--output_path",
                    output_path,
                    "--ref_model_path",
                    gt_path,
                    "--alignment_max_error",
                    "1",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                warnings.warn(
                    f"colmap model_aligner failed (exit {result.returncode}); "
                    f"GT metrics will be computed on the unaligned model. "
                    f"stderr tail: {result.stderr[-500:]}"
                )
            else:  # the model handed back is the one in the folder
                recon = pycolmap.Reconstruction(output_path)

        if save_depth and depth_refit != "none":
            if self.verbose:
                logger.info("Saving refit depth maps (%s)...", depth_refit)
            torch.save(
                self._dense_export(depth_refit, fill=fill_depth),
                os.path.join(output_path, "depths.pth"),
            )
        elif save_depth:
            if self.verbose:
                logger.info("Saving depth maps...")
            torch.save(self._edge_depths(), os.path.join(output_path, "depths.pth"))

        # Keep `total` consistent whether or not `forward()` has been called
        # (e.g. if print_summary is skipped).  Downstream tooling reads the
        # last line of timings.txt as `total: <s>` and
        # training_logs.json["timings"]["total"], so this key must exist.
        self.timings["total"] = self.timings.get(
            "total_loading", 0.0
        ) + self.timings.get("total_optimization", 0.0)

        timings_path = os.path.join(output_path, "timings.txt")
        with open(timings_path, "w") as f:
            # ── per-iteration accumulators + one-shot times ──────────
            skip = {"total_loading", "total_optimization", "total"}
            for key, value in self.timings.items():
                if key in skip:
                    continue
                try:
                    f.write(f"{key}: {value:.4f} s\n")
                except (TypeError, ValueError):
                    f.write(f"{key}: {value}\n")
            # ── totals (timings.txt must end with `total:` for parsing) ─
            f.write(f"total_loading: {self.timings.get('total_loading', 0.0):.4f} s\n")
            f.write(
                f"total_optimization: {self.timings.get('total_optimization', 0.0):.4f} s\n"
            )
            f.write(f"total: {self.timings['total']:.4f}\n")

        # save training data such metrics series too as dict
        training_logs = {
            "steps_total": self.max_num_iterations,
            "steps_actual": self.completed_iterations,
            "list_loss": self.loss_list,
            "list_lr": self.lr_list,
            "auc_saving_freq": self.auc_saving_freq,
            "list_auc": self.auc_list,
            "list_changes": self.changes,
            "convergence_first": self.mlp_pose_convergence,
            "convergence_second": self.optim_convergence,
            "timings": self.timings,
            "max_edges": self.max_edges,
            "len_viewgraph": len(self.viewgraph),
            "window_pose": self.window_pose if hasattr(self, "window_pose") else 0,
            "window_depth": self.window_depth if hasattr(self, "window_depth") else 0,
            "convergence_tol_pose": (
                self.convergence_tol_pose
                if hasattr(self, "convergence_tol_pose")
                else 0
            ),
            "convergence_tol_depth": (
                self.convergence_tol_depth
                if hasattr(self, "convergence_tol_depth")
                else 0
            ),
            "min_viewgraph_points": self.min_points,
            "reprojection_error": self.reprojection_error,
            "sampling_factor": self.sampling_factor,
            "grad_t_offset": self.grad_t_offset,
            "grad_k": self.grad_k,
            "grad_z": self.grad_z,
            "grad_mlp_pose_refinement": self.use_mlp_pose_refinement,
            "lr_mlp_pose": self.mlp_pose_lr,
            "lr_k": self.k_lr,
            "lr_z": self.z_lr,
            "lr_R": self.R_lr,
            "lr_t": self.t_lr,
            "matcher_type": self.matcher_type,
        }
        if hasattr(self, "mre"):
            training_logs["observations"] = self.pad_masks.params.sum().item()
            training_logs["mean_reproj_error"] = self.mre.mean().item()
            training_logs["median_reproj_error"] = np.median(self.mre).item()
        # sort keys alphabetically
        training_logs = dict(sorted(training_logs.items()))
        training_logs_path = os.path.join(output_path, "training_logs.json")
        with open(training_logs_path, "w") as f:
            json.dump(training_logs, f, indent=4)

        pairs = self._solved_pairs()
        if pairs is not None:
            with open(os.path.join(output_path, "pairs.json"), "w") as f:
                json.dump(pairs, f)

        return recon

    def _solved_pairs(self):
        """The image-name pairs of the last solve, or ``None`` if none ran.

        EPO-LM's last stage solves the pairs :meth:`set_pairs` drew; EPO
        samples its steps from the whole viewgraph.
        """
        if not self.completed_iterations:
            return None
        drawn = getattr(self, "_drawn_pairs", None)
        if drawn is None:
            return [list(p) for p in self.viewgraph]
        names = {i: n for n, i in self.image_id_map.items()}
        return [[names[i], names[j]] for i, j in drawn.tolist()]

    @staticmethod
    def _uncrop_exported_depth(depth: torch.Tensor, data: dict) -> torch.Tensor:
        """Zero-pad an exported depth map back into ``resize_hw`` when cropped."""
        if "crop_offset" not in data and (
            "resize_hw" not in data or tuple(data["resize_hw"]) == tuple(depth.shape)
        ):
            return depth
        new_h, new_w = data.get("resize_hw", depth.shape)
        left, top = data.get("crop_offset", (0, 0))
        h, w = depth.shape
        out = depth.new_zeros((new_h, new_w))
        out[top : top + h, left : left + w] = depth
        return out

    @torch.no_grad()
    def _edge_depths(self):
        """``depths.pth`` entries of ``to_colmap(depth_refit="none")``: per image
        the refined depth at its edge pixels, 0 elsewhere.
        """
        edges = self.edges_padded.get_parameters(None).cpu()
        keep = self.pad_masks.get_parameters(None).cpu().bool()
        refined = self.sampled_depth.get_parameters(None).cpu()
        out = {}
        for name, i in self.image_id_map.items():
            h, w = self.images[name]["hw"]
            xy = edges[i][keep[i]]
            # The nearest pixel: EPO-LM moves the edges by up to half a pixel per
            # axis (lm_helpers.tangent.source_shift). A truncation writes the
            # depth one pixel up or left of its edge, at times onto another's.
            x = torch.floor(xy[:, 0] + 0.5).long().clamp(0, w - 1)
            y = torch.floor(xy[:, 1] + 0.5).long().clamp(0, h - 1)
            depth = torch.zeros((h, w))
            depth[y, x] = refined[i][keep[i]]
            depth = self._uncrop_exported_depth(depth, self.images[name])
            out[Path(name).with_suffix("").as_posix()] = {"depth": depth}
        return out

    def _dense_export(self, mode, fill=False):
        """``depths.pth`` entries of a dense ``depth_refit``: the refit maps
        (``"depth"``), the pixels the edge depths land on (``"edges"``) and the
        3DFM's depth confidence (``"confidence"``, when the input has one).
        """
        confidence = self._export_confidence()
        out = self._dense_refit(mode, confidence, fill=fill)
        for stem, entry in self._edge_depths().items():
            out[stem]["edges"] = entry["depth"] > 0
        for name, conf in confidence.items():
            stem = Path(name).with_suffix("").as_posix()
            out[stem]["confidence"] = self._uncrop_exported_depth(
                conf.float().cpu(), self.images[name]
            )
        return out

    def _refit_edge_keep(self, keep, min_edges):
        """Per-image edge mask for :meth:`_dense_refit`."""
        state = getattr(self, "_refit_state", None)
        if state is None:
            return keep
        from epo.lm_helpers.visibility import refit_edge_mask  # noqa: PLC0415

        mask = refit_edge_mask(self, self.lm_params, state)
        if mask is None:
            return keep
        sel = keep & mask.to(keep.device)
        return torch.where((sel.sum(dim=1) >= min_edges)[:, None], sel, keep)

    @torch.no_grad()
    def _dense_refit(self, mode, confidence=None, fill=False):
        """``depths.pth`` entries of ``to_colmap(depth_refit=mode, fill_depth=fill)``.

        Refits the dense depth maps (:func:`lm_helpers.depth_refit.refit_depth_maps`):
        0 where invalid or below the confidence floor by default, or every pixel
        filled when ``fill`` is True. ``confidence``: read when None.
        """
        from epo.lm_helpers.depth_refit import CONF, MIN_EDGES, refit_depth_maps

        if confidence is None:
            confidence = self._export_confidence()
        edges = self.edges_padded.get_parameters(None)
        keep = self._refit_edge_keep(
            self.pad_masks.get_parameters(None).bool(), MIN_EDGES
        )
        refined = self.sampled_depth.get_parameters(None)
        names, items = list(self.image_id_map), []
        for name in names:
            i, (h, w) = self.image_id_map[name], self.images[name]["hw"]
            items.append(
                {
                    "xy": edges[i][keep[i]],
                    "t": refined[i][keep[i]],
                    # mixed-size scenes pad the depth maps to a common shape
                    "depth": self.images[name]["depth"].to(self.device)[:h, :w],
                    "confidence": confidence.get(name),
                    "image": self.images[name]["image"],
                }
            )
        maps = refit_depth_maps(items, mode, fill=fill)
        empty = sum(not m.any() for m in maps)
        if empty:
            logger.warning(
                "depth_refit: %d of %d maps are empty; the confidence floor "
                "(%.1f) is VGGT-Omega's",
                empty,
                len(maps),
                CONF,
            )
        out = {}
        for name, m in zip(names, maps, strict=True):
            depth = self._uncrop_exported_depth(m, self.images[name])
            out[Path(name).with_suffix("").as_posix()] = {"depth": depth}
        return out

    def _export_confidence(self):
        """The input's depth confidence per image name, on the working grid.

        The maps the construction kept (``use_depth_confidence``), else read
        from ``depths_path`` again. ``{}`` when there is none (a depth file
        without confidence, or in-memory data built without
        ``use_depth_confidence``): every finite positive depth then counts.
        """
        held = {
            n: d["confidence"]
            for n, d in self.images.items()
            if d.get("confidence") is not None
        }
        if len(held) == len(self.images) or self.depths_path is None:
            return held
        entries = {n: {"coords": d["coords"]} for n, d in self.images.items()}
        load_and_preprocess_depths(
            self.depths_path,
            entries,
            target_size=self.images_size,
            max_workers=self.max_workers,
            load_with_pad=self.load_with_pad,
            dtype=self.dtype,
            device="cpu",
            load_confidence=True,
        )
        return {n: e["confidence"] for n, e in entries.items() if "confidence" in e}
