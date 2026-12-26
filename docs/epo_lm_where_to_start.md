# EPO-LM: where to start

EPO-LM (`epo.EPOLM`) refines a 3D foundation model's cameras and depth with
the same edge-to-distance-field objective as EPO, but finishes with a full-batch
Levenberg-Marquardt (LM) solver instead of Adam. It keeps EPO's whole setup
(loading, edges, distance fields, viewgraph, COLMAP export), so it is a drop-in
replacement:

```python
from epo import EPOLM, SolverConfig

epo = EPOLM(reconstruction_path=..., images_path=..., depths_path=...)
# Default warm start + LM; pass SolverConfig.offline() for the offline preset:
# epo(SolverConfig.offline())
epo()
epo.to_colmap("out/sparse", save_points=True)
```

or `python epo_offline.py --images_path <scene>/images --output_path out/<scene>`,
which runs VGGT-Omega first, runs the coarse-to-fine featuremetric stage by
default on single-pass `--version 2` scenes (`--skip-feature-stage` disables
it), and accepts known camera calibration via `--calibration`.

## How a run goes

The construction extracts Canny edges at 512 px. A scene whose median image
keeps fewer than 6000 valid edges is extracted again at Canny thresholds
0.10 / 0.15 instead of 0.15 / 0.20 (`edge_gate`, default `EDGE_GATE`); the
fine stage and the fallback's second run keep that choice.

`EPOLM.forward` (the module docstring of `epolm.py` has the same outline):

1. **Warm start** (`_gd_warm_start`, first call only): 100 steps of EPO's own
   Adam + MLP loop. The MLP is one network for all poses, so it moves a group of
   consecutive shots that start far off together with its neighbours, a path
   LM's per-camera steps do not find. Only poses and focal scales carry over.
2. **Coarse stages** (`_run_coarse`, `_coarse_start`): clamp 25 px, then 10 px,
   cameras only (pose, focal scale, radial `k1`); with `schedule="depth_last"`
   and more than 4 free cameras, the first stage automatically restricts pose
   steps to a smooth field of the camera centres (`lm_helpers/smooth.py`). Wide
   clamps find the basin on weak initialisations; freezing depth here stops
   edges sliding onto wrong neighbours.
3. **Last stage** (`_last_stage`): clamp 3 px, Huber 0.5, on oriented
   distance fields from here on (`oriented`, `lm_helpers/oriented.py`: one
   exact EDT per edge-orientation bin, 8 bins with polarity; each edge is
   measured against the field of its normal transported into the target).
   First the mutual nearest-edge check (`mutual_check`, `lm_helpers/mutual.py`)
   drops the edges whose nearest target edge does not map back to them, and
   `_compact_edges` moves their slots behind each image's kept edges and cuts
   the edge count (the kernels skip each image's empty tail blocks); then
   cameras only until the cost stalls, then cameras + one depth scale per edge
   pixel together. With a lens the magnification limit cut off
   (`magnified_attach`, constructor), its dropped cross pairs join here as rows
   against a coarser pyramid level of the magnified image (`_build_level_dts`).
4. **Fine-edge stage** (`_fine_stage`, `fine_edges`): the last stage once more,
   on edges re-extracted in place with a finer Canny (sigma 1.33, kernel 7), at
   1024 px (`fine_size`: images and depth maps reloaded,
   `lm_helpers/edges.py: reload_inputs`). Past 4096 rows every image keeps
   fewer edges, so that rows x edges stays the same (`_FINE_SAMPLES`).
5. **Annealing** (`anneal=2`): two more stages, clamp and Huber halved each
   time (1.5 / 0.25, then 0.75 / 0.125 px, times 1024 / 512 after `fine_size`).
   Here a projected edge within the clamp is measured by its signed distance
   to the tangent line of its nearest target edge at that edge's sub-pixel
   (Devernay) position, and the source edges move to their own sub-pixel
   positions before they are lifted (`tangent`, `lm_helpers/tangent.py`).

Optional settings (passed via `SolverConfig` or runtime kwargs of `EPOLM.forward`):

- Known calibration (`wrapper.forward(intrinsics=...)`, or `--calibration` in `epo_offline.py`): resects poses and depth to known cameras before refinement (`helpers/calibration.py`, `wrapper/base_wrapper.py`).
- Fine edge step (`edge_gate={"fine_step": True}` on `EPOLM`): extracts at half the last gate thresholds in the fine stage when the scene stays edge-poor (`epolm.py::_fine_gate_thresholds`).
- Visibility weighting (`SolverConfig(visible_only=True)`): zeros reprojected edges hidden behind the target depth map at each edge stage (`lm_helpers/visibility.py`).
- Carried fine depth (`SolverConfig(carry_depth=True)`): initialises the fine stage's per-edge depth from a per-image affine fit of the last stage's depth (`epolm.py::_fit_fine_depth`).
- Coarse-to-fine feature stage (`epo(feature_stage={"levels": (0.25, 0.5)})`, enabled by default in `epo_offline.py` unless `--skip-feature-stage` is passed): runs coarse featuremetric levels with view-redrawn references before the full pass (`lm_helpers/view_references.py`, `epolm.py::_feature_stage`).

The previous default (no oriented fields, no level rows, the fine-edge stage
at 518 px) is `EPOLM(..., magnified_attach=None)` and
`epo(SolverConfig(fine_size=None, oriented=None))`;
`epo(SolverConfig(tangent=None))` keeps the distance-field residual in the
anneal stages.

The pairs: up to 4096, drawn balanced (the best-connected images give up
pairs first), from a viewgraph gated both ways across cameras with a per-pair
depth scale and points behind a camera not counted (the `viewgraph_*` defaults
of `EPOLM`). The fewer pairs link two images, the fewer inliers their pair
needs (`helpers/reprojection.py: pair_weights`): the pairs go into ten spanning
trees, best pair first, and one of the `m`-th tree counts fully from `75 m`
round-trip inliers on, one that no tree takes from 750 on; below that it fades
out. The warm start takes the pairs that count fully, the solver all of them by
weight. With several lenses and free depth on mapping runs, one depth scale per
lens moves automatically in the frozen-depth phases (`_scale_direction`).

Caps: 45 LM iterations for the coarse stages, 150 in total (the fine-edge and
annealing stages have their own 100 each on top). Localisation (`polish_map` /
`localize`, and `SolverConfig.reloc_map()` / `SolverConfig.reloc_query()`) pins
the warm start, distortion, caps and the last-stage options off.

## One LM iteration (`_lm_step`)

1. **Direction** (`_direction`): solve the damped normal equations
   `(H + lambda D) delta = -g`. With the depth moving, the per-edge depth
   unknowns are eliminated by Schur complement (`lm_helpers/solve.py:
   solve_schur`), as bundle adjustment eliminates landmarks.
2. **Step length** (`_line_search`): the distance-field residual is piecewise
   linear, so the Gauss-Newton step is typically 4-16x too short. Starting from
   the previous scale, double while the cost falls, else halve. Each probe is a
   cost-only pass.
3. **Accept or reject**: if the cost fell, take the step, rebuild `H` and `g`
   at the new point (the iteration's one Jacobian pass) and divide `lambda` by
   10; otherwise multiply `lambda` by 10 and solve again.

A phase ends after two accepted steps in a row that each lower the cost by less
than `rtol` (1e-4).

## Reading order

Paths are relative to `src/epo/` (tests: the repository root).

| File | Read it for |
|---|---|
| `epolm.py` | the control flow: `forward`, `_run_coarse`, `_run_stage`, `_lm_step`, `_line_search`, `_direction`, `_retract`, `_gd_warm_start` |
| `lm_helpers/config.py` | `SolverConfig` dataclass, named presets (`offline`, `online`, `reloc_map`, `reloc_query`), dict/TOML loaders |
| `lm_helpers/layout.py` | the 16 camera columns of one row (pose, focal, `k1` of source and target) |
| `lm_helpers/rows.py` | which rows exist and where each parameter lives; built once per `set_pairs` |
| `lm_helpers/system.py` | assembly of `H`, `g` and the per-edge depth terms from the rows |
| `triton_dev/lm_helpers/system/` | the hot kernels: `_project` (9 numbered steps), `_cost_kernel`, `_blocks_kernel` (IRLS weight, Jacobian column table, landmark writes) |
| `lm_helpers/solve.py` | damped dense solve (float32 Cholesky + float64 refinement) and the Schur complement |
| `lm_helpers/residuals.py` | the PyTorch reference of the kernels; `_local_jacobian` has the derivation |
| `triton_dev/dispatch.py` | the one switch between a kernel and its PyTorch version: kernels on an NVIDIA GPU, PyTorch elsewhere (CPU, no Triton, `EPO_KERNELS=torch`) |
| `lm_helpers/smooth.py`, `prior.py` | smooth-start basis; optional camera prior (off by default) |
| `lm_helpers/mutual.py`, `edges.py` | the last-stage extras: the mutual nearest-edge check, the fine-edge re-extraction and the `fine_size` reload |
| `lm_helpers/oriented.py` | the oriented fields (binned exact EDTs) and each row's per-edge bin |
| `lm_helpers/graph.py` | the line search's cost probe as a replayed CUDA graph, and what invalidates it |
| `lm_helpers/tangent.py` | the sub-pixel point-to-tangent residual: per-image normal / Devernay-offset maps, the torch reference, the source-edge shift |
| `tests/test_lm_*.py` | Jacobian vs autograd, Triton vs torch parity, Schur vs dense solve, smooth basis, solver |
