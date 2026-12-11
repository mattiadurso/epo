# Benchmark

The pose metric and the evaluation scripts. None of it is needed to run EPO:
this folder is not part of the `epo` package and needs two more packages.

```bash
pip install -e ".[benchmark]"      # pandas, joblib
```

Run everything from the repository root.

## Pose metric

[benchmark_pose.py](benchmark_pose.py) scores a COLMAP model against a
ground-truth COLMAP model with the same image names. For every image pair it
takes the relative pose in both models and measures the rotation error and the
angle between the two translation directions, in degrees. A pair's error is the
larger of the two, and AUC@k is the area under the recall curve up to k
degrees. Relative poses need no alignment between the two models, and an image
the model does not register counts as a failed pair.

```bash
python benchmark/benchmark_pose.py \
    --input-model out/bicycle/sparse_epo \
    --target-model bicycle/sparse \
    --thrs 1 3 5
```

With `--many-scenes`, `--input-model` and `--target-model` are folders of
scenes (`<scene>/<--input-folder>` against `<scene>/<--target-folder>`) and the
result is one row per scene plus the mean. The tables are written as CSV to
`--output-dir`.

From Python:

```python
from benchmark.benchmark_pose import eval_colmap_model

# AUC per threshold, (registered, total) images, one row of errors per pair
auc, num_images, pairs = eval_colmap_model(
    model, ground_truth, thrs=[1, 3, 5], return_df=True
)
```

The root scripts print the same numbers when given a ground truth
(`python epo_offline.py ... --gt_path bicycle/sparse`), and
`EPO(...)(gt_path=...)` tracks them during the optimisation.
[utils_benchmark_pose.py](utils_benchmark_pose.py) holds the error and AUC
functions; `tests/test_benchmark_pose_equivalence.py` checks the vectorised
metric against the pairwise reference.

## Dataset roots

The scripts below read each dataset's folders from `benchmark/paths.json`,
which is machine-specific and not tracked:

```bash
cp benchmark/paths_example.json benchmark/paths.json    # then edit the paths
```

| key | meaning |
|---|---|
| `images_path`, `images_folder` | images of a scene: `<images_path>/<scene>/<images_folder>` |
| `gt_path`, `gt_folder` | ground-truth COLMAP model: `<gt_path>/<scene>/<gt_folder>` |
| `base_path` | the 3D foundation model's output, one folder per scene; its `vggt` path segment is replaced by `--model` |
| `reconstruction_folder`, `depths_folder` | the COLMAP model and `depths.pth` inside `<base_path>/<scene>` |

## Scripts

| task | script | what it measures |
|---|---|---|
| Offline (pose, Table 1) | [benchmark_pose.py](benchmark_pose.py) | relative-pose AUC@1/3/5 against ground-truth COLMAP models (single scene or `--many-scenes`) |
| Offline (depth, Table 2) | [benchmark_depth.py](benchmark_depth.py) | dense depth `AbsRel (%)`, `delta<1.05 (%)`, and `Cov (%)` after Sim(3) camera-center scale alignment (`--many-scenes` supported) |
| Online (trajectory) | [benchmark_online.py](benchmark_online.py) | Sim(3)-aligned ATE RMSE on TUM-format trajectories (`trajectory.txt` vs `groundtruth.txt`, `--many-scenes` supported) |
| Visual relocalization | [benchmark_vreloc.py](benchmark_vreloc.py) | pose recall at strict/loose bounds and median seconds/query on 7-Scenes, Indoor-6, Cambridge, and LaMAR (`epo_vreloc.py`'s pipeline) |
| Kernel parity | [kernel_parity.py](kernel_parity.py) | Triton vs. plain-PyTorch kernel numerical parity and timing check |

Each script documents its options in its docstring (`--help`). Run outputs go
to `benchmark_results/`, which is ignored by git.
