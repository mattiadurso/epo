<div align="center">

# Edge-based Pose Optimization <br> for 3D Foundation Models Revisited

<p>
  <a href="https://mattiadurso.com">Mattia D'Urso</a><sup>1</sup>&ensp;·&ensp;
  <a href="https://leonardomonchieri.github.io/">Leonardo Monchieri</a><sup>1</sup>&ensp;·&ensp;
  <a href="https://scholar.google.com/citations?user=wjOMl_8AAAAJ&hl=en">Francesco Di Sario</a><sup>3</sup>&ensp;·&ensp;
  <a href="https://scholar.google.com/citations?user=yamhd8AAAAAJ&hl=en">Linfei Pan</a><sup>2</sup><br>
  <a href="https://scholar.google.com/citations?user=U9-D8DYAAAAJ&hl=en">Daniel Barath</a><sup>2</sup>&ensp;·&ensp;
  <a href="https://scholar.google.com/citations?user=YYH0BjEAAAAJ&hl=en">Marc Pollefeys</a><sup>2,4</sup>&ensp;·&ensp;
  <a href="https://ivc.tugraz.at/people/friedrich-fraundorfer/">Friedrich Fraundorfer</a><sup>1</sup>
</p>

<p>
  <sup>1</sup>Graz University of Technology&ensp;
  <sup>2</sup>ETH Zürich&ensp;
  <sup>3</sup>University of Turin&ensp;
  <sup>4</sup>Microsoft
</p>

<p>
  <a href="https://mattiadurso.com/epo_revisited/"><img src="https://img.shields.io/badge/EPO%20Revisited-Project%20Page-orange?style=flat-square" alt="EPO Revisited project page"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/mattia-durso/TerraSky3D"><img src="https://img.shields.io/badge/TerraSky3D-Dataset-yellow?style=flat-square" alt="TerraSky3D Dataset"></a>
</p>

<img src="assets/teaser.jpg" alt="One scene, three tasks: online, offline, relocalization" width="100%">

<p><em>
  One scene (Graz Town Hall), three tasks. A monocular video is reconstructed online (<code>epo_online.py</code>, blue), an unordered image collection offline (<code>epo_offline.py</code>, green), and query images are localized in that model (<code>epo_vreloc.py</code>, orange). Each one starts from a 3D Foundation Model and refines it by aligning image edges.
</em></p>

</div>


## Overview

3D Foundation Models (3DFMs) reconstruct a scene in seconds, but their cameras are less accurate than those of classical Structure-from-Motion. We revisit [EPO](https://arxiv.org/abs/2607.00579) (ECCV 2026) to close this gap without keypoint matching or tracks, refining the cameras and depth of a frozen 3DFM by aligning each image's edges with the distance fields of its neighbours' edges. We address the ambiguity, discretization, and conditioning of the first version, and scale the method to any number of unordered images, to image streams, and to visual relocalization:

| script | task |
|---|---|
| [epo_offline.py](epo_offline.py) | offline reconstruction of an unordered image collection |
| [epo_online.py](epo_online.py) | online reconstruction of a video stream |
| [epo_vreloc.py](epo_vreloc.py) | visual relocalization of query images in a known map |

## Results

Mean pose AUC on scenes of up to 150 images and end-to-end runtime in seconds (one RTX 4090), per dataset group. *+feat* adds the optional featuremetric stage.

| | ETH3D @1° | DTU @1° | s | TerraSky3D @3° | ScanNet++ @3° | Mip-NeRF 360 @3° | T&T @3° | 7-Scenes @3° | s |
|---|---|---|---|---|---|---|---|---|---|
| COLMAP + LoMa | 84.7 | 83.8 | 48 | 89.9 | **87.0** | 95.0 | 88.7 | 62.6 | 332 |
| VGGT-Omega | 23.1 | 21.2 | 2 | 55.5 | 57.6 | 74.7 | 70.8 | 43.3 | 7 |
| + EPO | 47.5 | 49.1 | 4 | 78.3 | 78.9 | 90.3 | 82.2 | 62.7 | 10 |
| + EPO-LM | 86.4 | 84.1 | 5 | 91.2 | **87.0** | 95.3 | **92.6** | 65.6 | 20 |
| + EPO-LM +feat | **87.4** | **85.0** | 8 | **91.3** | 86.9 | **95.5** | 92.3 | **66.7** | 32 |

Applied unchanged to six 3DFMs (VGGT-Omega, Pi3X, DA3-Giant, Déjà View, Solv3R, LoopMap), EPO-LM brings all of them above 80 AUC@1° averaged over ETH3D and DTU. Online, it has the lowest trajectory error on six of eight datasets.

## Installation

Linux with an NVIDIA GPU (driver ≥ 580 for the default CUDA 13 torch) and Python ≥ 3.10:

```bash
git clone https://github.com/mattiadurso/EPO.git
cd EPO
conda create -n epo python=3.10 -y && conda activate epo
pip install -e .
```

- **Older driver:** install the CUDA 12.6 build first: `pip install "torch<2.14" "torchvision<0.29" --index-url https://download.pytorch.org/whl/cu126`.
- **No GPU:** every Triton kernel falls back to plain torch (also with `EPO_KERNELS=torch`), about 100x slower.
- **Exact environment** behind the reported numbers: `conda env create -f environment.yml`.
- **VGGT-Omega's weights are gated:** request access at [facebook/VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega); the first run asks for your Hugging Face token once (or use `hf auth login` / `HF_TOKEN`). The same goes for [facebook/loopmap](https://huggingface.co/facebook/loopmap).

Everything else is fetched on first use by [src/epo/wrapper/deps.py](src/epo/wrapper/deps.py): a model's submodule, the missing packages of its extra in [pyproject.toml](pyproject.toml) (nothing installed is upgraded), and its weights. To fetch it all up front: `git submodule update --init --recursive && pip install -e ".[all]"`.

### 3D Foundation Models

Each model is a thin driver in [src/epo/wrapper/](src/epo/wrapper) over a pristine submodule in [third_party/](third_party), loaded by name with `load_wrapper_class(name)`. The scripts use `vggt_omega_416`. Feed-forward models run their network once; looped models (`dvlt`, Déjà View, and `loopmap`, LoopMap) run the same weights over several passes. EPO-LM refines both kinds unchanged.

| name | type | submodule | wrapper |
|---|---|---|---|
| `vggt` | feed-forward | [third_party/vggt](third_party/vggt) | [vggt_wrapper.py](src/epo/wrapper/vggt_wrapper.py) |
| `vggt_omega` | feed-forward | [third_party/vggt-omega](third_party/vggt-omega) | [vggt_omega_wrapper.py](src/epo/wrapper/vggt_omega_wrapper.py) |
| `dvlt` | looped | [third_party/dvlt](third_party/dvlt) | [dvlt_wrapper.py](src/epo/wrapper/dvlt_wrapper.py) |
| `da3` | feed-forward | [third_party/depth_anything_3](third_party/depth_anything_3) | [da3_wrapper.py](src/epo/wrapper/da3_wrapper.py) |
| `mapanything` | feed-forward | [third_party/mapanything](third_party/mapanything) | [mapanything_wrapper.py](src/epo/wrapper/mapanything_wrapper.py) |
| `pi3x` | feed-forward | [third_party/pi3](third_party/pi3) | [pi3x_wrapper.py](src/epo/wrapper/pi3x_wrapper.py) |
| `loopmap` | looped | [third_party/loopmap](third_party/loopmap) | [loopmap_wrapper.py](src/epo/wrapper/loopmap_wrapper.py) |

Each wrapper also runs alone, writing a COLMAP model and `depths.pth`: `python -m epo.wrapper.vggt_wrapper --images_path scene/images/1 --output_path out/sparse` (fetch its submodule and extra first, e.g. `pip install -e ".[vggt]"`).

## Usage

### Offline reconstruction

```bash
python epo_offline.py --images_path bicycle/images --output_path out/bicycle \
    [--model vggt_omega_416] [--version 1|2] [--gt_path <colmap_gt>] \
    [--model_output <dir>] [--max_images N] [--3dgsfy]
```

Runs a 3DFM on the images (`--model`, any name of the table above, default `vggt_omega_416`), then refines its output: `--version 2` (default) runs EPO-LM, `--version 1` the ECCV 2026 EPO. Writes `sparse_<model>` and `sparse_epo` (COLMAP) under `--output_path`. `sparse_epo/depths.pth` holds per image the dense depth (`"depth"`, the 3DFM's depth refit onto the refined edges), a boolean mask of the edge pixels (`"edges"`) and the 3DFM's depth confidence (`"confidence"`). `sparse_epo/pairs.json` lists the image pairs the optimization used, by name (`[[name_a, name_b], ...]`). Images may be grouped in one folder per camera (`images/1/`, `images/2/`, ...); all must have one size, with an aspect ratio between 1:2 and 2:1.

A scene with more images than one VGGT-Omega pass fits in 95 % of the GPU's memory (about 380 on a 24 GB card) switches to the large-scene pipeline: chunks of similar images, each run through VGGT-Omega and EPO-LM, merged by motion averaging, then a window of EPO-LM rolled over the merged map. With `--version 1` or another model, a random subset of that many images is taken instead.

- `--gt_path` prints the pose AUC (needs `pip install -e ".[benchmark]"`).
- `--model_output` reuses a previous run's 3DFM output.
- `--max_images N` takes a random subset of N images.
- `--3dgsfy` adds 3D Gaussians (`splat_epo/gaussians.ply`) with [ReSplat](https://github.com/cvg/resplat); its first run builds ReSplat's CUDA extensions once ([scripts/install_resplat.sh](scripts/install_resplat.sh)).

### Online reconstruction

```bash
python epo_online.py --frames_path <sequence>/rgb.txt --output_path out/<sequence> \
    [--gt_path <sequence>/groundtruth.txt]
```

`--frames_path` is a folder of frames or a TUM `rgb.txt`; the output is the keyframe trajectory in TUM format.

### Visual relocalization

```bash
python epo_vreloc.py --map_images <map>/images --map_path <map>/sparse \
    --query_images <queries>/images --query_path <queries>/sparse \
    --output_path out/<scene> [--retrieval file.pth] [--descriptor megaloc|dino] [--rescue] [--gt_path <model>]
```

The map is a posed COLMAP model; `--query_path` gives the queries' cameras. [benchmark/benchmark_vreloc.py](benchmark/benchmark_vreloc.py) runs it on 7-Scenes, Indoor-6, Cambridge and LaMAR.

### Refining your own 3DFM output

EPO-LM refines any reconstruction laid out as `scene/images/` plus `scene/sparse/` (a COLMAP model and `depths.pth`, a `torch.save`d dict `{image_stem: {"depth": (H, W), "confidence": (H, W), optional}}`):

```python
from epo import EPOLM

epo = EPOLM(reconstruction_path="scene/sparse", images_path="scene/images",
            depths_path="scene/sparse/depths.pth")
epo()                                   # epo(feature_stage=True) for +feat
epo.to_colmap("out/sparse_epo", save_points=True)
```

`EPOLM.from_ff(ff_data)` takes a model's output already in memory, as every wrapper's `forward()` returns it. A few demo scenes, processed with VGGT, are [here](https://cloud.tugraz.at/index.php/s/dNfD96WNJ64kZCS).

## Layout

| path | content |
|---|---|
| [src/epo](src/epo) | the package: `EPO` ([epo.py](src/epo/epo.py)), `EPOLM` ([epolm.py](src/epo/epolm.py)), Triton kernels, wrappers, online reconstruction, relocalization |
| [third_party](third_party) | the models, as git submodules fetched on first use |
| [benchmark](benchmark) | pose metric and evaluation scripts, see its [README](benchmark/README.md) |
| [tests](tests) | `python -m pytest tests/` |
| [docs](docs) | how an EPO-LM run goes |

## Citation

If you find this work useful, please consider citing:

```bibtex
@misc{durso2026revisited,
  title     = {Edge-based Pose Optimization for 3D Foundation Models Revisited},
  author    = {Mattia D'Urso and Leonardo Monchieri and Francesco Di Sario and Linfei Pan and
               Daniel Barath and Marc Pollefeys and Friedrich Fraundorfer},
  year      = {2026},
}

@inproceedings{durso2026epo,
  title     = {Boosting 3D Foundation Models with Edge-Based Pose Optimization},
  author    = {Mattia D'Urso and Christian Sormann and Mattia Rossi and Friedrich Fraundorfer},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
}
```

---

<div align="center">
  <sub>Graz University of Technology · ETH Zürich · 2026</sub>
</div>
