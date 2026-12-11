"""Visual relocalization benchmark: pose recall of ``epo_vreloc.py``'s pipeline.

python benchmark/benchmark_vreloc.py run --dataset cambridge --scene ShopFacade
python benchmark/benchmark_vreloc.py report --dataset cambridge

``run`` localizes every test image of a scene against its training images
(one scene per process) and keeps the poses in
``<output_path>/<dataset>/<scene>.pth``; a stopped run resumes. ``report``
prints, per scene and averaged over the scenes, the share of queries whose
camera-centre and rotation errors are both below each threshold, and the
median seconds a query takes: its global descriptor, the network, the solve.
Loading and encoding the map is done once and is not in those seconds; run
alone on the GPU for them to mean anything.

Each scene is ``<data>/<folder>/<scene>/{train,test}/{images,sparse}``, with
COLMAP models. 7-Scenes takes its poses and focals from the SfM pseudo ground
truth of Brachmann et al. (ICCV 2021). The roots come from the ``reloc`` entry
of ``benchmark/paths.json``::

    "reloc": {"data": "...", "hloc": "...", "hloc_names": "..."}

With ``hloc`` and ``hloc_names`` (HLoc's stored MegaLoc descriptors and its
name tables), the retrieval file of a scene is written from those descriptors,
as in the paper's runs; without them MegaLoc runs here.
"""

import argparse
import json
import logging
import os
import time

import numpy as np
import torch

from epo.reloc.relocalizer import Relocalizer, load_network, pose_errors
from epo.reloc.retrieval import load_descriptors, load_megaloc, megaloc_descriptor
from epo.reloc.scene import Images, read_colmap

# Thresholds are (metres, degrees), strict then loose; ``paper`` is the loose
# recall of the paper's table.
DATASETS = {
    "7scenes": {
        "folder": "seven_scenes", "hloc": "seven_scenes_sfm_u200_mall",
        "scenes": ("chess", "fire", "heads", "office", "pumpkin", "redkitchen",
                   "stairs"),
        "bounds": ((0.02, 2.0), (0.05, 5.0)), "paper": 98.0,
    },
    "indoor6": {
        "folder": "indoor6", "hloc": "indoor6_original_u200_mall",
        "scenes": ("scene1", "scene2a", "scene3", "scene4a", "scene5", "scene6"),
        "bounds": ((0.02, 2.0), (0.05, 5.0)), "paper": 90.1,
    },
    "cambridge": {
        "folder": "cambridge_landmarks_pinhole",
        "hloc": "cambridge_landmarks_original_u200_mall",
        "scenes": ("GreatCourt", "KingsCollege", "OldHospital", "ShopFacade",
                   "StMarysChurch"),
        "bounds": ((0.25, 2.0), (0.50, 5.0)), "paper": 94.9,
    },
    # One folder per scene (lamar_cab/CAB, ...); queries no map image pairs
    # with get the second chance of ``Relocalizer(rescue=True)``.
    "lamar": {
        "folder": "lamar_{scene}", "hloc": "lamar_{scene}_original_u200_mall",
        "scenes": ("CAB", "HGE", "LIN"),
        "bounds": ((0.10, 1.0), (1.0, 5.0)), "paper": 79.0, "rescue": True,
    },
}  # fmt: skip
# A training image whose reference pose is wrong.
INVALID = {("cambridge", "GreatCourt"): ("seq5/frame00297.png",)}
PSEUDO_GT = "seven_scenes/visloc_pseudo_gt_limitations/pgt/sfm/7scenes"
SAVE_EVERY = 200


def read_pose_file(path, images):
    """``images`` with the poses and focals of a pseudo ground truth file.

    Each line is ``name qw qx qy qz tx ty tz f``, world-to-camera.
    """
    from scipy.spatial.transform import Rotation

    rows = {}
    with open(path) as lines:
        for line in lines:
            name, *values = line.split()
            rows[name] = [float(v) for v in values]
    w2c = np.tile(np.eye(4), (len(images.names), 1, 1))
    for i, name in enumerate(images.names):
        qw, qx, qy, qz, *t = rows[name][:7]
        w2c[i, :3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        w2c[i, :3, 3] = t
    focal = np.array([rows[name][7] for name in images.names])
    return Images(images.names, images.root, focal, images.principal, w2c)


def load_scene(data, dataset, scene):
    """The map (training images) and the queries (test images) of a scene."""
    out = []
    folder = DATASETS[dataset]["folder"].format(scene=scene.lower())
    for split in ("train", "test"):
        root = os.path.join(data, folder, scene, split)
        skip = INVALID.get((dataset, scene), ()) if split == "train" else ()
        images = read_colmap(f"{root}/sparse", f"{root}/images", skip)
        if dataset == "7scenes":
            poses = os.path.join(data, PSEUDO_GT, f"{scene}_{split}.txt")
            images = read_pose_file(poses, images)
        out.append(images)
    return out


def hloc_descriptors(roots, dataset, scene, map_images, queries, out):
    """Write the retrieval file ``out`` from HLoc's stored MegaLoc descriptors."""
    import h5py

    tree = DATASETS[dataset]["hloc"].format(scene=scene.lower())
    data = {"descriptor": "megaloc"}
    stored = os.path.join(roots["hloc"], tree, scene, "megaloc_loma/global-megaloc.h5")
    with h5py.File(stored, "r") as h5:
        for key, split, prefix, images in (
            ("map", "train", "db/", map_images),
            ("query", "test", "query/", queries),
        ):
            names = os.path.join(roots["hloc_names"], tree, scene, split, "names.json")
            with open(names) as f:
                flat = {name: prefix + k for k, name in json.load(f).items()}
            rows = [np.asarray(h5[flat[n]]["global_descriptor"]) for n in images.names]
            data[f"{key}_names"] = images.names
            data[key] = torch.from_numpy(np.stack(rows)).float()
    torch.save(data, out)


def run(args, roots):
    """Localize the queries of one scene; the poses are kept as they come."""
    map_images, queries = load_scene(roots["data"], args.dataset, args.scene)
    folder = os.path.join(args.output_path, args.dataset)
    os.makedirs(folder, exist_ok=True)
    retrieval = os.path.join(folder, f"{args.scene}.retrieval.pth")
    if not os.path.exists(retrieval) and "hloc" in roots:
        hloc_descriptors(
            roots, args.dataset, args.scene, map_images, queries, retrieval
        )
    network = load_network(args.cuda_id)
    descriptors = load_descriptors(retrieval, "megaloc", network, map_images, queries)
    rescue = DATASETS[args.dataset].get("rescue", False)
    relocalizer = Relocalizer(network, map_images, queries, descriptors, rescue)
    megaloc = load_megaloc(network.device)
    out = os.path.join(folder, f"{args.scene}.pth")
    done = torch.load(out) if os.path.exists(out) else {"pose": [], "seconds": []}
    n = len(queries.names) if args.queries is None else args.queries
    for i in range(len(done["pose"]), n):
        torch.cuda.synchronize()
        start = time.perf_counter()
        # A query's seconds count its descriptor, computed here as a deployed
        # run would; the ranking reads the stored one.
        megaloc_descriptor(megaloc, queries.path(i))
        solve = relocalizer.localize(i)
        torch.cuda.synchronize()
        done["seconds"].append(time.perf_counter() - start)
        pose = np.full((3, 4), np.nan) if solve.pose is None else solve.pose
        done["pose"].append(torch.from_numpy(pose))
        if (i + 1) % SAVE_EVERY == 0 or i + 1 == n:
            torch.save({**done, "names": queries.names[: i + 1]}, out)
            print(f"{args.scene}: {i + 1} / {n} queries", flush=True)


def scene_recall(folder, roots, dataset, scene):
    """Recall (%) at the dataset's bounds and the seconds of each query."""
    done = torch.load(os.path.join(folder, f"{scene}.pth"))
    _, queries = load_scene(roots["data"], dataset, scene)
    index = {name: i for i, name in enumerate(queries.names)}
    truth = queries.w2c[[index[name] for name in done["names"]]]
    poses = [None if p.isnan().any() else p.numpy() for p in done["pose"]]
    position, rotation = pose_errors(poses, truth)
    recall = [
        100 * np.mean((position < metres) & (rotation < degrees))
        for metres, degrees in DATASETS[dataset]["bounds"]
    ]
    return recall, np.asarray(done["seconds"]), len(poses)


def report(args, roots):
    """Print the recall per scene and its mean over the scenes.

    The seconds of a dataset are the median over all its queries, pooled.
    """
    spec = DATASETS[args.dataset]
    folder = os.path.join(args.output_path, args.dataset)
    scenes = [s for s in spec["scenes"] if os.path.exists(f"{folder}/{s}.pth")]
    header = " | ".join(f"{m * 100:g} cm, {d:g} deg" for m, d in spec["bounds"])
    print(f"{args.dataset}: recall % at {header} | median s a query | queries")
    rows, pooled = [], []
    for scene in scenes:
        recall, seconds, n = scene_recall(folder, roots, args.dataset, scene)
        rows.append(recall)
        pooled.append(seconds)
        median = np.median(seconds)
        print(f"  {scene:<14} {recall[0]:6.2f} | {recall[1]:6.2f} | {median:.2f} | {n}")
    mean, median = np.mean(rows, axis=0), np.median(np.concatenate(pooled))
    print(
        f"  mean of {len(scenes)} / {len(spec['scenes'])} scenes: {mean[0]:.2f} | "
        f"{mean[1]:.2f} | {median:.2f} pooled (paper, loose bound: {spec['paper']})"
    )


def parse_args():
    """Command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("run", "report"))
    parser.add_argument("--dataset", required=True, choices=tuple(DATASETS))
    parser.add_argument("--scene", default=None, help="The scene to run.")
    parser.add_argument("--output_path", default="benchmark_results/reloc")
    parser.add_argument("--queries", type=int, default=None, help="First N only.")
    parser.add_argument("--cuda_id", type=int, default=0)
    return parser.parse_args()


def main():
    """Run one scene, or report a dataset."""
    args = parse_args()
    logging.getLogger("epo").setLevel(logging.WARNING)
    paths = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paths.json")
    with open(paths) as f:
        roots = json.load(f)["reloc"]
    if args.command == "run":
        run(args, roots)
    else:
        report(args, roots)


if __name__ == "__main__":
    main()
