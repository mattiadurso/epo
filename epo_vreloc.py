"""EPO reloc: query images localized in a map of posed images.

python epo_vreloc.py --map_images <map>/images --map_path <map>/sparse \
    --query_images <queries>/images --query_path <queries>/sparse \
    --output_path out/<scene> [--retrieval file.pth] [--descriptor megaloc] \
    [--rescue] [--gauge_floor 0.5] [--gt_path <model>]

``--map_path`` is a COLMAP model with the map's cameras and poses,
``--query_path`` one with the queries' cameras (its poses are not read). A
camera is read as a pinhole with one focal (fx): lens distortion and a second
focal are left out, with a warning (EPO-LM's own exports are RADIAL). The
map keeps no 3D model: only its images, their cameras and a global descriptor
each. ``--retrieval`` is the file with the descriptors and the image names;
it is computed and written (MegaLoc, or VGGT-Omega's DINO class token) when
it does not exist. For every query, VGGT-Omega runs on the query and its
retrieved map images, and EPO-LM refines the query against those images held
at their known poses. A query paired with fewer than 4 of its 20 retrieved
images is solved again on its 10 best; ``--rescue`` (the paper's LaMAR
setting) gives one that pairs with none of those a wider pair test and then
a compact local map. The map is taken as metric: a map camera whose
predicted centre is further than 0.5 units (or a tenth of the local map's
spread, if that is more) from its known one is left out of the local map.
For a map that is not in metres (EPO-LM's own export of a 3D foundation
model's output), give ``--gauge_floor`` in the map's units; at 0.5 its local
maps are narrower than the bound, which then tests nothing. Writes ``<output_path>/sparse_epo``: the queries' model
with their poses in the map's frame; a query without a pose is left out, and
the model is written also when a query ends the run. The map's images must
share one orientation (landscape or portrait); a query of the other one, or
one whose file cannot be read, gets no pose.
"""

import argparse
import logging
import os

import numpy as np
import pycolmap

from epo.reloc.relocalizer import Relocalizer, load_network, pose_errors
from epo.reloc.retrieval import load_descriptors
from epo.reloc.scene import read_colmap


def export(query_path, queries, poses, out):
    """Write the queries' model with their poses; one without a pose is left out.

    Every image is written with a frame of its own: a query is solved by
    itself, so its pose is its camera's, also when the queries' model ties
    several cameras into a rig.
    """
    source = pycolmap.Reconstruction(query_path)
    images = {image.name: image for image in source.images.values()}
    rec = pycolmap.Reconstruction()
    for camera in source.cameras.values():
        rec.add_camera_with_trivial_rig(camera)
    for name, pose in zip(queries.names, poses, strict=True):
        if pose is None:
            continue
        old = images[name]
        image = pycolmap.Image(
            name=name, camera_id=old.camera_id, image_id=old.image_id
        )
        rigid = pycolmap.Rigid3d(pycolmap.Rotation3d(pose[:, :3]), pose[:, 3])
        rec.add_image_with_trivial_frame(image, rigid)
    os.makedirs(out, exist_ok=True)
    rec.write(out)


def parse_args():
    """Command line."""
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0], fromfile_prefix_chars="@"
    )
    parser.add_argument("--map_images", required=True)
    parser.add_argument("--map_path", required=True, help="COLMAP model of the map.")
    parser.add_argument("--query_images", required=True)
    parser.add_argument("--query_path", required=True, help="The queries' cameras.")
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--retrieval", default=None, help="Descriptors (.pth).")
    parser.add_argument("--descriptor", default="megaloc", choices=("megaloc", "dino"))
    parser.add_argument(
        "--rescue", action="store_true", help="Second chance for unpaired queries."
    )
    parser.add_argument(
        "--gauge_floor", type=float, default=0.5,
        help="Smallest bound on a map camera's centre, map units (0.5: metric map).",
    )  # fmt: skip
    parser.add_argument("--gt_path", default=None, help="COLMAP model, errors only.")
    parser.add_argument("--cuda_id", type=int, default=0)
    return parser.parse_args()


def main():
    """Load the map and the queries, localize each query, export."""
    args = parse_args()
    logging.getLogger("epo").setLevel(logging.WARNING)
    map_images = read_colmap(args.map_path, args.map_images)
    queries = read_colmap(args.query_path, args.query_images)
    network = load_network(args.cuda_id)
    retrieval = args.retrieval or os.path.join(args.output_path, "retrieval.pth")
    descriptors = load_descriptors(
        retrieval, args.descriptor, network, map_images, queries
    )
    relocalizer = Relocalizer(
        network, map_images, queries, descriptors, args.rescue, args.gauge_floor
    )
    poses = [None] * len(queries.names)
    out = os.path.join(args.output_path, "sparse_epo")
    try:
        for i in range(len(poses)):
            poses[i] = relocalizer.localize(i).pose
    finally:
        # Also when a query ends the run: the queries solved before it are kept.
        export(args.query_path, queries, poses, out)
    print(f"{len(map_images.names)} map images, {len(poses)} queries, model in {out}")
    if args.gt_path is not None:
        truth = read_colmap(args.gt_path, args.query_images)
        index = {name: i for i, name in enumerate(truth.names)}
        true = truth.w2c[[index[name] for name in queries.names]]
        position, rotation = pose_errors(poses, true)
        print(
            f"median query error: {np.median(position):.4f} (map units), "
            f"{np.median(rotation):.3f} deg"
        )


if __name__ == "__main__":
    main()
