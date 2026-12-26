"""Cameras and depth of a 3D foundation model for photos of known calibration."""

import json
import os

import numpy as np
import torch

_SUPPORTED_COLMAP_MODELS = ("SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL")
_MODEL_RANK = {"SIMPLE_PINHOLE": 0, "SIMPLE_RADIAL": 1, "RADIAL": 2}
_RANK_TO_MODEL = ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL")


def _match_image_names(
    image_names: list[str], source_map: dict, source_desc: str
) -> dict:
    """Match ``image_names`` against ``source_map`` by relpath or unique basename."""
    unique_imgs = list(dict.fromkeys(image_names))
    img_unique = len({os.path.basename(n) for n in unique_imgs}) == len(unique_imgs)
    src_unique = len({os.path.basename(k) for k in source_map}) == len(source_map)
    by_base = (
        {os.path.basename(k): v for k, v in source_map.items()}
        if (img_unique and src_unique)
        else None
    )
    matched, missing = {}, []
    for relpath in image_names:
        if relpath in source_map:
            matched[relpath] = source_map[relpath]
        elif by_base is not None and os.path.basename(relpath) in by_base:
            matched[relpath] = by_base[os.path.basename(relpath)]
        else:
            missing.append(relpath)
    if missing:
        raise ValueError(
            f"Calibration ({source_desc}) is missing {len(missing)} image(s): {missing}"
        )
    return matched


def _parse_calibration_matrix(raw, label: str) -> np.ndarray:
    """Validate and convert a JSON 3x3 numeric matrix to float64."""
    valid = (
        isinstance(raw, list)
        and len(raw) == 3
        and all(
            isinstance(row, list)
            and len(row) == 3
            and all(isinstance(v, int | float) and not isinstance(v, bool) for v in row)
            for row in raw
        )
    )
    if not valid:
        raise ValueError(
            f"Invalid calibration matrix for {label}: expected a 3x3 numeric matrix."
        )
    arr = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(arr).all() or arr[0, 0] <= 0 or arr[1, 1] <= 0:
        raise ValueError(
            f"Invalid calibration matrix for {label}: entries must be finite "
            "with positive focal lengths."
        )
    return arr


def _load_colmap_calibration(path: str, image_names: list[str]) -> dict:
    """Read per-image intrinsics and radial distortion from a COLMAP model dir."""
    from epo.helpers.load import read_reconstruction_without_points

    rec = read_reconstruction_without_points(path)
    source_map = {im.name: rec.cameras[im.camera_id] for im in rec.images.values()}
    matched = _match_image_names(image_names, source_map, path)
    intrinsics, k1_all, k2_all, rank = {}, {}, {}, 0
    for relpath, cam in matched.items():
        name = cam.model.name
        if name in ("SIMPLE_PINHOLE", "PINHOLE"):
            mapped, k1_val, k2_val = "SIMPLE_PINHOLE", 0.0, 0.0
        elif name == "SIMPLE_RADIAL":
            mapped, k1_val, k2_val = "SIMPLE_RADIAL", float(cam.params[3]), 0.0
        elif name == "RADIAL":
            mapped = "RADIAL"
            k1_val, k2_val = float(cam.params[3]), float(cam.params[4])
        else:
            supported = ", ".join(_SUPPORTED_COLMAP_MODELS)
            raise ValueError(
                f"Unsupported COLMAP camera model {name!r} for {relpath!r}; "
                f"supported models: {supported}."
            )
        intrinsics[relpath] = np.asarray(cam.calibration_matrix(), dtype=np.float64)
        k1_all[relpath] = k1_val
        k2_all[relpath] = k2_val
        rank = max(rank, _MODEL_RANK[mapped])
    return {
        "intrinsics": intrinsics,
        "camera_model": _RANK_TO_MODEL[rank],
        "k1": k1_all if rank >= 1 else {},
        "k2": k2_all if rank >= 2 else {},
    }


def _load_json_calibration(path: str, image_names: list[str]) -> dict:
    """Read shared or per-image 3x3 ``K`` matrices from a JSON file."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, list):
        K = _parse_calibration_matrix(data, path)
        intrinsics = {relpath: K.copy() for relpath in image_names}
    elif isinstance(data, dict):
        matched = _match_image_names(image_names, data, path)
        intrinsics = {
            relpath: _parse_calibration_matrix(val, relpath)
            for relpath, val in matched.items()
        }
    else:
        raise ValueError(
            f"Invalid JSON calibration in {path}: expected a 3x3 list or "
            "an {image: 3x3} object."
        )
    return {
        "intrinsics": intrinsics,
        "camera_model": "SIMPLE_PINHOLE",
        "k1": {},
        "k2": {},
    }


def load_calibration(path: str, image_names: list[str]) -> dict:
    """Load known camera calibration for ``image_names`` from COLMAP or JSON.

    Args:
        path: COLMAP model directory or JSON file containing either a shared
            3x3 intrinsic matrix or a ``{image_name: 3x3}`` mapping.
        image_names: Relative image paths under the scene's image root.

    Returns:
        Dict with ``"intrinsics"`` (``{relpath: np.ndarray(3, 3)}`` float64),
        ``"camera_model"`` (``"SIMPLE_PINHOLE"``, ``"SIMPLE_RADIAL"`` or
        ``"RADIAL"``), and per-image ``"k1"`` / ``"k2"`` dicts (empty when not
        used by ``camera_model``).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If any image is unmatched, a matrix is not 3x3 numeric, or
            a COLMAP camera uses an unsupported model.
    """
    src = os.fspath(path)
    if not os.path.exists(src):
        raise FileNotFoundError(f"Calibration path does not exist: {src}")
    if os.path.isdir(src):
        return _load_colmap_calibration(src, image_names)
    return _load_json_calibration(src, image_names)


def _skew(v):
    """``(..., 3)`` vectors -> their ``(..., 3, 3)`` cross-product matrices."""
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*v.shape, 3)


def _resect(points, uv, valid, K, iters):
    """Rigid motion ``(R, t)`` per image that puts ``points`` on ``uv``.

    The least sum of reprojection distances, by reweighted Gauss-Newton steps
    from the identity; ``points`` ``(S, P, 3)`` in the camera's frame, ``uv``
    ``(P, 2)`` px, ``K`` ``(S, 3, 3)``.
    """
    f, c = K[:, None, [0, 1], [0, 1]], K[:, None, :2, 2]
    R = torch.eye(3, dtype=K.dtype, device=K.device).repeat(len(K), 1, 1)
    t = torch.zeros_like(points[:, 0])
    for _ in range(iters):
        Y = points @ R.mT + t[:, None]
        front = valid & (Y[..., 2] > 1e-6)
        z = Y[..., 2:].clamp(min=1e-6)
        p = Y[..., :2] / z
        r = f * p + c - uv
        w = front / r.norm(dim=-1).clamp(min=1e-3)  # squares -> distances
        eye = torch.eye(2, dtype=K.dtype, device=K.device).expand(*p.shape, 2)
        d_proj = (f / z)[..., None] * torch.cat([eye, -p[..., None]], -1)
        J = torch.cat([d_proj @ -_skew(Y), d_proj], -1)
        Jw = (J * w[..., None, None]).flatten(1, 2).mT
        step, info = torch.linalg.solve_ex(
            Jw @ J.flatten(1, 2), -Jw @ r.flatten(1)[..., None]
        )
        ok = (info == 0) & (front.sum(1) >= 3) & torch.isfinite(step).all(dim=(1, 2))
        step = torch.where(ok[:, None, None], step, 0.0)
        for _ in range(8):
            turn = torch.linalg.matrix_exp(_skew(step[:, :3, 0]))
            Rn, tn = turn @ R, (turn @ t[..., None] + step[:, 3:])[..., 0]
            z_next = torch.einsum("spc,sc->sp", points, Rn[:, 2]) + tn[:, 2:3]
            ratio = torch.where(front, z_next / z[..., 0], torch.nan)
            bad = torch.nanmedian(ratio, dim=1).values < 0.1
            if not bad.any():
                break
            step = torch.where(bad[:, None, None], 0.5 * step, step)
        R, t = torch.where(bad[:, None, None], R, Rn), torch.where(bad[:, None], t, tn)
    return R, t


def fit_to_calibration(depth, K_model, poses, K, stride=16, iters=20):
    """Poses and depth of a model whose photos have the known calibration ``K``.

    A model predicts its own focal and takes the picture's middle for the
    principal point; its poses and depth hold for that camera only. Here its
    3D points stay where they are, each camera is solved again on its own
    points with ``K``, and its depth is read again from there. With ``K`` the
    model's own calibration nothing changes.

    Assumes zero-skew, undistorted ``K`` (distortion terms are not applied
    during resection) and runs in FP64 on the input device (~1 GB GPU memory
    for 150 images at 512x512).

    Args:
        depth: ``(S, H, W)`` depth maps; NaN or non-positive where invalid.
        K_model: ``(S, 3, 3)`` the model's intrinsics, in the maps' pixels.
        poses: ``(S, 3, 4)`` camera-from-world.
        K: ``(S, 3, 3)`` the known intrinsics, in the maps' pixels.
        stride: Distance (px) of the depth samples the cameras are solved on.
        iters: Gauss-Newton iterations.

    Returns:
        ``(depth, poses)``, of the inputs' shapes and dtypes.
    """
    z = depth.double()
    K_model, K, P = K_model.to(z), K.to(z), poses.to(z)
    v, u = torch.meshgrid(
        *(torch.arange(n).to(z) + 0.5 for n in z.shape[1:]), indexing="ij"
    )
    uv = torch.stack([u, v], -1)
    ray = (uv - K_model[:, None, None, :2, 2]) / K_model[:, None, None, [0, 1], [0, 1]]
    points = torch.cat([ray, torch.ones_like(ray[..., :1])], -1) * z[..., None]
    valid = torch.isfinite(z) & (z > 0)
    s = slice(min(stride // 2, max(min(z.shape[1:]) - 1, 0)), None, stride)
    grid = torch.nan_to_num(points[:, s, s]).flatten(1, 2)
    R, t = _resect(grid, uv[s, s].flatten(0, 1), valid[:, s, s].flatten(1), K, iters)
    z_new = torch.einsum("shwc,sc->shw", points, R[:, 2]) + t[:, 2, None, None]
    z_new = torch.where(valid & (z_new > 0), z_new, torch.nan)
    R_new = R @ P[:, :, :3]
    t_new = R @ P[:, :, 3:] + t[..., None]
    return z_new.to(depth), torch.cat([R_new, t_new], -1).to(poses)
