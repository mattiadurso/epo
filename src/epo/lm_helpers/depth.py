"""A fresh per-image or per-pixel depth correction over EPO's depth."""

from epo.modules.depth import DepthModule


def make_depth_module(epo, per_pixel: bool, grad: bool, depth=None) -> DepthModule:
    """A fresh per-image ``(a, b)`` or per-pixel DepthModule over EPO's depth.

    ``depth`` replaces the sampled edge depth (``None``: keep the current one).
    """
    old = epo.sampled_depth
    return DepthModule(
        image_id_map=epo.image_id_map,
        depth=old.depth if depth is None else depth,
        device=epo.device,
        lr=epo.z_lr,
        grad=grad,
        per_pixel=per_pixel,
        min_depth=old.min_depth,
        max_num_iterations=epo.max_num_iterations,
        warmup_steps=epo.warmup_steps,
        dtype=epo.dtype,
    )
