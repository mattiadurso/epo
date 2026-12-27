"""A map's encoding: what the network reads of each map image, computed once.

VGGT-Omega's encoder reads one image at a time, so the patch tokens of a map
image are the same in every local map it joins. They are computed when the
map is loaded; a query then costs the encoder one image, whatever the size
of its local map.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from epo.chunks import exact
from epo.reloc.scene import frame_focal, frame_principal, load_frame


@dataclass
class MapEncoding:
    """The map images as the network and the solver read them."""

    frames: torch.Tensor  # (M, 3, H, W) uint8
    tokens: torch.Tensor  # (M, P, C) the encoder's patch tokens
    focal: np.ndarray  # (M,) pixels of the frames
    principal: np.ndarray  # (M, 2) pixels of the frames


class _Stored(torch.nn.Module):
    """Stands in for the encoder: hands back the tokens it holds."""

    tokens = None

    def forward(self, images):
        """The stored tokens of ``images``."""
        return self.tokens


@exact
@torch.no_grad()
def encode(network, frames):
    """The encoder's patch tokens ``(N, P, C)`` of frames ``(N, 3, H, W)``."""
    network._join_warm_up()
    aggregator = network.model.aggregator
    x = ((frames[None] - aggregator._resnet_mean) / aggregator._resnet_std)[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return aggregator.patch_embed(x)["x_norm_patchtokens"]


def encode_map(network, images, size, batch=32):
    """Load and encode every image of a map.

    Args:
        network: the VGGT-Omega wrapper.
        images: the map's :class:`~epo.reloc.scene.Images`.
        size: the scene's frame size (:func:`epo.reloc.scene.frame_size`).
        batch: images per encoder pass.
    """
    n = len(images.names)
    frames, tokens, sizes = None, None, []
    with ThreadPoolExecutor(8) as pool:
        for lo in range(0, n, batch):
            paths = [images.path(i) for i in range(lo, min(lo + batch, n))]
            loaded = list(pool.map(lambda path: load_frame(path, size), paths))
            chunk = torch.stack([frame for frame, _ in loaded])
            encoded = encode(network, chunk.to(network.device)).cpu()
            if tokens is None:
                frames = torch.empty(n, *chunk.shape[1:], dtype=torch.uint8)
                tokens = torch.empty(n, *encoded.shape[1:], dtype=encoded.dtype)
            frames[lo : lo + batch] = (chunk * 255).round().to(torch.uint8)
            tokens[lo : lo + batch] = encoded
            sizes += [file_size for _, file_size in loaded]
    cameras = zip(images.focal, images.principal, sizes, strict=True)
    focal, principal = zip(
        *(
            (frame_focal(f, s, size), frame_principal(p, s, size))
            for f, p, s in cameras
        ),
        strict=True,
    )
    return MapEncoding(frames, tokens, np.array(focal), np.array(principal))


@exact
@torch.no_grad()
def forward(network, tokens, images):
    """VGGT-Omega on frames whose patch tokens are known.

    Args:
        network: the VGGT-Omega wrapper.
        tokens: the frames' patch tokens ``(S, P, C)``, on the network's device.
        images: the frames ``(S, 3, H, W)``, on the network's device.

    Returns:
        World-to-camera ``(S, 3, 4)`` (numpy), depth ``(S, H, W)`` and its
        confidence ``(S, H, W)`` (on the device); the first frame holds the
        gauge.
    """
    from epo.wrapper.sparse_attention import frames
    from epo.wrapper.vggt_omega_wrapper import encoding_to_camera

    aggregator = network.model.aggregator
    stored = _Stored()
    stored.tokens = tokens
    network._join_warm_up()
    encoder, aggregator.patch_embed = aggregator.patch_embed, stored
    try:
        with frames(len(images)):
            out = network.model(images)
    finally:
        aggregator.patch_embed = encoder
    pose, _ = encoding_to_camera(out["pose_enc"], images.shape[-2:])
    return pose[0].cpu().numpy(), out["depth"][0, ..., 0], out["depth_conf"][0]
