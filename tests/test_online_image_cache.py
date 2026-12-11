"""EPO online's image cache (``VGGTOmegaChunker(image_cache=...)``): a batch larger than what the cache still holds.

Decoding the images a batch lacks evicts the oldest cached ones, which may be the batch's own. Previously, the
batch was then read back from the cache and raised ``KeyError``; EPO online dropped that loop candidate silently (over
``image_cache`` keyframes). No model and no GPU: the loader is replaced by one that makes an image from its path.
"""

import sys
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture()
def chunker(monkeypatch):
    """A chunker without its network, holding 4 images; ``decoded`` lists what the loader was asked for."""
    from epo import online
    from epo.online import VGGTOmegaChunker

    decoded = []

    def loader(paths, _target_size):
        decoded.append(list(paths))
        images = torch.stack([torch.full((3, 2, 2), int(p) / 255) for p in paths])
        return images, torch.tensor(
            [[float(p)] * 6 for p in paths], dtype=torch.float32
        )

    monkeypatch.setattr(online.image_load, "load_square_pil", loader)
    c = object.__new__(VGGTOmegaChunker)
    c.wrapper = SimpleNamespace(_square_side=lambda: 4)
    c.load_resolution = 4
    c.image_cache = 4
    c._images = OrderedDict()
    c._images_lock = threading.Lock()
    c._prefetch_pool = ThreadPoolExecutor(max_workers=1)
    c._prefetching = {}
    return c, decoded


def values(loaded):
    """The paths a loaded batch stands for, read back from its pixels and its coordinates."""
    images, coords = loaded
    assert torch.equal((images[:, 0, 0, 0] * 255).round(), coords[:, 0])
    return [str(int(v)) for v in coords[:, 0]]


def test_a_batch_larger_than_the_cache(chunker):
    c, _decoded = chunker
    batch = ["1", "2", "3", "4", "5", "6"]
    assert values(c._load(batch)) == batch
    assert list(c._images) == ["3", "4", "5", "6"]


def test_a_cached_image_evicted_by_its_own_batch(chunker):
    c, decoded = chunker
    c._load(["1", "2", "3", "4"])
    batch = [
        "1",
        "5",
        "6",
        "7",
        "8",
    ]  # "1" is the oldest: decoding the other four evicts it
    assert values(c._load(batch)) == batch
    got = sorted(sum(decoded, []))
    expected = ["1", "2", "3", "4", "5", "6", "7", "8"]
    assert got == expected, "what the cache had is not decoded again"


def test_a_prefetched_batch_larger_than_the_cache(chunker):
    c, decoded = chunker
    batch = ["1", "2", "3", "4", "5", "6"]
    c.prefetch(batch)
    assert values(c._load(batch)) == batch
    got = sorted(sum(decoded, []))
    expected = sorted(batch + ["1", "2"])
    assert got == expected, "the two evicted by the prefetch are decoded again"


def test_the_cache_serves_what_it_holds(chunker):
    c, decoded = chunker
    c._load(["1", "2", "3"])
    assert values(c._load(["3", "1", "3"])) == ["3", "1", "3"]
    assert sorted(sum(decoded, [])) == ["1", "2", "3"]


def test_prefetch_supplies_the_batch_with_bit_identical_round_trip(
    chunker, monkeypatch
):
    """``prefetch`` decodes on its thread so ``_load`` decodes nothing; all 256 byte
    values round-trip via uint8 bit-identically and non-byte floats keep float32.
    """
    c, decoded = chunker
    ramp = torch.arange(256, dtype=torch.uint8).reshape(16, 16)
    byte_img = torch.stack([ramp, ramp.T, 255 - ramp]).to(torch.float32).div(255)
    by_path = {
        "bytes": (byte_img, torch.tensor([0.0, 1.0, 2.0, 3.0, 16.0, 16.0])),
        "float": (
            torch.full((3, 16, 16), 0.1234567, dtype=torch.float32),
            torch.tensor([1.0, 2.0, 3.0, 4.0, 16.0, 16.0]),
        ),
    }

    def loader(paths, _target_size):
        decoded.append(list(paths))
        return (
            torch.stack([by_path[p][0].clone() for p in paths]),
            torch.stack([by_path[p][1].clone() for p in paths]),
        )

    from epo import online

    monkeypatch.setattr(online.image_load, "load_square_pil", loader)
    batch = ["bytes", "float", "bytes"]
    c.prefetch(batch)
    assert set(c._prefetching) == {"bytes", "float"}
    for future in set(c._prefetching.values()):
        future.result()
    assert sorted(sum(decoded, [])) == ["bytes", "float"]
    got_imgs, got_coords = c._load(batch)
    got = sorted(sum(decoded, []))
    assert got == ["bytes", "float"], "_load must be served by prefetch"
    assert torch.equal(got_imgs, torch.stack([by_path[p][0] for p in batch]))
    assert torch.equal(got_coords, torch.stack([by_path[p][1] for p in batch]))
    assert c._images["bytes"][0].dtype == torch.uint8
    assert c._images["float"][0].dtype == torch.float32
