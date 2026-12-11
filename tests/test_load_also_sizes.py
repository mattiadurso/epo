"""``load_and_preprocess_images(also_sizes=...)``: the extra sizes, resized
from the same decoded file, equal a separate load at that size bit for bit,
and the main size is unchanged (EPOLM's fine stage reuses them,
``lm_helpers.edges.prefetch_inputs``).
"""

import numpy as np
import pytest
import torch
from PIL import Image

from epo.helpers.load import also_entry, load_and_preprocess_images


@pytest.mark.parametrize("load_with_pad", [False, True])
def test_also_sizes_match_a_separate_load(tmp_path, load_with_pad):
    """Random JPEGs of three shapes, loaded at 512 with 1024 also, at 512 and at 1024."""
    rng = np.random.default_rng(0)
    paths = []
    for i, (w, h) in enumerate([(1500, 1000), (900, 1600), (2048, 1536)]):
        path = tmp_path / f"img{i}.jpg"
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(
            path, quality=90
        )
        paths.append(str(path))
    kw = dict(max_workers=2, load_with_pad=load_with_pad, device="cpu")
    both = load_and_preprocess_images(
        paths, str(tmp_path), target_size=512, also_sizes=(1024,), **kw
    )
    small = load_and_preprocess_images(paths, str(tmp_path), target_size=512, **kw)
    large = load_and_preprocess_images(paths, str(tmp_path), target_size=1024, **kw)
    assert list(both) == list(small) == list(large)
    for name, entry in both.items():
        assert torch.equal(entry["image"], small[name]["image"])
        assert entry["hw"] == small[name]["hw"]
        assert "also" not in small[name]
        fine = also_entry(entry["also"][1024], device="cpu")
        assert torch.equal(fine["image"], large[name]["image"])
        assert torch.equal(fine["coords"], large[name]["coords"])
        assert fine["scale"] == large[name]["scale"] and fine["hw"] == large[name]["hw"]
