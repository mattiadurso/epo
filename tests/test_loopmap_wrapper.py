"""LoopMapWrapper's conversions, with a fake mapper (no weights, CPU).

Checks the inference grid (upstream ``inference_size_hw``), the world-to-camera
inversion, the principal point at the frame centre, the
ff_data entries, and the rescale of the exported cameras to the file size.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("epo.wrapper.loopmap_wrapper")
from epo.wrapper.loopmap_wrapper import LoopMapWrapper  # noqa: E402


class _FakeMapper:
    """Returns fixed cameras and a constant depth for whatever images it gets."""

    def loop(self, images, max_steps=None, adaptive_stopping=None):
        """One ``primary`` reconstruction, as ``LoopMapper.loop`` returns."""
        self.max_steps = max_steps
        n, _, h, w = images.shape
        c2w = torch.eye(4).repeat(n, 1, 1)
        c2w[:, 0, 3] = torch.arange(n, dtype=torch.float32)
        k = torch.tensor([[400.0, 0, w / 2], [0, 400.0, h / 2], [0, 0, 1]])
        rec = SimpleNamespace(
            camera_to_world=c2w,
            intrinsics=k.repeat(n, 1, 1),
            depth=torch.full((n, h, w), 2.0),
            refinement_steps=3,
        )
        return SimpleNamespace(primary=rec)


@pytest.fixture()
def wrapper():
    """A LoopMapWrapper on the CPU with the fake mapper."""
    w = object.__new__(LoopMapWrapper)
    w.device = torch.device("cpu")
    w.framing = "auto"
    w.max_steps = w.last_steps = None
    w.adaptive = True
    w.model = _FakeMapper()
    return w


@pytest.fixture()
def scene(tmp_path):
    """Three 1000x600 images in one camera folder."""
    folder = tmp_path / "images" / "1"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for i in range(3):
        arr = rng.integers(0, 255, (600, 1000, 3), dtype=np.uint8)
        Image.fromarray(arr).save(folder / f"{i:03d}.png")
    return tmp_path / "images"


def test_forward_conversions(wrapper, scene, tmp_path):
    """Grid, poses, principal point, ff_data and the exported cameras."""
    ff, rec, depths = wrapper.forward(str(scene), str(tmp_path / "out"), save=False)
    assert wrapper.last_steps == 3
    assert sorted(ff) == ["1/000.png", "1/001.png", "1/002.png"]
    e = ff["1/001.png"]
    assert tuple(e["resize_hw"]) == (304, 512)  # 600 * 512 / 1000 = 307.2 -> 304
    assert tuple(e["file_wh"]) == (1000, 600)
    assert torch.allclose(e["pose"][:, 3], torch.tensor([-1.0, 0, 0]))
    assert torch.allclose(e["intrinsic"][:2, 2], torch.tensor([256.0, 152.0]))
    assert torch.all(e["depth"] == 2.0) and "confidence" not in e
    assert set(depths) == {"1/000", "1/001", "1/002"}
    assert all("confidence" not in entry for entry in depths.values())
    cam = next(iter(rec.cameras.values()))
    assert (cam.width, cam.height) == (1000, 600)
    fx, fy, cx, cy = cam.params
    assert np.allclose([fx, cx], [400 * 1000 / 512, 256.0 * 1000 / 512])
    assert np.allclose([fy, cy], [400 * 600 / 304, 152.0 * 600 / 304])


def test_loopmap_depths_survive_dense_refit_export(wrapper, scene, tmp_path):
    """Omitting placeholder confidence keeps all valid depths in dense export."""
    from epo.lm_helpers.depth_refit import refit_depth_maps

    _, _, depths = wrapper.forward(str(scene), str(tmp_path / "out"), save=False)
    entry = next(iter(depths.values()))
    d = entry["depth"]
    h, w = d.shape
    item = {
        "depth": d,
        "confidence": entry.get("confidence"),
        "image": torch.zeros(3, h, w),
        "xy": torch.tensor([[10.0, 10.0], [20.0, 20.0]]),
        "t": torch.tensor([2.0, 2.0]),
    }
    out = refit_depth_maps([item], "field")[0]
    assert int(out.count_nonzero()) == h * w


def test_loopmap_defaults_enable_fast_mode():
    """The imported LoopMapper enables fast inference by default."""
    import inspect

    import epo.wrapper.loopmap_wrapper as lw

    for fn in (lw.LoopMapper.from_pretrained, lw.LoopMapper.from_checkpoint):
        params = inspect.signature(fn).parameters
        assert getattr(params.get("accelerate"), "default", None) == "auto"


@pytest.mark.parametrize("kwargs, passes", [({}, 4), ({"max_steps": 7}, 7)])
def test_passes_are_capped_at_four_unless_given(monkeypatch, kwargs, passes):
    """``max_steps`` (LoopMap's K) is 4 by default and reaches the model."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(LoopMapWrapper, "_load_model", lambda *_: _FakeMapper())
    w = LoopMapWrapper(**kwargs)
    w._run_model(torch.zeros(2, 3, 32, 32))
    assert w.model.max_steps == passes


def test_load_model_keeps_native_loopmap_unmodified(monkeypatch, tmp_path):
    """LoopMapWrapper keeps fast LoopMap inference with full-precision weights."""
    from loopmap.models.memory_efficient_inference import resolve_memory_efficient

    import epo.wrapper.loopmap_wrapper as lw

    sentinel = object()
    calls = []

    class _FakeLoopMapper:
        @staticmethod
        def from_pretrained(model_path, *, device=None, memory_efficient=None):
            calls.append(("pretrained", model_path, device, memory_efficient))
            return sentinel

        @staticmethod
        def from_checkpoint(model_path, *, device=None, memory_efficient=None):
            calls.append(("checkpoint", model_path, device, memory_efficient))
            return sentinel

    monkeypatch.setattr(lw, "LoopMapper", _FakeLoopMapper)
    w = object.__new__(LoopMapWrapper)
    w.device = torch.device("cpu")
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"")
    opt = {"quantize_weights": False}
    assert w._load_model("facebook/loopmap") is sentinel
    assert w._load_model(str(ckpt)) is sentinel
    assert calls == [
        ("pretrained", "facebook/loopmap", torch.device("cpu"), opt),
        ("checkpoint", str(ckpt), torch.device("cpu"), opt),
    ]
    cuda = torch.device("cuda", 0)
    auto = resolve_memory_efficient("auto", device=cuda)
    resolved = resolve_memory_efficient(calls[0][3], device=cuda)
    assert resolved.quantize_weights is False
    assert resolved.host_offload_above_patches == auto.host_offload_above_patches
    assert resolved.host_offload_above_patches is not None
