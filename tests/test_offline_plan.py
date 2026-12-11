"""``epo_offline.plan``: one pass, the large-scene pipeline or a random subset."""

import argparse
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import epo_offline  # noqa: E402


def _args(tmp_path, count, **kwargs):
    images = tmp_path / "images" / "1"
    images.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (images / f"{i}.jpg").write_bytes(b"")
    base = dict(
        images_path=str(tmp_path / "images"), model="vggt_omega_416", version=2,
        max_images=None, model_output=None, cuda_id=0,
    )  # fmt: skip
    return argparse.Namespace(**{**base, **kwargs})


@pytest.fixture()
def cap(monkeypatch):
    monkeypatch.setattr(epo_offline, "capacity", lambda model, cuda_id: 5)


def test_a_scene_that_fits_runs_one_pass_on_all_images(tmp_path, cap):
    assert epo_offline.plan(_args(tmp_path, 5)) == ("single", None)


def test_a_larger_scene_runs_the_large_pipeline_with_epo_lm(tmp_path, cap):
    assert epo_offline.plan(_args(tmp_path, 6)) == ("large", 5)


def test_epo_takes_a_random_subset_of_what_fits(tmp_path, cap):
    with pytest.warns(UserWarning, match="taken at random"):
        assert epo_offline.plan(_args(tmp_path, 6, version=1)) == ("single", 5)


def test_max_images_and_a_saved_output_come_first(tmp_path, cap):
    assert epo_offline.plan(_args(tmp_path, 9, max_images=3)) == ("single", 3)
    assert epo_offline.plan(_args(tmp_path, 9, model_output="x")) == ("single", None)


def test_a_model_without_a_measured_pass_is_not_checked(tmp_path):
    assert epo_offline.capacity("pi3x", 0) is None
    assert epo_offline.plan(_args(tmp_path, 500, model="pi3x")) == ("single", None)


def test_the_capacity_follows_the_measured_pass(monkeypatch):
    class Device:
        total_memory = 24 * 2**30

    monkeypatch.setattr(epo_offline.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        epo_offline.torch.cuda, "get_device_properties", lambda i: Device
    )
    # (0.95 * 24 - 5.0) / 0.0455 = 391.2: 400 images (23.2 GiB) do not fit
    assert epo_offline.capacity("vggt_omega_416", 0) == 391
