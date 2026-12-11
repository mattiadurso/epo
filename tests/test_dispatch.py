"""The kernel dispatch and the plain-torch versions it falls back to.

``triton_dev.dispatch`` is the one place that decides between a Triton kernel
and its PyTorch reference. These tests pin its rule, that EPO-LM imports and
runs without Triton, and the one reference chain no older test compares with
its kernel: the soft mutual check's per-edge weight.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from test_lm_jacobian import CLAMP, DELTA, MIN_DEPTH, _make_problem

from epo.lm_helpers import lm_system
from epo.triton_dev.dispatch import dispatch, on_triton

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KW = {
    "clamp_max": CLAMP, "huber_delta": DELTA, "min_depth": MIN_DEPTH,
    "need_jac": True,
}  # fmt: skip
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _system(base, geo, rows, num_pairs, backend):
    n_c = 6 * base["q"].shape[0] + 5 * base["alpha"].shape[0]
    return lm_system(base, geo, rows, n_c, num_pairs, backend=backend, **KW)


def test_cpu_tensors_take_the_reference(monkeypatch):
    """Off the GPU the dispatch picks the plain-torch version, whatever is asked."""
    x = torch.zeros(3)
    assert not on_triton(x)
    assert dispatch(lambda v: "kernel", lambda v: "torch", x, on=x) == "torch"
    base, geo, rows, num_pairs = _make_problem(seed=12, per_pixel=True)
    auto = _system(base, geo, rows, num_pairs, "triton")
    ref = _system(base, geo, rows, num_pairs, "torch")
    assert all(torch.equal(a, b) for a, b in zip(auto[:3], ref[:3], strict=True))


@gpu
def test_environment_switch_forces_the_reference(monkeypatch):
    """``EPO_KERNELS=torch`` turns every kernel off; ``when`` is its contract."""
    x = torch.zeros(3, device="cuda")
    assert on_triton(x) and not on_triton(x, when=False)
    monkeypatch.setenv("EPO_KERNELS", "torch")
    assert not on_triton(x)
    assert dispatch(lambda v: "kernel", lambda v: "torch", x, on=x) == "torch"


@gpu
def test_soft_weights_match_the_kernel():
    """The per-edge weight of the soft mutual check, torch chain vs kernels."""
    from test_lm_triton import _cuda_problem

    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")  # see test_lm_triton
    try:
        base, geo, rows, num_pairs = _cuda_problem(seed=12)
        plain = _system(base, geo, rows, num_pairs, "torch")
        gen = torch.Generator().manual_seed(3)
        geo["ew"] = torch.rand(geo["edges"].shape[:2], generator=gen).cuda()
        c0, H0, g0, l0 = _system(base, geo, rows, num_pairs, "torch")
        c1, H1, g1, l1 = _system(base, geo, rows, num_pairs, "triton")
    finally:
        torch.set_float32_matmul_precision(prev)
    assert abs(float(c0 - plain[0])) > 1e-2 * abs(float(plain[0]))  # it weighs
    assert abs(float(c1 - c0)) < 1e-5 * abs(float(c0))
    assert (H1 - H0).abs().max() < 1e-4 * H0.abs().max()
    assert (g1 - g0).abs().max() < 1e-4 * g0.abs().max()
    for k in ("h", "g", "V"):
        assert (l1[k] - l0[k]).abs().max() < 1e-4 * l0[k].abs().max(), k


def test_epo_lm_imports_and_solves_without_triton():
    """A machine without Triton (a Mac) imports EPO-LM and builds a system."""
    code = (
        "import sys; sys.modules['triton'] = None\n"
        f"sys.path[:0] = [{os.path.join(ROOT, 'src')!r}, {os.path.join(ROOT, 'tests')!r}]\n"
        "from epo import epolm as epo_lm\nimport epo.lm_helpers.system as system\n"
        "from test_dispatch import _make_problem, _system\n"
        "assert epo_lm.retract_triton is None\n"
        "assert system.lm_rows_blocks_triton is None\n"
        "out = _system(*_make_problem(seed=12, per_pixel=True), 'triton')\n"
        "assert out[1].isfinite().all()\n"
    )
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    run = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr[-2000:]
