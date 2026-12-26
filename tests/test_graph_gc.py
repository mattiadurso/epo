"""A dropped graph must not be garbage-collected inside another capture.

``make_graphed_callables`` keeps its graphs in a reference cycle, so a
dropped graph waits for the cyclic garbage collector. A collection that an
allocation triggers inside a later capture destroys it mid-capture and the
capture fails. Every capture runs with the collector paused
(``helpers.cuda_graph_ops.gc_paused``).
"""

from __future__ import annotations

import contextlib
import gc
import os
import sys
import types
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epo import EPO
from epo.epolm import EPOLM, SolverConfig
from epo.helpers import cuda_graph_ops
from epo.helpers.cuda_graph_ops import (
    GeometryHead,
    StaticGraph,
    capture_forward_backward,
    gc_paused,
    release_captured_graph,
)
from epo.lm_helpers.graph import ReplayGraph

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("drop_graph", [False, True])
def test_geometry_head_does_not_keep_epo_alive(monkeypatch, drop_graph):
    def fake_capture(head, _samples, **_):
        # Model the dispatcher retaining the original bound forward method.
        eager_forward = head.forward
        head.forward = lambda: eager_forward()

    monkeypatch.setattr(cuda_graph_ops, "_warm_up_forward_backward", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", fake_capture)
    with gc_paused():
        epo = EPO.__new__(EPO)
        torch.nn.Module.__init__(epo)
        epo.images = {"0/0.png": {"image": torch.empty(1, device="cpu")}}
        image_ref = weakref.ref(epo.images["0/0.png"]["image"])
        head = GeometryHead(epo)
        head_ref = weakref.ref(head)
        epo._geometry_graph = capture_forward_backward(head)
        del head
        if drop_graph:
            epo._geometry_graph = None

        epo_ref = weakref.ref(epo)
        del epo
        assert epo_ref() is None
        assert image_ref() is None
        assert head_ref() is None


@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_capture_restores_forward(monkeypatch, override, fail):
    module = torch.nn.Identity()
    if override:
        module.forward = torch.neg

    def fake_capture(module, _samples, **_):
        module.forward = torch.abs
        if fail:
            raise RuntimeError("capture failed")

    monkeypatch.setattr(cuda_graph_ops, "_warm_up_forward_backward", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", fake_capture)
    if fail:
        with pytest.raises(RuntimeError, match="capture failed"):
            capture_forward_backward(module)
    else:
        assert capture_forward_backward(module) is torch.abs
    if override:
        assert module.forward is torch.neg
    else:
        assert "forward" not in vars(module)


def test_autograd_capture_warms_up_on_the_shared_stream(monkeypatch):
    device = torch.device("cuda:0")
    caller = SimpleNamespace(device=device, wait_stream=lambda _: None)
    warm_streams, warmups, captures = [], [], []

    def new_stream(*, device):
        stream = SimpleNamespace(device=device, wait_stream=lambda _: None)
        warm_streams.append(stream)
        return stream

    def use_stream(stream):
        warmups.append(stream)
        return nullcontext()

    def fake_capture(_module, _samples, *, num_warmup_iters):
        captures.append(num_warmup_iters)

    monkeypatch.setattr(cuda_graph_ops, "_WARM_STREAMS", {})
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: caller)
    monkeypatch.setattr(torch.cuda, "Stream", new_stream)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.cuda, "make_graphed_callables", fake_capture)
    grad_inputs = []
    real_grad = torch.autograd.grad

    def record_grad(outputs, inputs, grad_outputs):
        grad_inputs.append(len(inputs))
        return real_grad(outputs, inputs, grad_outputs)

    monkeypatch.setattr(torch.autograd, "grad", record_grad)
    sample = torch.ones(1, 2, requires_grad=True)
    for _ in range(2):
        capture_forward_backward(torch.nn.Linear(2, 2), (sample,))

    assert len(warm_streams) == 1
    assert warmups == warm_streams * 2
    assert captures == [0, 0]
    assert grad_inputs == [3] * 6  # sample, weight and bias for each warm-up


def _cyclic_graph():
    buffer = torch.empty(1)

    class Graphed(torch.autograd.Function):
        @staticmethod
        def forward(ctx):
            return buffer

    return Graphed.apply, weakref.ref(buffer)


@pytest.mark.parametrize("geometry", [False, True])
def test_warm_start_collects_dropped_graph_buffers(monkeypatch, geometry):
    lm = EPOLM.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    lm._geometry_graph = None
    lm.poses = SimpleNamespace(
        _graphed_mlp=None,
        update_all_matrices=lambda: None,
        get_all_matrices=lambda: torch.eye(4)[None],
    )
    lm.intrinsics = SimpleNamespace(params=torch.zeros(1, 1))
    lm.lm_params, lm.timings = {}, {"total_optimization": 0.0}
    refs = []

    def warm_forward(epo, **_):
        graph, ref = _cyclic_graph()
        refs.append(ref)
        if geometry:
            epo._geometry_graph = graph
        else:
            epo.poses._graphed_mlp = graph

    monkeypatch.setattr(EPO, "forward", warm_forward)
    monkeypatch.setattr(gc, "collect", lambda *a, **k: pytest.fail("gc.collect called"))
    with gc_paused():
        with torch.no_grad():
            lm._gd_warm_start()
        assert lm._geometry_graph is lm.poses._graphed_mlp is None
        assert refs[0]() is None
        assert not gc.isenabled()


@pytest.mark.parametrize(
    ("cfg_kw", "fwd_kw"),
    [({}, {"fixed_images": ["0/0.png"]}), ({"warm_start": False}, {})],
)
def test_skipped_warm_start_releases_constructor_graph(cfg_kw, fwd_kw, monkeypatch):
    lm = EPOLM.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    lm.num_images, lm.images_size = 2, 32
    lm.image_id_map = {"0/0.png": 0, "0/1.png": 1}
    lm.device = torch.device("cpu")
    lm.edge_extractor = None
    lm.poses = SimpleNamespace()
    lm.intrinsics = SimpleNamespace(k_params=torch.ones(1, 3))
    lm.intr_optim = dict.fromkeys(("f", "k1", "k2", "cx", "cy"), False)
    lm.lm_params = {"a": torch.zeros(2, 1)}
    lm._warm_pending, lm._geometry_graph = True, None
    lm.timings = {}
    lm.set_pairs = lambda *_: None
    lm.retest_pairs = lambda *a, **k: {"secs": 0.0}
    lm.num_pairs = 0  # stop at the guard after warm-start selection

    monkeypatch.setattr(gc, "collect", lambda *a, **k: pytest.fail("gc.collect called"))
    with gc_paused():
        lm.poses._graphed_mlp, buffer_ref = _cyclic_graph()
        with pytest.raises(ValueError, match="the viewgraph has no pair"):
            lm(SolverConfig(fine_edges=None, oriented=None, **cfg_kw), **fwd_kw)
        assert lm._warm_pending
        assert lm.timings["warm_start"] == 0
        assert lm.poses._graphed_mlp is None
        del lm
        assert buffer_ref() is None
        assert not gc.isenabled()


def test_release_captured_graph_breaks_make_graphed_callables_layout(monkeypatch):
    """Nested ``make_graphed_callables`` closures free buffers and reset graphs without GC."""
    resets = []

    class _FakeGraph:
        def reset(self):
            resets.append(1)

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(gc, "collect", lambda *a, **k: pytest.fail("gc.collect called"))
    kept = torch.ones(2)

    def orig_fwd(x):
        return x + kept

    def _build():
        fwd_buf, bwd_buf = torch.empty(4), torch.empty(4)
        fwd_graph, bwd_graph = _FakeGraph(), _FakeGraph()
        rf, rb = weakref.ref(fwd_buf), weakref.ref(bwd_buf)

        class _Graphed(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return (fwd_graph, fwd_buf)[1]

            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx, g):
                return (bwd_graph, bwd_buf)[1]

        def functionalized(x):
            return _Graphed.apply(x)

        func = torch.nn.Identity()

        def new_fwd(x):
            return functionalized(x) if func.training else orig_fwd(x)

        return new_fwd, rf, rb

    new_fwd, rf, rb = _build()
    with gc_paused():
        release_captured_graph(new_fwd)
        del new_fwd
        assert rf() is None and rb() is None
        assert len(resets) == 2
        assert torch.equal(orig_fwd(torch.zeros(2)), kept)


def test_epolm_freed_by_refcounting_after_full_run_with_feature_stage(
    tmp_path, monkeypatch
):
    """A full EPOLM run with the feature stage frees by refcounting alone (no GC)."""
    from epo import epolm as em

    monkeypatch.setattr(gc, "collect", lambda *a, **k: pytest.fail("gc.collect called"))
    monkeypatch.setattr(
        em,
        "_feature_images",
        lambda obj, _sz: [
            (obj.images[n]["image"].clamp(0, 1) * 255).byte().cpu()
            for n in sorted(obj.image_id_map, key=obj.image_id_map.get)
        ],
    )

    def _run():
        h, w, f = 64, 96, 90.0
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        entries = {}
        for i in range(4):
            fi = f * (1.0 + 0.15 * (i % 2))
            K = torch.tensor([[fi, 0.0, w / 2], [0.0, fi, h / 2], [0.0, 0.0, 1.0]])
            img = torch.full((3, h, w), 0.15)
            bx = xx - int(round(-0.15 * i * fi / 6.0))
            img[:, ((bx // 6) + (yy // 6)) % 2 == 0] = 0.8
            pose = torch.eye(4)
            pose[0, 3] = -0.15 * i
            entries[f"{i % 2}/v{i}.png"] = {
                "image": img,
                "depth": torch.full((h, w), 6.0),
                "confidence": torch.linspace(0.5, 5.0, h * w).view(h, w),
                "pose": pose,
                "intrinsic": K,
            }
        lm = EPOLM.from_ff(
            entries, device="cpu", backend="torch", fuse_reduction=False,
            use_amp=False, warm_start_steps=2, min_points=1, max_edges_points=256,
            edge_gate=None, edge_boost=None,
        )  # fmt: skip
        lm.image_path_list = sorted(lm.images)
        lm(
            SolverConfig(
                clamp_max=(25.0, 10.0, 3.0),
                fine_edges={"sigma": 1.33, "kernel_size": 7},
                fine_size=None,
                anneal=1,
                restart_last=0,
                oriented=em.ORIENTED,
                tangent=None,
                photometric=False,
                visible_only=True,
                carry_depth=True,
                max_num_iterations=3,
                max_coarse_iterations=2,
                max_total_iterations=14,
            ),
            feature_stage={"levels": (0.5,), "max_iters": 2, "max_edge": 96},
        )
        lm.to_colmap(str(tmp_path / "sparse"), save_points=True, save_depth=True)
        return (
            weakref.ref(lm),
            weakref.ref(lm.dt_fields.params),
            weakref.ref(lm.sampled_depth.depth),
        )

    with gc_paused():
        r_lm, r_dt, r_dep = _run()
        assert r_lm() is None and r_dt() is None and r_dep() is None
        assert not gc.isenabled()


@pytest.fixture
def dead_graphs():
    """Two dropped graphs, alive only in a reference cycle."""
    lin = torch.nn.Linear(8, 8).cuda()
    x = torch.randn(4, 8, device="cuda", requires_grad=True)
    graphed = capture_forward_backward(lin, (x,))
    del graphed
    yield
    gc.collect()


def _fn(t):
    # A full collection, as the automatic collector runs (only while it is
    # enabled) when an allocation inside the capture crosses its threshold.
    if gc.isenabled():
        gc.collect()
    return (t * 2 + 1,)


@cuda
@pytest.mark.usefixtures("dead_graphs")
def test_replay_graph_capture_survives_gc():
    x = torch.randn(1000, device="cuda")
    out = ReplayGraph(_fn, [x], warmup=0)(x)[0]
    assert torch.equal(out, x * 2 + 1)


@cuda
@pytest.mark.usefixtures("dead_graphs")
def test_static_graph_capture_survives_gc():
    x = torch.randn(1000, device="cuda")
    out = StaticGraph(_fn, x, warmup=0)(x)[0]
    assert torch.equal(out, x * 2 + 1)


@cuda
def test_the_warm_up_runs_of_every_graph_share_one_stream(monkeypatch):
    """Each graph warmed up on a stream of its own, and PyTorch keeps what a library allocates for a stream (cuBLAS's
    workspace, 32 MiB) for the life of the process: memory held grew with the number of EPO-LMs built.
    """
    made = []

    class Counted(torch.cuda.Stream):
        def __new__(cls, *args, **kwargs):
            # a new stream, not current_stream()'s handle of one
            if "stream_id" not in kwargs:
                made.append(1)
            return super().__new__(cls, *args, **kwargs)

    x = torch.randn(1000, device="cuda")
    ReplayGraph(_fn, [x], warmup=2)  # the shared streams exist from here on
    StaticGraph(lambda t: t * 2 + 1, x, warmup=2)
    monkeypatch.setattr(torch.cuda, "Stream", Counted)
    for _ in range(3):
        assert torch.equal(ReplayGraph(_fn, [x], warmup=2)(x)[0], x * 2 + 1)
        assert torch.equal(StaticGraph(lambda t: t * 2 + 1, x, warmup=2)(x), x * 2 + 1)
    assert not made


@pytest.mark.parametrize("exc_type", [RuntimeError, torch.OutOfMemoryError])
def test_geometry_step_keeps_mlp_graph_disabled_on_capture_failure(
    monkeypatch, exc_type
):
    """Capture failure falls back to eager without re-enabling ``use_mlp_graph``."""
    from epo import epo as epo_mod

    epo = EPO.__new__(EPO)
    torch.nn.Module.__init__(epo)
    epo._geometry_graph = None
    epo.use_geometry_graph = True
    calls = []

    def _update_poses():
        calls.append(("poses", epo.poses.use_mlp_graph))

    epo.poses = SimpleNamespace(
        use_mlp_graph=True,
        _graphed_mlp=None,
        update_all_matrices=_update_poses,
    )
    epo.intrinsics = SimpleNamespace(
        update_all_matrices=lambda: calls.append(("intrinsics", None))
    )
    epo.unproject_edges_to_3D = lambda: calls.append(("edges", None))

    def fail_capture(_head):
        raise exc_type("capture failed")

    monkeypatch.setattr(epo_mod, "capture_forward_backward", fail_capture)
    epo._geometry_step()

    assert epo.use_geometry_graph is False
    assert epo.poses.use_mlp_graph is False
    assert epo._geometry_graph is None
    assert calls == [("poses", False), ("intrinsics", None), ("edges", None)]


def test_capture_headroom_probe_blocks_capture_begin_and_make_graphed(monkeypatch):
    """A failing headroom probe aborts before ``capture_begin`` / ``make_graphed_callables``."""
    # No-op on CPU or non-positive probe size.
    cuda_graph_ops._check_capture_headroom(torch.device("cpu"))
    cuda_graph_ops._check_capture_headroom(torch.device("cuda:0"), probe_bytes=0)

    def fail_empty(*args, **kwargs):
        raise torch.OutOfMemoryError("probe OOM")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d: SimpleNamespace(total_memory=1024),
    )
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(cuda_graph_ops, "_CAPTURE_STREAM", object())
    monkeypatch.setattr(torch, "empty", fail_empty)

    began = []
    fake_graph = SimpleNamespace(
        capture_begin=lambda **_: began.append(True),
        capture_end=lambda: None,
    )
    with pytest.raises(torch.OutOfMemoryError, match="probe OOM"):
        with cuda_graph_ops.capture(fake_graph):
            pass
    assert not began

    graphed = []
    module = torch.nn.Identity()
    module.forward = torch.neg
    monkeypatch.setattr(cuda_graph_ops, "_warm_up_forward_backward", lambda *_: None)
    monkeypatch.setattr(
        torch.cuda, "make_graphed_callables", lambda *a, **k: graphed.append(True)
    )
    with pytest.raises(torch.OutOfMemoryError, match="probe OOM"):
        capture_forward_backward(module)
    assert not graphed
    assert module.forward is torch.neg


@cuda
def test_release_captured_graph_breaks_real_make_graphed_callables_cycle(monkeypatch):
    """Real ``make_graphed_callables`` tensors free without ``gc.collect``."""
    monkeypatch.setattr(gc, "collect", lambda *a, **k: pytest.fail("gc.collect called"))

    def _closure_tensors(root):
        seen, stack, refs = set(), [root], []
        while stack:
            obj = stack.pop()
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))
            if torch.is_tensor(obj):
                refs.append(weakref.ref(obj))
            elif isinstance(obj, tuple | list):
                stack.extend(obj)
            elif isinstance(obj, type) and issubclass(obj, torch.autograd.Function):
                for attr in ("forward", "backward"):
                    val = obj.__dict__.get(attr)
                    if val is not None:
                        stack.append(getattr(val, "__func__", val))
            elif isinstance(obj, types.FunctionType) and obj.__closure__:
                for cell in obj.__closure__:
                    with contextlib.suppress(ValueError):
                        stack.append(cell.cell_contents)
        return refs

    def _build():
        lin = torch.nn.Linear(8, 8).cuda()
        x = torch.randn(4, 8, device="cuda", requires_grad=True)
        graphed = capture_forward_backward(lin, (x,))
        return graphed, weakref.ref(lin), _closure_tensors(graphed)

    graphed, lin_ref, tensor_refs = _build()
    assert tensor_refs
    with gc_paused():
        release_captured_graph(graphed)
        del graphed
        assert lin_ref() is None
        assert all(ref() is None for ref in tensor_refs)
        assert not gc.isenabled()
