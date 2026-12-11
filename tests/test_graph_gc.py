"""A dropped graph must not be garbage-collected inside another capture.

``make_graphed_callables`` keeps its graphs in a reference cycle, so a
dropped graph waits for the cyclic garbage collector. A collection that an
allocation triggers inside a later capture destroys it mid-capture and the
capture fails. Every capture runs with the collector paused
(``helpers.cuda_graph_ops.gc_paused``).
"""

from __future__ import annotations

import gc
import os
import sys
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from epo.epo import EPO
from epo.epolm import EPOLM
from epo.helpers import cuda_graph_ops
from epo.helpers.cuda_graph_ops import (
    GeometryHead,
    StaticGraph,
    capture_forward_backward,
    gc_paused,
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
    with gc_paused():
        with torch.no_grad():
            lm._gd_warm_start()
        assert lm._geometry_graph is lm.poses._graphed_mlp is None
        assert refs[0]() is None
        assert not gc.isenabled()


@pytest.mark.parametrize(
    "options", [{"fixed_images": ["0/0.png"]}, {"warm_start": False}]
)
def test_skipped_warm_start_releases_constructor_graph(options):
    lm = EPOLM.__new__(EPOLM)
    torch.nn.Module.__init__(lm)
    lm.num_images, lm.images_size = 2, 32
    lm.image_id_map = {"0/0.png": 0, "0/1.png": 1}
    lm.device = torch.device("cpu")
    lm.edge_extractor = None
    lm.poses = SimpleNamespace()
    lm.intrinsics = SimpleNamespace(k_params=torch.ones(1, 3))
    lm.intr_optim = dict.fromkeys(("f", "k1", "k2", "cx", "cy"), False)
    lm.depth_mode, lm.lm_params = "pixel", {"a": torch.zeros(2, 1)}
    lm._warm_pending, lm._geometry_graph, lm._top_up = True, None, None
    lm.timings = {}
    lm.set_pairs = lambda *_: None
    lm.num_pairs = 0  # stop at the guard after warm-start selection

    with gc_paused():
        lm.poses._graphed_mlp, buffer_ref = _cyclic_graph()
        with pytest.raises(ValueError, match="the viewgraph has no pair"):
            lm(fine_edges=None, oriented=None, compiled=False, top_up_at=(), **options)
        assert lm._warm_pending
        assert lm.timings["warm_start"] == 0
        assert lm.poses._graphed_mlp is None
        del lm
        assert buffer_ref() is None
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
