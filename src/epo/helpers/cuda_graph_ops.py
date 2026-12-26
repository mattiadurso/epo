"""CUDA-graph capture helpers for the optimization loop.

Several blocks of an EPO step are dominated by kernel-launch dispatch
rather than by GPU work: the pose-refinement MLP (7 linear layers over
``(N_img, 12)``), the whole geometry rebuild, and the per-step convergence
metric. Their shapes never change during a run, so each can be captured
once and replayed. A replay runs the identical kernels in the identical
order, so values and gradients stay bit-identical to the eager path.

Two capture styles are provided:

* :func:`capture_forward_backward` — for a differentiable ``nn.Module``,
  wrapping ``torch.cuda.make_graphed_callables`` (forward *and* backward).
* :class:`StaticGraph` — for a plain no-grad function of fixed-shape
  tensors, using a manual capture with static input/output buffers.

Four traps, each of which produced *silently wrong* results before being
found, are handled or documented here:

1. ``make_graphed_callables`` patches ``module.forward`` to a dispatcher
   that ignores the input shape, so a later call with a different batch
   silently gets the captured shape back. :func:`capture_forward_backward`
   returns that dispatcher and restores the eager ``forward``.
2. Modules that override ``parameters()`` (EPO's per-image modules return
   only their own leaf) hide parameters from the capture, and those get no
   gradient at all. Use :func:`leaf_parameters`.
3. The autocast weight cache must be off during capture, or BF16 copies of
   the weights are baked into the graph and never see an optimizer update.
   :func:`capture_forward_backward` passes ``cache_enabled=False``.
4. Outputs alias static buffers that the next replay overwrites. A caller
   that must hold a value across steps has to copy it.

Capture also fails if any backward has already run in the process (stale
AccumulateGrad nodes on the default stream), so capture before the first
optimization step.

A graph from :func:`capture_forward_backward` that is dropped lives on in a
reference cycle (``make_graphed_callables`` keeps it in a dynamically
created ``autograd.Function``) until the cyclic garbage collector runs. If
that collection happens inside another capture, the graph is destroyed
mid-capture, which CUDA forbids, and the capture fails ("operation failed
due to a previous error during capture"). torch no longer collects before
a capture (``torch.compiler.config.force_cudagraph_gc``), so every capture
here runs under :func:`gc_paused`.
"""

import contextlib
import gc
import types
import weakref

import torch
import torch.nn as nn
from torch.utils._pytree import tree_leaves


@contextlib.contextmanager
def gc_paused():
    """Hold Python's cyclic garbage collector off for a CUDA-graph capture.

    Garbage found meanwhile is collected at the next run after the capture,
    where destroying a dead graph is legal (see the module docstring).
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def release_captured_graph(fn) -> None:
    """Break ``make_graphed_callables`` reference cycles and reset its graphs.

    Clears generated closure cells and the dynamic ``autograd.Function``
    ``_backward_cls`` / ``_forward_cls`` link so captured graphs, private pools
    and static tensors free immediately by refcounting, without ``gc.collect()``.
    """
    seen, stack = set(), [fn]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.cuda.CUDAGraph):
            obj.reset()
        elif isinstance(obj, type) and issubclass(obj, torch.autograd.Function):
            bwd = getattr(obj, "_backward_cls", None)
            for attr in ("forward", "backward", "_backward_cls"):
                val = obj.__dict__.get(attr)
                if attr != "_backward_cls" and val is not None:
                    stack.append(getattr(val, "__func__", val))
                with contextlib.suppress(AttributeError, TypeError):
                    delattr(obj, attr)
            with contextlib.suppress(AttributeError, TypeError):
                if bwd is not None:
                    delattr(bwd, "_forward_cls")
        elif isinstance(obj, types.MethodType) and isinstance(obj.__self__, type):
            if issubclass(obj.__self__, torch.autograd.Function):
                stack.append(obj.__self__)
        elif isinstance(obj, types.FunctionType) and obj.__closure__:
            for name, cell in zip(
                obj.__code__.co_freevars, obj.__closure__, strict=True
            ):
                if name in ("orig_fwd", "func"):
                    continue
                with contextlib.suppress(ValueError):
                    stack.append(cell.cell_contents)
                    cell.cell_contents = None


_CAPTURE_STREAM = None


def _check_capture_headroom(device, probe_bytes: int = 16 << 20) -> None:
    """Probe free CUDA memory before entering a CUDA-graph capture.

    Allocating and freeing a small buffer tests physical VRAM, per-process
    memory-fraction caps and fragmentation simultaneously, raising a catchable
    ``torch.OutOfMemoryError`` before ``CUDAGraph::capture_begin``.
    """
    if probe_bytes <= 0 or device is None or not torch.cuda.is_available():
        return
    dev = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    if dev.type != "cuda":
        return
    probe = torch.empty(probe_bytes, dtype=torch.uint8, device=dev)
    del probe


def _capture_device(module: nn.Module, samples):
    """Return the device for a module capture, or ``None`` if unavailable."""
    for tensor in samples:
        if torch.is_tensor(tensor):
            return tensor.device
    with contextlib.suppress(AttributeError):
        for param in module.parameters():
            return param.device
    return torch.cuda.current_device() if torch.cuda.is_available() else None


@contextlib.contextmanager
def capture(graph, capture_error_mode="global"):
    """``torch.cuda.graph(graph)``, its cache release only under memory
    pressure, under :func:`gc_paused`.

    ``torch.cuda.graph`` empties the caching allocator before every capture
    (``empty_cache``, ~10 ms of ``cudaFree`` and device syncs each, which
    EPO-LM pays once per clamp stage). The release only returns cached
    blocks to the driver, so the captured kernels and their values are the
    same without it; but near the memory limit it is what keeps a later
    multi-GiB allocation (the Jacobian pass's ``V``) from failing on a
    fragmented cache (TerraSky3D munich_marienplatz, 20 of 24 GB). So it
    runs while the cache holds more than half of the device. Like
    ``torch.cuda.graph``, it captures on one side stream shared by all
    captures, after a device sync.
    """
    global _CAPTURE_STREAM
    if _CAPTURE_STREAM is None:
        _CAPTURE_STREAM = torch.cuda.Stream()
    torch.cuda.synchronize()
    device = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(device).total_memory
    if torch.cuda.memory_reserved() > total // 2:
        torch.cuda.empty_cache()
    _check_capture_headroom(device)
    with gc_paused(), torch.cuda.stream(_CAPTURE_STREAM):
        graph.capture_begin(capture_error_mode=capture_error_mode)
        try:
            yield
        finally:
            graph.capture_end()


_WARM_STREAMS = {}


@contextlib.contextmanager
def warm_up_stream():
    """Run a graph's eager warm-up on the shared side stream for its device.

    PyTorch's native cuBLAS workspace cache keeps an allocation for each
    handle and stream after the graph and its tensors are gone.
    Stream creation and warm-ups assume a single GPU-dispatch thread.
    """
    caller_stream = torch.cuda.current_stream()
    device = caller_stream.device
    stream = _WARM_STREAMS.get(device)
    if stream is None:
        _WARM_STREAMS[device] = stream = torch.cuda.Stream(device=device)
    stream.wait_stream(caller_stream)
    try:
        with torch.cuda.stream(stream):
            yield
    finally:
        caller_stream.wait_stream(stream)


def leaf_parameters(modules) -> list[torch.Tensor]:
    """Collect the distinct trainable leaves of ``modules``, in order.

    Goes through ``nn.Module.parameters`` explicitly: EPO's per-image
    modules override ``parameters()`` to return only their own leaf tensor,
    which would hide nested parameters (the pose MLP, the translation
    offset) from a graph capture.

    Args:
        modules: Iterable of modules to collect from.

    Returns:
        The parameters with ``requires_grad=True``, de-duplicated by
        identity, in module order.
    """
    seen, out = set(), []
    for module in modules:
        for param in nn.Module.parameters(module):
            if param.requires_grad and id(param) not in seen:
                seen.add(id(param))
                out.append(param)
    return out


def _warm_up_forward_backward(module, samples):
    """Run PyTorch's three autograd warm-ups on our reusable side stream."""
    inputs = tuple(t for t in (*samples, *module.parameters()) if t.requires_grad)
    with warm_up_stream():
        for _ in range(3):
            outputs = tuple(t for t in tree_leaves(module(*samples)) if t.requires_grad)
            if outputs:
                grad_outputs = tuple(torch.empty_like(t) for t in outputs)
                torch.autograd.grad(outputs, inputs, grad_outputs)


def capture_forward_backward(module: nn.Module, sample_args=(), autocast_dtype=None):
    """Capture ``module``'s forward and backward as CUDA graphs.

    Args:
        module: Module to capture. Its parameters must be the ones the
            optimizer updates (a graph reads the same memory, so in-place
            updates are picked up by later replays).
        sample_args: Example inputs, used only for their shape/dtype and
            ``requires_grad``. They are cloned, so the originals are left
            untouched. Empty when the module reads everything from its own
            parameters and buffers.
        autocast_dtype: Run the capture under ``torch.autocast`` with this
            dtype (weight cache off — see the module docstring). ``None``
            captures outside autocast.

    Returns:
        A callable with the same signature as ``module.forward`` that
        replays the graph. ``module.forward`` itself is left eager, so
        calls with other shapes still work.
    """
    samples = tuple(
        t.detach().clone().requires_grad_(t.requires_grad) for t in sample_args
    )
    scope = (
        torch.autocast(device_type="cuda", dtype=autocast_dtype, cache_enabled=False)
        if autocast_dtype is not None
        else contextlib.nullcontext()
    )
    with scope, gc_paused():
        has_override = "forward" in vars(module)
        eager_forward = vars(module).get("forward")
        try:
            # PyTorch's built-in warm-up uses a fresh stream on every capture.
            _warm_up_forward_backward(module, samples)
            _check_capture_headroom(_capture_device(module, samples))
            torch.cuda.make_graphed_callables(module, samples, num_warmup_iters=0)
            return module.forward
        finally:
            if has_override:
                module.forward = eager_forward
            elif "forward" in vars(module):
                del module.forward


class GeometryHead(nn.Module):
    """The per-step geometry rebuild, as one capturable callable.

    Recomputes the projection matrices, the intrinsic matrices and the
    unprojected edge points from the current parameter values and returns
    them. It exists purely so ``EPO._geometry_step`` can hand the whole
    block (forward and backward) to :func:`capture_forward_backward`:
    the work is tiny per kernel and dominated by launch dispatch.

    The EPO reference is weak because the captured callable retains this head.
    It is stored outside the module registry to avoid registering the owner as
    a child. ``parameters()`` exposes the leaves used by the captured backward.
    """

    def __init__(self, epo):
        """Args: epo: the owning ``EPO`` instance (not registered)."""
        super().__init__()
        object.__setattr__(self, "_epo", weakref.proxy(epo))

    def parameters(self, recurse=True):
        """Return the learnable leaves the captured block differentiates."""
        epo = self._epo
        return leaf_parameters((epo.poses, epo.intrinsics, epo.sampled_depth))

    def forward(self):
        """Return ``(P_all, K_all, points_3D)`` for every image."""
        epo = self._epo
        epo.poses.poses = None  # invalidate before recomputing
        poses = epo.poses.get_projection_matrix(None)
        epo.poses.poses = poses  # the unprojection below fetches it
        epo.intrinsics.cameras = None
        cameras = epo.intrinsics.get_intrinsic_matrix(None)
        epo.intrinsics.cameras = cameras
        return poses, cameras, epo.compute_edges_3D()


class StaticGraph:
    """Replay a fixed-shape, gradient-free function from a CUDA graph.

    For blocks that are many tiny kernels behind a few hundred microseconds
    of dispatch. Inputs are copied into static buffers on every call, so
    the caller may pass any tensor of the captured shape.
    """

    def __init__(self, fn, *sample_inputs: torch.Tensor, warmup: int = 3):
        """Capture ``fn`` for the given input shapes.

        Args:
            fn: Callable taking exactly ``sample_inputs`` tensors and
                returning a tensor (or tuple of tensors). Must not sync or
                allocate outside the graph pool.
            *sample_inputs: Tensors giving the shape/dtype/device of each
                argument; their values are not used.
            warmup: Eager iterations run on a side stream before recording
                (lazy init and allocations must not happen inside a
                capture).
        """
        self._inputs = tuple(torch.empty_like(t) for t in sample_inputs)

        with warm_up_stream():
            for _ in range(warmup):
                fn(*self._inputs)

        self._graph = torch.cuda.CUDAGraph()
        with capture(self._graph):
            self._output = fn(*self._inputs)

    def __call__(self, *args: torch.Tensor):
        """Replay the graph on ``args`` and return the static output.

        The result aliases a buffer that the next call overwrites — consume
        or copy it before replaying again.
        """
        for static, arg in zip(self._inputs, args, strict=False):
            static.copy_(arg)
        self._graph.replay()
        return self._output
