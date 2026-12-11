"""CUDA-graph replay of a fixed-shape, gradient-free LM block.

A line-search probe (retract the step, score the candidate) is ~200 small
kernels behind ~1 ms of host dispatch, which is what a probe costs on small
scenes. Its shapes and kernel arguments are fixed within a clamp stage, so
it is captured once per stage and replayed: the same kernels with the same
arguments in the same order, so the values are bit-identical to the eager
run. The line-search probe is replayed as a CUDA graph, as cuRobo does for
its optimiser (Sundaralingam et al., NVIDIA, arXiv 2310.17274).
"""

import torch

from epo.helpers.cuda_graph_ops import capture, warm_up_stream


def address_key(obj):
    """What a captured graph bakes in of ``obj``, for its cache key.

    Tensors by address, shape, strides and dtype (a replay reads the
    capture's addresses, so a tensor replaced by a new one, e.g. weights or
    level rows added to the row dict, changes the key, while an in-place
    edit, e.g. the mutual check's ``pad``, is seen by the replay); plain
    values by value, through lists and tuples. Nested dicts are skipped:
    in the row dict they are the passes' caches, which only grow. The graph
    need not hold what it reads: an equal key means the current tensors sit
    at the captured addresses with the captured layout.
    """
    if torch.is_tensor(obj):
        return (obj.data_ptr(), tuple(obj.shape), obj.stride(), obj.dtype)
    if isinstance(obj, dict):
        return tuple(
            (k, address_key(v)) for k, v in obj.items() if not isinstance(v, dict)
        )
    if isinstance(obj, list | tuple):
        if not any(isinstance(v, torch.Tensor | dict | list | tuple) for v in obj):
            return tuple(obj)  # plain values (a per-image list of widths)
        return tuple(address_key(v) for v in obj)
    return obj


class ReplayGraph:
    """Capture ``fn`` on copies of ``inputs``; each call copies new inputs in,
    replays, and returns copies of the outputs.

    ``fn`` takes tensors and returns a tuple of tensors; it must not sync
    the device or branch on tensor values. Outputs are copied because the
    next replay overwrites the graph's own buffers (unless ``clone`` is
    off: then they are those buffers, valid until the next replay).
    """

    def __init__(self, fn, inputs, warmup=2, clone=True):
        """Args: fn, inputs, clone: as above; warmup: eager runs on a side
        stream before the capture (lazy initialisation must not be
        captured; 0 when ``fn`` already ran eagerly in this process with
        these shapes and caches).
        """
        self._inputs = [x.clone() for x in inputs]
        self._clone = clone
        if warmup:
            with warm_up_stream():
                for _ in range(warmup):
                    fn(*self._inputs)
        self._graph = torch.cuda.CUDAGraph()
        # thread_local: only this thread's CUDA calls can invalidate the
        # capture. The fine-stage input prefetch (lm_helpers.edges) runs on
        # another thread meanwhile; it issues no GPU work, but a tensor it
        # releases can reach the caching allocator from that thread, which
        # the default global mode counts as a capture error. gc_paused: a
        # dropped autograd graph must not be collected inside this capture
        # (helpers.cuda_graph_ops docstring).
        with capture(self._graph, capture_error_mode="thread_local"):
            self._outputs = fn(*self._inputs)
        self._last = [None] * len(self._inputs)  # (tensor, version) copied in

    def __call__(self, *inputs):
        """Replay on ``inputs`` (same shapes and dtypes as at capture).

        An input that is the tensor the previous call copied in, unchanged
        since (same version counter), is not copied again: a line search
        probes one step at several scales, so only the scale changes. ``fn``
        never writes its inputs, so the copy still holds it.
        """
        for i, (static, x) in enumerate(zip(self._inputs, inputs, strict=True)):
            last = self._last[i]
            if last is None or last[0] is not x or last[1] != x._version:
                static.copy_(x)
                self._last[i] = (x, x._version)
        self._graph.replay()
        if not self._clone:
            return list(self._outputs)
        return [y.clone() for y in self._outputs]
