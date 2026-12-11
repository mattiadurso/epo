"""One switch between EPO's Triton kernels and their plain-torch versions.

Every fused kernel has a plain-torch version taking the same arguments: the
Mac / CPU path, and the reference the kernel is checked against. A caller
never picks one. It hands both to :func:`dispatch`, which runs the kernel on
an NVIDIA GPU and the torch version everywhere else. Code that has to know
the path before it runs (a CUDA graph around the kernels) asks
:func:`on_triton`, the rule :func:`dispatch` applies.

Importing this module never imports Triton.
"""

import importlib
import importlib.util
import os

_INSTALLED = importlib.util.find_spec("triton") is not None


def on_triton(tensor, when=True):
    """Whether an op on ``tensor`` runs its Triton kernel.

    The rule: the kernel's contract holds, the tensor lives on an NVIDIA GPU,
    Triton is installed and ``EPO_KERNELS=torch`` is not set (it forces the
    torch versions, to check a run against its reference).

    Args:
        tensor: Any tensor of the op (they share one device).
        when: The kernel's own contract on its inputs (dtype, layout, ...).
    """
    if not when or not tensor.is_cuda or not _INSTALLED:
        return False
    return os.environ.get("EPO_KERNELS") != "torch"


def kernel(module, name):
    """The kernel wrapper ``name`` of ``module``; ``None`` without Triton.

    For module-level imports, so a module that calls kernels still imports
    where Triton is missing (:func:`on_triton` is false there, and the
    wrapper is never called).
    """
    if not _INSTALLED:
        return None
    return getattr(importlib.import_module(module), name)


def dispatch(fused, reference, *args, on, when=True, **kwargs):
    """Run an op on its Triton kernel or on its plain-torch version.

    Args:
        fused: The kernel wrapper (:func:`kernel`).
        reference: The plain-torch version: same arguments, same result.
        *args: The op's arguments.
        on: See :func:`on_triton` (``tensor``).
        when: See :func:`on_triton`.
        **kwargs: The op's keyword arguments.
    """
    return (fused if on_triton(on, when) else reference)(*args, **kwargs)
