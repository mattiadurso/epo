"""Deterministic scatter-add for indices that stay fixed across LM iterations.

``index_add_`` on CUDA adds with float atomics: duplicate indices are summed in
a run-dependent order, so the result changes in its last bits from run to run,
and LM's accept / stop decisions turn those bits into different trajectories.
``index_put_(accumulate=True)`` is deterministic but sorts the indices on every
call (10-30x slower here). The indices of LM's scatters (the normal equations,
the Schur complement) only change with the viewgraph, so the sort is done once:
a plan holds the stable sort order and the runs of equal indices, and every
call sums each run with ``segment_reduce``, in that fixed order.
"""

import torch


def scatter_plan(index):
    """Stable sort order and runs of equal values of a fixed 1-D ``index``."""
    perm = torch.argsort(index, stable=True)
    uniq, counts = torch.unique_consecutive(index[perm], return_counts=True)
    return perm, uniq, counts


def scatter_add(out, plan, values):
    """``out[index] += values``, duplicates summed, for a planned ``index``.

    ``out`` is 1-D (pass a view); the result is bit-for-bit repeatable.
    """
    perm, uniq, counts = plan
    # unsafe: the plan's lengths are valid by construction; the check syncs.
    out[uniq] += torch.segment_reduce(values[perm], "sum", lengths=counts, unsafe=True)
