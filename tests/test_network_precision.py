"""Relocalisation network passes run in full float32, and EPO leaves cuDNN autotuning off.

EPO-LM's setup leaves TF32 on for the process (``set_float32_matmul_precision("high")`` on a 4090), so VGGT-Omega
gave one output on the first query of a scene against later ones. Relocalisation passes wrap VGGT-Omega with
``@exact``, while the solve keeps its setting. ``MiscModule.fix_seed`` leaves ``cudnn.benchmark`` off so the
feature stage does not vary between an idle and a busy GPU.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture()
def tf32_on():
    was = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True  # as after an EPO-LM solve on a 4090
    yield
    torch.backends.cuda.matmul.allow_tf32 = was


class Seen(Exception):
    """Ends the pass once the setting is noted."""


def note(seen):
    def network(*args, **kwargs):
        seen.append(torch.backends.cuda.matmul.allow_tf32)
        raise Seen

    return network


def test_the_relocalisation_passes_run_in_full_precision(tf32_on):
    from epo.reloc import encoding

    seen = []
    one = torch.ones(1, 3, 1, 1)
    aggregator = SimpleNamespace(
        _resnet_mean=one, _resnet_std=one, patch_embed=note(seen)
    )
    network = SimpleNamespace(
        model=SimpleNamespace(aggregator=aggregator), _join_warm_up=note(seen)
    )
    with pytest.raises(Seen):
        encoding.encode(network, torch.zeros(2, 3, 4, 4))
    with pytest.raises(Seen):
        encoding.forward(network, None, torch.zeros(2, 3, 4, 4))
    assert seen == [False, False]
    assert torch.backends.cuda.matmul.allow_tf32


def test_epo_does_not_leave_cudnn_autotuning_on_for_the_process():
    """Under ``cudnn.benchmark`` a convolution's algorithm is timed on the first call of each input shape, on a
    GPU that may be busy: the feature stage gave other maps idle and loaded, and whatever ran after an EPO-LM
    in the same process inherited the setting."""
    from epo.epo_modules import MiscModule

    was = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.benchmark = False
        MiscModule.fix_seed(SimpleNamespace(seed=42, device="cpu"))
        assert torch.backends.cudnn.benchmark is False
    finally:
        torch.backends.cudnn.benchmark = was
