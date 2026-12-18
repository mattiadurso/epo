"""With in_place_register_blocks=False, the fused path keeps every aggregator state observable."""

import pytest
import torch

pytest.importorskip("loopmap")
from loopmap.models.loopmap import LoopMap  # noqa: E402

from epo.wrapper.vggt_omega_wrapper import _use_fused_blocks  # noqa: E402


def _observe(agg):
    """Wrap the aggregator's two per-block steps; return the list they fill."""
    states = []
    run_frame, run_inter = agg._run_frame_block, agg._run_inter_frame_attention_block

    def frame_step(*args):
        tokens, frame_tokens = run_frame(*args)
        states.append((frame_tokens, frame_tokens.clone()))
        return tokens, frame_tokens

    def inter_step(*args):
        tokens = run_inter(*args)
        states.append((tokens, tokens.clone()))
        return tokens

    agg._run_frame_block, agg._run_inter_frame_attention_block = frame_step, inter_step
    return states


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("in_place", [False, True])
def test_aggregator_states_observable(in_place):
    """Off: 2 * depth states, none changed later. On: register blocks are hidden."""
    torch.manual_seed(0)
    model = LoopMap().cuda().eval()
    for module in model.modules():
        if getattr(module, "bias_mask", None) is not None:
            module.bias_mask.zero_()
    states = _observe(model.aggregator)
    _use_fused_blocks(
        model,
        sage=True,
        layers_pkg="loopmap.models.layers",
        in_place_register_blocks=in_place,
    )
    images = torch.rand(1, 3, 3, 208, 304, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        replay = model.initialize_latent_state(images)
        model.refine_latent_once(images, replay, None)

    depth = model.aggregator.depth
    if in_place:
        assert len(states) < 2 * depth
        return
    assert len(states) == 2 * depth
    for kept, snapshot in states:
        assert torch.equal(kept, snapshot)
