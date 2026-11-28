"""Nemotron-Labs-Diffusion's REAL remote code (pinned revision) on a tiny random-weight config, on
CPU in fp32: the official `generate(..., threshold=tau)` against NemotronAdapter + the loop with
the native threshold rule (`tests/support/native_threshold.py`; experiment planners are not
changed). Skipped when the config and code files of the pinned revision are not in the local HF
cache (no weights are needed).

What is compared, per prompt [sourced: modeling_nemotron_labs_diffusion.py at revision 0d51902d,
`generate` L380-529]:
- tokens up to the first EOS of the generated part (the official generate cuts there, L520-527);
  without an EOS, the whole canvas: the official code drops the seed sampled after the last
  block and our adapter forces none there, so both have exactly prompt + max_new_tokens tokens;
- our decode-forward count == official nfe minus its commit forwards, and our commit count ==
  blocks entered when no EOS is generated. The official nfe counts one forward per denoise step
  plus one commit per block entered (L476, L511) and not the prompt prefill (L424).

At a stop token our NFE can be up to 2 forwards below the official nfe, tokens identical (the
loop does no work once the stop is settled; see the NemotronAdapter docstring): no commit after a
block settled by the stop, and no denoise forward in a block whose forced first token is the
stop. The tiny random model emits no EOS, so those branches are not exercised here.
"""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import PromptAlignedBlocks
from dllm_planners.models.nemotron import BLOCK, MASK_ID, STOP_ID, NemotronAdapter
from tests.support.native_threshold import NativeThreshold
from tests.support.tiny_remote import tiny_remote_model

MAX_NEW = 64
SHRINK = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
}


@pytest.fixture(scope="module")
def tiny():
    model = tiny_remote_model("nemotron-labs-diffusion-3b", "AutoModel", SHRINK)
    # random init gives near-uniform logits; scale the head so confidences spread over (0, 1)
    # and the threshold path keeps several positions in some steps and one in others
    with torch.no_grad():
        model.diffusion_head.weight.mul_(40.0)
    return model


def prompts():
    gen = torch.Generator().manual_seed(0)
    # lengths: not a multiple of 32, exactly 32, short
    return [torch.randint(200, 1000, (n,), generator=gen) for n in (45, 32, 7)]


def first_eos(gen: list[int]) -> int | None:
    return gen.index(STOP_ID) if STOP_ID in gen else None


@pytest.mark.parametrize("tau", [0.9, 0.5, 0.0])
def test_loop_matches_official_generate_tiny(tiny, tau):
    for ids in prompts():
        n = int(ids.numel())
        out, nfe = tiny.generate(ids.unsqueeze(0), MAX_NEW, BLOCK, threshold=tau)
        official = out[0].tolist()
        adapter = NemotronAdapter(tiny, max_new_tokens=MAX_NEW)
        stop = StopPolicy(stop_ids=(STOP_ID,), mask_id=MASK_ID)
        res = decode(adapter, NativeThreshold(tau), PromptAlignedBlocks(BLOCK), stop, ids, MAX_NEW)
        ours = res.tokens.tolist()
        eos = first_eos(official[n:])
        if eos is None:
            assert ours == official
            assert len(ours) == n + MAX_NEW
            blocks_entered = MAX_NEW // BLOCK
            assert res.counters.nfe_by_role["commit"] == blocks_entered
        else:
            assert ours[: n + eos + 1] == official[: n + eos + 1]
            blocks_entered = eos // BLOCK + 1
        assert res.counters.nfe_by_role["decode"] == nfe - blocks_entered
        assert res.counters.nfe_by_role["prefill"] == 1


def test_thresholds_exercise_multi_reveal_steps(tiny):
    """Guard for the scaling above: with tau 0.5 some steps reveal more than one position and
    some reveal one, so the parity test covers both branches of the native rule."""
    ids = prompts()[0]
    stop = StopPolicy(stop_ids=(STOP_ID,), mask_id=MASK_ID)
    res = decode(
        NemotronAdapter(tiny, max_new_tokens=MAX_NEW),
        NativeThreshold(0.5),
        PromptAlignedBlocks(BLOCK),
        stop,
        ids,
        MAX_NEW,
    )
    sizes = {len(s.chosen) for s in res.steps if s.role == "decode"}
    assert 1 in sizes and max(sizes) > 1
