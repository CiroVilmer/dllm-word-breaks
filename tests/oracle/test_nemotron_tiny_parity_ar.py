"""Nemotron AR mode: the loop (NemotronARAdapter + TopK(k=1) + OneSlotWindow) vs the remote
code's own `ar_generate`, on a tiny random-weight model built from the REAL remote code of the
pinned revision (CPU, fp32, no weights). Token identity up to the first EOS, and the same NFE.

Skipped when the config and code files of the pinned revision are not in the local HF cache.
Tiny random weights check the call path (encoder + diffusion_head, positions, cache, mode), not
output quality.
"""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow
from dllm_planners.models.nemotron import BOS_ID, STOP_ID
from dllm_planners.models.nemotron_ar import NemotronARAdapter
from tests.support.tiny_remote import tiny_remote_model

KEY = "nemotron-labs-diffusion-3b-ar"
VOCAB = 512
MAX_NEW = 64
SHRINK = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "intermediate_size": 128,
    "vocab_size": VOCAB,
}


@pytest.fixture(scope="module")
def tiny():
    return tiny_remote_model(KEY, "AutoModel", SHRINK)


def prompt(seed, n=10):
    gen = torch.Generator().manual_seed(seed)
    return torch.cat([torch.tensor([BOS_ID]), torch.randint(12, VOCAB, (n - 1,), generator=gen)])


def flags(model):
    return [layer.self_attn.diffusion_lm for layer in model.encoder.layers]


def set_flags(model, value):
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = value


def official(model, ids, eos, max_new=MAX_NEW):
    out, nfe = model.ar_generate(ids.unsqueeze(0), max_new_tokens=max_new, eos_token_id=eos)
    return out[0].tolist(), nfe


def ours(model, ids, eos, max_new=MAX_NEW):
    adapter = NemotronARAdapter(model, stop_ids=(eos,))
    stop = StopPolicy(stop_ids=(eos,), mask_id=adapter.spec.mask_id, early_exit=True)
    return decode(adapter, build_planner("top-k", k=1), OneSlotWindow(), stop, ids, max_new)


def until_first(seq, prompt_len, eos):
    gen = seq[prompt_len:]
    return seq[: prompt_len + gen.index(eos) + 1] if eos in gen else seq


@pytest.mark.parametrize("seed", range(4))
def test_matches_ar_generate_with_the_model_eos(tiny, seed):
    ids = prompt(seed)
    set_flags(tiny, True)  # the dLLM default; our adapter must switch it off and back
    result = ours(tiny, ids, STOP_ID)
    assert flags(tiny) == [True] * len(tiny.encoder.layers)
    expected, nfe = official(tiny, ids, STOP_ID)
    set_flags(tiny, True)  # ar_generate leaves the flags off
    assert list(result.output_ids) == until_first(expected, len(ids), STOP_ID)
    assert result.counters.nfe_total == nfe


def test_matches_ar_generate_with_an_early_eos(tiny):
    """An EOS that occurs mid-run (the model's own id 11 may never come up with random weights):
    the 5th token of the free run, chosen fresh so the cut is at step 5."""
    for seed in range(16):
        ids = prompt(seed)
        free = official(tiny, ids, VOCAB + 5)[0][len(ids) :]
        if free[4] not in free[:4]:
            break
    else:
        pytest.fail("no prompt with a fresh token at step 5")
    eos = free[4]
    set_flags(tiny, True)
    result = ours(tiny, ids, eos)
    expected, nfe = official(tiny, ids, eos)
    set_flags(tiny, True)
    assert list(result.output_ids) == expected
    assert result.n_generated == 5 and result.stopped_by == "stop_token"
    assert result.counters.nfe_total == nfe == 5
