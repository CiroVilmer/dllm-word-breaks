"""LLaDA-8B-Instruct through the generalised MDLM adapter, against the dLLM sampler copy, on CPU.

The dLLM `MDLMSampler` (tests/support/official_mdlm.py) derives from LLaDA's `generate()` and gives
the same canvas and forwards when `steps` splits each block evenly; LLaDA's EOS flags map to its
`suppress_tokens` (`logits_eos_inf`) and `begin_suppress_tokens` (`confidence_eos_eot_inf`)
[vault/10-research/investigations/2026-10-24-large-model-adapters.md]. LLaDA's own code has no
license, so it is never copied here. The stub uses small ids in the roles of LLaDA's ids.
"""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Counters, DecodeState, Window
from dllm_planners.decoding.windows import GenerationBlocks, SingleWindow
from dllm_planners.models.mdlm import MDLMAdapter
from tests.support.official_mdlm import MDLMSampler, MDLMSamplerConfig
from tests.support.stub_mdlm_model import StubMDLMModel

MASK = 63  # LLaDA: <|mdm_mask|> 126336
EOT = 62  # LLaDA: <|eot_id|> 126348
EOS = 61  # LLaDA: <|endoftext|> 126081
VOCAB = 64


class StubTokenizer:
    mask_token_id = MASK
    bos_token_id = 1
    eos_token_id = EOS


def raw_prompt(n):
    return (torch.arange(n) * 7 % 50) + 2  # ids 2..51: never mask, EOS or EOT


def make_model(dtype, seed, stop_rate):
    return StubMDLMModel(
        vocab=VOCAB,
        mask_id=MASK,
        stop_id=EOT,
        dtype=dtype,
        seed=seed,
        stop_rate=stop_rate,
        extra_stop_ids=(EOS,),
    )


def run_both(n_prompt, max_new, block, steps, *, suppress, dtype, seed, stop_rate=0.15):
    model = make_model(dtype, seed, stop_rate)
    ids = raw_prompt(n_prompt)
    config = MDLMSamplerConfig(
        max_new_tokens=max_new,
        block_size=block,
        steps=steps,
        temperature=0.0,
        remasking="low_confidence",
        begin_suppress_tokens=[EOS, EOT] if suppress else None,
    )
    official = MDLMSampler(model=model, tokenizer=StubTokenizer()).sample([ids], config)
    official_calls = model.n_calls
    model.n_calls = 0
    adapter = MDLMAdapter(
        model,
        name="llada-8b-instruct",
        mask_id=MASK,
        stop_ids=(EOT, EOS),
        begin_suppress_ids=(EOS, EOT) if suppress else (),
    )
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=MASK, early_exit=False)
    one_block = block >= max_new
    planner = build_planner(
        "top-k-schedule", steps=steps, n_masked=max_new, block_size=None if one_block else block
    )
    windows = SingleWindow() if one_block else GenerationBlocks(block)
    result = decode(adapter, planner, windows, stop, ids, max_new)
    return official[0].tolist(), official_calls, result, model.n_calls


CASES = [  # (n_prompt, max_new, block, steps): steps split every block evenly, as LLaDA requires
    (5, 32, 32, 32),
    (5, 64, 32, 64),
    (9, 64, 32, 32),
    (12, 128, 32, 128),
    (12, 128, 32, 64),
    (7, 64, 64, 16),
]


@pytest.mark.parametrize("suppress", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("n_prompt,max_new,block,steps", CASES)
def test_llada_matches_the_official_sampler(n_prompt, max_new, block, steps, seed, dtype, suppress):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, block, steps, suppress=suppress, dtype=dtype, seed=seed * 100 + n_prompt
    )
    assert result.tokens.tolist() == ids
    assert result.counters.nfe_total == official_calls == harness_calls


def test_the_cases_do_emit_both_end_tokens():
    seen = set()
    for n_prompt, max_new, block, steps in CASES:
        ids, *_ = run_both(
            n_prompt, max_new, block, steps, suppress=True, dtype=torch.float32, seed=n_prompt
        )
        seen |= set(ids[n_prompt:]) & {EOS, EOT}
    assert seen == {EOS, EOT}


def test_begin_suppressed_ids_keep_the_token_but_zero_its_confidence():
    model = make_model(torch.float32, seed=4, stop_rate=0.5)
    adapter = MDLMAdapter(
        model,
        name="llada-8b-instruct",
        mask_id=MASK,
        stop_ids=(EOT, EOS),
        begin_suppress_ids=(EOS, EOT),
    )
    tokens = torch.cat([raw_prompt(4), torch.full((12,), MASK)])
    state = DecodeState(tokens=tokens, prompt_len=4, cache=None, counters=Counters())
    view = adapter.forward_window(state, Window(4, 16, 0, 16, 4))
    ends = torch.isin(view.tok, torch.tensor([EOS, EOT]))
    assert bool(ends.any())  # the argmax still picks the end tokens
    assert bool((view.conf[ends] == 0).all())  # but they are picked last
    assert bool((view.conf[~ends] > 0).all())


def test_suppress_ids_remove_a_token_before_the_argmax():
    model = make_model(torch.float32, seed=4, stop_rate=0.5)
    adapter = MDLMAdapter(
        model, name="llada-8b-instruct", mask_id=MASK, stop_ids=(EOT, EOS), suppress_ids=(EOS,)
    )
    tokens = torch.cat([raw_prompt(4), torch.full((12,), MASK)])
    state = DecodeState(tokens=tokens, prompt_len=4, cache=None, counters=Counters())
    view = adapter.forward_window(state, Window(4, 16, 0, 16, 4))
    assert EOS not in view.tok.tolist()


def test_spec_carries_every_stop_id():
    adapter = MDLMAdapter(
        make_model(torch.float32, 0, 0.0),
        name="llada-8b-instruct",
        mask_id=MASK,
        stop_ids=(EOT, EOS),
    )
    assert adapter.spec.stop_ids == (EOT, EOS)
    assert adapter.spec.name == "llada-8b-instruct"
    assert adapter.spec.logit_shift is False
