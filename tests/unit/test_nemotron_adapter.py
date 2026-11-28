import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import (
    REASON_COMMIT_ARGMAX,
    REASON_PREFILL_ARGMAX,
    Counters,
    DecodeState,
    Window,
)
from dllm_planners.decoding.windows import PromptAlignedBlocks
from dllm_planners.models.nemotron import MASK_ID, STOP_ID, NemotronAdapter
from tests.support.stub_nemotron import StubCache, StubNemotronModel

PROMPT = torch.arange(2, 47)  # 45 tokens: not a multiple of 32
STOP = StopPolicy(stop_ids=(STOP_ID,), mask_id=MASK_ID)


def run(model, max_new_tokens=64, tau=1.0):
    return decode(
        NemotronAdapter(model, max_new_tokens=max_new_tokens),
        build_planner("threshold-prefix", tau=tau),
        PromptAlignedBlocks(32),
        STOP,
        PROMPT,
        max_new_tokens,
    )


def flags(m):
    return [layer.self_attn.diffusion_lm for layer in m.encoder.layers]


def test_spec():
    spec = NemotronAdapter(StubNemotronModel(), max_new_tokens=64).spec
    assert spec.name == "nemotron-labs-diffusion"
    assert (spec.mask_id, spec.stop_ids, spec.native_block, spec.logit_shift) == (
        100,
        (11,),
        32,
        False,
    )


def test_stub_never_emits_stop_or_mask():
    # the forward-count tests below rely on it
    res = run(StubNemotronModel(n_layers=2))
    gen = res.tokens[45:]
    assert STOP_ID not in gen.tolist() and MASK_ID not in gen.tolist()


def test_first_block_position_comes_from_prefill():
    res = run(StubNemotronModel(n_layers=2))
    prefill = res.steps[0]
    assert prefill.role == "prefill" and prefill.chosen == (45,)
    assert prefill.why == (REASON_PREFILL_ARGMAX,)
    first_decode = res.steps[1]
    # block 0 starts at the prompt end (not at 64, the absolute-aligned start) and its first
    # position is not a candidate: the prefill revealed it
    assert first_decode.role == "decode" and first_decode.win == (45, 77)
    assert first_decode.cand[0] == 46 and len(first_decode.cand) == 31


def test_l2r_forwards_by_role():
    # 64 new tokens, the stub never emits the stop: 2 blocks, position 0 of each forced
    # (prefill for block 0, commit for block 1), 31 L2R decode forwards per block. The loop
    # also commits after the last block (decoding/loop.py L286-288: it skips the commit only when
    # the block is settled by a stop token), as the official generate does (L501-511).
    res = run(StubNemotronModel(n_layers=2))
    assert res.counters.nfe_by_role == {"prefill": 1, "decode": 62, "commit": 2}
    commits = [s for s in res.steps if s.role == "commit"]
    # the final block's commit runs and counts but forces nothing (official discards that seed)
    assert [c.chosen for c in commits] == [(77,), ()]
    assert commits[0].why == (REASON_COMMIT_ARGMAX,) and commits[1].why == ()
    decodes = [s for s in res.steps if s.role == "decode"]
    assert {s.win for s in decodes} == {(45, 77), (77, 109)}


@pytest.mark.parametrize("prompt_len", [45, 32, 7])
def test_never_writes_past_max_new_tokens(prompt_len):
    # 64 new tokens, no stop: exactly 64 generated tokens, the final commit still counted
    prompt = torch.arange(2, 2 + prompt_len)
    res = decode(
        NemotronAdapter(StubNemotronModel(n_layers=2), max_new_tokens=64),
        build_planner("threshold-prefix", tau=1.0),
        PromptAlignedBlocks(32),
        STOP,
        prompt,
        64,
    )
    assert res.stopped_by == "length"
    assert res.tokens.numel() == prompt_len + 64
    assert len(res.output_ids) == prompt_len + 64
    assert MASK_ID not in res.tokens.tolist()
    assert res.counters.nfe_by_role == {"prefill": 1, "decode": 62, "commit": 2}


def test_requires_whole_blocks():
    with pytest.raises(ValueError):
        NemotronAdapter(StubNemotronModel(), max_new_tokens=48)


def test_call_modes_and_cache_lengths():
    m = StubNemotronModel(n_layers=2, diffusion_lm=True)
    run(m)
    log = m.log
    prefill, decodes, commits = log[0], log[1:32] + log[33:64], [log[32], log[64]]
    assert len(log) == 65
    # prefill: causal pass, diffusion off, cache kept
    assert (prefill.kind, prefill.modes, prefill.causal, prefill.use_cache) == (
        "prefill",
        (False, False),
        True,
        True,
    )
    assert prefill.q_len == 45
    # decode: diffusion on, the whole block against the cache, cache not updated
    for c in decodes:
        assert (c.kind, c.modes, c.causal, c.use_cache, c.q_len) == (
            "cached",
            (True, True),
            False,
            False,
            32,
        )
    assert {c.cache_len for c in log[1:32]} == {45}
    assert {c.cache_len for c in log[33:64]} == {77}
    # commit: causal pass over the block, diffusion off, cache updated
    for c, before in zip(commits, (45, 77), strict=True):
        assert (c.kind, c.modes, c.causal, c.use_cache, c.q_len, c.cache_len) == (
            "cached",
            (False, False),
            True,
            True,
            32,
            before,
        )
    assert flags(m) == [True, True]


@pytest.mark.parametrize("initial", [True, False])
def test_modes_restored_after_each_call(initial):
    m = StubNemotronModel(n_layers=2, diffusion_lm=initial)
    a = NemotronAdapter(m, max_new_tokens=64)
    pre = a.prefill(torch.tensor([1, 2, 3]))
    assert flags(m) == [initial] * 2
    state = DecodeState(
        tokens=torch.tensor([1, 2, 3, pre.forced[0].token] + [MASK_ID] * 31),
        prompt_len=3,
        cache=pre.cache,
        counters=Counters(),
    )
    window = Window(3, 35, 3, 35, 3)
    a.forward_window(state, window)
    assert flags(m) == [initial] * 2
    a.after_window(state, window)
    assert flags(m) == [initial] * 2


class _RaisingStub(StubNemotronModel):
    def forward(self, *args, **kwargs):
        raise RuntimeError("forward failed")

    __call__ = forward


def test_mode_restored_when_the_forward_raises():
    m = _RaisingStub(n_layers=2, diffusion_lm=True)
    with pytest.raises(RuntimeError):
        NemotronAdapter(m, max_new_tokens=64).prefill(torch.tensor([1, 2, 3]))
    assert flags(m) == [True, True]


def test_conf_is_softmax_probability_of_argmax():
    m = StubNemotronModel(n_layers=2)
    a = NemotronAdapter(m, max_new_tokens=64, top_k=3)
    pre = a.prefill(PROMPT)
    tokens = torch.cat([PROMPT, torch.tensor([pre.forced[0].token]), torch.full((31,), MASK_ID)])
    state = DecodeState(tokens=tokens, prompt_len=45, cache=pre.cache, counters=Counters())
    view = a.forward_window(state, Window(45, 77, 45, 77, 45))
    # the stub was built with diffusion_lm=True, the mode of a decode forward
    logits = m(tokens[45:77].unsqueeze(0), past_key_values=StubCache(45)).logits[0]
    probs = torch.softmax(logits, dim=-1)
    # no logit shift: the logit at position i predicts position i
    assert view.pos.tolist() == list(range(46, 77))
    assert torch.equal(view.tok, probs[1:].argmax(dim=-1))
    assert torch.allclose(view.conf, probs[1:].max(dim=-1).values)
    assert view.top_ids.shape == (31, 3)
    assert (view.cost.q_tokens, view.cost.n_ctx, view.cost.n_logit_pos) == (32, 77, 32)


def test_refuses_a_cache_that_does_not_end_at_the_block_start():
    a = NemotronAdapter(StubNemotronModel(), max_new_tokens=64)
    state = DecodeState(
        tokens=torch.cat([PROMPT, torch.full((32,), MASK_ID)]),
        prompt_len=45,
        cache=StubCache(44),
        counters=Counters(),
    )
    with pytest.raises(ValueError, match="cache"):
        a.forward_window(state, Window(45, 77, 45, 77, 45))
    with pytest.raises(ValueError, match="cache"):
        a.after_window(state, Window(45, 77, 45, 77, 45))
