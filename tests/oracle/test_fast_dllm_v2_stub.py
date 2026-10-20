from dataclasses import replace

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Counters, DecodeState
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fast_dllm_v2 import FastDLLMv2Adapter
from tests.support.official_v2 import official_generate
from tests.support.stub_v2_model import StubV2Model

MASK = 63
STOP = 62
VOCAB = 64


def raw_prompt(n):
    return (torch.arange(n) * 7 % 50) + 1  # ids 1..50: never mask or stop


def run_both(n_prompt, max_new, tau, *, stop_rate, dtype, seed):
    model = StubV2Model(
        vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=dtype, seed=seed, stop_rate=stop_rate
    )
    ids = raw_prompt(n_prompt)
    official = official_generate(
        model, ids.unsqueeze(0), max_new, tau, mask_id=MASK, stop_token=STOP
    )
    official_calls = model.n_calls
    model.n_calls = 0
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=MASK)
    planner = build_planner("threshold", tau=tau)
    result = decode(adapter, planner, AbsoluteAlignedBlocks(), stop, ids, max_new)
    return official[0].tolist(), official_calls, result, model.n_calls


@pytest.mark.parametrize("n_prompt", [5, 31, 32, 33, 40, 63, 64, 70])
@pytest.mark.parametrize("tau", [1.0, 0.5])
@pytest.mark.parametrize("max_new", [32, 64, 96])
@pytest.mark.parametrize("stop_rate", [0.0, 0.08])
def test_harness_matches_the_official_loop_fp32(n_prompt, tau, max_new, stop_rate):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, tau, stop_rate=stop_rate, dtype=torch.float32, seed=n_prompt
    )
    assert list(result.output_ids) == ids
    assert result.counters.nfe_total == official_calls == harness_calls


@pytest.mark.parametrize("n_prompt", [40, 64])
@pytest.mark.parametrize("tau", [1.0, 0.9, 0.5])
@pytest.mark.parametrize("stop_rate", [0.0, 0.08])
def test_harness_matches_the_official_loop_fp16(n_prompt, tau, stop_rate):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, 64, tau, stop_rate=stop_rate, dtype=torch.float16, seed=3
    )
    assert list(result.output_ids) == ids
    assert result.counters.nfe_total == official_calls == harness_calls


def test_stop_rate_controls_how_runs_end():
    endings0 = set()
    endings1 = set()
    for seed in range(5):
        endings0.add(
            run_both(40, 96, 0.5, stop_rate=0.0, dtype=torch.float32, seed=seed)[2].stopped_by
        )
        endings1.add(
            run_both(40, 96, 0.5, stop_rate=0.08, dtype=torch.float32, seed=seed)[2].stopped_by
        )
    assert endings0 == {"length"}
    assert "stop_token" in endings1


def make_state_with_cache(adapter, n_prompt):
    ids = raw_prompt(n_prompt)
    pre = adapter.prefill(ids)
    state = DecodeState(tokens=ids, prompt_len=n_prompt, cache=pre.cache, counters=Counters())
    state, windows = AbsoluteAlignedBlocks().open_block(state, 0, MASK, 64)
    return state, windows


def test_view_keeps_the_softmax_dtype_and_upcasts_the_trace_fields():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=torch.float16)
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    state, windows = make_state_with_cache(adapter, 40)
    view = adapter.forward_window(state, windows[1])  # window [40, 48)
    assert view.pos.tolist() == list(range(40, 48))
    assert view.conf.dtype == torch.float16  # compared against tau in this dtype
    assert view.entropy.dtype == torch.float32 and view.top_p.dtype == torch.float32
    assert view.top_ids.shape == (8, 5)
    assert view.cost.q_tokens == 32 and view.cost.n_ctx == 64  # 32 cached + 32 fed


def test_softmax_dtype_override_changes_the_confidence_dtype():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=torch.float16)
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP, softmax_dtype=torch.float32)
    state, windows = make_state_with_cache(adapter, 40)
    assert adapter.forward_window(state, windows[1]).conf.dtype == torch.float32


def test_mask_guard_and_optional_exclusion():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP, mask_logit=50.0)
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK)
    planner = build_planner("threshold", tau=0.5)
    plain = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    with pytest.raises(ValueError, match="mask id"):
        decode(plain, planner, AbsoluteAlignedBlocks(), stop, raw_prompt(40), 32)
    guarded = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP, exclude_mask_logit=True)
    result = decode(guarded, planner, AbsoluteAlignedBlocks(), stop, raw_prompt(40), 32)
    assert MASK not in result.output_ids


def test_spec_matches_the_registry_values():
    adapter = FastDLLMv2Adapter(StubV2Model(), mask_id=151665)
    assert adapter.spec.mask_id == 151665
    assert adapter.spec.stop_ids == (151645,)
    assert adapter.spec.native_block == 32 and adapter.spec.logit_shift is True


def test_misaligned_window_is_refused_before_any_forward():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    state, windows = make_state_with_cache(adapter, 40)  # cache holds 32, block starts at 32
    calls = model.n_calls
    shifted = replace(windows[0], block_start=0, block_end=32)
    with pytest.raises(ValueError, match="must agree"):
        adapter.forward_window(state, shifted)
    with pytest.raises(ValueError, match="must agree"):
        adapter.after_window(state, shifted)
    assert model.n_calls == calls


def test_window_without_cache_must_start_at_zero():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    state, windows = make_state_with_cache(adapter, 20)  # short prompt: cache stays None
    assert state.cache is None and windows[0].block_start == 0
    adapter.forward_window(state, windows[0])
    with pytest.raises(ValueError, match="must agree"):
        adapter.forward_window(state, replace(windows[0], block_start=32, block_end=64))


def test_tokens_on_another_device_than_the_model_are_refused():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    model.device = torch.device("meta")  # stands in for a CUDA model while the tokens are on CPU
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    with pytest.raises(ValueError, match="model is on meta"):
        adapter.prefill(raw_prompt(40))
    state, windows = make_state_with_cache(
        FastDLLMv2Adapter(StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP), mask_id=MASK), 40
    )
    with pytest.raises(ValueError, match="model is on meta"):
        adapter.forward_window(state, windows[0])
    with pytest.raises(ValueError, match="model is on meta"):
        adapter.after_window(state, windows[0])


def test_prompt_of_exactly_one_block_keeps_the_official_offset():
    model = StubV2Model(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    adapter = FastDLLMv2Adapter(model, mask_id=MASK, stop_id=STOP)
    state, windows = make_state_with_cache(adapter, 32)  # no prefill, block starts at 32
    assert state.cache is None and windows[0].block_start == 32
    adapter.forward_window(state, windows[0])  # the official quirk: allowed
    with pytest.raises(ValueError, match="must agree"):
        adapter.forward_window(state, replace(windows[0], block_start=64, block_end=96))
