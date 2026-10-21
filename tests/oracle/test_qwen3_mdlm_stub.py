import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Counters, DecodeState, Window
from dllm_planners.decoding.windows import GenerationBlocks, SingleWindow
from dllm_planners.models.qwen3_mdlm import Qwen3MDLMAdapter
from tests.support.official_mdlm import MDLMSampler, MDLMSamplerConfig
from tests.support.stub_mdlm_model import StubMDLMModel
from tests.support.ties import boundary_ties

MASK = 63
STOP = 62
VOCAB = 64


class StubTokenizer:
    """The three ids MDLMSampler reads from the tokenizer."""

    mask_token_id = MASK
    bos_token_id = 1
    eos_token_id = STOP


def raw_prompt(n):
    return (torch.arange(n) * 7 % 50) + 1  # ids 1..50: never mask or stop


def run_both(
    n_prompt, max_new, steps, *, stop_rate=0.0, dtype=torch.float32, seed=0, block=None, **extra
):
    model = StubMDLMModel(
        vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=dtype, seed=seed, stop_rate=stop_rate
    )
    ids = raw_prompt(n_prompt)
    sampler = MDLMSampler(model=model, tokenizer=StubTokenizer())
    config = MDLMSamplerConfig(
        max_new_tokens=max_new,
        block_size=max_new if block is None else block,  # default: one block, full diffusion
        steps=steps,
        temperature=0.0,
        remasking="low_confidence",
        **extra,
    )
    official = sampler.sample([ids], config)
    official_calls = model.n_calls
    model.n_calls = 0
    adapter = Qwen3MDLMAdapter(
        model, mask_id=MASK, stop_id=STOP, exclude_mask_logit=bool(extra.get("suppress_tokens"))
    )
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=MASK, early_exit=False)
    one_block = block is None or block >= max_new
    planner = build_planner(
        "top-k-schedule", steps=steps, n_masked=max_new, block_size=None if one_block else block
    )
    windows = SingleWindow() if one_block else GenerationBlocks(block)
    result = decode(adapter, planner, windows, stop, ids, max_new)
    return official[0].tolist(), official_calls, result, model.n_calls


CASES = [  # (n_prompt, max_new, steps)
    (5, 16, 16),  # one token per step (steps == max_new_tokens, the official eval setting)
    (17, 40, 40),
    (9, 24, 6),  # even split: 4 per step
    (9, 24, 5),  # the rounding of the schedule matters: not an even split
    (12, 33, 10),
    (3, 20, 7),
    (30, 64, 24),
    (4, 8, 20),  # more steps than masks: the official sampler skips the empty steps
    (6, 10, 1),  # a single step reveals everything
]


@pytest.mark.parametrize("stop_rate", [0.0, 0.08])
@pytest.mark.parametrize("n_prompt,max_new,steps", CASES)
def test_harness_matches_the_official_sampler_fp32(n_prompt, max_new, steps, stop_rate):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, steps, stop_rate=stop_rate, seed=n_prompt
    )
    assert result.tokens.tolist() == ids  # whole canvas, tail included
    assert result.counters.nfe_total == official_calls == harness_calls
    assert result.counters.nfe_by_role == {"decode": official_calls}


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n_prompt,max_new,steps", CASES)
def test_harness_matches_the_official_sampler_in_bf16(n_prompt, max_new, steps, seed):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, steps, stop_rate=0.08, dtype=torch.bfloat16, seed=seed * 100 + n_prompt
    )
    assert result.tokens.tolist() == ids
    assert result.counters.nfe_total == official_calls == harness_calls


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("n_prompt,max_new,steps", CASES)
def test_harness_matches_the_official_sampler_in_fp16(n_prompt, max_new, steps, seed):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, steps, stop_rate=0.08, dtype=torch.float16, seed=seed * 100 + n_prompt
    )
    assert result.tokens.tolist() == ids
    assert result.counters.nfe_total == official_calls == harness_calls


BLOCK_CASES = [  # (n_prompt, max_new, block, steps)
    (5, 64, 32, 64),  # two blocks, one token per step
    (5, 64, 32, 32),  # steps == block count times the per-block steps, half the masks
    (5, 64, 32, 128),  # more steps than masks: empty steps are skipped per block
    (9, 64, 16, 64),  # four blocks
    (9, 64, 16, 24),  # uneven split inside each block
    (12, 96, 32, 96),  # three blocks
    (12, 96, 32, 50),  # steps not divisible by the number of blocks: ceil(50 / 3) per block
    (7, 40, 16, 40),  # the last block is partial (8 slots)
    (7, 40, 16, 10),
    (3, 33, 32, 33),  # the last block holds a single slot
    (4, 20, 1, 20),  # one slot per block
    (6, 24, 64, 8),  # block larger than max_new_tokens: a single block
    (30, 128, 32, 128),  # the authors' chat.py shape
    (4, 20, 4, 3),  # fewer steps than blocks: ceil(3 / 5) = 1 step reveals each whole block
]


@pytest.mark.parametrize("stop_rate", [0.0, 0.3])
@pytest.mark.parametrize("n_prompt,max_new,block,steps", BLOCK_CASES)
def test_blocks_match_the_official_sampler_fp32(n_prompt, max_new, block, steps, stop_rate):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, steps, block=block, stop_rate=stop_rate, seed=n_prompt
    )
    assert result.tokens.tolist() == ids
    assert result.counters.nfe_total == official_calls == harness_calls
    assert result.counters.nfe_by_role == {"decode": official_calls}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("n_prompt,max_new,block,steps", BLOCK_CASES)
def test_blocks_match_the_official_sampler_in_half_precision(
    n_prompt, max_new, block, steps, seed, dtype
):
    ids, official_calls, result, harness_calls = run_both(
        n_prompt,
        max_new,
        steps,
        block=block,
        stop_rate=0.08,
        dtype=dtype,
        seed=seed * 100 + n_prompt,
    )
    assert result.tokens.tolist() == ids
    assert result.counters.nfe_total == official_calls == harness_calls


def test_a_stop_token_in_an_early_block_does_not_skip_the_later_blocks():
    ids, official_calls, result, _ = run_both(5, 64, 64, block=16, stop_rate=0.5, seed=3)
    assert STOP in ids[5:21]  # a stop token lands in the first block
    assert result.counters.nfe_total == official_calls == 64  # every block still decodes
    assert MASK not in result.tokens.tolist()
    assert result.stopped_by == "stop_token"


def test_the_trace_reports_the_generation_block_of_each_step():
    _, _, result, _ = run_both(5, 40, 40, block=16)
    assert {step.block for step in result.steps} == {5, 21, 37}
    assert all(
        step.win[0] >= step.block and step.win[1] <= step.block + 16 for step in result.steps
    )
    assert all(step.cost["q_tokens"] == 45 for step in result.steps)  # the whole canvas is fed


def test_the_half_precision_cases_do_hit_confidence_ties_at_the_k_boundary():
    # Measured while writing the plan: with a stable lowest-index tie break, 5 of 108 bf16 runs
    # of this stub diverged from the official sampler; resolving ties with torch.topk on the
    # canvas vector removed every divergence. This keeps the cases above sensitive to that.
    ties = sum(
        boundary_ties(
            run_both(n, m, s, stop_rate=0.08, dtype=torch.bfloat16, seed=seed * 100 + n)[2]
        )
        for n, m, s in CASES
        for seed in range(6)
    )
    assert ties > 0


def test_a_stop_token_does_not_end_decoding_early():
    ids, official_calls, result, _ = run_both(5, 40, 40, stop_rate=0.3, seed=2)
    assert STOP in ids[5:]
    assert official_calls == 40  # the official sampler fills the whole canvas
    assert result.counters.nfe_total == 40
    assert result.stopped_by == "stop_token"
    assert result.output_ids[-1] == STOP  # output is cut after the first stop token
    assert len(result.output_ids) < len(ids)


def test_without_a_stop_token_the_run_is_length():
    _, _, result, _ = run_both(5, 16, 16, stop_rate=0.0, seed=1)
    assert result.stopped_by == "length"
    assert len(result.output_ids) == 5 + 16


def test_mask_suppression_matches_the_official_suppress_tokens():
    ids, official_calls, result, _ = run_both(6, 16, 8, seed=4, suppress_tokens=[MASK])
    assert result.tokens.tolist() == ids
    assert result.counters.nfe_total == official_calls
    assert MASK not in ids


def test_a_predicted_mask_id_is_refused_without_suppression():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP, mask_logit=50.0)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    stop = StopPolicy(stop_ids=(STOP,), mask_id=MASK, early_exit=False)
    planner = build_planner("top-k", k=2)
    with pytest.raises(ValueError, match="mask id"):
        decode(adapter, planner, SingleWindow(), stop, raw_prompt(5), 8)
    guarded = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP, exclude_mask_logit=True)
    result = decode(guarded, planner, SingleWindow(), stop, raw_prompt(5), 8)
    assert MASK not in result.tokens.tolist()


def make_state(n_prompt, max_new):
    ids = raw_prompt(n_prompt)
    state = DecodeState(tokens=ids, prompt_len=n_prompt, cache=None, counters=Counters())
    state, (window,) = SingleWindow().open_block(state, 0, MASK, max_new)
    return state, window


def test_view_covers_the_masked_slots_and_keeps_the_softmax_dtype():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=torch.float16)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    state, window = make_state(5, 12)
    view = adapter.forward_window(state, window)
    assert view.pos.tolist() == list(range(5, 17))
    assert view.conf.dtype == torch.float16
    assert view.entropy.dtype == torch.float32 and view.top_p.dtype == torch.float32
    assert view.top_ids.shape == (12, 5)
    assert (view.cost.q_tokens, view.cost.n_ctx, view.cost.n_logit_pos) == (17, 17, 17)


def test_softmax_dtype_override_changes_the_confidence_dtype():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP, dtype=torch.float16)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP, softmax_dtype=torch.float32)
    state, window = make_state(5, 12)
    assert adapter.forward_window(state, window).conf.dtype == torch.float32


def test_a_window_that_does_not_end_the_canvas_is_refused_before_any_forward():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    state, window = make_state(5, 12)
    short = Window(window.start, window.end - 4, window.start, window.end - 4, window.start)
    with pytest.raises(ValueError, match="whole canvas"):
        adapter.forward_window(state, short)
    assert model.n_calls == 0


def test_spec_matches_the_registry_values():
    adapter = Qwen3MDLMAdapter(StubMDLMModel())
    assert adapter.spec.mask_id == 151669
    assert adapter.spec.stop_ids == (151645,)
    assert adapter.spec.native_block is None and adapter.spec.logit_shift is False


def test_there_is_no_prefill_and_no_commit():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    pre = adapter.prefill(raw_prompt(5))
    assert pre.cost is None and pre.cache is None and pre.forced == ()
    state, window = make_state(5, 12)
    assert adapter.after_window(state, window) is None
    assert model.n_calls == 0


def test_tokens_on_another_device_than_the_model_are_refused():
    model = StubMDLMModel(vocab=VOCAB, mask_id=MASK, stop_id=STOP)
    model.device = torch.device("meta")  # stands in for a CUDA model while the tokens are on CPU
    adapter = Qwen3MDLMAdapter(model, mask_id=MASK, stop_id=STOP)
    with pytest.raises(ValueError, match="model is on meta"):
        adapter.prefill(raw_prompt(5))
    state, window = make_state(5, 12)
    with pytest.raises(ValueError, match="model is on meta"):
        adapter.forward_window(state, window)
