"""AR adapter vs `model.generate` on tiny random models (CPU, fp32, no weights).

The loop (ARAdapter + TopK(k=1) + OneSlotWindow) must reproduce HF greedy `generate` with the
harness generation config token for token."""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import OneSlotWindow
from dllm_planners.models.ar import ARAdapter, generate_greedy, harness_generation_config
from tests.support.tiny_ar import FAMILIES, VOCAB, prompt_ids, tiny_ar_model

N = 16
PAD = 0


def run_loop(model, ids, stop_ids, n=N):
    adapter = ARAdapter(model, name="tiny", stop_ids=stop_ids)
    stop = StopPolicy(stop_ids=stop_ids, mask_id=adapter.spec.mask_id, early_exit=True)
    return decode(adapter, build_planner("top-k", k=1), OneSlotWindow(), stop, ids, n)


def run_generate(model, ids, stop_ids, n=N):
    return generate_greedy(model, ids, stop_ids, PAD, n)


def free_run(model, ids, n=N):
    """Greedy continuation with a stop id that cannot occur (outside the vocab)."""
    return run_generate(model, ids, (VOCAB + 5,), n)[len(ids) :]


def absent_stop(model, ids):
    gen = set(free_run(model, ids))
    return next(i for i in range(1, VOCAB) if i not in gen)


@pytest.mark.parametrize("family", FAMILIES)
def test_ar_tiny_parity_no_stop(family):
    model = tiny_ar_model(family)
    ids = prompt_ids()
    stop = (absent_stop(model, ids),)
    result = run_loop(model, ids, stop)
    assert list(result.output_ids) == run_generate(model, ids, stop)
    assert result.stopped_by == "length"


@pytest.mark.parametrize("family", FAMILIES)
def test_ar_tiny_parity_stop_at_step_3(family):
    model = tiny_ar_model(family)
    for seed in range(8):
        ids = prompt_ids(seed=seed)
        free = free_run(model, ids)
        if free[2] not in free[:2]:
            break
    else:
        pytest.fail("no prompt with a fresh token at step 3")
    stop = (free[2],)
    result = run_loop(model, ids, stop)
    expected = run_generate(model, ids, stop)
    assert list(result.output_ids) == expected
    assert len(expected) == len(ids) + 3 and expected[-1] == free[2]
    assert result.stopped_by == "stop_token"
    assert result.counters.nfe_total == 3


@pytest.mark.parametrize("family", FAMILIES)
def test_ar_stop_at_first_token(family):
    model = tiny_ar_model(family)
    ids = prompt_ids()
    first = free_run(model, ids)[0]
    result = run_loop(model, ids, (first,))
    assert list(result.output_ids) == run_generate(model, ids, (first,))
    assert len(result.output_ids) == len(ids) + 1
    assert result.counters.nfe_by_role == {"prefill": 1}


def test_ar_length_equals_generate_max_new_tokens():
    model = tiny_ar_model("qwen2")
    ids = prompt_ids()
    stop = (absent_stop(model, ids),)
    for n in (1, 2, 16):
        result = run_loop(model, ids, stop, n)
        assert len(result.output_ids) == len(ids) + n
        assert len(run_generate(model, ids, stop, n)) == len(ids) + n


def test_ar_nfe_equals_generated_tokens():
    model = tiny_ar_model("qwen3")
    ids = prompt_ids()
    stop = (absent_stop(model, ids),)
    result = run_loop(model, ids, stop)
    n_generated = len(result.output_ids) - len(ids)
    assert n_generated == N
    assert result.counters.nfe_total == n_generated
    assert result.counters.nfe_by_role == {"prefill": 1, "decode": n_generated - 1}


def test_ar_sentinel_never_fed():
    model = tiny_ar_model("llama")
    ids = prompt_ids()
    stop = (absent_stop(model, ids),)
    seen = []
    original = model.forward

    def spy(*args, **kwargs):
        seen.append(kwargs["input_ids"].clone())
        return original(*args, **kwargs)

    model.forward = spy
    try:
        run_loop(model, ids, stop)
    finally:
        del model.forward
    assert len(seen) == N  # prefill + N-1 decode forwards
    assert seen[0].shape[1] == len(ids) and all(s.shape[1] == 1 for s in seen[1:])
    assert all(int(s.max()) < VOCAB for s in seen)  # the sentinel is VOCAB


def test_ar_trace_costs_and_forced_prefill():
    model = tiny_ar_model("qwen2")
    ids = prompt_ids()
    stop = (absent_stop(model, ids),)
    result = run_loop(model, ids, stop)
    p = len(ids)
    pre, first = result.steps[0], result.steps[1]
    assert (pre.role, pre.chosen, pre.why) == ("prefill", (p,), ("forced:prefill_argmax",))
    assert (pre.cost["q_tokens"], pre.cost["n_ctx"], pre.cost["n_logit_pos"]) == (p, p, 1)
    assert (first.role, first.cand, first.chosen) == ("decode", (p + 1,), (p + 1,))
    assert first.win == (p + 1, p + 2)
    assert (first.cost["q_tokens"], first.cost["n_ctx"], first.cost["n_logit_pos"]) == (1, p + 1, 1)
    assert len(first.top_ids[0]) == 5 and first.top_ids[0][0] == first.tok[0]
    assert 0 < first.conf[0] <= 1 and first.entropy[0] > 0
    assert result.counters.nfe_total == len(result.steps)


def test_ar_generation_config_leak():
    """The model's own generation_config (Qwen2.5 repo values) must change nothing: the loop is
    explicit and so is the harness config passed to generate."""
    repo = dict(
        repetition_penalty=1.05,
        do_sample=True,
        top_k=20,
        top_p=0.8,
        temperature=0.7,
        eos_token_id=[VOCAB - 3, VOCAB - 2],
    )
    clean = tiny_ar_model("qwen2")
    leaky = tiny_ar_model("qwen2")
    for key, value in repo.items():
        setattr(leaky.generation_config, key, value)
    stop = (VOCAB + 5,)
    differs = 0
    differs_half = 0
    for seed in range(6):
        ids = prompt_ids(seed=seed)
        reference = run_generate(clean, ids, stop)
        assert list(run_loop(leaky, ids, stop).output_ids) == reference
        assert run_generate(leaky, ids, stop) == reference
        torch.manual_seed(0)
        with torch.no_grad():  # negative control: the repo defaults left in
            raw = leaky.generate(ids.unsqueeze(0), max_new_tokens=N, pad_token_id=PAD)[0].tolist()
        differs += raw != reference
        # generate with the explicit config but WITHOUT use_model_defaults=False leaks as well
        torch.manual_seed(0)
        with torch.no_grad():
            half = leaky.generate(
                ids.unsqueeze(0), generation_config=harness_generation_config(stop, PAD, N)
            )[0].tolist()
        differs_half += half != reference
    assert differs >= 1, "the leak control never differs: this test could not catch a leak"
    assert differs_half >= 1, "use_model_defaults=False is not what protects generate"


def test_ar_generation_config_leak_repetition_penalty_only():
    """Negative control that does not rely on `do_sample`: a repo default of only
    `repetition_penalty` must leak into plain `generate` (so the check can see it) and must not
    leak into the loop or `generate_greedy`."""
    clean = tiny_ar_model("qwen2")
    leaky = tiny_ar_model("qwen2")
    leaky.generation_config.repetition_penalty = 1.1
    stop = (VOCAB + 5,)
    differs = 0
    for seed in range(6):
        ids = prompt_ids(seed=seed)
        reference = run_generate(clean, ids, stop)
        assert list(run_loop(leaky, ids, stop).output_ids) == reference
        assert run_generate(leaky, ids, stop) == reference
        with torch.no_grad():  # greedy generate with the repo default left in
            raw = leaky.generate(
                ids.unsqueeze(0),
                generation_config=harness_generation_config(stop, PAD, N),
            )[0].tolist()
        differs += raw != reference
    assert differs >= 1, "a repetition_penalty-only leak is never visible: the control is blind"


@pytest.mark.parametrize("family", FAMILIES)
def test_ar_prefill_computes_only_the_recorded_logit_positions(family):
    """The prefill records `n_logit_pos == 1`, so it must compute one row of logits (as `generate`
    does with `logits_to_keep=1`), not one per prompt token."""
    model = tiny_ar_model(family)
    shapes = []
    model.register_forward_hook(lambda _m, _args, out: shapes.append(tuple(out.logits.shape)))
    ids = prompt_ids(9)
    adapter = ARAdapter(model, name="tiny", stop_ids=(VOCAB - 1,))
    prefill = adapter.prefill(ids)
    assert shapes == [(1, 1, model.config.vocab_size)]
    assert prefill.cost.n_logit_pos == shapes[0][1]
