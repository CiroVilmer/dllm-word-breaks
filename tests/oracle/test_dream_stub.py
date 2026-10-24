"""Dream adapter + loop + `top-k-schedule-dream` against the verbatim official sampler, on CPU.

Both runs start from the same global seed (`torch.manual_seed`), because the official sampler
draws from the global generator when temperature > 0 and the adapter does the same when
`DecodeState.rng` is None. Steps > max_new exercises the empty steps of Dream's schedule.
"""

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.dream import DreamAdapter
from tests.support.stub_dream_model import StubDreamModel

MASK, EOT, EOS = 63, 62, 61


def raw_prompt(n):
    return (torch.arange(n) * 7 % 50) + 2


def run_both(
    n_prompt, max_new, steps, *, alg, temperature, top_p=None, top_k=None, dtype, seed, rng=None
):
    model = StubDreamModel(mask_id=MASK, stop_id=EOS, extra_stop_ids=(EOT,), dtype=dtype,
                           seed=seed, stop_rate=0.1)  # fmt: skip
    ids = raw_prompt(n_prompt)
    torch.manual_seed(seed)
    official = model.official(
        ids, max_new=max_new, steps=steps, alg=alg, temperature=temperature, top_p=top_p,
        top_k=top_k,
    )  # fmt: skip
    official_calls = model.n_calls
    model.n_calls = 0
    adapter = DreamAdapter(
        model, mask_id=MASK, stop_ids=(EOS, EOT), alg=alg, temperature=temperature, top_p=top_p,
        top_k=top_k,
    )  # fmt: skip
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=MASK, early_exit=False)
    planner = build_planner("top-k-schedule-dream", steps=steps, n_masked=max_new)
    torch.manual_seed(seed)
    result = decode(adapter, planner, SingleWindow(), stop, ids, max_new, rng=rng)
    return official, official_calls, result, model.n_calls


ALGS = ["maskgit_plus", "topk_margin", "entropy"]
SHAPES = [(10, 32, 32), (10, 32, 16), (10, 32, 64), (6, 64, 64), (6, 64, 24), (4, 16, 40)]
SAMPLING = [(0.0, None), (0.1, 0.9), (0.7, None)]


@pytest.mark.parametrize("temperature,top_p", SAMPLING)
@pytest.mark.parametrize("alg", ALGS)
@pytest.mark.parametrize("n_prompt,max_new,steps", SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dream_matches_the_official_sampler(n_prompt, max_new, steps, alg, temperature, top_p,
                                            dtype):  # fmt: skip
    official, official_calls, result, harness_calls = run_both(
        n_prompt, max_new, steps, alg=alg, temperature=temperature, top_p=top_p, dtype=dtype,
        seed=n_prompt * 10 + steps,
    )  # fmt: skip
    assert result.tokens.tolist() == official
    assert result.counters.nfe_total == official_calls == harness_calls == steps


def test_more_steps_than_tokens_has_empty_steps_that_still_count():
    _, official_calls, result, _ = run_both(
        4, 16, 40, alg="entropy", temperature=0.1, top_p=0.9, dtype=torch.float32, seed=3
    )
    empty = [step for step in result.steps if not step.chosen]
    assert len(empty) > 0
    assert result.counters.nfe_total == official_calls == 40


def test_an_explicit_generator_matches_the_same_seed_on_the_global_one():
    # On CPU a fresh Generator seeded with s yields the same stream as torch.manual_seed(s).
    a = run_both(10, 32, 32, alg="entropy", temperature=0.7, dtype=torch.float32, seed=5)
    b = run_both(10, 32, 32, alg="entropy", temperature=0.7, dtype=torch.float32, seed=5,
                 rng=torch.Generator().manual_seed(5))  # fmt: skip
    assert a[2].tokens.tolist() == b[2].tokens.tolist() == a[0]


def test_dream_seed_reproducible():
    first = run_both(10, 32, 32, alg="entropy", temperature=0.7, dtype=torch.float32, seed=11)
    again = run_both(10, 32, 32, alg="entropy", temperature=0.7, dtype=torch.float32, seed=11)
    assert first[2].tokens.tolist() == again[2].tokens.tolist()


def test_the_view_scores_by_alg_and_conf_is_the_token_probability():
    _, _, result, _ = run_both(
        10, 32, 32, alg="entropy", temperature=0.0, dtype=torch.float32, seed=2
    )
    step = result.steps[0]
    assert all(0.0 < c <= 1.0 for c in step.conf)


def test_unsupported_algs_are_refused():
    model = StubDreamModel()
    for alg in ("origin", "nope"):
        with pytest.raises((NotImplementedError, ValueError)):
            DreamAdapter(model, mask_id=MASK, stop_ids=(EOS,), alg=alg)


def test_spec_has_the_logit_shift():
    adapter = DreamAdapter(StubDreamModel(), mask_id=MASK, stop_ids=(EOS, EOT))
    assert adapter.spec.logit_shift is True
    assert adapter.spec.name == "dream-7b-instruct"
    assert adapter.spec.stop_ids == (EOS, EOT)


@pytest.mark.parametrize("temperature,top_p", [(0.0, None), (0.1, 0.9)])
@pytest.mark.parametrize("alg", ALGS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_dream_matches_with_the_official_implicit_top_k(alg, temperature, top_p, dtype):
    # top_k=50 is what diffusion_generate applies when called without a generation_config
    official, official_calls, result, _ = run_both(
        10, 32, 32, alg=alg, temperature=temperature, top_p=top_p, top_k=50, dtype=dtype, seed=4
    )
    assert result.tokens.tolist() == official
    assert result.counters.nfe_total == official_calls == 32


def test_the_adapter_defaults_to_the_official_implicit_top_k():
    assert DreamAdapter(StubDreamModel(), mask_id=MASK, stop_ids=(EOS,)).top_k == 50


def test_a_generator_on_the_wrong_device_raises_instead_of_going_greedy():
    class BadGenerator:
        device = torch.device("meta")

    with pytest.raises(Exception):  # noqa: B017 - any error, as long as it is not swallowed
        run_both(10, 32, 32, alg="entropy", temperature=0.7, dtype=torch.float32, seed=5,
                 rng=BadGenerator())  # fmt: skip


def test_threshold_refuses_a_model_specific_score():
    from dllm_planners.decoding.planners.planner import build_planner as bp

    model = StubDreamModel(mask_id=MASK, stop_id=EOS, extra_stop_ids=(EOT,))
    adapter = DreamAdapter(model, mask_id=MASK, stop_ids=(EOS, EOT), alg="entropy")
    stop = StopPolicy(stop_ids=adapter.spec.stop_ids, mask_id=MASK, early_exit=False)
    with pytest.raises(ValueError, match="threshold compares token probabilities"):
        decode(adapter, bp("threshold", tau=0.5), SingleWindow(), stop, raw_prompt(10), 32)


def test_the_trace_ranks_chosen_tokens_by_the_score():
    _, _, result, _ = run_both(10, 32, 32, alg="entropy", temperature=0.0, dtype=torch.float32,
                               seed=2)  # fmt: skip
    nonempty = [step for step in result.steps if step.chosen]
    assert all(step.score is not None for step in result.steps)
    assert all(sorted(step.chosen_rank) == list(range(len(step.chosen))) for step in nonempty)
