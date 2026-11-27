"""The passive step observer (`on_step`) of `decode()` and `decode_batch()`.

Engineering project, live streaming (spec phase 1 "Streaming"): the observer sees every step
record in the order the trace stores it, and it can never change the decode, even when it
raises."""

from dataclasses import replace

import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.windows import AbsoluteAlignedBlocks
from dllm_planners.models.fake import FakeAdapter
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from tests.support.helpers import make_prompt
from tests.support.stub_v2_batch import StubV2BatchModel

MASK, STOP, PAD = 63, 62, 61


def untimed(steps):
    """Step records without their measured times (`t_*_ms` differ between two runs)."""
    return [
        replace(r, cost={k: v for k, v in r.cost.items() if not k.startswith("t_")}) for r in steps
    ]


def run_loop(on_step=None):
    fake = FakeAdapter(blocks=True)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    kwargs = {} if on_step is None else {"on_step": on_step}
    return decode(
        fake,
        build_planner("top-k", k=3),
        AbsoluteAlignedBlocks(),
        stop,
        make_prompt(40),
        64,
        **kwargs,
    )


def run_batch(on_step=None):
    gen = torch.Generator().manual_seed(0)
    prompts = [torch.randint(0, 50, (n,), generator=gen) for n in (5, 40, 70)]
    model = StubV2BatchModel(seed=1, stop_rate=0.05)
    adapter = FastDLLMv2BatchAdapter(
        model, mask_id=MASK, stop_id=STOP, pad_id=PAD, block_cache=True
    )
    kwargs = {} if on_step is None else {"on_step": on_step}
    return decode_batch(
        adapter,
        prompts,
        96,
        selection="planner",
        planner=build_planner("threshold-prefix", tau=0.9),
        **kwargs,
    )


def test_loop_observer_sees_every_step_in_order():
    seen = []
    result = run_loop(seen.append)
    assert seen and tuple(seen) == result.steps


def test_loop_observer_does_not_change_the_decode():
    plain, observed = run_loop(), run_loop(lambda _step: None)
    assert observed.output_ids == plain.output_ids
    assert untimed(observed.steps) == untimed(plain.steps)
    assert observed.counters.nfe_by_role == plain.counters.nfe_by_role
    assert observed.counters.tokens_processed == plain.counters.tokens_processed


def test_loop_observer_that_raises_is_switched_off_and_the_decode_finishes(caplog):
    calls = []

    def broken(step):
        calls.append(step)
        raise RuntimeError("observer bug")

    plain, observed = run_loop(), run_loop(broken)
    assert len(calls) == 1  # switched off after its first failure
    assert observed.output_ids == plain.output_ids
    assert untimed(observed.steps) == untimed(plain.steps)
    assert "observer bug" in caplog.text


def test_batch_observer_sees_each_rows_steps_in_order():
    seen: dict[int, list] = {}
    result = run_batch(lambda row, step: seen.setdefault(row, []).append(step))
    assert sorted(seen) == [0, 1, 2]
    for row, rec in enumerate(result.rows):
        assert tuple(seen[row]) == rec.steps


def test_batch_observer_does_not_change_the_decode():
    plain, observed = run_batch(), run_batch(lambda _row, _step: None)
    for a, b in zip(plain.rows, observed.rows, strict=True):
        assert a.output_ids == b.output_ids and untimed(a.steps) == untimed(b.steps)


def test_batch_observer_that_raises_does_not_change_the_decode():
    def broken(_row, _step):
        raise RuntimeError("observer bug")

    plain, observed = run_batch(), run_batch(broken)
    for a, b in zip(plain.rows, observed.rows, strict=True):
        assert a.output_ids == b.output_ids and untimed(a.steps) == untimed(b.steps)
