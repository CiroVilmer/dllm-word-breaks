"""Planner contract: unit conflicts, requested / shortfall, per-sample seed, old trace rows."""

import pytest
import torch

from dllm_planners.decoding.batch_loop import decode_batch
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.count import (
    DreamScheduledTopK,
    ScheduledTopK,
    Threshold,
    TopK,
)
from dllm_planners.decoding.planners.planner import Planner, build_planner
from dllm_planners.decoding.records import StepRecord
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Units
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.fake import FakeAdapter
from dllm_planners.models.fast_dllm_v2_batch import FastDLLMv2BatchAdapter
from dllm_planners.trace.manifest import SCHEMA_VERSION
from dllm_planners.trace.schema import StepRow
from tests.support.helpers import make_prompt
from tests.support.stub_v2_batch import StubV2BatchModel
from tests.unit.test_planners import make_state, make_view


def units_of(scores, conflicts=()):
    n = len(scores)
    return Units(
        members=tuple((i,) for i in range(n)),
        score=torch.tensor(scores),
        conflicts=tuple(conflicts),
    )


def old_topk(score, k):
    """TopK.choose before conflicts existed."""
    return tuple(torch.sort(score, descending=True, stable=True).indices.tolist()[:k])


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("k", [1, 2, 5, 9, 12])
def test_topk_without_conflicts_unchanged(seed, k):
    gen = torch.Generator().manual_seed(seed)
    random_scores = torch.rand(9, generator=gen)
    # half precision makes equal confidences common: these are the tied cases
    tied = (torch.rand(9, generator=gen) * 4).floor().to(torch.float16) / 4
    for score in (random_scores, tied, torch.full((9,), 0.5)):
        units = Units(members=tuple((i,) for i in range(9)), score=score)
        choice = TopK(k).choose(units, make_view([0.5] * 9), make_state())
        assert choice.unit_ids == old_topk(score, k)


def test_topk_skips_conflicting_units():
    units = units_of([0.9, 0.8, 0.7, 0.6], [(0, 1)])
    choice = TopK(2).choose(units, make_view([0.9, 0.8, 0.7, 0.6]), make_state())
    assert choice.unit_ids == (0, 2)
    assert choice.requested == 2


def test_topk_conflict_ties_keep_the_lowest_index_first():
    units = units_of([0.5, 0.5, 0.5], [(0, 1)])
    choice = TopK(2).choose(units, make_view([0.5] * 3), make_state())
    assert choice.unit_ids == (0, 2)


def test_topk_requested_is_min_k_n():
    choice = TopK(4).choose(units_of([0.9, 0.8, 0.7]), make_view([0.9, 0.8, 0.7]), make_state())
    assert choice.requested == 3
    assert len(choice.unit_ids) == 3


class ConflictGrouping:
    name = "test-conflicts"

    def __init__(self, conflicts, detail=None):
        self.conflicts = conflicts
        self.detail = detail or {}

    def units(self, view, state):
        n = int(view.pos.numel())
        return Units(
            members=tuple((i,) for i in range(n)),
            score=view.conf,
            conflicts=self.conflicts,
            detail=self.detail,
        )


def test_selection_shortfall():
    view = make_view([0.9, 0.8, 0.7, 0.6])
    # k = 2, unit 1 conflicts with unit 0 and unit 2 takes its place: nothing is short
    sel = Planner(ConflictGrouping(((0, 1),)), TopK(2)).select(view, make_state())
    assert (sel.requested, sel.shortfall) == (2, 0)
    # every other unit conflicts with the best one: one of the two requested is lost
    sel = Planner(ConflictGrouping(((0, 1), (0, 2), (0, 3))), TopK(2)).select(view, make_state())
    assert sel.positions == (10,)
    assert (sel.requested, sel.shortfall) == (2, 1)


def test_selection_requested_none_for_rules_without_k():
    sel = Planner(ConflictGrouping(()), Threshold(0.5)).select(make_view([0.9, 0.2]), make_state())
    assert sel.requested is None and sel.shortfall is None


def test_selection_merges_units_detail():
    planner = Planner(ConflictGrouping((), {"placebo_merges": 3}), TopK(1))
    sel = planner.select(make_view([0.9, 0.2]), make_state())
    assert sel.detail["placebo_merges"] == 3
    assert sel.detail["count"]["rule"] == "top-k"


@pytest.mark.parametrize(
    "rule",
    [Threshold(0.5), ScheduledTopK(4, 4), DreamScheduledTopK(4, 4)],
    ids=["threshold", "top-k-schedule", "top-k-schedule-dream"],
)
def test_other_count_rules_refuse_conflicts(rule):
    view = make_view([0.9, 0.8, 0.7, 0.6])
    with pytest.raises(ValueError, match="conflicts"):
        rule.choose(units_of([0.9, 0.8, 0.7, 0.6], [(0, 1)]), view, make_state())


def old_step_row(**extra):
    row = {
        "schema_version": SCHEMA_VERSION,
        "fwd": 0,
        "role": "decode",
        "block": 0,
        "win": [0, 4],
        "n_masked_total": 4,
        "n_masked_win": 4,
        "cand": [0],
        "conf": [0.5],
        "entropy": [0.1],
        "top_ids": [[1]],
        "top_p": [[0.5]],
        "chosen": [0],
        "tok": [1],
        "why": ["topk"],
        "chosen_conf": [0.5],
        "chosen_rank": [0],
        "group": 0,
        "units": [[0]],
        "cost": {"q_tokens": 1},
    }
    return {**row, **extra}


def test_steprow_old_rows_validate():
    row = StepRow.model_validate(old_step_row())
    assert row.requested is None and row.shortfall is None
    row = StepRow.model_validate(old_step_row(requested=2, shortfall=1))
    assert (row.requested, row.shortfall) == (2, 1)


def test_decode_records_requested_and_shortfall():
    fake = FakeAdapter(seed=0)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    result = decode(fake, build_planner("top-k", k=3), SingleWindow(), stop, make_prompt(5), 16)
    assert result.steps
    for step in result.steps:
        assert step.requested == min(3, len(step.cand))
        assert step.shortfall == 0
    result = decode(
        FakeAdapter(seed=0),
        build_planner("threshold", tau=0.5),
        SingleWindow(),
        stop,
        make_prompt(5),
        16,
    )
    assert all(s.requested is None and s.shortfall is None for s in result.steps)


def test_step_record_new_fields_default_to_none():
    assert StepRecord.__dataclass_fields__["requested"].default is None
    assert StepRecord.__dataclass_fields__["shortfall"].default is None


class SeedSpy:
    """Wraps a planner and records the DecodeState.seed of every call."""

    def __init__(self, inner):
        self.inner = inner
        self.seen = []

    def select(self, view, state):
        self.seen.append(state.seed)
        return self.inner.select(view, state)


def test_decode_passes_the_seed():
    fake = FakeAdapter(seed=0)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    spy = SeedSpy(build_planner("top-k", k=4))
    decode(fake, spy, SingleWindow(), stop, make_prompt(5), 8, seed=123)
    assert spy.seen and set(spy.seen) == {123}
    spy = SeedSpy(build_planner("top-k", k=4))
    decode(FakeAdapter(seed=0), spy, SingleWindow(), stop, make_prompt(5), 8)
    assert set(spy.seen) == {None}


class RowSpy:
    """Records (prompt_len, seed) per call; a row is identified by its prompt length."""

    def __init__(self, inner):
        self.inner = inner
        self.seen = set()

    def select(self, view, state):
        self.seen.add((state.prompt_len, state.seed))
        return self.inner.select(view, state)


def make_batch_adapter(stop_rate):
    model = StubV2BatchModel(seed=1, stop_rate=stop_rate)
    return FastDLLMv2BatchAdapter(model, mask_id=63, stop_id=62, pad_id=61, block_cache=False)


@pytest.mark.parametrize("finished_rows", ["keep", "drop"])
def test_decode_batch_passes_row_seeds(finished_rows):
    lens = [5, 40, 70]
    seeds = [11, 22, 33]
    gen = torch.Generator().manual_seed(0)
    prompts = [torch.randint(0, 50, (n,), generator=gen) for n in lens]
    spy = RowSpy(build_planner("top-k", k=3))
    decode_batch(
        make_batch_adapter(0.02),
        prompts,
        96,
        selection="planner",
        planner=spy,
        finished_rows=finished_rows,
        seeds=seeds,
    )
    assert spy.seen == set(zip(lens, seeds, strict=True))


def test_decode_batch_rejects_wrong_seed_count():
    with pytest.raises(ValueError, match="seeds"):
        decode_batch(
            make_batch_adapter(0.0),
            [torch.zeros(5, dtype=torch.long)],
            32,
            selection="planner",
            planner=build_planner("top-k", k=2),
            seeds=[1, 2],
        )
