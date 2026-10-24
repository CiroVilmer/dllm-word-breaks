import dataclasses
import json

import pytest
import torch

from dllm_planners.decoding import loop
from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.planner import build_planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import Selection
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.fake import FakeAdapter
from tests.support.helpers import make_prompt, reconstruct_canvas

N_PROMPT = 5
MAX_NEW = 16


def run_full(planner, *, seed=0):
    fake = FakeAdapter(seed=seed)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id)
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)
    return fake, result


@pytest.mark.parametrize(
    "planner",
    [build_planner("top-k", k=3), build_planner("threshold", tau=0.5)],
    ids=["top-k", "threshold"],
)
def test_loop_nfe_equals_the_adapters_own_count(planner):
    fake, result = run_full(planner)
    assert result.counters.nfe_total == fake.n_forwards
    assert result.counters.nfe_decode == fake.calls["decode"]
    assert result.counters.nfe_by_role == {"decode": fake.calls["decode"]}
    assert result.steps[-1].cost["nfe_total"] == result.counters.nfe_total


def test_topk_nfe_follows_the_schedule():
    fake3, _ = run_full(build_planner("top-k", k=3))
    fake1, _ = run_full(build_planner("top-k", k=1))
    assert fake3.calls["decode"] == 6  # ceil(16 / 3)
    assert fake1.calls["decode"] == MAX_NEW


def test_tokens_processed_counts_every_forward():
    _, result = run_full(build_planner("top-k", k=3))
    seq_len = N_PROMPT + MAX_NEW  # SingleWindow feeds the whole sequence every step
    assert result.counters.tokens_processed == seq_len * result.counters.nfe_total


def test_every_generated_position_is_revealed_exactly_once():
    fake, result = run_full(build_planner("threshold", tau=0.5))
    mask = fake.spec.mask_id
    canvas = reconstruct_canvas(result, mask)  # asserts no position is revealed twice
    assert torch.equal(canvas, result.tokens)
    assert (result.tokens[N_PROMPT:] != mask).all()
    assert torch.equal(result.tokens[:N_PROMPT], make_prompt(N_PROMPT))
    revealed = sorted(p for step in result.steps for p in step.chosen)
    assert revealed == list(range(N_PROMPT, N_PROMPT + MAX_NEW))
    assert result.n_generated == MAX_NEW
    assert result.stopped_by == "length"


def test_k1_identity_topk_and_threshold_above_one_give_the_same_sequence():
    _, a = run_full(build_planner("top-k", k=1))
    _, b = run_full(build_planner("threshold", tau=2.0))
    assert torch.equal(a.tokens, b.tokens)
    assert [s.chosen for s in a.steps] == [s.chosen for s in b.steps]


def test_each_step_reveals_something_from_its_candidates():
    _, result = run_full(build_planner("threshold", tau=0.5))
    for step in result.steps:
        assert step.chosen
        assert set(step.chosen) <= set(step.cand)
        assert len(step.tok) == len(step.chosen) == len(step.why) == len(step.chosen_conf)
        assert sorted(step.chosen_rank) == sorted(set(step.chosen_rank))
        assert step.group is not None


def test_steps_serialise_to_strict_json():
    _, result = run_full(build_planner("top-k", k=2))
    for step in result.steps:
        json.dumps(dataclasses.asdict(step), allow_nan=False)


def test_wall_time_covers_forward_time():
    _, result = run_full(build_planner("top-k", k=4))
    assert result.wall_s >= result.counters.t_forward_s >= 0.0


class OutOfWindowPlanner:
    name = "bad"

    def select(self, view, state):
        return Selection(positions=(0,), why=("x",), units=((0,),), detail={})

    def describe(self):
        return {}


def test_loop_rejects_a_selection_outside_the_candidates():
    fake = FakeAdapter()
    stop = StopPolicy(stop_ids=(), mask_id=fake.spec.mask_id)
    with pytest.raises(ValueError, match="outside the candidates"):
        decode(fake, OutOfWindowPlanner(), SingleWindow(), stop, make_prompt(N_PROMPT), MAX_NEW)


class ScriptedPlanner:
    """Returns a fixed selection; aborts after a few calls so a missing guard cannot hang."""

    name = "scripted"
    MAX_CALLS = 3

    def __init__(self, positions):
        self._positions = tuple(positions)
        self._calls = 0

    def select(self, view, state):
        self._calls += 1
        if self._calls > self.MAX_CALLS:
            raise RuntimeError("loop kept calling the planner after a degenerate selection")
        return Selection(
            positions=self._positions,
            why=("x",) * len(self._positions),
            units=tuple((p,) for p in self._positions),
            detail={},
        )

    def describe(self):
        return {}


def test_loop_stops_a_planner_that_keeps_selecting_nothing(monkeypatch):
    # Empty steps are allowed (Dream's schedule has them), so the loop caps how many come in a row
    # instead of spinning forever; `Planner` already refuses empty choices from ordinary rules.
    monkeypatch.setattr(loop, "MAX_EMPTY_STREAK", 2)
    monkeypatch.setattr(ScriptedPlanner, "MAX_CALLS", 5)
    fake = FakeAdapter()
    stop = StopPolicy(stop_ids=(), mask_id=fake.spec.mask_id)
    with pytest.raises(ValueError, match="empty selections in a row"):
        decode(fake, ScriptedPlanner(()), SingleWindow(), stop, make_prompt(N_PROMPT), 4)


def test_loop_rejects_duplicate_positions_in_a_selection():
    fake = FakeAdapter()
    stop = StopPolicy(stop_ids=(), mask_id=fake.spec.mask_id)
    first = N_PROMPT
    with pytest.raises(ValueError, match="duplicate"):
        decode(
            fake, ScriptedPlanner((first, first)), SingleWindow(), stop, make_prompt(N_PROMPT), 4
        )
