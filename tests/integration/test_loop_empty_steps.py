"""Empty decode steps, `DecodeState.rng` and `StepView.score` (contracts needed by Dream).

Dream's official sampler runs exactly `steps` forwards and some reveal nothing; the loop must
count those forwards so that NFE equals the official count
[vault/10-research/investigations/2026-10-24-large-model-adapters.md]."""

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import pytest
import torch

from dllm_planners.decoding.loop import decode
from dllm_planners.decoding.planners.count import TopK
from dllm_planners.decoding.planners.grouping import CoReveal
from dllm_planners.decoding.planners.planner import Planner
from dllm_planners.decoding.stop import StopPolicy
from dllm_planners.decoding.types import (
    Choice,
    Counters,
    DecodeState,
    ForwardCost,
    StepView,
    Units,
)
from dllm_planners.decoding.windows import SingleWindow
from dllm_planners.models.fake import FakeAdapter, FakeTokenizer
from dllm_planners.trace.io import read_steps
from dllm_planners.trace.schema import StepRow
from tests.support.helpers import make_prompt
from tests.support.traces import make_fake_run

N_PROMPT = 5


@dataclass(frozen=True)
class PatternCount:
    """Reveal `pattern[j]` units at decode forward j (test-only)."""

    pattern: tuple[int, ...]
    name: ClassVar[str] = "pattern"
    allows_empty_steps: ClassVar[bool] = True

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        k = self.pattern[state.counters.nfe_decode]
        order = torch.sort(units.score, descending=True, stable=True).indices.tolist()[:k]
        return Choice(unit_ids=tuple(order), why=("pattern",) * len(order))

    def params(self) -> dict[str, Any]:
        return {"pattern": list(self.pattern)}


@dataclass(frozen=True)
class NoFlagEmpty:
    name: ClassVar[str] = "no-flag-empty"

    def choose(self, units, view, state):
        return Choice(unit_ids=(), why=())

    def params(self):
        return {}


PATTERN = (0, 1, 0, 2, 0, 0, 3, 2)  # 8 forwards, 8 tokens


def run_pattern(**decode_kwargs):
    fake = FakeAdapter(seed=1)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id, early_exit=False)
    planner = Planner(grouping=CoReveal(), count=PatternCount(PATTERN))
    result = decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), 8, **decode_kwargs)
    return fake, result


def make_view(conf, score=None):
    n = len(conf)
    return StepView(
        pos=torch.arange(10, 10 + n),
        tok=torch.arange(n) + 100,
        conf=torch.tensor(conf),
        entropy=torch.zeros(n),
        top_ids=torch.zeros(n, 5, dtype=torch.long),
        top_p=torch.zeros(n, 5),
        cost=ForwardCost(8, 8, n),
        score=None if score is None else torch.tensor(score),
    )


def make_state():
    return DecodeState(
        tokens=torch.zeros(30, dtype=torch.long), prompt_len=10, cache=None, counters=Counters()
    )


def test_the_loop_counts_empty_steps():
    fake, result = run_pattern()
    assert result.counters.nfe_total == fake.calls["decode"] == len(PATTERN)
    assert [len(step.chosen) for step in result.steps] == list(PATTERN)
    assert fake.spec.mask_id not in result.tokens.tolist()


def test_empty_rows_carry_no_group_and_keep_the_canvas():
    _, result = run_pattern()
    empty = [step for step in result.steps if not step.chosen]
    assert len(empty) == PATTERN.count(0)
    assert all(step.group is None and step.tok == () and step.why == () for step in empty)
    assert all(step.cand for step in empty)  # the candidates were still scored
    groups = [step.group for step in result.steps if step.chosen]
    assert groups == list(range(len(groups)))


def test_the_planner_rejects_empty_from_a_rule_without_the_flag():
    planner = Planner(grouping=CoReveal(), count=NoFlagEmpty())
    with pytest.raises(ValueError, match="returned no unit"):
        planner.select(make_view([0.5, 0.4]), make_state())


def test_the_planner_allows_empty_with_the_flag():
    planner = Planner(grouping=CoReveal(), count=PatternCount((0,)))
    sel = planner.select(make_view([0.5, 0.4]), make_state())
    assert sel.positions == () and sel.why == () and sel.units == ()


def test_existing_rules_do_not_allow_empty_steps():
    assert not getattr(TopK, "allows_empty_steps", False)


def test_coreveal_ranks_by_score_when_present():
    view = make_view([0.9, 0.1, 0.5], score=[-3.0, -0.1, -2.0])
    units = CoReveal().units(view, make_state())
    assert units.score.tolist() == pytest.approx([-3.0, -0.1, -2.0])
    assert CoReveal().units(make_view([0.9, 0.1]), make_state()).score.tolist() == pytest.approx(
        [0.9, 0.1]
    )


def test_decode_stores_the_rng_in_the_state():
    seen = []

    class RecordingAdapter(FakeAdapter):
        def forward_window(self, state, window):
            seen.append(state.rng)
            return super().forward_window(state, window)

    fake = RecordingAdapter(seed=1)
    stop = StopPolicy(stop_ids=fake.spec.stop_ids, mask_id=fake.spec.mask_id, early_exit=False)
    rng = torch.Generator().manual_seed(7)
    planner = Planner(grouping=CoReveal(), count=TopK(4))
    decode(fake, planner, SingleWindow(), stop, make_prompt(N_PROMPT), 8, rng=rng)
    assert seen and all(r is rng for r in seen)


def test_the_rng_defaults_to_none():
    assert make_state().rng is None
    assert replace(make_state(), rng=None).rng is None


def test_trace_roundtrip_with_empty_steps(tmp_path):
    planner = Planner(grouping=CoReveal(), count=PatternCount((0, 2, 0, 0, 3, 1, 2)))
    run_dir = make_fake_run(
        tmp_path, "empty-steps", prompt_len=4, max_new_tokens=8, planner=planner,
        blocks=False, stop=False, tokenizer=FakeTokenizer(),
    )  # fmt: skip
    rows = [StepRow.model_validate(row) for row in read_steps(run_dir / "samples" / "s0")]
    assert [len(row.chosen) for row in rows if row.role == "decode"] == [0, 2, 0, 0, 3, 1, 2]
