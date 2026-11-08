"""Planner = grouping rule followed by count rule. Pure: no adapter calls, no state mutation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dllm_planners.decoding.planners.count import (
    DreamScheduledTopK,
    ScheduledTopK,
    Threshold,
    ThresholdPrefix,
    TopK,
)
from dllm_planners.decoding.planners.grouping import (
    CoReveal,
    NoAdjacentPair,
    OnePerWord,
    RandomPaced,
    ShiftedBoundary,
)
from dllm_planners.decoding.protocols import CountRule, GroupingRule
from dllm_planners.decoding.types import DecodeState, Selection, StepView

_COUNT_ALIASES = {"topk": "top-k"}


@dataclass(frozen=True)
class Planner:
    grouping: GroupingRule
    count: CountRule

    @property
    def name(self) -> str:
        return f"{self.count.name} x {self.grouping.name}"

    def describe(self) -> dict[str, Any]:
        # grouping params are optional (co-reveal has none; its dict must not change: cell ids)
        params = getattr(self.grouping, "params", None)
        return {
            "name": self.name,
            "count": {"rule": self.count.name, "params": self.count.params()},
            "grouping": {"rule": self.grouping.name, "params": {} if params is None else params()},
        }

    def select(self, view: StepView, state: DecodeState) -> Selection:
        if view.pos.numel() == 0:
            raise ValueError("planner called with no candidates")
        units = self.grouping.units(view, state)
        choice = self.count.choose(units, view, state)
        # A rule may skip a forward only if it says so (Dream's schedule has steps that reveal
        # nothing); otherwise an empty choice is a bug that would never end the loop.
        allows_empty = bool(getattr(self.count, "allows_empty_steps", False))
        if not choice.unit_ids and not allows_empty:
            raise ValueError(f"count rule {self.count.name!r} returned no unit")
        pos = view.pos.tolist()
        rows = sorted(
            (pos[i], why)
            for unit_id, why in zip(choice.unit_ids, choice.why, strict=True)
            for i in units.members[unit_id]
        )
        chosen_units = tuple(
            tuple(pos[i] for i in units.members[unit_id]) for unit_id in choice.unit_ids
        )
        requested = choice.requested
        return Selection(
            positions=tuple(p for p, _ in rows),
            why=tuple(w for _, w in rows),
            units=chosen_units,
            detail={**self.describe(), **units.detail},
            allows_empty=allows_empty,
            requested=requested,
            shortfall=None if requested is None else requested - len(choice.unit_ids),
        )


def build_planner(
    count: str,
    grouping: str = "co-reveal",
    *,
    tau: float | None = None,
    k: int | None = None,
    steps: int | None = None,
    n_masked: int | None = None,
    block_size: int | None = None,
) -> Planner | RandomPaced:
    """Build a planner from names (ADR-0001 and ADR-0014 names; `topk` is accepted as an alias).
    The E3b arms need `top-k` (only it honours unit conflicts); `random-paced` is planner-level."""
    count = _COUNT_ALIASES.get(count, count)
    group_rule = _grouping_rule(grouping, count)
    if grouping == "random-paced":
        if k is None:
            raise ValueError("random-paced needs k")
        return RandomPaced(k)
    if count == "top-k":
        if k is None:
            raise ValueError("count rule 'top-k' needs k")
        rule: CountRule = TopK(k)
    elif count == "top-k-schedule":
        if steps is None or n_masked is None:
            raise ValueError("count rule 'top-k-schedule' needs steps and n_masked")
        rule = ScheduledTopK(steps, n_masked, block_size)
    elif count == "top-k-schedule-dream":
        if steps is None or n_masked is None:
            raise ValueError("count rule 'top-k-schedule-dream' needs steps and n_masked")
        rule = DreamScheduledTopK(steps, n_masked)
    elif count == "threshold":
        if tau is None:
            raise ValueError("count rule 'threshold' needs tau")
        rule = Threshold(tau)
    elif count == "threshold-prefix":
        if tau is None:
            raise ValueError("count rule 'threshold-prefix' needs tau")
        rule = ThresholdPrefix(tau)
    else:
        raise ValueError(
            f"unknown count rule {count!r}; known: top-k, top-k-schedule, "
            "top-k-schedule-dream, threshold, threshold-prefix"
        )
    return Planner(grouping=group_rule, count=rule)


_ARMS: dict[str, type[GroupingRule] | None] = {
    "one-per-word": OnePerWord,
    "no-adjacent-pair": NoAdjacentPair,
    "shifted-boundary": ShiftedBoundary,
    "random-paced": None,  # planner-level: build_planner returns RandomPaced
}


def _grouping_rule(grouping: str, count: str) -> GroupingRule:
    """The grouping rule for `grouping` (co-reveal when it is planner-level)."""
    if grouping == "co-reveal":
        return CoReveal()
    if grouping not in _ARMS:
        raise ValueError(
            f"unknown grouping rule {grouping!r}; known: co-reveal, " + ", ".join(_ARMS)
        )
    if count != "top-k":
        raise ValueError(f"grouping rule {grouping!r} needs count rule 'top-k', got {count!r}")
    cls = _ARMS[grouping]
    return CoReveal() if cls is None else cls()
