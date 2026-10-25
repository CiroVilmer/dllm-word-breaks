"""Grouping rules: split the candidates into atomic reveal units."""

from __future__ import annotations

from typing import ClassVar

from dllm_planners.decoding.types import DecodeState, StepView, Units


class CoReveal:
    """One unit per position: nothing looks at words or neighbours (the baseline).

    Matches the native Fast-dLLM v2 rule, which reveals any set of positions that passes the
    count rule [hypothesis: mapping to this name per ADR-0001, provisional]."""

    name: ClassVar[str] = "co-reveal"

    def units(self, view: StepView, state: DecodeState) -> Units:
        n = int(view.pos.numel())
        score = view.conf if view.score is None else view.score
        return Units(members=tuple((i,) for i in range(n)), score=score)
