"""Count rules: how many units to reveal in this step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from dllm_planners.decoding.planners.schedules import linear_transfer_schedule
from dllm_planners.decoding.types import Choice, DecodeState, StepView, Units


@dataclass(frozen=True)
class TopK:
    """The k most confident units per step. With multi-position units k counts units
    (revisit when a grouping rule other than co-reveal exists)."""

    k: int
    name: ClassVar[str] = "top-k"

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        # Stable descending sort: ties keep the lowest unit index first.
        order = torch.sort(units.score, descending=True, stable=True).indices.tolist()
        picked = tuple(order[: self.k])
        return Choice(unit_ids=picked, why=("topk",) * len(picked))

    def params(self) -> dict[str, Any]:
        return {"k": self.k}


@dataclass(frozen=True)
class ScheduledTopK:
    """Top-k whose k follows the dLLM library's MDLMSampler schedule for one block of `n_masked`
    masks and `steps` nominal steps (`linear_transfer_schedule`).

    The rule stays pure: the step is recovered from the number of candidates, because with one
    window opened with exactly `n_masked` masks and no other reveals, the masks left before step i
    are `n_masked - sum(schedule[:i])`, strictly decreasing. A candidate count that is not in
    that table means the rule is used outside that setting and raises instead of guessing.

    Ties: the sampler calls `torch.topk` on a vector with one score per canvas position (-inf
    where nothing can be revealed) and `torch.topk` does not promise which of several equal
    scores it keeps. In half precision equal confidences are common, so this rule builds the same
    vector (each unit's score at its first member's position) and calls `torch.topk` on it, so
    that on the same device and dtype it keeps the same positions [sourced: mdlm.py L215-L227 of
    dLLM commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed]. `TopK` breaks ties to the lowest
    index instead (stable sort, as Fast-dLLM v2); the two can differ on ties."""

    steps: int
    n_masked: int
    name: ClassVar[str] = "top-k-schedule"

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.n_masked < 1:
            raise ValueError(f"n_masked must be >= 1, got {self.n_masked}")

    @property
    def schedule(self) -> tuple[int, ...]:
        return linear_transfer_schedule(self.n_masked, self.steps)

    def k_for(self, n_candidates: int) -> int:
        remaining = self.n_masked
        for k in self.schedule:
            if remaining == n_candidates:
                return k
            remaining -= k
        raise ValueError(
            f"{n_candidates} candidates is not a step of the schedule for n_masked="
            f"{self.n_masked}, steps={self.steps}; use this rule with one window of exactly "
            "n_masked masks and no forced reveals"
        )

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        k = self.k_for(int(view.pos.numel()))
        first_members = torch.tensor([members[0] for members in units.members], dtype=torch.long)
        at = view.pos[first_members.to(view.pos.device)]
        canvas_scores = torch.full(
            (int(state.tokens.numel()),),
            -torch.inf,
            dtype=units.score.dtype,
            device=units.score.device,
        )
        canvas_scores[at] = units.score
        kept = torch.topk(canvas_scores, k=k).indices.tolist()
        unit_at = {pos: unit_id for unit_id, pos in enumerate(at.tolist())}
        return Choice(unit_ids=tuple(unit_at[pos] for pos in kept), why=("topk",) * k)

    def params(self) -> dict[str, Any]:
        return {"steps": self.steps, "n_masked": self.n_masked, "schedule": list(self.schedule)}


@dataclass(frozen=True)
class Threshold:
    """Units with score strictly above tau, plus the best unit (never an empty step).

    [sourced: modeling.py L810-813] `unmask_idx = (x1_p > threshold)` then the argmax is forced.
    `score > tau` runs directly on the tensor, in its own dtype, exactly like the official code;
    do not convert the scores to Python floats or float32 here."""

    tau: float
    name: ClassVar[str] = "threshold"

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        score = units.score
        above = score > self.tau
        best = int(torch.argmax(score))  # first maximal index
        picked = above.clone()
        picked[best] = True
        ids = tuple(torch.nonzero(picked).flatten().tolist())
        why = tuple("gt_tau" if bool(above[i]) else "forced_min" for i in ids)
        return Choice(unit_ids=ids, why=why)

    def params(self) -> dict[str, Any]:
        return {"tau": self.tau}
