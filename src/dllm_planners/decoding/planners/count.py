"""Count rules: how many units to reveal in this step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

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
