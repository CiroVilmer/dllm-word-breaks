"""Parity-only planner with Nemotron-Labs-Diffusion's native threshold rule (not an experiment
planner: no spec, profile or bench cell builds it). Used by the parity oracle tests
(`tests/oracle/test_nemotron_tiny_parity.py`, via the re-export in
`tests/support/native_threshold.py`), the GPU parity test and `scripts/nemotron_smoke.py`.

`_get_transfer_index` with a threshold keeps the top-1 candidate always and every other candidate
whose confidence is `>= threshold` [sourced: modeling_nemotron_labs_diffusion.py of
nvidia/Nemotron-Labs-Diffusion-3B at revision 0d51902d, L852-860: `topk` over all masked
positions, then position k >= 1 is dropped when `confidence < threshold`]. Our experiment planners
keep their own rules (`Threshold` is `> tau`); this one exists only so the loop can be compared
token by token with the official `generate`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from dllm_planners.decoding.planners.grouping import CoReveal
from dllm_planners.decoding.planners.planner import Planner
from dllm_planners.decoding.types import Choice, DecodeState, StepView, Units


@dataclass(frozen=True)
class NativeThresholdCount:
    tau: float
    name: ClassVar[str] = "native-threshold"

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        score = units.score
        keep = score >= self.tau  # in the softmax dtype, like the official comparison
        best = int(torch.argmax(score))  # first maximal index
        picked = keep.clone()
        picked[best] = True
        ids = tuple(torch.nonzero(picked).flatten().tolist())
        why = tuple("ge_tau" if bool(keep[i]) else "forced_top1" for i in ids)
        return Choice(unit_ids=ids, why=why)

    def params(self) -> dict[str, Any]:
        return {"tau": self.tau}


def NativeThreshold(tau: float) -> Planner:  # noqa: N802 (reads like a class at call sites)
    """`conf >= tau` over all candidates of the block, top-1 always kept, co-reveal."""
    return Planner(CoReveal(), NativeThresholdCount(tau))
