"""Records produced by the decode loop; `trace/` serialises them."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from dllm_planners.decoding.types import Counters


@dataclass(frozen=True)
class StepRecord:
    """One forward (prefill, decode or commit). Positions are absolute.

    `cand`, `conf`, `entropy`, `top_ids`, `top_p` describe the candidates seen by the planner
    (empty for prefill and commit). `chosen`, `tok`, `why`, `chosen_conf`, `chosen_rank` are
    aligned. `n_masked_total` is measured before the reveals of this step. `chosen_rank` is the
    position of the token's confidence among this step's candidates (0 = most confident;
    forced reveals are 0)."""

    fwd: int
    role: str
    block: int | None
    win: tuple[int, int] | None
    n_masked_total: int
    n_masked_win: int
    cand: tuple[int, ...]
    conf: tuple[float, ...]
    entropy: tuple[float, ...]
    top_ids: tuple[tuple[int, ...], ...]
    top_p: tuple[tuple[float, ...], ...]
    chosen: tuple[int, ...]
    tok: tuple[int, ...]
    why: tuple[str, ...]
    chosen_conf: tuple[float, ...]
    chosen_rank: tuple[int, ...]
    group: int | None
    units: tuple[tuple[int, ...], ...] | None
    cost: dict[str, float | int]
    # the ranking score when it is not `conf` (StepView.score, e.g. Dream's alg confidence);
    # `chosen_rank` then ranks by it
    score: tuple[float, ...] | None = None
    # units the count rule asked for (min(k, candidates) for top-k) and units it could not
    # reveal because of the grouping constraint; None for rules without a k
    requested: int | None = None
    shortfall: int | None = None
    # coincident fake word starts of the shifted-boundary placebo this step
    # (Selection.detail["placebo_merges"]); None for every other grouping rule
    placebo_merges: int | None = None


@dataclass(frozen=True)
class DecodeResult:
    tokens: torch.Tensor  # the whole canvas, masks included if a stop left some
    output_ids: tuple[int, ...]  # prompt plus generated tokens, cut after the first stop
    prompt_len: int
    steps: tuple[StepRecord, ...]
    counters: Counters
    wall_s: float
    stopped_by: str  # "stop_token" or "length"

    @property
    def n_generated(self) -> int:
        return len(self.output_ids) - self.prompt_len
