"""Count rules: how many units to reveal in this step."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from dllm_planners.decoding.planners.schedules import dream_transfer_count, linear_transfer_schedule
from dllm_planners.decoding.types import Choice, DecodeState, StepView, Units


def _refuse_conflicts(rule: str, units: Units) -> None:
    if units.conflicts:
        raise ValueError(f"count rule {rule!r} cannot honour unit conflicts; only 'top-k' does")


@dataclass(frozen=True)
class TopK:
    """The k most confident units per step; k counts units, not positions.

    Without `units.conflicts` it takes the first k units of the stable descending score order
    (ties to the lowest unit index). With conflicts (a grouping arm such as `one-per-word`) it
    walks that same order greedily and skips a unit that conflicts with one already chosen, so
    it can return fewer than k units. `Choice.requested` is min(k, n_units): the units asked
    for before the conflicts removed any (`Selection.shortfall` = requested - chosen)."""

    k: int
    name: ClassVar[str] = "top-k"

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        # Stable descending sort: ties keep the lowest unit index first.
        order = torch.sort(units.score, descending=True, stable=True).indices.tolist()
        requested = min(self.k, len(order))
        if not units.conflicts:
            picked = tuple(order[: self.k])
        else:
            # Greedy in that same order: skip a unit that conflicts with one already chosen.
            blocked: dict[int, set[int]] = {}
            for a, b in units.conflicts:
                if not (0 <= a < len(order) and 0 <= b < len(order)):
                    raise ValueError(
                        f"unit conflict {(a, b)} names a unit outside 0..{len(order) - 1}"
                    )
                blocked.setdefault(a, set()).add(b)
                blocked.setdefault(b, set()).add(a)
            chosen: list[int] = []
            for unit_id in order:
                if len(chosen) == self.k:
                    break
                if blocked.get(unit_id, set()).isdisjoint(chosen):
                    chosen.append(unit_id)
            picked = tuple(chosen)
        return Choice(unit_ids=picked, why=("topk",) * len(picked), requested=requested)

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
    block_size: int | None = None
    name: ClassVar[str] = "top-k-schedule"

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.n_masked < 1:
            raise ValueError(f"n_masked must be >= 1, got {self.n_masked}")
        if self.block_size is not None and self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")

    @property
    def n_blocks(self) -> int:
        """Blocks the sampler splits `n_masked` slots into (1 without `block_size`)."""
        if self.block_size is None:
            return 1
        return math.ceil(self.n_masked / self.block_size)

    @property
    def steps_per_block(self) -> int:
        """`steps = ceil(steps / num_blocks)` [sourced: mdlm.py L131 of the dLLM commit]."""
        return math.ceil(self.steps / self.n_blocks)

    @property
    def schedule(self) -> tuple[int, ...]:
        """Reveal counts of the first block (the only block without `block_size`)."""
        return self.block_schedule(0)

    def block_width(self, block_idx: int) -> int:
        if self.block_size is None:
            return self.n_masked
        return min(self.block_size, self.n_masked - block_idx * self.block_size)

    def block_schedule(self, block_idx: int) -> tuple[int, ...]:
        """The schedule restarts at every block: its width and `steps_per_block` only."""
        return linear_transfer_schedule(self.block_width(block_idx), self.steps_per_block)

    def _block_of(self, view: StepView, state: DecodeState) -> int:
        """Block that holds the candidates. Earlier blocks are fully revealed, so the first
        candidate is in the current block. Needs the canvas opened up front, as the policy
        `GenerationBlocks` does."""
        if self.block_size is None:
            return 0
        opened = int(state.tokens.numel()) - state.prompt_len
        if opened != self.n_masked:
            raise ValueError(
                f"the canvas has {opened} generated slots but n_masked={self.n_masked}; with "
                "block_size the whole canvas must be opened up front (GenerationBlocks)"
            )
        return (int(view.pos[0]) - state.prompt_len) // self.block_size

    def k_for(self, n_candidates: int, block_idx: int = 0) -> int:
        remaining = self.block_width(block_idx)
        for k in self.block_schedule(block_idx):
            if remaining == n_candidates:
                return k
            remaining -= k
        raise ValueError(
            f"{n_candidates} candidates is not a step of the schedule for n_masked="
            f"{self.block_width(block_idx)}, steps={self.steps_per_block}; use this rule with "
            "windows of exactly one block of masks and no forced reveals"
        )

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        _refuse_conflicts(self.name, units)
        k = self.k_for(int(view.pos.numel()), self._block_of(view, state))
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
        params: dict[str, Any] = {
            "steps": self.steps,
            "n_masked": self.n_masked,
            "schedule": list(self.schedule),
        }
        if self.block_size is not None:
            params["block_size"] = self.block_size
            params["steps_per_block"] = self.steps_per_block
            params["block_schedules"] = [list(self.block_schedule(b)) for b in range(self.n_blocks)]
        return params


@dataclass(frozen=True)
class DreamScheduledTopK:
    """Top-k whose k follows Dream's official schedule (`dream_transfer_count`): with `steps`
    forwards over one window of `n_masked` masks, forward j reveals
    `int(n_left * (1 - s_j / t_j))` positions, which is 0 for some forwards (the forward still
    counts) and everything left at the last one.

    The step index is the number of decode forwards before this one (`state.counters.nfe_decode`):
    Dream has no prefill or commit forward and decodes one window, so that is the official loop
    index. Ties: the official code calls `torch.topk` on a `[1, L]` vector in the logits dtype with
    `-inf` off the masks [sourced: generation_utils.py L438-L442 @ 05334cb9]; this rule builds the
    same vector."""

    steps: int
    n_masked: int
    eps: float = 1e-3
    name: ClassVar[str] = "top-k-schedule-dream"
    allows_empty_steps: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.n_masked < 1:
            raise ValueError(f"n_masked must be >= 1, got {self.n_masked}")

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        _refuse_conflicts(self.name, units)
        opened = int(state.tokens.numel()) - state.prompt_len
        if opened != self.n_masked:
            raise ValueError(
                f"the canvas has {opened} generated slots but n_masked={self.n_masked}; this rule "
                "needs one window over the whole canvas (SingleWindow)"
            )
        step = state.counters.nfe_decode
        if step >= self.steps:
            raise ValueError(f"forward {step} is past its last step ({self.steps} steps)")
        k = dream_transfer_count(int(view.pos.numel()), step, self.steps, self.eps, view.pos.device)
        if k == 0:
            return Choice(unit_ids=(), why=())
        first_members = torch.tensor([members[0] for members in units.members], dtype=torch.long)
        at = view.pos[first_members.to(view.pos.device)]
        canvas_scores = torch.full(
            (1, int(state.tokens.numel())),
            -torch.inf,
            dtype=units.score.dtype,
            device=units.score.device,
        )
        canvas_scores[0, at] = units.score
        kept = torch.topk(canvas_scores, k).indices[0].tolist()
        unit_at = {pos: unit_id for unit_id, pos in enumerate(at.tolist())}
        return Choice(unit_ids=tuple(unit_at[pos] for pos in kept), why=("topk",) * k)

    def params(self) -> dict[str, Any]:
        return {"steps": self.steps, "n_masked": self.n_masked, "eps": self.eps}


@dataclass(frozen=True)
class Threshold:
    """Units with score strictly above tau, plus the best unit (never an empty step).

    [sourced: modeling.py L810-813] `unmask_idx = (x1_p > threshold)` then the argmax is forced.
    `score > tau` runs directly on the tensor, in its own dtype, exactly like the official code;
    do not convert the scores to Python floats or float32 here."""

    tau: float
    name: ClassVar[str] = "threshold"

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        _refuse_conflicts(self.name, units)
        if view.score is not None:
            raise ValueError(
                "threshold compares token probabilities with tau, but this model ranks by another "
                "score (StepView.score, e.g. Dream's negative entropy); use a top-k rule"
            )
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


@dataclass(frozen=True)
class ThresholdPrefix:
    """PARD's count rule: scan the step's candidates left to right and reveal the leading run
    whose confidence is strictly above tau; if that run is empty, reveal the leftmost candidate
    [sourced: arXiv 2607.24306 §4, definition of U^{AR-C} (unnumbered, after Eq. 2; the prefix
    of the confident positions) and §5.2 (tau 0.9)].

    Differences from `Threshold`: only a prefix is taken (a confident position after a
    less-confident one waits), and the fallback is the leftmost candidate, not the argmax.
    The candidates are the active sub-block's masked positions, ascending by position, so
    positions already revealed are not in the scan and never break the prefix. That the scan
    covers a sub-block rather than the whole window is
    `[hypothesis: from App. D.3 "upper-bounded by 8"]`.

    No official code exists (checked: arXiv abs/HTML, HF papers, gh search; 2026-11-08), so this
    follows the paper text only. `conf > tau` runs on the tensor in its own (softmax) dtype,
    exactly like `Threshold`. It compares probabilities, so a model that ranks by another score
    (`StepView.score`) is refused, and it cannot honour unit conflicts. With every confidence
    at or below tau a step reveals one position, the leftmost (expected, unverified: such a
    step is left-to-right)."""

    tau: float
    name: ClassVar[str] = "threshold-prefix"
    published_name: ClassVar[str] = "PARD"

    def choose(self, units: Units, view: StepView, state: DecodeState) -> Choice:
        _refuse_conflicts(self.name, units)
        if units.members != tuple((i,) for i in range(int(view.pos.numel()))):
            raise ValueError(
                "threshold-prefix needs one unit per candidate in position order (co-reveal)"
            )
        if view.score is not None:
            raise ValueError(
                "threshold-prefix compares token probabilities with tau, but this model ranks by "
                "another score (StepView.score, e.g. Dream's negative entropy); use a top-k rule"
            )
        # Units are the candidates in ascending position (checked above).
        above = (units.score > self.tau).tolist()
        n = 0
        while n < len(above) and above[n]:
            n += 1
        if n == 0:
            return Choice(unit_ids=(0,), why=("forced_leftmost",))
        return Choice(unit_ids=tuple(range(n)), why=("gt_tau",) * n)

    def params(self) -> dict[str, Any]:
        return {"tau": self.tau}
