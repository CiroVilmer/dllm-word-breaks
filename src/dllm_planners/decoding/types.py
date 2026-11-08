"""Core immutable types of the decoding harness.

Batch size is always 1. Positions are absolute indices into the canvas (the prompt followed by
generated slots); a slot holding `mask_id` is not revealed yet.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch

ROLE_PREFILL = "prefill"
ROLE_DECODE = "decode"
ROLE_COMMIT = "commit"
FORCED_PREFIX = "forced:"
REASON_COMMIT_ARGMAX = "forced:commit_argmax"
REASON_PREFILL_ARGMAX = "forced:prefill_argmax"


def is_forced(reason: str) -> bool:
    """True for reveals the adapter made by itself (see the REASON_* constants)."""
    return reason.startswith(FORCED_PREFIX)


@dataclass(frozen=True)
class ModelSpec:
    """What the loop needs to know about a model. Verified per adapter, never assumed."""

    name: str
    mask_id: int
    stop_ids: tuple[int, ...]
    native_block: int | None  # None for full diffusion
    logit_shift: bool  # True: the logit at i-1 predicts position i (Fast-dLLM v2)


@dataclass(frozen=True)
class Window:
    """Candidate positions [start, end) and the positions [block_start, block_end) fed to the
    model for them. `region_start` is the first position opened together with the block (the
    official code's `prompt_length`); the stop rule only looks from there on
    [sourced: modeling.py L720-724, L760-763]."""

    start: int
    end: int
    block_start: int
    block_end: int
    region_start: int


@dataclass(frozen=True)
class ForwardCost:
    q_tokens: int  # tokens processed by this forward
    n_ctx: int  # context length attended to (cache plus q_tokens)
    n_logit_pos: int  # positions whose logits were computed


@dataclass(frozen=True)
class Counters:
    nfe_by_role: dict[str, int] = field(default_factory=dict)
    tokens_processed: int = 0
    t_forward_s: float = 0.0

    @property
    def nfe_total(self) -> int:
        return sum(self.nfe_by_role.values())

    @property
    def nfe_decode(self) -> int:
        return self.nfe_by_role.get(ROLE_DECODE, 0)

    def record(self, role: str, cost: ForwardCost, wall_s: float) -> Counters:
        by_role = dict(self.nfe_by_role)
        by_role[role] = by_role.get(role, 0) + 1
        return Counters(by_role, self.tokens_processed + cost.q_tokens, self.t_forward_s + wall_s)


@dataclass(frozen=True)
class DecodeState:
    """Decoding state. Frozen does not prevent in-place edits of `tokens`: consumers must not
    mutate it (use `reveal` / `extend`, which return a new state).

    `rng` is the generator a sampling adapter draws from. `None` means the device's global
    generator, which is what the official samplers use (seed it with `torch.manual_seed`); it is
    shared by reference, so drawing from it advances it for every later state."""

    tokens: torch.Tensor  # [L] int64; mask_id where not revealed yet
    prompt_len: int
    cache: Any  # opaque; only the adapter reads or writes it
    counters: Counters
    rng: torch.Generator | None = None
    # per-sample seed for planners that draw random numbers (random-paced); set by decode() and
    # decode_batch(). None when the caller gave none; such planners raise instead of guessing.
    seed: int | None = None

    def masked_in(self, start: int, end: int, mask_id: int) -> list[int]:
        window = self.tokens[start:end]
        return (torch.nonzero(window == mask_id).flatten() + start).tolist()

    def n_masked(self, mask_id: int) -> int:
        return int((self.tokens == mask_id).sum())

    def reveal(
        self, positions: Sequence[int], token_ids: Sequence[int], mask_id: int
    ) -> DecodeState:
        """Return a new state with `token_ids` written at `positions`.

        A position is valid if it is currently masked or is exactly the next free slot (append).
        Revealing `mask_id` is refused: it would never make progress.
        """
        tokens = self.tokens.clone()
        for pos, tok in zip(positions, token_ids, strict=True):
            if tok == mask_id:
                raise ValueError(f"refusing to reveal the mask id ({mask_id}) at position {pos}")
            if pos == tokens.numel():
                tokens = torch.cat([tokens, tokens.new_tensor([tok])])
            elif 0 <= pos < tokens.numel() and tokens[pos].item() == mask_id:
                tokens[pos] = tok
            else:
                raise ValueError(f"position {pos} is neither masked nor the next free slot")
        return replace(self, tokens=tokens)

    def extend(self, n: int, mask_id: int) -> DecodeState:
        pad = torch.full((n,), mask_id, dtype=self.tokens.dtype, device=self.tokens.device)
        return replace(self, tokens=torch.cat([self.tokens, pad]))


@dataclass(frozen=True)
class StepView:
    """What a planner sees after one decode forward. Candidates are masked positions of the
    window, ascending by position. `conf` keeps the softmax dtype (fp16/bf16 for the real model)
    so that `conf > tau` is the same tensor operation as in the official code
    [sourced: modeling.py L810].

    Frozen does not prevent in-place edits of the tensors: consumers must not mutate them."""

    pos: torch.Tensor  # [n] absolute positions
    tok: torch.Tensor  # [n] argmax token per candidate
    conf: torch.Tensor  # [n] probability of `tok`, softmax dtype
    entropy: torch.Tensor  # [n] float32
    top_ids: torch.Tensor  # [n, K]
    top_p: torch.Tensor  # [n, K] float32
    cost: ForwardCost
    # [n] ranking score when the model's official rule is not the token probability (Dream's
    # `alg`: negative entropy, top-1 margin), in the dtype the official code computes it in.
    # None: grouping rules rank by `conf`.
    score: torch.Tensor | None = None
    # [n] int64 word id per candidate (equal ids = same word), -1 = no word. None when the
    # model or caller does not provide word ids; grouping rules that need them raise.
    word: torch.Tensor | None = None
    # [m] int64 absolute positions of the R3 word starts in the active window [start, end)
    # (revealed tokens and candidates), plus the start of the word that holds the window's first
    # position if that word began earlier. None when no builder provides it; the
    # shifted-boundary placebo raises.
    window_word_starts: torch.Tensor | None = None


@dataclass(frozen=True)
class Units:
    """Atomic reveal units produced by a grouping rule. `members` index into StepView.pos;
    `score` has one entry per unit and the same dtype as StepView.conf."""

    members: tuple[tuple[int, ...], ...]
    score: torch.Tensor
    # pairs of unit ids that cannot both be chosen in one step (only top-k honours them)
    conflicts: tuple[tuple[int, int], ...] = ()
    # grouping-rule diagnostics merged into Selection.detail (e.g. how many starts a rule
    # shifted or dropped)
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Choice:
    """Units picked by a count rule; `why` is aligned with `unit_ids`."""

    unit_ids: tuple[int, ...]
    why: tuple[str, ...]
    # units the rule wanted to reveal when it has a k (min(k, n_units)); None for rules without k
    requested: int | None = None


@dataclass(frozen=True)
class Selection:
    # ascending absolute positions; empty only for count rules with `allows_empty_steps`
    positions: tuple[int, ...]
    why: tuple[str, ...]  # aligned with positions
    units: tuple[tuple[int, ...], ...]  # chosen units as absolute positions
    detail: dict[str, Any]  # rule names and parameters, goes to the trace
    # True only when the count rule declares `allows_empty_steps`; the loop rejects any other
    # empty selection at once (it would never end)
    allows_empty: bool = False
    # requested = units the count rule asked for, shortfall = requested - units chosen (what the
    # grouping constraint removed); both None for count rules without a k
    requested: int | None = None
    shortfall: int | None = None


@dataclass(frozen=True)
class Forced:
    """A reveal the adapter makes by itself (not decided by the planner)."""

    pos: int
    token: int
    conf: float
    reason: str


@dataclass(frozen=True)
class Prefill:
    cache: Any
    cost: ForwardCost | None  # None when the model did no forward for the prompt
    forced: tuple[Forced, ...] = ()


@dataclass(frozen=True)
class Commit:
    cache: Any
    cost: ForwardCost
    forced: tuple[Forced, ...] = ()
