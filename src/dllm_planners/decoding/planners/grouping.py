"""Grouping rules: split the candidates into atomic reveal units.

The E3b arms (`one-per-word`, `no-adjacent-pair`, `shifted-boundary`, `random-paced`) are defined
in ADR-0014 (`vault/40-decisions/ADR-0014-e3b-arms-and-pard.md`) after spec final §6.0. The first
three are grouping rules that keep one unit per candidate and express their constraint as unit
conflicts, which only the `top-k` count rule honours (greedy in score order, ties to the lowest
index). `random-paced` needs two selections, so it is a planner-level rule (`RandomPaced`).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import combinations
from typing import Any, ClassVar

import torch

from dllm_planners.decoding.planners.count import TopK
from dllm_planners.decoding.types import DecodeState, Selection, StepView, Units
from dllm_planners.tokenization.words import NO_WORD

# internal id of the placebo's left-context group; never a position (>= 0) nor NO_WORD
_LEFT_CONTEXT = -2


def _score(view: StepView) -> torch.Tensor:
    return view.conf if view.score is None else view.score


def _singletons(view: StepView) -> tuple[tuple[int, ...], ...]:
    return tuple((i,) for i in range(int(view.pos.numel())))


def _require_words(rule: str, view: StepView) -> list[int]:
    if view.word is None:
        raise ValueError(
            f"grouping rule {rule!r} needs word ids (StepView.word), but the view has none"
        )
    return view.word.tolist()


def _same_word_conflicts(word: list[int]) -> tuple[tuple[int, int], ...]:
    """All pairs of candidates with the same word id >= 0 (no-word candidates never conflict)."""
    by_word: dict[int, list[int]] = {}
    for i, w in enumerate(word):
        if w != NO_WORD:
            by_word.setdefault(w, []).append(i)
    return tuple(sorted(pair for ids in by_word.values() for pair in combinations(ids, 2)))


class CoReveal:
    """One unit per position: nothing looks at words or neighbours (the baseline).

    Matches the native Fast-dLLM v2 rule, which reveals any set of positions that passes the
    count rule [hypothesis: mapping to this name per ADR-0001, provisional]."""

    name: ClassVar[str] = "co-reveal"

    def units(self, view: StepView, state: DecodeState) -> Units:
        n = int(view.pos.numel())
        score = view.conf if view.score is None else view.score
        return Units(members=tuple((i,) for i in range(n)), score=score)


class OnePerWord:
    """`one-per-word` [definition: ADR-0014 (proposed), after spec final §6.0]: "candidates in
    score order, skipping a candidate whose word already has a piece chosen this step, until k
    or none left".

    One unit per candidate scored like co-reveal (`score`, else `conf`); conflicts are all pairs
    with the same `StepView.word` >= 0. Candidates without a word (-1: punctuation, digits,
    newlines) never block. With `TopK(k)` this is exactly the greedy rule above; requested is
    min(k, n) and the shortfall is what the word constraint removed. Raises without word ids."""

    name: ClassVar[str] = "one-per-word"

    def units(self, view: StepView, state: DecodeState) -> Units:
        word = _require_words(self.name, view)
        return Units(
            members=_singletons(view), score=_score(view), conflicts=_same_word_conflicts(word)
        )

    def params(self) -> dict[str, Any]:
        return {}


class NoAdjacentPair:
    """`no-adjacent-pair` [definition: ADR-0014 (proposed), after spec final §6.0]: "candidates
    in score order, skipping a candidate at token distance 1 from a position already chosen
    this step, until k".
    Revealed tokens do not count (Ciro, 2026-11-08): only candidates of this step conflict, so a
    candidate next to a revealed token is free. Needs no word ids."""

    name: ClassVar[str] = "no-adjacent-pair"

    def units(self, view: StepView, state: DecodeState) -> Units:
        pos = view.pos.tolist()
        conflicts = tuple((i, i + 1) for i in range(len(pos) - 1) if pos[i + 1] - pos[i] == 1)
        return Units(members=_singletons(view), score=_score(view), conflicts=conflicts)

    def params(self) -> dict[str, Any]:
        return {}


class ShiftedBoundary:
    """`shifted-boundary` placebo [definition: ADR-0014 (proposed), after spec final §6.0;
    R3 starts and the +1 shift are Ciro's (2026-11-08); the window, drop and no-merge details are
    controller rulings of 2026-11-08 pending his sign-off]: `one-per-word` on a fake
    segmentation whose word starts are the predicted (R3) starts moved `shift` = 1 token right.

    - Real starts: `StepView.window_word_starts`, the R3 word starts of the whole active window
      (revealed tokens and candidates, so a fully revealed word inside the window counts), plus
      the start of the word holding the window's first position if it began earlier. Raises when
      the view has none. Fake starts: each real start + 1.
    - A fake start after the window's last candidate is dropped (it would assign no candidate);
      the count goes to `detail["placebo_dropped"]` (not to the trace).
    - Each word-bearing candidate gets the nearest fake start at or before it; candidates before
      the first fake start share the left-context group. Candidates without a word
      (`StepView.word` == -1: punctuation, digits, newlines) stay out of every fake word, as in
      `one-per-word`, so the two differ only in where the boundaries fall.
    - "Coincident starts merge" never happens: a uniform +1 shift of distinct starts is
      injective, so no merge count is recorded."""

    name: ClassVar[str] = "shifted-boundary"
    shift: ClassVar[int] = 1

    def units(self, view: StepView, state: DecodeState) -> Units:
        word = _require_words(self.name, view)
        if view.window_word_starts is None:
            raise ValueError(
                f"grouping rule {self.name!r} needs the window's word starts "
                "(StepView.window_word_starts), but the view has none"
            )
        pos = view.pos.tolist()
        shifted = sorted({s + self.shift for s in view.window_word_starts.tolist()})
        fake_starts = [f for f in shifted if f <= pos[-1]]
        fake: list[int] = []
        for p, w in zip(pos, word, strict=True):
            if w == NO_WORD:
                fake.append(NO_WORD)
                continue
            at_or_before = [f for f in fake_starts if f <= p]
            fake.append(at_or_before[-1] if at_or_before else _LEFT_CONTEXT)
        return Units(
            members=_singletons(view),
            score=_score(view),
            conflicts=_same_word_conflicts(fake),
            detail={"placebo_dropped": len(shifted) - len(fake_starts)},
        )

    def params(self) -> dict[str, Any]:
        return {"shift": self.shift}


def random_paced_hash64(seed: int, nfe_decode: int) -> int:
    """Seed of the `random-paced` generator: `blake2b(f"{seed}:{nfe_decode}", digest_size=8)` read
    as a little-endian int and masked to 63 bits (`torch.Generator.manual_seed` takes a
    non-negative int64). Fixed so that a draw is a pure function of the sample seed and the
    decode forward."""
    digest = hashlib.blake2b(f"{seed}:{nfe_decode}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


@dataclass(frozen=True)
class RandomPaced:
    """`random-paced` active control [definition: ADR-0014 (proposed), after spec final §6.0;
    the generator is Ciro's (2026-11-08); the concrete hash is an implementation choice]. A
    planner-level rule (count `top-k` x grouping `random-paced`):

    1. c_t = how many positions `top-k(k)` x `one-per-word` would reveal from the same view.
    2. co = the positions `top-k(k)` x `co-reveal` would reveal.
    3. Reveal c_t of co, drawn uniformly without replacement with `torch.randperm` on a CPU
       generator seeded by `random_paced_hash64(state.seed, state.counters.nfe_decode)`.

    No state between steps: the same view, seed and nfe_decode give the same draw, at B = 1 or
    inside a batch (batch_loop builds a per-row DecodeState). requested = min(k, n) and the
    shortfall equals `one-per-word`'s. Raises without a seed or without word ids."""

    k: int
    name: ClassVar[str] = "top-k x random-paced"
    grouping_name: ClassVar[str] = "random-paced"

    def __post_init__(self) -> None:
        TopK(self.k)  # validates k

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "count": {"rule": TopK.name, "params": {"k": self.k}},
            "grouping": {
                "rule": self.grouping_name,
                "params": {"hash": "blake2b(digest_size=8),le,mask63:seed:nfe"},
            },
        }

    def select(self, view: StepView, state: DecodeState) -> Selection:
        n = int(view.pos.numel())
        if n == 0:
            raise ValueError("planner called with no candidates")
        if state.seed is None:
            raise ValueError("random-paced needs a per-sample seed (DecodeState.seed)")
        count = TopK(self.k)
        paced = count.choose(OnePerWord().units(view, state), view, state)
        co = count.choose(CoReveal().units(view, state), view, state)
        c_t = len(paced.unit_ids)
        gen = torch.Generator().manual_seed(
            random_paced_hash64(state.seed, state.counters.nfe_decode)
        )
        draw = torch.randperm(len(co.unit_ids), generator=gen)[:c_t].tolist()
        pos = view.pos.tolist()
        positions = tuple(sorted(pos[co.unit_ids[j]] for j in draw))
        requested = co.requested
        assert requested is not None
        return Selection(
            positions=positions,
            why=("random-paced",) * len(positions),
            units=tuple((p,) for p in positions),
            detail=self.describe(),
            requested=requested,
            shortfall=requested - len(positions),
        )
