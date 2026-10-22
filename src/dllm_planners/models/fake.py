"""Test doubles: a deterministic CPU adapter and a tiny tokenizer. Not a model.

Logits depend only on (seed, position), so tests control which positions are confident. The
adapter counts its own calls in `self.calls`, independently of the loop's counters.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from dllm_planners.decoding.types import (
    REASON_COMMIT_ARGMAX,
    REASON_PREFILL_ARGMAX,
    Commit,
    DecodeState,
    Forced,
    ForwardCost,
    ModelSpec,
    Prefill,
    StepView,
    Window,
)


class FakeAdapter:
    """`blocks=False` behaves like a full-diffusion model (no prefill, no commit).
    `blocks=True` mimics Fast-dLLM v2's extra forwards: a prefill when len > block (with a forced
    first token when len % block == 0) and a commit forward with a forced token after each block.

    Mask and stop ids are never predicted, except where `overrides` ({pos: token}) forces a
    token (confidence about 1.0) at a position."""

    def __init__(
        self,
        *,
        vocab: int = 32,
        mask_id: int = 31,
        seed: int = 0,
        blocks: bool = False,
        block: int = 32,
        stop_ids: Sequence[int] = (),
        overrides: dict[int, int] | None = None,
        top_k: int = 5,
    ) -> None:
        self.spec = ModelSpec(
            name="fake",
            mask_id=mask_id,
            stop_ids=tuple(stop_ids),
            native_block=block if blocks else None,
            logit_shift=False,
        )
        self.vocab = vocab
        self.seed = seed
        self.blocks = blocks
        self.block = block
        self.overrides = dict(overrides or {})
        self.top_k = min(top_k, vocab)
        self.calls = {"prefill": 0, "decode": 0, "commit": 0}

    @property
    def n_forwards(self) -> int:
        return sum(self.calls.values())

    def _logits(self, pos: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(self.seed * 1_000_003 + pos)
        scale = 0.5 + 2.5 * torch.rand(1, generator=gen).item()
        row = torch.randn(self.vocab, generator=gen) * scale
        row[self.spec.mask_id] = float("-inf")
        for stop_id in self.spec.stop_ids:
            row[stop_id] = float("-inf")
        if pos in self.overrides:
            row[self.overrides[pos]] = 1000.0
        return row

    def _forced(self, pos: int, reason: str) -> Forced:
        probs = torch.softmax(self._logits(pos), dim=-1)
        tok = int(torch.argmax(probs))
        return Forced(pos=pos, token=tok, conf=float(probs[tok]), reason=reason)

    def prefill(self, prompt_ids: torch.Tensor) -> Prefill:
        n = int(prompt_ids.numel())
        if not self.blocks or n <= self.block:
            return Prefill(cache=None, cost=None)
        self.calls["prefill"] += 1
        usable = n // self.block * self.block
        forced = (self._forced(n, REASON_PREFILL_ARGMAX),) if n % self.block == 0 else ()
        return Prefill(cache=None, cost=ForwardCost(usable, usable, usable), forced=forced)

    def forward_window(self, state: DecodeState, window: Window) -> StepView:
        self.calls["decode"] += 1
        positions = state.masked_in(window.start, window.end, self.spec.mask_id)
        probs = torch.softmax(torch.stack([self._logits(p) for p in positions]), dim=-1)
        tok = probs.argmax(dim=-1)
        conf = torch.gather(probs, -1, tok.unsqueeze(-1)).squeeze(-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-30))).sum(dim=-1)
        top_p, top_ids = torch.topk(probs, self.top_k, dim=-1)
        # Full diffusion has no cache: the model is fed the whole sequence up to block_end.
        q_tokens = window.block_end - (window.block_start if self.blocks else 0)
        return StepView(
            pos=torch.tensor(positions, dtype=torch.long),
            tok=tok,
            conf=conf,
            entropy=entropy,
            top_ids=top_ids,
            top_p=top_p,
            cost=ForwardCost(q_tokens, window.block_end, len(positions)),
        )

    def after_window(self, state: DecodeState, window: Window) -> Commit | None:
        if not self.blocks:
            return None
        self.calls["commit"] += 1
        q_tokens = window.block_end - window.block_start
        forced = self._forced(int(state.tokens.numel()), REASON_COMMIT_ARGMAX)
        return Commit(
            cache=None, cost=ForwardCost(q_tokens, window.block_end, q_tokens), forced=(forced,)
        )


class FakeTokenizer:
    """Byte-level-looking pieces: 'Ġw<i>' starts a word, 's<i>' continues one (i % 3 == 0).
    `added_ids` are reported as added tokens, the way `<think>` is in the Qwen3 tokenizer."""

    def __init__(self, vocab_size: int = 32, added_ids: Sequence[int] = ()) -> None:
        self.pieces = [f"s{i}" if i % 3 == 0 else f"Ġw{i}" for i in range(vocab_size)]
        self.added_tokens_decoder = {int(i): None for i in added_ids}

    def convert_ids_to_tokens(self, ids: Sequence[int]) -> list[str]:
        return [self.pieces[i] for i in ids]

    def decode(self, ids: Sequence[int], **_kwargs: object) -> str:
        return "".join(self.pieces[i] for i in ids).replace("Ġ", " ")
