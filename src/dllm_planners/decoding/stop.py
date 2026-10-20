"""Stop policy of Fast-dLLM v2's generate() [sourced: modeling.py L707, L720-724, L819-822]."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class StopPolicy:
    """`early_exit=False` is for full-diffusion samplers that never stop early (the loop runs
    until no mask is left); `truncate` and `any_stop` still see the stop tokens, so the output is
    cut after the first one and `stopped_by` reports that an end marker was generated."""

    stop_ids: tuple[int, ...]
    mask_id: int
    early_exit: bool = True

    def _first_stop(self, tokens: torch.Tensor, start: int) -> int | None:
        """Index (relative to `start`) of the first stop token in tokens[start:], or None."""
        if not self.stop_ids:
            return None
        ids = torch.tensor(self.stop_ids, device=tokens.device)
        hits = torch.nonzero(torch.isin(tokens[start:], ids)).flatten()
        return int(hits[0]) if hits.numel() else None

    def any_stop(self, tokens: torch.Tensor, start: int) -> bool:
        """A stop token is present in tokens[start:] (the block-loop head check)."""
        return self._first_stop(tokens, start) is not None

    def settled(self, tokens: torch.Tensor, region_start: int) -> bool:
        """A stop token is revealed in tokens[region_start:] and nothing before it is masked
        (the in-block check; `region_start` excludes the forced first token of the block).
        Always False when `early_exit` is off."""
        if not self.early_exit:
            return False
        first = self._first_stop(tokens, region_start)
        if first is None:
            return False
        before = tokens[region_start : region_start + first]
        return not bool((before == self.mask_id).any())

    def truncate(self, tokens: torch.Tensor, prompt_len: int) -> torch.Tensor:
        """Cut after the first stop token of the generated part (inclusive)."""
        first = self._first_stop(tokens, prompt_len)
        if first is None:
            return tokens
        return tokens[: prompt_len + first + 1]
