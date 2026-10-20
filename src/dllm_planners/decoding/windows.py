"""Window policies: which positions are candidates and which positions the model is fed."""

from __future__ import annotations

from dataclasses import dataclass

from dllm_planners.decoding.types import DecodeState, Window


@dataclass(frozen=True)
class AbsoluteAlignedBlocks:
    """Fast-dLLM v2 schedule [sourced: modeling.py L706-713, L749-754].

    Blocks of `block` positions aligned to the ABSOLUTE position (the first block includes the
    tail of the prompt, `len(prompt) % block` positions), sub-windows of `sub` positions from
    left to right. The model is fed the whole block for every sub-window."""

    block: int = 32
    sub: int = 8

    def __post_init__(self) -> None:
        if self.block % self.sub != 0:
            raise ValueError(f"sub ({self.sub}) must divide block ({self.block})")

    def n_blocks(self, max_new_tokens: int) -> int:
        if max_new_tokens < self.block:
            raise ValueError(f"max_new_tokens must be >= {self.block}, got {max_new_tokens}")
        return max_new_tokens // self.block

    def open_block(
        self, state: DecodeState, block_idx: int, mask_id: int, max_new_tokens: int
    ) -> tuple[DecodeState, tuple[Window, ...]]:
        region_start = int(state.tokens.numel())
        block_end = (region_start // self.block + 1) * self.block
        block_start = block_end - self.block
        opened = state.extend(block_end - region_start, mask_id)
        windows = tuple(
            Window(
                start=block_start + i * self.sub,
                end=block_start + (i + 1) * self.sub,
                block_start=block_start,
                block_end=block_end,
                region_start=region_start,
            )
            for i in range(self.block // self.sub)
        )
        return opened, windows


@dataclass(frozen=True)
class SingleWindow:
    """One window over every generated slot, preallocated up front (full-diffusion style).
    The model is fed the whole sequence for every step."""

    def n_blocks(self, max_new_tokens: int) -> int:
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        return 1

    def open_block(
        self, state: DecodeState, block_idx: int, mask_id: int, max_new_tokens: int
    ) -> tuple[DecodeState, tuple[Window, ...]]:
        start = int(state.tokens.numel())
        opened = state.extend(max_new_tokens, mask_id)
        end = start + max_new_tokens
        return opened, (Window(start, end, start, end, start),)
