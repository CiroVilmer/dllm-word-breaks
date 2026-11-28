"""Window policies: which positions are candidates and which positions the model is fed."""

from __future__ import annotations

import math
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
class PromptAlignedBlocks:
    """Blocks of `block` positions aligned to the END OF THE PROMPT (Nemotron-Labs-Diffusion):
    block j covers `[n + block*j, n + block*(j+1))` for prompt length `n`, with one window per
    block. The model is fed the whole block for it. `max_new_tokens` must be at least one block;
    a remainder smaller than a block is not generated.

    The block's first position may already be revealed when it opens: the Nemotron adapter's
    prefill (block 0) and commit (later blocks) append it as a forced reveal [sourced:
    modeling_nemotron_labs_diffusion.py of nvidia/Nemotron-Labs-Diffusion-3B at revision 0d51902d,
    L442 `mask_block[:, 0] = next_token[:, 0]`, L445 `block_start = prompt_ids.size(1) +
    num_block * block_length`].
    The block still starts at `n + block*j`; only the missing slots are filled with masks."""

    block: int = 32

    def __post_init__(self) -> None:
        if self.block < 1:
            raise ValueError(f"block must be >= 1, got {self.block}")

    def n_blocks(self, max_new_tokens: int) -> int:
        if max_new_tokens < self.block:
            raise ValueError(f"max_new_tokens must be >= {self.block}, got {max_new_tokens}")
        return max_new_tokens // self.block

    def open_block(
        self, state: DecodeState, block_idx: int, mask_id: int, max_new_tokens: int
    ) -> tuple[DecodeState, tuple[Window, ...]]:
        start = state.prompt_len + block_idx * self.block
        end = start + self.block
        have = int(state.tokens.numel())
        if not start <= have <= start + 1:
            raise ValueError(
                f"block {block_idx} starts at {start} but the canvas has {have} slots "
                f"(expected {start}, or {start + 1} with a forced first position)"
            )
        opened = state.extend(end - have, mask_id)
        return opened, (Window(start, end, start, end, start),)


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


@dataclass(frozen=True)
class GenerationBlocks:
    """Semi-autoregressive blocks of a full-diffusion model [sourced: mdlm.py L121-L131, L133-L145,
    L222 of dLLM commit ca176752fbceec49c6b4777a2c18ae88e4eb10ed].

    The whole canvas (every generated slot) is allocated up front, because the official sampler
    feeds the model the entire canvas at every step, later blocks still masked. The generated
    slots are then split into `ceil(max_new_tokens / block_size)` consecutive blocks aligned to the
    END OF THE PROMPT (the last block is partial when `block_size` does not divide
    `max_new_tokens`), and each block is decoded to completion, left to right, before the next
    opens. Candidates are only the masked slots of the current block.

    The window reports the generation block as `start`/`end` and `block_start`; `block_end` is the
    end of the canvas, because that is what the model is fed (the Qwen3 adapter checks it).
    `block_size >= max_new_tokens` is one block, i.e. `SingleWindow`."""

    block_size: int

    def __post_init__(self) -> None:
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")

    def n_blocks(self, max_new_tokens: int) -> int:
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        return math.ceil(max_new_tokens / self.block_size)

    def open_block(
        self, state: DecodeState, block_idx: int, mask_id: int, max_new_tokens: int
    ) -> tuple[DecodeState, tuple[Window, ...]]:
        region_start = state.prompt_len
        canvas_end = region_start + max_new_tokens
        opened = state.extend(max_new_tokens, mask_id) if block_idx == 0 else state
        if int(opened.tokens.numel()) != canvas_end:
            raise ValueError(
                f"canvas has {int(opened.tokens.numel())} slots, expected {canvas_end} "
                f"(prompt {region_start} + max_new_tokens {max_new_tokens})"
            )
        start = region_start + block_idx * self.block_size
        end = min(start + self.block_size, canvas_end)
        return opened, (Window(start, end, start, canvas_end, region_start),)


@dataclass(frozen=True)
class OneSlotWindow:
    """Autoregressive schedule: one new slot per block, one window per slot.

    The first generated token is revealed by the adapter's prefill (append at position P), so a
    run of `max_new_tokens` tokens needs `max_new_tokens - 1` blocks. Each block extends the canvas
    by one sentinel slot (`mask_id`) and the window covers exactly that slot, so the loop keeps
    its "candidates are the masked slots" contract. The sentinel is never fed to the model."""

    def n_blocks(self, max_new_tokens: int) -> int:
        return max(max_new_tokens - 1, 0)

    def open_block(
        self, state: DecodeState, block_idx: int, mask_id: int, max_new_tokens: int
    ) -> tuple[DecodeState, tuple[Window, ...]]:
        slot = int(state.tokens.numel())
        opened = state.extend(1, mask_id)
        return opened, (Window(slot, slot + 1, slot, slot + 1, slot),)
