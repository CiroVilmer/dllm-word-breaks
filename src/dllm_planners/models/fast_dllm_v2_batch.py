"""Batched Fast-dLLM v2 adapter primitives (sub-block cache path).

Thin wrappers over `Fast_dLLM_QwenForCausalLM.forward` that issue the exact forward calls, in the
same kwargs, that the official `batch_sample` uses [sourced: NVlabs/Fast-dLLM
`v2/generation_functions.py` @ a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b; "gf"]:

- prefill on `input_ids[:, :min_len // 32 * 32]`, `use_cache=True, update_past_key_values=True,
  block_size=32` (gf:36-46). Deliberate difference: `logits_to_keep=1`, so only the last position's
  logits are materialised (the logits at that position are the same; hypothesis, to be checked on
  GPU against the oracle).
- full block forward: `use_cache=True, past_key_values=cache, update_past_key_values=False,
  use_block_cache=True` (gf:103); with `block_cache=False` the same call without `use_block_cache`
  (gf:108-112 else branch). The logits are shifted by one, `cat([l[:, :1], l[:, :-1]])` (gf:111).
- partial forward on one sub-block with `block_past_key_values` and `replace_position` (gf:107-109),
  shifted the same way.
- commit forward with `update_past_key_values=True`; the next token is the argmax of the last
  logit (gf:81-83).
- finished rows are dropped with `DynamicCache.batch_select_indices` (gf:153-155; transformers
  4.57.6 has no `key_cache`/`value_cache` to slice).

`suppress_stop=True` sets the stop logit to -inf in every returned logit tensor and in the commit
argmax; it exists only for memory checks (no row can finish). Not used for results.

`piece_table` (optional, built once by the loader) is only held here: the planner path of
`decode_batch` reads `adapter.piece_table` to fill each row's `StepView.word`, as the batch-1
adapter does; the vectorized threshold path never computes words.
"""

from __future__ import annotations

from typing import Any

import torch

from dllm_planners.decoding.types import ModelSpec
from dllm_planners.models.fast_dllm_v2 import BLOCK, STOP_TOKEN_ID, load_fast_dllm_v2
from dllm_planners.tokenization.piece_table import PieceTable


class FastDLLMv2BatchAdapter:
    def __init__(
        self,
        model: Any,
        *,
        mask_id: int = 151665,
        stop_id: int = STOP_TOKEN_ID,
        pad_id: int,
        small_block: int = 8,
        block_cache: bool = True,
        suppress_stop: bool = False,
        piece_table: PieceTable | None = None,
    ) -> None:
        if BLOCK % small_block != 0:
            raise ValueError(f"small_block {small_block} must divide the block size {BLOCK}")
        self.model = model
        self.mask_id = mask_id
        self.stop_id = stop_id
        self.pad_id = pad_id
        self.small_block = small_block
        self.block_cache = block_cache
        self.suppress_stop = suppress_stop
        self.piece_table = piece_table
        # With `keep_last_logits` (set by `decode_batch` when it records steps), `last_logits` is a
        # contiguous copy `[B, V]` of the last-position logits of the latest prefill or commit
        # forward (after `suppress_stop`), used only for a forced reveal's confidence. Otherwise
        # it stays None, so the timed path retains no logits. Each prefill/commit clears it first.
        self.keep_last_logits = False
        self.last_logits: torch.Tensor | None = None
        self.spec = ModelSpec(
            name="fast-dllm-v2",
            mask_id=mask_id,
            stop_ids=(stop_id,),
            native_block=BLOCK,
            logit_shift=True,
        )

    def _suppress(self, logits: torch.Tensor) -> torch.Tensor:
        if self.suppress_stop:
            logits[..., self.stop_id] = float("-inf")
        return logits

    def _keep(self, last: torch.Tensor) -> None:
        # a copy, not a view: a view would keep the whole `[B, Q, V]` logits storage alive
        if self.keep_last_logits:
            self.last_logits = last.clone(memory_format=torch.contiguous_format)

    @staticmethod
    def _shift(logits: torch.Tensor) -> torch.Tensor:
        return torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)  # gf:111

    @torch.no_grad()
    def prefill(
        self, input_ids: torch.Tensor, *, min_len: int
    ) -> tuple[Any | None, torch.Tensor | None]:
        """Prefix cache over `[:, :min_len // 32 * 32]` and the last-logit argmax `[B]`.

        `min_len` is the official shortest prompt length of the batch (required: a default
        would silently prefill over padding). Returns `(None, None)` when `min_len <= 32`
        (gf:36, no prefill). The argmax is returned only when `min_len % 32 == 0` (gf:47), else
        `None`; the loop uses it only for rows with `seq_len == min_len` (gf:48-55)."""
        self.last_logits = None
        if min_len <= BLOCK:
            return None, None
        usable = min_len // BLOCK * BLOCK
        out = self.model(
            input_ids=input_ids[:, :usable],
            use_cache=True,
            update_past_key_values=True,
            block_size=BLOCK,
            logits_to_keep=1,
        )
        last = self._suppress(out.logits[:, -1, :])
        self._keep(last)
        if min_len % BLOCK != 0:
            return out.past_key_values, None
        return out.past_key_values, last.argmax(dim=-1)

    @torch.no_grad()
    def forward_full(self, x_block: torch.Tensor, cache: Any) -> tuple[torch.Tensor, Any]:
        """Shifted logits `[B, 32, V]` and the new block cache (None if `block_cache=False`)."""
        kwargs: dict[str, Any] = {}
        if self.block_cache:
            kwargs["use_block_cache"] = True
        out = self.model(
            input_ids=x_block,
            use_cache=True,
            past_key_values=cache,
            update_past_key_values=False,
            **kwargs,
        )
        block_cache = out.block_past_key_values if self.block_cache else None
        return self._suppress(self._shift(out.logits)), block_cache

    @torch.no_grad()
    def forward_partial(
        self, x_sub: torch.Tensor, cache: Any, block_cache: Any, replace_position: int
    ) -> torch.Tensor:
        """Shifted logits `[B, 8, V]` for one sub-block; updates `block_cache` in place."""
        if not self.block_cache or block_cache is None:
            raise ValueError("forward_partial needs block_cache=True and a block cache")
        out = self.model(
            input_ids=x_sub,
            use_cache=True,
            past_key_values=cache,
            update_past_key_values=False,
            use_block_cache=True,
            block_past_key_values=block_cache,
            replace_position=replace_position,
        )
        return self._suppress(self._shift(out.logits))

    @torch.no_grad()
    def commit(self, x_block: torch.Tensor, cache: Any) -> tuple[Any, torch.Tensor]:
        """Append the block to the prefix cache; return it and the next-token argmax `[B]`.

        With `cache=None` (block 0, `min_len <= 32`) the model creates the cache."""
        self.last_logits = None
        out = self.model(
            input_ids=x_block,
            use_cache=True,
            past_key_values=cache,
            update_past_key_values=True,
            block_size=BLOCK,
        )
        last = self._suppress(out.logits[:, -1, :])
        self._keep(last)
        return out.past_key_values, last.argmax(dim=-1)

    @staticmethod
    def select_rows(cache: Any, keep: torch.Tensor) -> Any:
        """Keep the rows where `keep` is True, in order (in place, like the official code)."""
        cache.batch_select_indices(keep)
        return cache


def load_fast_dllm_v2_batch(
    entry: dict[str, Any],
    dtype: torch.dtype,
    *,
    device: str = "cuda",
    **adapter_kwargs: Any,
) -> tuple[FastDLLMv2BatchAdapter, Any]:
    """Load through `load_fast_dllm_v2` (same pinned weights and id checks), rewrap in the batch
    adapter with `pad_id` from the tokenizer and the piece table that loader built (once)."""
    single, tokenizer = load_fast_dllm_v2(entry, dtype, device=device)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("tokenizer has no pad_token_id")
    adapter = FastDLLMv2BatchAdapter(
        single.model,
        mask_id=single.spec.mask_id,
        stop_id=single.spec.stop_ids[0],
        pad_id=pad_id,
        piece_table=single.piece_table,
        **adapter_kwargs,
    )
    return adapter, tokenizer
