"""Copy of `tests/support/stub_v2_batch.py` (the batched Fast-dLLM v2 stub of the research tests)
for `scripts/serve.py --chat-stub`. A copy, not a move, so the research test support stays
untouched; `serving/stub.py` builds on it. Not a model.

Original docstring:
A deterministic CPU stand-in for the batched Fast_dLLM_QwenForCausalLM.forward (not real).

Models the cache semantics that the sub-block decoder depends on:
- prefix cache (`StubBatchCache`): per-row token lists, grown only on `update_past_key_values`;
- block cache (`StubBlockCache`): a per-row snapshot of the 32 fed block tokens, taken by a full
  forward with `use_block_cache=True`; a partial forward with `replace_position=rp` overwrites the
  snapshot at [rp, rp+len) in place, and its logits depend on the (partly stale) snapshot;
- without a block cache, or on a full block forward, logits depend on prefix + fed ids only;
- rows are independent (no cross-row numerics).
`.calls` counts forwards by kind: prefill, full, partial, commit. A commit with no prefix cache
yet (the block-0 commit when min_len <= 32) is counted as `prefill`.
"""

from collections import Counter
from types import SimpleNamespace

import torch


class StubBatchCache:
    """Prefix cache: one token list per row."""

    def __init__(self, rows: list[list[int]] | None = None) -> None:
        self.rows: list[list[int]] = rows if rows is not None else []

    def get_seq_length(self) -> int:
        return len(self.rows[0]) if self.rows else 0

    def __len__(self) -> int:
        return len(self.rows)

    def batch_select_indices(self, indices) -> None:
        """Keep the selected rows (bool mask or index tensor), like DynamicCache."""
        idx = torch.as_tensor(indices)
        if idx.dtype == torch.bool:
            idx = idx.nonzero().flatten()
        self.rows = [self.rows[i] for i in idx.tolist()]


class StubBlockCache:
    """Block cache: one snapshot of the block tokens per row."""

    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = rows

    def get_seq_length(self) -> int:
        return len(self.rows[0]) if self.rows else 0

    def __len__(self) -> int:
        return len(self.rows)

    def batch_select_indices(self, indices) -> None:
        idx = torch.as_tensor(indices)
        if idx.dtype == torch.bool:
            idx = idx.nonzero().flatten()
        self.rows = [self.rows[i] for i in idx.tolist()]


class StubV2BatchModel:
    def __init__(
        self,
        *,
        vocab: int = 64,
        mask_id: int = 63,
        stop_id: int = 62,
        pad_id: int = 61,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
        stop_rate: float = 0.0,
    ) -> None:
        self.vocab = vocab
        self.mask_id = mask_id
        self.stop_id = stop_id
        self.pad_id = pad_id
        self.dtype = dtype
        self.seed = seed
        self.stop_rate = stop_rate
        self.device = torch.device("cpu")
        self.calls: Counter = Counter()

    def _row(self, key: tuple, j: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed((hash((key, j)) ^ self.seed) % (2**63))
        scale = 0.5 + 3.0 * torch.rand(1, generator=gen).item()
        row = torch.randn(self.vocab, generator=gen) * scale
        row[self.mask_id] = -1e4
        row[self.pad_id] = -1e4
        stop_hit = torch.rand(1, generator=gen).item() < self.stop_rate
        row[self.stop_id] = row.max() + 2.0 if stop_hit else -1e4
        return row

    def forward(
        self,
        input_ids=None,
        use_cache=None,
        past_key_values=None,
        update_past_key_values=False,
        block_size=32,
        use_block_cache=False,
        block_past_key_values=None,
        replace_position=None,
        logits_to_keep=0,
        **_kwargs,
    ):
        batch = input_ids.shape[0]
        fed = [tuple(r) for r in input_ids.tolist()]
        if update_past_key_values:
            self.calls["prefill" if past_key_values is None else "commit"] += 1
        elif block_past_key_values is not None and replace_position is not None:
            self.calls["partial"] += 1
        else:
            self.calls["full"] += 1
        if use_cache and past_key_values is None:
            past_key_values = StubBatchCache([[] for _ in range(batch)])
        prefixes = (
            [tuple(r) for r in past_key_values.rows]
            if past_key_values is not None
            else [()] * batch
        )
        partial = (
            use_block_cache and block_past_key_values is not None and replace_position is not None
        )
        if use_block_cache and block_past_key_values is None:
            block_past_key_values = StubBlockCache([list(r) for r in fed])
        offset = 0
        if partial:
            offset = replace_position
            for r, ids in enumerate(fed):
                block_past_key_values.rows[r][offset : offset + len(ids)] = list(ids)
            keys = [
                (prefixes[r], tuple(block_past_key_values.rows[r]), fed[r]) for r in range(batch)
            ]
        else:
            keys = [(prefixes[r], fed[r]) for r in range(batch)]
        logits = torch.stack(
            [
                torch.stack([self._row(keys[r], offset + j) for j in range(len(fed[r]))])
                for r in range(batch)
            ]
        ).to(self.dtype)
        if logits_to_keep == 1:
            logits = logits[:, -1:, :]
        if update_past_key_values and past_key_values is not None:
            for r, ids in enumerate(fed):
                past_key_values.rows[r].extend(ids)
        return SimpleNamespace(
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
            block_past_key_values=block_past_key_values if use_block_cache else None,
        )

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
