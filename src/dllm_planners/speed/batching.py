"""Static batches for HF `generate`, shared by the quality path (`bench`, engine `hf-generate`) and
the AR timing path (`speed/ar.py`): left padding and the canonical batching rule.

Research note: vault/10-research/investigations/2026-11-02-ar-generate-quality-path.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

BUCKET_RULE = "prompt length descending, then item id; chunks of batch_size, last one short"


def left_pad(prompts: Sequence[torch.Tensor], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad 1-D id tensors to one [B, L] batch and the matching attention mask (1 = real)."""
    width = max(int(p.numel()) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for i, p in enumerate(prompts):
        n = int(p.numel())
        ids[i, width - n :] = p.to("cpu").long()
        mask[i, width - n :] = 1
    return ids, mask


def canonical_batches(prompt_lens: Mapping[str, int], batch_size: int) -> list[list[str]]:
    """The batches of a cell: its items sorted by prompt length (longest first, as lm-eval's
    `generate_until` collator does), ties by item id, cut into chunks of `batch_size`; the last
    chunk keeps its real size (prompts are never cycled or duplicated). A function of the cell's
    item set, its prompt ids and the batch size only: resuming, a session `--limit` and the order
    in which items were decoded never change it."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    order = sorted(prompt_lens, key=lambda item_id: (-int(prompt_lens[item_id]), item_id))
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
