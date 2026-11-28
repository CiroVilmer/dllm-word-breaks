"""Static batches for HF `generate`, shared by the quality path (`bench`, engine `hf-generate`) and
the AR timing path (`speed/ar.py`): left padding and the canonical batching rule. Engine `batched`
cells use the same rule, or the length-bucketed one (Nemotron, `batching: length-bucketed`).

Research note: vault/10-research/investigations/2026-11-02-ar-generate-quality-path.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from dllm_planners.data.schema import DatasetItem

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


LENGTH_BUCKET_RULE = (
    "items grouped by exact prompt length (token ids), longest length first; within a length by "
    "item id; each group cut into chunks of batch_size, its last one short"
)


def length_bucketed_batches(prompt_lens: Mapping[str, int], batch_size: int) -> list[list[str]]:
    """Batches with no padding at all (engine `batched`, `batching: length-bucketed`): the order
    of `canonical_batches` (length descending, then item id), but a chunk never spans two prompt
    lengths, so each length's last chunk can be short. Also a function of the item set, the prompt
    ids and the batch size only."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be an integer >= 1, got {batch_size!r}")
    groups: dict[int, list[str]] = {}
    for item_id in sorted(prompt_lens, key=lambda i: (-int(prompt_lens[i]), i)):
        groups.setdefault(int(prompt_lens[item_id]), []).append(item_id)
    return [g[s : s + batch_size] for g in groups.values() for s in range(0, len(g), batch_size)]


def batches_for(
    prompt_lens: Mapping[str, int], batch_size: int, batching: str = "padded"
) -> list[list[str]]:
    """A batched or hf-generate cell's batches under its `batching` mode (`RunConfig.batching`):
    `padded` -> `canonical_batches`, `length-bucketed` -> `length_bucketed_batches`."""
    if batching == "padded":
        return canonical_batches(prompt_lens, batch_size)
    if batching == "length-bucketed":
        return length_bucketed_batches(prompt_lens, batch_size)
    raise ValueError(f"unknown batching {batching!r} (padded or length-bucketed)")


def select_speed_items(
    items: Sequence[DatasetItem],
    *,
    lang: str | None,
    limit: int | None,
    require_full_batch: int | None = None,
) -> tuple[DatasetItem, ...]:
    """The items a speed script times: keep `item.lang == lang` first (all items when `lang` is
    None), then the bench's own `select_items(..., limit)`. With one language the round-robin
    has a single queue, so `limit=N` is the first N ids of that language (nested in the N + 1
    subset); without `lang` it alternates over the first tag, which on a mixed es + en file
    gives half of each language, and `canonical_batches` could then mix languages in one batch.
    `ValueError` for a `lang` that no item has, and, with `require_full_batch=B`, when the
    result is not a multiple of B (a short last batch). Both speed scripts call this one
    function, so the item ids are identical on the AR and the dLLM side."""
    from dllm_planners.bench.spec import select_items  # lazy: the bench is a heavy import

    pool = tuple(items)
    if lang is not None:
        pool = tuple(i for i in pool if i.lang == lang)
        if not pool:
            known = sorted({i.lang for i in items})
            raise ValueError(f"no item has lang {lang!r} (languages in the dataset: {known})")
    chosen = select_items(pool, limit)
    if require_full_batch is not None and len(chosen) % require_full_batch != 0:
        raise ValueError(
            f"{len(chosen)} items are not a multiple of batch {require_full_batch}: the last "
            "batch would be short (--require-full-batches)"
        )
    return chosen


def speed_dataset(spec: Any, override: Path | None) -> tuple[list[DatasetItem], dict[str, Any]]:
    """The items and the `dataset` header record of a speed run: the spec's dataset, or the file
    `--dataset` names (relative paths from the repo root, as a spec's). The record holds the
    path, the canonical sha256 and whether it replaced the spec's dataset."""
    from dllm_planners.bench.spec import resolve_path  # lazy: the bench is a heavy import
    from dllm_planners.data.io import read_dataset

    if override is None:
        return list(spec.items), {
            "path": str(spec.dataset_path),
            "sha256": spec.dataset_sha,
            "overrides_spec": False,
        }
    path = resolve_path(override)
    items, sha = read_dataset(path)
    return items, {"path": str(path), "sha256": sha, "overrides_spec": True}


def selection_header(
    prompts: Mapping[str, Any], lang: str | None, dataset: Mapping[str, Any] | None
) -> dict[str, Any]:
    """The item-selection fields of every speed output file (timing and memory, both sides):
    `lang` (None when unset), `item_ids` (sorted), `dataset` (path, sha256, whether it replaced
    the spec's) and `started_at_utc` (taken when the run starts, before any timed call)."""
    from datetime import UTC, datetime

    return {
        "lang": lang,
        "item_ids": sorted(prompts),
        "dataset": None if dataset is None else dict(dataset),
        "started_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
