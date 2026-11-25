"""Which pending requests run together next (pure: no clock, no queue, no model).

`decode_batch()` runs a batch to completion with one planner and one `max_new_tokens`, so a job is
a group of requests with the same `DecodeSettings.batch_key()`. The oldest request always goes
next (no starvation); the job waits up to `window_s` from that request's arrival to fill up."""

from __future__ import annotations

from collections.abc import Sequence

from dllm_planners.serving.types import GenerationRequest


def next_batch(
    pending: Sequence[GenerationRequest],
    *,
    max_batch: int,
    window_s: float,
    now: float,
    batched_model: bool,
) -> list[GenerationRequest]:
    """The batch to run now, or [] to keep waiting. `pending` is in arrival order."""
    if not pending:
        return []
    head = pending[0]
    if not batched_model or head.isolated:
        return [head]
    key = head.settings.batch_key()
    batch = [r for r in pending if not r.isolated and r.settings.batch_key() == key][:max_batch]
    if len(batch) >= max_batch or now - head.submitted_at >= window_s:
        return batch
    return []
