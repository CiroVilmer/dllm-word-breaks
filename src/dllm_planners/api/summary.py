"""Derived metrics of one sample. Computed when read; never written to the trace (design note,
gap 8). Populations are stated in the field descriptions of `Summary` (api/models.py)."""

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from dllm_planners.api.models import Summary
from dllm_planners.decoding.types import is_forced


def derive_summary(
    tokens: Sequence[Mapping[str, Any]],
    step_rows: Sequence[Mapping[str, Any]],
    stop_ids: Collection[int],
) -> Summary:
    stops = frozenset(stop_ids)
    forced = sum(1 for row in step_rows for reason in row["why"] if is_forced(reason))
    confidences = [float(token["conf"]) for token in tokens if token["id"] not in stops]
    mean = sum(confidences) / len(confidences) if confidences else None
    return Summary(forced_reveals=forced, mean_chosen_conf=mean, content_tokens=len(confidences))
