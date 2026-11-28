"""Settings of one chat request, their validation, and the request record."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, fields
from typing import Literal

from dllm_planners.runs.config import (
    CO_REVEAL,
    ENGINE_BATCHED,
    ENGINE_LOOP,
    RunConfig,
    validate_config,
)
from dllm_planners.runs.profiles import PROFILES

PlannerName = Literal["threshold", "topk", "threshold-prefix"]


def is_batched_model(model: str) -> bool:
    """Fast-dLLM v2 keys have a batched loader; every other model runs one request at a time."""
    profile = PROFILES.get(model)
    # the Nemotron profiles have a batch loader too (the bench runs it), but serving calls only
    # Fast-dLLM v2's `decode_batch`: a Nemotron chat request runs the loop engine, one request at
    # a time (lead ruling for the Nemotron experiment; serving is out of its scope)
    return (
        profile is not None
        and profile.batch_loader is not None
        and model.startswith("fast-dllm-v2")
    )


@dataclass(frozen=True)
class DecodeSettings:
    """What a chat turn asks the decoder for. Names match `RunConfig` and the CLI flags."""

    planner: PlannerName
    tau: float | None = None
    k: int | None = None
    grouping: str = CO_REVEAL
    max_new_tokens: int = 128
    seed: int = 0

    def batch_key(self) -> tuple:
        """Requests with equal keys can share one `decode_batch()` call: everything but the seed,
        which `decode_batch(seeds=...)` takes per row."""
        return tuple(getattr(self, f.name) for f in fields(self) if f.name != "seed")

    def to_run_config(self, model: str, *, batch_size: int) -> RunConfig:
        batched = is_batched_model(model)
        return RunConfig(
            model=model,
            planner=self.planner,
            tau=self.tau,
            k=self.k,
            grouping=self.grouping,
            max_new_tokens=self.max_new_tokens,
            seed=self.seed,
            chat=True,
            engine=ENGINE_BATCHED if batched else ENGINE_LOOP,
            batch_size=batch_size if batched else 1,
        )


def validate_settings(model: str, s: DecodeSettings) -> list[str]:
    """Problems before anything is queued (empty means valid). The CLI fills a missing tau or k
    with model defaults; a chat request must say which value it wants, so both are required."""
    if s.planner in ("threshold", "threshold-prefix") and s.tau is None:
        return [f"planner {s.planner} needs tau"]
    if s.planner == "topk" and s.k is None:
        return ["planner topk needs k"]
    return validate_config(s.to_run_config(model, batch_size=1))


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass(frozen=True)
class GenerationRequest:
    request_id: str
    conversation_id: str
    turn: int
    messages: tuple[dict[str, str], ...]
    settings: DecodeSettings
    isolated: bool
    submitted_at: float
