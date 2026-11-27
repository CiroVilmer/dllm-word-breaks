"""Replay of a stored generation as client events, and their SSE framing.

Phase 1 streams by replay (spec, decided 2026-11-25): the generation runs to completion, then its
recorded steps are sent in order. Positions are absolute (prompt included): the `start` event gives
`prompt_len` so the client can lay out a masked canvas of `n_tokens` slots.

Live streaming (engineering project, after phase 2): while a request decodes, the backend sends
`live_start_event` (the output length is unknown yet, so it gives `max_new_tokens`) and one
`live_step_event` per step that reveals tokens, built by `StepStreamer` from the loops' passive
step observer. A live step carries what a replayed step does plus `role`, `special` (the token
is one of the model's stop ids) and `display` (each token's text as the tokenizer decodes it on
its own, so the web never decodes ids)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

from dllm_planners.decoding.records import StepRecord

Emit = Callable[[str, dict], None]
"""Where the backend sends one request's live event: (request id, event)."""


def reveal_events(steps: Sequence[Mapping[str, Any]], result: Mapping[str, Any]) -> Iterator[dict]:
    yield {
        "type": "start",
        "prompt_len": len(result["prompt_ids"]),
        "n_tokens": len(result["output_ids"]),
    }
    i = 0
    for row in steps:
        if not row["chosen"]:  # forwards that reveal nothing (prefill, empty steps)
            continue
        yield {
            "type": "step",
            "step": i,
            "fwd": row["fwd"],
            "positions": list(row["chosen"]),
            "tokens": list(row["tok"]),
            "conf": list(row["chosen_conf"]),
        }
        i += 1
    yield done_event(result)


def done_event(result: Mapping[str, Any]) -> dict:
    """The last frame of a stream, live or replayed. `n_tokens` lets a live canvas, laid out
    from `max_new_tokens`, drop the slots the generation never used."""
    return {
        "type": "done",
        "text": result["output_text"],
        "n_tokens": len(result["output_ids"]),
        "totals": result["totals"],
    }


def error_event(message: str) -> dict:
    return {"type": "error", "detail": message}


def format_sse(event: Mapping[str, Any]) -> str:
    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event['type']}\ndata: {data}\n\n"


def live_start_event(prompt_len: int, max_new_tokens: int) -> dict:
    return {
        "type": "start",
        "live": True,
        "prompt_len": prompt_len,
        "max_new_tokens": max_new_tokens,
    }


def live_step_event(
    step: int, rec: StepRecord, display: Sequence[str], special: Sequence[bool]
) -> dict:
    return {
        "type": "step",
        "step": step,
        "fwd": rec.fwd,
        "role": rec.role,
        "positions": list(rec.chosen),
        "tokens": list(rec.tok),
        "display": list(display),
        "special": list(special),
        "conf": list(rec.chosen_conf),
    }


class StepStreamer:
    """The step observer of one request: numbers the steps that reveal tokens and emits them.
    It decodes only the few tokens of each step, so it stays cheap inside the decode loop."""

    def __init__(
        self, request_id: str, tokenizer: Any, emit: Emit, special_ids: frozenset[int] = frozenset()
    ) -> None:
        self.request_id = request_id
        self.tokenizer = tokenizer
        self.emit = emit
        self.special_ids = special_ids  # the model's stop ids: drawn as pills, not text
        self.n = 0

    def __call__(self, rec: StepRecord) -> None:
        if not rec.chosen:  # forwards that reveal nothing, as in the replay
            return
        display = [self.tokenizer.decode([t], clean_up_tokenization_spaces=False) for t in rec.tok]
        special = [t in self.special_ids for t in rec.tok]
        self.emit(self.request_id, live_step_event(self.n, rec, display, special))
        self.n += 1
