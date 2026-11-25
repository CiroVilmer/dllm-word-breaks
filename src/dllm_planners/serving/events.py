"""Replay of a stored generation as client events, and their SSE framing.

Phase 1 streams by replay (spec, decided 2026-11-25): the generation runs to completion, then its
recorded steps are sent in order. Positions are absolute (prompt included): the `start` event gives
`prompt_len` so the client can lay out a masked canvas of `n_tokens` slots."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from typing import Any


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
    yield {"type": "done", "text": result["output_text"], "totals": result["totals"]}


def error_event(message: str) -> dict:
    return {"type": "error", "detail": message}


def format_sse(event: Mapping[str, Any]) -> str:
    data = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event['type']}\ndata: {data}\n\n"
