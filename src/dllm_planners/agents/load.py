"""Load metrics of one simulated-users run, computed only from its session events (phase 5).

The events are the `posted` and `reply` lines of `personas.jsonl`. A reply carries the server's
`ServerRecord` (as a dict) and the reply's generated-token count, so nothing here needs the
server. Throughput is reported three ways because the rounds are a closed loop:
- `orchestrator_wall`: over the whole run, persona generation included;
- `server_span`: from the first request submitted to the last one finished;
- `server_busy`: over the union of the server's job intervals.

Exploratory numbers for one machine and one config, never server benchmarks."""

from __future__ import annotations

import math

NOTE = (
    "exploratory load numbers of one simulated-users run on one machine and one config; "
    "not a server benchmark"
)


def percentiles(values: list[float]) -> dict:
    """Nearest-rank p50 and p90, plus max and n (all None when there are no values)."""
    if not values:
        return {"n": 0, "p50": None, "p90": None, "max": None}
    ordered = sorted(values)

    def rank(q: float):
        return ordered[max(0, math.ceil(q * len(ordered)) - 1)]

    return {"n": len(ordered), "p50": rank(0.5), "p90": rank(0.9), "max": ordered[-1]}


def busy_seconds(intervals: list[tuple[float, float]]) -> float:
    """Total length of the union of the intervals."""
    total = 0.0
    end = -math.inf
    for start, finish in sorted(intervals):
        if finish <= end:
            continue
        total += finish - max(start, end)
        end = finish
    return float(total)


def _rate(count: float, seconds: float) -> float | None:
    return count / seconds if seconds > 0 else None


def _throughput(seconds: float, requests: int, tokens: int) -> dict:
    return {
        "seconds": float(seconds),
        "requests_per_s": _rate(requests, seconds),
        "tokens_per_s": _rate(tokens, seconds),
        "n": requests,
    }


def load_metrics(events: list[dict], *, wall_s: float, info: dict) -> dict:
    posted = {e["request_id"] for e in events if e.get("kind") == "posted"}
    replies = [e for e in events if e.get("kind") == "reply"]
    records = [e["record"] for e in replies]
    ok = [e for e in replies if e["record"]["status"] == "ok"]
    ok_records = [e["record"] for e in ok]
    tokens = sum(int(e.get("n_generated") or 0) for e in ok)

    batches: dict[str, int] = {}
    for r in records:
        batches.setdefault(r["batch_id"], 1 + len(r["batch_peers"]))
    sizes = list(batches.values())
    size_stats = percentiles(sizes)

    if ok_records:
        span = max(r["finished_at"] for r in ok_records) - min(
            r["submitted_at"] for r in ok_records
        )
    else:
        span = 0.0
    busy = busy_seconds([(r["started_at"], r["finished_at"]) for r in ok_records])
    answered = {e["request_id"] for e in replies}
    return {
        "note": NOTE,
        "server": {
            "model_key": info.get("model_key"),
            "max_batch": info.get("max_batch"),
            "batched_warning": info.get("batched") is False,
        },
        "requests": {
            "posted": len(posted),
            "answered": len(answered),
            "ok": len(ok),
            "error": len(replies) - len(ok),
            "missing": len(posted - answered),
        },
        "queue_wait_s": percentiles([r["started_at"] - r["submitted_at"] for r in records]),
        "run_s": percentiles([r["finished_at"] - r["started_at"] for r in records]),
        "batch_size": {
            "n_batches": len(sizes),
            "p50": size_stats["p50"],
            "max": size_stats["max"],
            "mean": sum(sizes) / len(sizes) if sizes else None,
        },
        "throughput": {
            "orchestrator_wall": _throughput(wall_s, len(ok), tokens),
            "server_span": _throughput(span, len(ok), tokens),
            "server_busy": _throughput(busy, len(ok), tokens),
        },
    }
