"""Check that a threshold-prefix tau = 1.0 (L2R) run really decodes left to right.

A correct L2R decode step (`role` = `decode` in `steps.jsonl`) reveals exactly one position, the
smallest of its candidates, and its `why` is `["forced_leftmost"]` (`decoding/planners/count.py`
`ThresholdPrefix`: at tau = 1.0 no confidence is above tau, so the leftmost candidate is forced).
The commit and prefill rows are not checked. The nemotron worker runs this (through
`scripts/check_l2r_trace.py`) on the first finished sample of each language of an L2R cell, while
the cell is still running.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dllm_planners.metrics.broken_words import sample_dirs
from dllm_planners.trace import io as trace_io

DECODE = "decode"
WHY = ["forced_leftmost"]


def step_problem(row: Mapping[str, Any]) -> str | None:
    """Why one steps.jsonl row is not a left-to-right decode step, or None (not a decode row, or
    correct). `cand` is read as given, so a candidate list that is not ascending is judged by its
    minimum, never by its first element."""
    if row["role"] != DECODE:
        return None
    cand, chosen, why = list(row["cand"]), list(row["chosen"]), list(row["why"])
    if not cand:
        return "a decode step with no candidates"
    if chosen != [min(cand)]:
        return f"chosen {chosen}, expected [min(cand)] = [{min(cand)}]"
    if why != WHY:
        return f"why {why}, expected {WHY}"
    return None


def sample_problem(steps: Iterable[Mapping[str, Any]]) -> tuple[int, str | None, int | None]:
    """(number of decode steps, first problem, its `fwd`) of one sample. A sample with no decode
    step (the model stopped at prefill: no planner choice was made) has 0 steps and no problem:
    it is a valid stop that verifies nothing, so `check_run` looks at the next sample."""
    n = 0
    for row in steps:
        if row["role"] == DECODE:
            n += 1
        problem = step_problem(row)
        if problem is not None:
            return n, problem, int(row["fwd"])
    return n, None, None


def lang_of(sample_id: str) -> str:
    """`mgsm-es-0001` -> `es` (the item id layout `<benchmark>-<lang>-<n>`)."""
    parts = sample_id.split("-")
    if len(parts) < 3:
        raise ValueError(f"sample id {sample_id!r} is not `<benchmark>-<lang>-<n>`")
    return parts[-2]


def check_run(run_dir: Path, langs: Sequence[str]) -> list[dict[str, Any]]:
    """One verdict per requested language, on the first finished sample (in id order) of that
    language that has decode steps; a sample that stopped at prefill (no decode step) is a valid
    stop and is skipped. `status` is `ok`, `fail` (a real L2R violation: sample, reason, `fwd`
    of the first bad step), `no-decode-steps` (finished samples exist but none has a decode step
    yet: `skipped` of them) or `pending` (no finished sample yet)."""
    by_lang: dict[str, list[Path]] = {}
    for sdir in sample_dirs(Path(run_dir)):
        by_lang.setdefault(lang_of(sdir.name), []).append(sdir)
    out = []
    for lang in langs:
        sdirs = by_lang.get(lang, [])
        if not sdirs:
            out.append({"lang": lang, "status": "pending"})
            continue
        skipped = 0
        for sdir in sdirs:
            n, problem, fwd = sample_problem(trace_io.read_steps(sdir))
            if n == 0:
                skipped += 1
                continue
            verdict = {"lang": lang, "sample": sdir.name, "decode_steps": n, "skipped": skipped}
            if problem is None:
                out.append({**verdict, "status": "ok"})
            else:
                out.append({**verdict, "status": "fail", "reason": problem, "fwd": fwd})
            break
        else:
            out.append({"lang": lang, "status": "no-decode-steps", "skipped": skipped})
    return out
