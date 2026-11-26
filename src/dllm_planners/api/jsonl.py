"""Tolerant reading of JSON-lines files that other processes write (sessions, the chat store).

A writer killed mid-line leaves a truncated last line, possibly cut inside a multi-byte UTF-8
character (the writers keep non-ASCII text as is). Each line is decoded and parsed on its own:
one that fails is skipped and counted, never failing the whole file."""

from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: Path) -> tuple[list[dict], int]:
    """(the lines that are JSON objects, how many non-empty lines were not)."""
    rows: list[dict] = []
    corrupt = 0
    for raw in Path(path).read_bytes().split(b"\n"):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            corrupt += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            corrupt += 1
    return rows, corrupt
