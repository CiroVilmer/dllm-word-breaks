"""The record of one agent session: one JSON line per event, appended as it happens, so a crash
keeps everything up to the crash.

Kinds: `start`, `model_input`, `model_output`, `plan`, `tool_call`, `tool_result`, `guard`,
`end`."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class Transcript:
    def __init__(self, path: Path):
        self.path = Path(path)

    def write(self, kind: str, **fields: Any) -> None:
        entry = {"kind": kind, "t": time.time(), **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def events(self) -> list[dict]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
