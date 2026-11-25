"""On-disk state of the chat server: one trace run per generation, server records, conversations.

Layout under `root`:
- `runs/<run_id>/`: a normal trace v0 run (manifest, `samples/<request_id>/`), so the read-only
  viewer opens it with `scripts/serve.py --runs-dir <root>/runs`;
- `records.jsonl`: one line per finished request (ok or error); the last line of an id wins;
- `conversations/<conversation_id>.jsonl`: one line per turn.

A generation's run is written before its record, so a failure in between leaves the data on disk
(the anti-goal of the spec is losing a generation, not an unreferenced run)."""

from __future__ import annotations

import dataclasses
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from dllm_planners.decoding.records import StepRecord
from dllm_planners.trace import io as trace_io


@dataclass(frozen=True)
class Generation:
    request_id: str
    manifest: dict[str, Any]
    steps: tuple[StepRecord, ...]
    result: dict[str, Any]


@dataclass(frozen=True)
class ServerRecord:
    request_id: str
    conversation_id: str
    turn: int
    status: Literal["ok", "error"]
    run_id: str | None
    batch_id: str
    batch_peers: tuple[str, ...]
    submitted_at: float
    started_at: float
    finished_at: float
    error: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ServerRecord:
        return cls(**{**data, "batch_peers": tuple(data["batch_peers"])})


def _line(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n"


class ServerStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.runs_dir = self.root / "runs"
        self.records_path = self.root / "records.jsonl"
        self.conversations_dir = self.root / "conversations"
        self._lock = threading.Lock()

    def write_generation(self, gen: Generation, record: ServerRecord) -> Path:
        run_dir = self.runs_dir / gen.manifest["run_id"]
        trace_io.write_manifest(run_dir, gen.manifest)
        trace_io.write_sample(run_dir, gen.request_id, gen.steps, gen.result)
        self._append_record(_line(dataclasses.asdict(record)))
        return run_dir

    def write_error(self, record: ServerRecord) -> None:
        self._append_record(_line(dataclasses.asdict(record)))

    def _append_record(self, line: str) -> None:
        with self._lock:
            self.root.mkdir(parents=True, exist_ok=True)
            with self.records_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)

    def record(self, request_id: str) -> ServerRecord | None:
        with self._lock:
            if not self.records_path.exists():
                return None
            lines = self.records_path.read_text(encoding="utf-8").splitlines()
        for line in reversed(lines):
            data = json.loads(line)
            if data["request_id"] == request_id:
                return ServerRecord.from_dict(data)
        return None

    def steps_and_result(self, record: ServerRecord) -> tuple[list[dict], dict]:
        if record.run_id is None:
            raise ValueError(f"request {record.request_id} has no run (status {record.status})")
        sample_dir = self.runs_dir / record.run_id / "samples" / record.request_id
        return trace_io.read_steps(sample_dir), trace_io.read_result(sample_dir)

    def create_conversation(self, conversation_id: str) -> None:
        with self._lock:
            self.conversations_dir.mkdir(parents=True, exist_ok=True)
            (self.conversations_dir / f"{conversation_id}.jsonl").touch()

    def has_conversation(self, conversation_id: str) -> bool:
        return (self.conversations_dir / f"{conversation_id}.jsonl").is_file()

    def append_turn(
        self, conversation_id: str, role: str, content: str, request_id: str | None
    ) -> None:
        turn = {"role": role, "content": content, "request_id": request_id}
        with self._lock:
            self.conversations_dir.mkdir(parents=True, exist_ok=True)
            path = self.conversations_dir / f"{conversation_id}.jsonl"
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(_line(turn))

    def conversation(self, conversation_id: str) -> list[dict]:
        path = self.conversations_dir / f"{conversation_id}.jsonl"
        with self._lock:
            if not path.exists():
                return []
            lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]
