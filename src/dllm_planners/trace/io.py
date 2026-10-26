"""Write and read trace v0 files. Plain stdlib json; strict (no NaN or Infinity)."""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dllm_planners.decoding.records import StepRecord
from dllm_planners.trace.manifest import SCHEMA_VERSION

SCHEMA_PREFIX = "trace/"


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def _check_schema(data: Any, where: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a JSON object, got {type(data).__name__}")
    version = str(data.get("schema_version", ""))
    if not version.startswith(SCHEMA_PREFIX):
        raise ValueError(f"{where}: unsupported schema_version {version!r}")


def _write_text(path: Path, text: str) -> None:
    # newline="\n" keeps files byte-stable across platforms.
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
    # Serialize first so a bad value cannot leave a partial run directory behind.
    text = _dumps(manifest) + "\n"
    run_dir.mkdir(parents=True, exist_ok=False)
    path = run_dir / "manifest.json"
    _write_text(path, text)
    return path


def rewrite_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
    """Replace an existing manifest.json through a temp file and a rename (a crash leaves the old
    one). Used to append a session record on resume."""
    text = _dumps(manifest) + "\n"
    path = run_dir / "manifest.json"
    tmp = run_dir / "manifest.json.tmp"
    _write_text(tmp, text)
    os.replace(tmp, path)
    return path


def write_sample(
    run_dir: Path, sample_id: str, steps: Sequence[StepRecord], result: dict[str, Any]
) -> Path:
    lines = [_dumps({"schema_version": SCHEMA_VERSION, **dataclasses.asdict(s)}) for s in steps]
    steps_text = "\n".join(lines) + "\n"
    result_text = _dumps(result) + "\n"
    sample_dir = run_dir / "samples" / sample_id
    sample_dir.mkdir(parents=True, exist_ok=False)
    _write_text(sample_dir / "steps.jsonl", steps_text)
    _write_text(sample_dir / "result.json", result_text)
    return sample_dir


def read_manifest(run_dir: Path) -> dict[str, Any]:
    data = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    _check_schema(data, "manifest.json")
    return data


def read_steps(sample_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate((sample_dir / "steps.jsonl").read_text("utf-8").splitlines()):
        row = json.loads(line)
        _check_schema(row, f"steps.jsonl line {number + 1}")
        rows.append(row)
    return rows


def read_result(sample_dir: Path) -> dict[str, Any]:
    data = json.loads((sample_dir / "result.json").read_text(encoding="utf-8"))
    _check_schema(data, "result.json")
    return data
