"""Write and read trace v0 files. Plain stdlib json; strict (no NaN or Infinity)."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from dllm_planners.decoding.records import StepRecord
from dllm_planners.trace.manifest import SCHEMA_VERSION

SCHEMA_PREFIX = "trace/"


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def _check_schema(data: dict[str, Any], where: str) -> None:
    version = str(data.get("schema_version", ""))
    if not version.startswith(SCHEMA_PREFIX):
        raise ValueError(f"{where}: unsupported schema_version {version!r}")


def write_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=False)
    path = run_dir / "manifest.json"
    path.write_text(_dumps(manifest) + "\n", encoding="utf-8")
    return path


def write_sample(
    run_dir: Path, sample_id: str, steps: Sequence[StepRecord], result: dict[str, Any]
) -> Path:
    sample_dir = run_dir / "samples" / sample_id
    sample_dir.mkdir(parents=True, exist_ok=False)
    lines = [_dumps({"schema_version": SCHEMA_VERSION, **dataclasses.asdict(s)}) for s in steps]
    (sample_dir / "steps.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (sample_dir / "result.json").write_text(_dumps(result) + "\n", encoding="utf-8")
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
