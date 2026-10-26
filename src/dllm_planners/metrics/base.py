"""Where metric rows live and how they are written: `results/<exp>/metrics/<run_id>.jsonl`, one JSON
object per line, each carrying the `scorer` that wrote it (name@version). The metrics folder is
gitignored (it can be regenerated from runs/); summaries next to it are small and committed."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from dllm_planners.models.registry import ROOT

DEFAULT_RESULTS_ROOT = ROOT / "results"


def experiment_dir(exp: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    return Path(results_root) / exp


def metrics_dir(exp: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    return experiment_dir(exp, results_root) / "metrics"


def write_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> Path:
    """Write rows as JSON lines through a temp file and a rename, so a crash never leaves a
    half-written file for `aggregate` to read."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, path)
    return path


def read_rows(exp: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> Iterator[dict[str, Any]]:
    """Every row of every metrics file of an experiment, files in name order."""
    folder = metrics_dir(exp, results_root)
    if not folder.is_dir():
        raise FileNotFoundError(f"no metrics for {exp!r} under {folder} (run `score` first)")
    for path in sorted(folder.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)
