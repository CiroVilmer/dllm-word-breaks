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


def read_rows(
    exp: str,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    cells: Mapping[str, str] | None = None,
    subdir: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Rows of an experiment's metrics files, files in name order. With `cells` ({run_id:
    cell_id}, the spec's current cells), only `<run_id>.jsonl` of those run ids are read and only
    rows whose `cell_id` matches, so stale files (cells no longer in the spec, or rows of another
    cell) never reach a summary. Without it, every file is read (ad-hoc use). `subdir` reads a
    scorer's own folder under metrics/ instead (`broken_words@2`); without it, only the
    top-level files (`broken_words@1`) are read, never a subfolder."""
    folder = metrics_dir(exp, results_root)
    if subdir is not None:
        folder = folder / subdir
    if not folder.is_dir():
        raise FileNotFoundError(f"no metrics for {exp!r} under {folder} (run `score` first)")
    if cells is None:
        paths = sorted(folder.glob("*.jsonl"))
    else:
        paths = [folder / f"{run_id}.jsonl" for run_id in sorted(cells)]
    for path in paths:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if cells is None or row.get("cell_id") == cells[path.stem]:
                    yield row
