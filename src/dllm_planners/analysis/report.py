"""`results/<exp>/report.json`: everything the benchmark viewer needs about ONE experiment, in one
file written by `aggregate` (so `score` + `aggregate`, or `bench.py report`, regenerate it).

Fields (`report_version` 1; numbers are JSON numbers, undefined values are null):
- `experiment`: name, description, spec path (relative to the repo when inside it), spec and
  dataset sha256, dataset name, number of dataset items, `max_new_tokens`, requested dtype.
- `provenance`: `scorer` (name@version of the metric rows), `generated_at` (UTC), `git_sha` and
  `dirty` of the machine that ran the aggregate (NOT of the decode), and per cell the git sha and
  dirty flag of the run's last session (null when the run directory does not exist).
- `cells`: one entry per cell of the spec, in spec order: ids, model and its revision, setting
  (the slug), seed, tag, the spec's `limit`, `total` (samples the cell should have: the dataset
  after its `limit`), `done` (samples with a result.json), `scored` (its metrics file exists and
  its rows are of this cell) and `n_scored` (samples in those rows). A cell with `done < total`
  is partial; one with `n_scored != done` has stale metrics (re-run `score`).
- `summary` and `paired`: the rows of summary.csv and paired.csv with the same columns, as
  numbers (not rounded to the CSV's 6 significant digits) or null.
- `per_sample`: one entry per scored sample with its own rates (`aggregate.per_sample_rows`).
- `provisional`: every metric here is provisional and unreviewed by a human.

All of it is derived from the scored rows and the run directories; it holds no claim of its own.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dllm_planners.analysis.aggregate import SUMMARY_COLUMNS, per_sample_rows
from dllm_planners.analysis.paired import PAIRED_COLUMNS
from dllm_planners.bench.plan import DEFAULT_RUNS_DIR, done_ids
from dllm_planners.bench.spec import ExperimentSpec, expand, select_items
from dllm_planners.metrics.broken_words import SCORER, cell_tag
from dllm_planners.models.registry import ROOT, load_registry
from dllm_planners.runner import current_session
from dllm_planners.trace.manifest import git_info

REPORT_VERSION = 1
REPORT_NAME = "report.json"
PROVISIONAL_NOTES = (
    "Every metric is provisional [hypothesis]: the definitions of metrics/broken_words.py were "
    "fixed for the H-001 pilot and are not validated against human annotation.",
    "Rates are pooled or macro-averaged as documented in analysis/aggregate.py and "
    "analysis/paired.py; confidence intervals describe prompt-to-prompt variation of this prompt "
    "set and seed only, not a test of H-001.",
    "No conclusion in this file has been reviewed by a human.",
)


def _spec_path(spec: ExperimentSpec) -> str:
    path = Path(spec.path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _manifest(run_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _cells(spec: ExperimentSpec, runs_dir: Path, scored: Mapping[str, int]) -> tuple[list, list]:
    """The `cells` and per-cell provenance entries of the spec, in spec order."""
    registry = load_registry()
    cells: list[dict[str, Any]] = []
    prov: list[dict[str, Any]] = []
    for cell in expand(spec):
        run_dir = runs_dir / cell.run_id
        manifest = _manifest(run_dir)
        model = (manifest or {}).get("model") or {}
        revision = model.get("revision") or registry.get(cell.model, {}).get("revision")
        session = current_session(manifest) if manifest else {}
        cells.append(
            {
                "cell_id": cell.cell_id,
                "run_id": cell.run_id,
                "model": cell.model,
                "revision": revision,
                "setting": cell.slug,
                "seed": cell.seed,
                "tag": cell_tag(cell.slug),
                "limit": cell.limit,
                "total": len(select_items(spec.items, cell.limit)),
                "done": len(done_ids(run_dir)),
                "scored": cell.run_id in scored,
                "n_scored": scored.get(cell.run_id, 0),
            }
        )
        prov.append(
            {
                "run_id": cell.run_id,
                "git_sha": session.get("git_sha"),
                "dirty": session.get("dirty"),
            }
        )
    return cells, prov


def build_report(
    spec: ExperimentSpec,
    rows: Sequence[Mapping[str, Any]],
    *,
    summary: Sequence[Mapping[str, Any]],
    paired: Sequence[Mapping[str, Any]],
    runs_dir: Path | None = None,
    generated_at: str | None = None,
    git: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The report dict. `rows` are the scored metric rows of the spec's current cells (what
    `aggregate` read), `summary` and `paired` the row dicts it wrote to the CSVs."""
    runs_dir = Path(runs_dir) if runs_dir is not None else DEFAULT_RUNS_DIR
    git = git if git is not None else git_info()
    n_scored: dict[str, int] = {}
    for row in rows:
        if row["kind"] == "sample":
            n_scored[row["run_id"]] = n_scored.get(row["run_id"], 0) + 1
    scorers = sorted({str(r["scorer"]) for r in rows if r.get("scorer")})
    cells, cell_prov = _cells(spec, runs_dir, n_scored)
    return {
        "report_version": REPORT_VERSION,
        "experiment": {
            "name": spec.name,
            "description": spec.description,
            "spec_path": _spec_path(spec),
            "spec_sha": spec.spec_sha,
            "dataset_name": spec.dataset_name,
            "dataset_sha": spec.dataset_sha,
            "n_items": len(spec.items),
            "max_new_tokens": spec.max_new_tokens,
            "dtype": spec.dtype,
        },
        "provenance": {
            "scorer": "|".join(scorers) if scorers else SCORER,
            "generated_at": generated_at or datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": git.get("sha"),
            "dirty": git.get("dirty"),
            "cells": cell_prov,
        },
        "cells": cells,
        "summary": [{c: r.get(c) for c in SUMMARY_COLUMNS} for r in summary],
        "paired": [{c: r.get(c) for c in PAIRED_COLUMNS} for r in paired],
        "per_sample": per_sample_rows(rows),
        "provisional": {
            "metric": SCORER,
            "reviewed": False,
            "notes": list(PROVISIONAL_NOTES),
        },
    }


def write_report(results_dir: Path, report: Mapping[str, Any]) -> Path:
    """Write `<results_dir>/report.json` (UTF-8, indented, strict JSON) through a temp file and a
    rename, so a reader never sees a half-written file."""
    path = Path(results_dir) / REPORT_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    os.replace(tmp, path)
    return path
