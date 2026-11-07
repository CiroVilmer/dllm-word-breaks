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
- `definitions`: machine-readable meaning of every rate column of `summary`, `paired` and
  `per_sample` (`columns[table][column]`: `aggregation`, `numerator`, `denominator`, `ci`; counts
  are of words unless stated), and `chart_x_axis` with the reason it is the realized-parallelism
  axis. Built by `rate_definitions()`.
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
from dllm_planners.bench.spec import AR_KIND, ExperimentSpec, expand, select_items
from dllm_planners.metrics.broken_words import SCORER, cell_tag
from dllm_planners.models.registry import ROOT, load_registry
from dllm_planners.runner import current_session
from dllm_planners.trace.manifest import git_info

REPORT_VERSION = 1
REPORT_NAME = "report.json"
FINALIZE_FAILED_NAME = "finalize_failed.json"  # written by bench.execute.finalize on failure
PROVISIONAL_NOTES = (
    "Every metric is provisional [hypothesis]: the definitions of metrics/broken_words.py were "
    "fixed for the H-001 pilot and are not validated against human annotation.",
    "Rates are pooled or macro-averaged as documented in analysis/aggregate.py and "
    "analysis/paired.py; confidence intervals describe prompt-to-prompt variation of this prompt "
    "set and seed only, not a test of H-001.",
    "No conclusion in this file has been reviewed by a human.",
)
AR_CONTROL_NOTE = (
    "AR cells are a control: co-reveal is zero by construction (one token per forward), "
    "not a measured planner effect."
)


CHART_X_AXIS = "kept_tokens_per_reveal_fwd"
CHART_X_AXIS_NOTE = (
    "kept_tokens_per_reveal_fwd counts the tokens that survive to the scored text per forward "
    "that revealed at least one of them, so it is the parallelism the planner realized on the "
    "text that gets scored; generated_tokens_per_decode_nfe is not (full-diffusion models run "
    "every step and are cut at the stop, and Fast-dLLM v2 counts forced reveals in the tokens "
    "but not in the decode NFE), so it is only a cost-per-token reading."
)
_BOOT = "prompt-clustered percentile bootstrap, 95%, 2000 resamples (analysis/aggregate.py)"
_PAIRED_BOOT = "paired percentile bootstrap over the common prompts, 95%, 2000 resamples"
_POOLED = "pooled over words (ratio of sums over the cell's samples)"
_MACRO = "macro average over samples (mean of per-sample rates where defined)"
# rate name -> (aggregation in summary, numerator, denominator, has a CI in summary)
_RATES: dict[str, tuple[str, str, str, bool]] = {
    "oov_rate": (_POOLED, "OOV multi-token words", "OOV-scored multi-token words", True),
    "oov_rate_co": (
        _POOLED,
        "OOV co-revealed multi-token words",
        "OOV-scored co-revealed multi-token words",
        True,
    ),
    "oov_rate_not": (
        _POOLED,
        "OOV not-co-revealed multi-token words",
        "OOV-scored not-co-revealed multi-token words",
        True,
    ),
    "oov_diff": (
        "difference of two pooled rates (oov_rate_co - oov_rate_not)",
        "oov_rate_co - oov_rate_not (a difference of two rates)",
        "n/a",
        True,
    ),
    "dup_rate": (_POOLED, "adjacent duplicate pairs", "adjacent pairs with a duplicate flag", True),
    "dup_rate_co": (
        _POOLED,
        "duplicate pairs sharing a reveal forward",
        "adjacent pairs sharing a reveal forward",
        True,
    ),
    "dup_rate_not": (
        _POOLED,
        "duplicate pairs not sharing a reveal forward",
        "adjacent pairs not sharing a reveal forward",
        True,
    ),
    "combined_rate": (_POOLED, "words that are OOV or a duplicate (once)", "words", True),
    "oov_type_rate": (
        _MACRO,
        "distinct OOV word norms in the sample",
        "distinct norms of OOV-scored multi-token words in the sample",
        True,
    ),
    "combined_type_rate": (
        _MACRO,
        "distinct norms with any OOV or duplicate occurrence in the sample",
        "distinct word norms in the sample",
        True,
    ),
    "kept_tokens_per_reveal_fwd": (
        _POOLED.replace("words", "tokens"),
        "kept tokens (before the first stop token), in tokens",
        "distinct reveal forwards among the kept tokens",
        False,
    ),
    "generated_tokens_per_decode_nfe": (
        _POOLED.replace("words", "tokens"),
        "generated tokens (stop token included), in tokens",
        "decode NFE (forward passes)",
        False,
    ),
}


def _def(aggregation: str, numerator: str, denominator: str, ci: str) -> dict[str, str]:
    return {
        "aggregation": aggregation,
        "numerator": numerator,
        "denominator": denominator,
        "ci": ci,
    }


def rate_definitions() -> dict[str, Any]:
    """The `definitions` block: for every rate column of summary, paired and per_sample, how it
    is aggregated, what its numerator and denominator count, and what its CI is. All provisional
    [hypothesis: the definitions of metrics/broken_words.py are not human-validated]."""
    summary: dict[str, dict[str, str]] = {}
    per_sample: dict[str, dict[str, str]] = {}
    paired: dict[str, dict[str, str]] = {}
    for name, (agg, num, den, has_ci) in _RATES.items():
        summary[name] = _def(agg, num, den, _BOOT if has_ci else "none")
        if not has_ci:
            continue  # no `_lo`/`_hi` columns exist for these
        for suffix, side in (("_lo", "lower"), ("_hi", "upper")):
            summary[name + suffix] = _def(f"{side} bound of the CI of {name}", "n/a", "n/a", _BOOT)
    for name in ("oov_rate", "oov_type_rate", "dup_rate", "combined_rate", "combined_type_rate"):
        _, num, den, _ = _RATES[name]
        per_sample[name] = _def("within one sample (not aggregated)", num, den, "none")
        paired[f"d_{name}"] = _def(
            "macro mean over prompts where both cells' rates are defined of (parallel - reference)",
            f"sum over prompts of the per-prompt difference of {name}",
            f"prompts where {name} is defined in both cells (d_{name}_n)",
            _PAIRED_BOOT,
        )
        for suffix, side in (("_lo", "lower"), ("_hi", "upper")):
            paired[f"d_{name}{suffix}"] = _def(
                f"{side} bound of the CI of d_{name}", "n/a", "n/a", _PAIRED_BOOT
            )
        for suffix, cell in (("_ref", "reference"), ("_par", "parallel")):
            paired[name + suffix] = _def(
                f"macro average of the per-prompt {name} of the {cell} cell, over the same prompts",
                f"sum over prompts of {name}",
                f"prompts where {name} is defined in both cells",
                "none",
            )
    per_sample["kept_tokens_per_reveal_fwd"] = _def(
        "within one sample (not aggregated)",
        _RATES["kept_tokens_per_reveal_fwd"][1],
        _RATES["kept_tokens_per_reveal_fwd"][2],
        "none",
    )
    for suffix, cell in (("_ref", "reference"), ("_par", "parallel")):
        paired[f"kept_tokens_per_reveal_fwd{suffix}"] = _def(
            f"pooled over the common prompts, {cell} cell (ratio of sums)",
            _RATES["kept_tokens_per_reveal_fwd"][1],
            _RATES["kept_tokens_per_reveal_fwd"][2],
            "none",
        )
    return {
        "chart_x_axis": CHART_X_AXIS,
        "chart_x_axis_note": CHART_X_AXIS_NOTE,
        "columns": {"summary": summary, "paired": paired, "per_sample": per_sample},
    }


def _oom(run_dir: Path) -> dict[str, Any] | None:
    """The batch size and batch index an hf-generate cell ran out of memory at (oom.json)."""
    try:
        data = json.loads((run_dir / "oom.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return {"batch_size": data.get("oom_at_batch_size"), "batch_index": data.get("batch_index")}


def oom_notes(cells: Sequence[Mapping[str, Any]]) -> list[str]:
    """One note per cell that ran out of memory: its rows are a biased subset."""
    return [
        f"{c['run_id']} ran out of memory at batch size {c['oom']['batch_size']} (batch "
        f"{c['oom']['batch_index']}): {c['oom']['kept']} of {c['oom']['total']} items kept, the "
        "longest prompts first, so its rows are a biased subset, not comparable with complete "
        "cells."
        for c in cells
        if c.get("oom")
    ]


def provisional_notes(spec: ExperimentSpec) -> list[str]:
    """The provisional notes; a spec with an autoregressive cell adds the control note. Decided
    by the spec's cells (rate kind), so an experiment without one gets exactly the base notes."""
    notes = list(PROVISIONAL_NOTES)
    if any(cell.rate_kind == AR_KIND for cell in expand(spec)):
        notes.append(AR_CONTROL_NOTE)
    return notes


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
        oom = _oom(run_dir)
        if oom is not None:  # additive key, only on cells that ran out of memory
            cells[-1]["oom"] = {**oom, "kept": cells[-1]["done"], "total": cells[-1]["total"]}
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
        "definitions": rate_definitions(),
        "provisional": {
            "metric": SCORER,
            "reviewed": False,
            "notes": provisional_notes(spec) + oom_notes(cells),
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
