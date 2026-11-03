"""Summary of the `language_fidelity@1` rows (`metrics/language_fidelity.py`).

`aggregate_language_fidelity(exp)` -> `results/<exp>/summary_language_fidelity.csv`: one row per
(model, setting, seed, lang, reading, subset), for both readings (`strip_math`, the primary one,
and `lcb`, LCB verbatim) and two subsets: `all` items, and `same_lang` (without the items whose
prompt requests another response language, `requests_other_lang`, e.g. 62 of IFEval's 1,082;
`n_requests_other_lang` counts them in the `all` rows):
- `lpr`: responses whose every kept line passes / responses not skipped (LCB's line-level pass
  rate, a response-level number);
- `line_acc_mean`: mean over non-skipped responses of the share of their lines that pass (LCB's
  `acc`);
- `line_pass_rate`: lines that pass / lines, pooled over responses (ours: per line);
- `n_skipped`: responses with no line of >= 5 words (in no denominator). LCB reports 1.0 for an
  empty set; here the rates are empty instead.
- `fail_labels`: JSON counts of the detected labels of failing lines ("unknown" = probability
  <= 0.3).
95% CIs of the three rates: the percentile bootstrap clustered by prompt of
`analysis/aggregate.py` (2,000 resamples, `random.Random(0)`).

PROVISIONAL [hypothesis: the CIs describe prompt-to-prompt variation of one prompt set and seed
only]."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dllm_planners.analysis.aggregate import (
    GROUP_KEYS,
    _sum,
    _write_csv,
    bootstrap_replicates,
    percentile_ci,
)
from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT, experiment_dir, read_rows
from dllm_planners.metrics.language_fidelity import READINGS, SCORER

SUMMARY_NAME = "summary_language_fidelity.csv"
KEYS = (*GROUP_KEYS, "lang", "reading", "subset")
SUBSETS = ("all", "same_lang")
META_KEYS = ("experiment", "run_id", "cell_id", "git_sha", "scorer", "lid_model", "lid_package")
RATES = ("lpr", "line_acc_mean", "line_pass_rate")
SUMMARY_COLUMNS = (
    *KEYS,
    "n_samples",
    "n_requests_other_lang",
    "n_skipped",
    "n_evaluated",
    "n_pass",
    "n_lines",
    "n_line_errors",
    *(c for r in RATES for c in (r, f"{r}_lo", f"{r}_hi")),
    "fail_labels",
    "threshold",
    "min_words",
    *META_KEYS,
)


def _ratio(num: str, den: str):
    def stat(t: Mapping[str, float]) -> float | None:
        return t[num] / t[den] if t[den] else None

    return stat


STATS = {
    "lpr": _ratio("pass", "evaluated"),
    "line_acc_mean": _ratio("line_acc", "evaluated"),
    "line_pass_rate": _ratio("lines_ok", "lines"),
}


def sample_counts(reading: Mapping[str, Any]) -> dict[str, float]:
    evaluated = not reading["skipped"]
    return {
        "evaluated": 1.0 if evaluated else 0.0,
        "skipped": 0.0 if evaluated else 1.0,
        "pass": 1.0 if reading["response_pass"] else 0.0,
        "line_acc": float(reading["line_acc"]) if evaluated else 0.0,
        "lines": float(reading["n_lines"]),
        "lines_ok": float(reading["n_lines"] - reading["n_line_errors"]),
    }


def summary_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    units: dict[tuple, dict[str, dict[str, float]]] = defaultdict(dict)
    fails: dict[tuple, Counter] = defaultdict(Counter)
    meta: dict[tuple, dict[str, Any]] = {}
    other: dict[tuple, int] = defaultdict(int)
    for row, reading, subset in (
        (row, reading, subset) for row in rows for reading in READINGS for subset in SUBSETS
    ):
        requests_other = bool(row.get("requests_other_lang"))
        if subset == "same_lang" and requests_other:
            continue
        key = (*(row[k] for k in GROUP_KEYS), row["lang"], reading, subset)
        other[key] += int(requests_other)
        meta.setdefault(
            key,
            {
                **{k: row.get(k) for k in META_KEYS},
                "threshold": row["threshold"],
                "min_words": row["min_words"],
            },
        )
        r = row["readings"][reading]
        units[key][row["sample_id"]] = sample_counts(r)
        fails[key].update(line["detected"] for line in r["lines"] if not line["pass"])
    out = []
    for key, per_sample in units.items():
        total = _sum(list(per_sample.values()))
        summary: dict[str, Any] = dict(zip(KEYS, key, strict=True))
        summary.update(meta[key])
        summary.update(
            n_samples=len(per_sample),
            n_requests_other_lang=other[key],
            n_skipped=int(total["skipped"]),
            n_evaluated=int(total["evaluated"]),
            n_pass=int(total["pass"]),
            n_lines=int(total["lines"]),
            n_line_errors=int(total["lines"] - total["lines_ok"]),
            fail_labels=json.dumps(dict(sorted(fails[key].items())), ensure_ascii=False),
        )
        for name, stat in STATS.items():
            summary[name] = stat(total)
        reps = bootstrap_replicates(per_sample, list(STATS.values()))
        for name, rep in zip(STATS, reps, strict=True):
            summary[f"{name}_lo"], summary[f"{name}_hi"] = percentile_ci(rep)
        out.append(summary)
    return sorted(out, key=lambda s: tuple(str(s[k]) for k in KEYS))


def aggregate_language_fidelity(
    exp: str,
    *,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    cells: Mapping[str, str] | None = None,
) -> Path:
    """Write results/<exp>/summary_language_fidelity.csv from metrics/language_fidelity@1/."""
    rows = list(read_rows(exp, results_root, cells, subdir=SCORER))
    path = experiment_dir(exp, results_root) / SUMMARY_NAME
    return _write_csv(path, SUMMARY_COLUMNS, summary_rows(rows))
