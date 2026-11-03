"""Summary of the `grammar@1` rows (`metrics/grammar.py`).

`aggregate_grammar(exp)` -> `results/<exp>/summary_grammar.csv`: one row per (model, setting,
seed, lang):
- `counted_per_100_words`: counted matches (categories `counted_categories`) / words, pooled over
  samples (a ratio of sums), with the 95% percentile bootstrap CI clustered by prompt of
  `analysis/aggregate.py` (2,000 resamples, `random.Random(0)`);
- `category_counts`: JSON counts of every match by category (counted or not), so another
  category set can be read without a rescore.
Compare within a language only (the decided use; the Spanish and English category sets cover
different rules, see `metrics/grammar.py`).

PROVISIONAL [hypothesis: not validated against human judgement; the CIs describe prompt-to-prompt
variation of one prompt set and seed only]."""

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
from dllm_planners.metrics.grammar import SCORER

SUMMARY_NAME = "summary_grammar.csv"
KEYS = (*GROUP_KEYS, "lang")
META_KEYS = (
    "experiment",
    "run_id",
    "cell_id",
    "git_sha",
    "scorer",
    "lt_version",
    "lt_language",
    "lt_package",
)
SUMMARY_COLUMNS = (
    *KEYS,
    "n_samples",
    "n_words",
    "n_matches",
    "n_counted",
    "counted_per_100_words",
    "counted_per_100_words_lo",
    "counted_per_100_words_hi",
    "counted_categories",
    "category_counts",
    *META_KEYS,
)


def _per100(t: Mapping[str, float]) -> float | None:
    return 100.0 * t["counted"] / t["words"] if t["words"] else None


def summary_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    units: dict[tuple, dict[str, dict[str, float]]] = defaultdict(dict)
    cats: dict[tuple, Counter] = defaultdict(Counter)
    meta: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        key = (*(row[k] for k in GROUP_KEYS), row["lang"])
        meta.setdefault(
            key,
            {
                **{k: row.get(k) for k in META_KEYS},
                "counted_categories": ",".join(row["counted_categories"]),
            },
        )
        units[key][row["sample_id"]] = {
            "words": float(row["n_words"]),
            "matches": float(row["n_matches"]),
            "counted": float(row["n_counted"]),
        }
        cats[key].update(row["category_counts"])
    out = []
    for key, per_sample in units.items():
        total = _sum(list(per_sample.values()))
        summary: dict[str, Any] = dict(zip(KEYS, key, strict=True))
        summary.update(meta[key])
        summary.update(
            n_samples=len(per_sample),
            n_words=int(total["words"]),
            n_matches=int(total["matches"]),
            n_counted=int(total["counted"]),
            counted_per_100_words=_per100(total),
            category_counts=json.dumps(dict(sorted(cats[key].items()))),
        )
        (rep,) = bootstrap_replicates(per_sample, [_per100])
        lo, hi = percentile_ci(rep)
        summary["counted_per_100_words_lo"], summary["counted_per_100_words_hi"] = lo, hi
        out.append(summary)
    return sorted(out, key=lambda s: tuple(str(s[k]) for k in KEYS))


def aggregate_grammar(
    exp: str,
    *,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    cells: Mapping[str, str] | None = None,
) -> Path:
    """Write results/<exp>/summary_grammar.csv from metrics/grammar@1/."""
    rows = list(read_rows(exp, results_root, cells, subdir=SCORER))
    path = experiment_dir(exp, results_root) / SUMMARY_NAME
    return _write_csv(path, SUMMARY_COLUMNS, summary_rows(rows))
