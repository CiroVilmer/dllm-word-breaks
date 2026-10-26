"""Aggregates of the broken-word rows (`metrics/broken_words.py`) of one experiment.

- `aggregate(exp)` -> `results/<exp>/summary.csv`: one row per (model, setting, seed) with the
  OOV rate of multi-token words (overall, among co-revealed, among not co-revealed, and the
  difference co - not), the adjacent-duplicate rate (overall and split by whether the pair shares
  a reveal forward), the combined rate (words that are OOV or a duplicate, each counted once) /
  words, the two type-level rates below, and two throughput columns, both pooled over samples
  (ratios of sums):
  - `kept_tokens_per_reveal_fwd`: kept tokens (before the first stop token) / number of distinct
    `reveal_fwd` among them. This is the parallelism the planner realized on the text that gets
    scored: tokens revealed per forward that revealed at least one kept token. It does not count
    forwards that revealed nothing kept, so it is not a cost measure.
  - `generated_tokens_per_decode_nfe`: generated tokens (stop token included) / decode NFE. NOT
    realized parallelism: full-diffusion models run every step and cut at the stop, and Fast-dLLM
    v2 counts forced reveals in the tokens but not in the decode NFE. Use it as a cost-per-token
    reading only.
  Both are blank for traces scored before the `n_kept` columns existed (re-run `score`).
- Type-level rates, MACRO averages over samples (mean of per-sample rates, unlike the pooled
  token-level rates above), so that one degenerate sample repeating a broken word dozens of
  times weighs as one sample, not dozens of words. Word types are keyed on `norm`; excluded
  words are left out, as in every count. Per sample [hypothesis: provisional definitions]:
  - `oov_type_rate`: distinct OOV norms / distinct norms of OOV-scored multi-token words;
  - `combined_type_rate`: distinct broken norms (a type is broken if ANY of its occurrences is
    OOV or an adjacent duplicate) / distinct norms.
  A sample whose denominator is 0 has no rate and is left out of the average.
- 95% CIs: percentile bootstrap clustered by prompt (resample sample ids with replacement,
  `N_RESAMPLES` = 2,000, `random.Random(0)`), for the OOV rates, their difference, the duplicate
  rates (overall, co, not), the combined rate and the two type-level rates. Token-level rates
  are ratios of sums; type-level rates are (sum of per-sample rates) / (samples with a rate). A
  replicate whose denominator is 0 is undefined and left out of its CI; a CI with fewer than
  half of the replicates defined is left blank.
- `aggregate` also writes `results/<exp>/paired.csv`: every cell against its group's
  one-token-per-step reference, prompt by prompt (`analysis/paired.py`).
- `export_annotation(exp, n_flagged, n_random)` -> `results/<exp>/annotation.csv`, blinded.

All definitions are the provisional ones of `metrics/broken_words.py` [hypothesis: not validated
against human annotation]. The CIs describe prompt-to-prompt variation for this prompt set and
seed only; they are not a test of H-001. Stdlib only (numpy is a dev dependency)."""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT, experiment_dir, read_rows
from dllm_planners.metrics.words import EXCLUDED

N_RESAMPLES = 2000
BOOT_SEED = 0
CI_LEVEL = 0.95
LABELS = ("ok", "broken", "duplicated", "foreign", "name_or_number", "unclear")
LABEL_HELP = {
    "ok": "a correct word of the language in this context",
    "broken": "a deformed, truncated or invented word",
    "duplicated": "a word wrongly repeated from the previous word",
    "foreign": "a word of another language (e.g. English) where Spanish is expected",
    "name_or_number": "a proper name, number, code or symbol (not judged)",
    "unclear": "cannot decide",
}

Stat = Callable[[Mapping[str, float]], float | None]
COUNTERS = (
    "words",
    "multi",
    "multi_scored",
    "oov",
    "multi_co",
    "oov_co",
    "multi_not",
    "oov_not",
    "pairs",
    "dups",
    "pairs_co",
    "dups_co",
    "pairs_not",
    "dups_not",
    "broken",
    "n_generated",
    "nfe_decode",
    "n_kept",
    "n_kept_fwds",
    "oov_type_sum",
    "oov_type_n",
    "combined_type_sum",
    "combined_type_n",
)
TYPE_SETS = ("scored", "oov", "words", "broken")


def _ratio(num: str, den: str) -> Stat:
    def stat(t: Mapping[str, float]) -> float | None:
        return t[num] / t[den] if t[den] else None

    return stat


def _diff(t: Mapping[str, float]) -> float | None:
    co, not_co = _ratio("oov_co", "multi_co")(t), _ratio("oov_not", "multi_not")(t)
    return None if co is None or not_co is None else co - not_co


def _combined(t: Mapping[str, float]) -> float | None:
    return t["broken"] / t["words"] if t["words"] else None


BOOT_STATS: dict[str, Stat] = {
    "oov_rate": _ratio("oov", "multi_scored"),
    "oov_rate_co": _ratio("oov_co", "multi_co"),
    "oov_rate_not": _ratio("oov_not", "multi_not"),
    "oov_diff": _diff,
    "dup_rate": _ratio("dups", "pairs"),
    "dup_rate_co": _ratio("dups_co", "pairs_co"),
    "dup_rate_not": _ratio("dups_not", "pairs_not"),
    "combined_rate": _combined,
    "oov_type_rate": _ratio("oov_type_sum", "oov_type_n"),
    "combined_type_rate": _ratio("combined_type_sum", "combined_type_n"),
}
POINT_STATS: dict[str, Stat] = {
    **BOOT_STATS,
    "kept_tokens_per_reveal_fwd": _ratio("n_kept", "n_kept_fwds"),
    "generated_tokens_per_decode_nfe": _ratio("n_generated", "nfe_decode"),
}


def _sum(units: Sequence[Mapping[str, float]]) -> dict[str, float]:
    total: dict[str, float] = defaultdict(float)
    for unit in units:
        for key, value in unit.items():
            total[key] += value
    return total


def bootstrap_replicates(
    units: Mapping[str, Mapping[str, float]],
    stats: Sequence[Stat],
    *,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOT_SEED,
) -> list[list[float | None]]:
    """Cluster bootstrap: `units` maps a prompt (sample id) to its summed counters. Each replicate
    draws len(units) prompts with replacement (ids in sorted order, `random.Random(seed)`), sums
    their counters and applies every stat. Returns one list of replicates per stat."""
    ids = sorted(units)
    rng = random.Random(seed)
    out: list[list[float | None]] = [[] for _ in stats]
    for _ in range(n_resamples):
        total = _sum([units[i] for i in rng.choices(ids, k=len(ids))])
        for j, stat in enumerate(stats):
            out[j].append(stat(total))
    return out


def _quantile(values: Sequence[float], q: float) -> float:
    """Linear interpolation between order statistics (numpy's default method)."""
    xs = sorted(values)
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def percentile_ci(replicates: Sequence[float | None]) -> tuple[float | None, float | None]:
    defined = [r for r in replicates if r is not None]
    if not defined or len(defined) < len(replicates) / 2:
        return None, None
    alpha = (1 - CI_LEVEL) / 2
    return _quantile(defined, alpha), _quantile(defined, 1 - alpha)


def _word_counts(row: Mapping[str, Any]) -> dict[str, float]:
    c = dict.fromkeys(COUNTERS, 0.0)
    if row["skip"] in EXCLUDED:
        return c
    c["words"] = 1
    if row["multi_token"]:
        c["multi"] = 1
    if row["oov"] is not None:
        oov = 1 if row["oov"] else 0
        side = "co" if row["co_revealed"] else "not"
        c["multi_scored"] = 1
        c["oov"] = oov
        c[f"multi_{side}"] = 1
        c[f"oov_{side}"] = oov
    if row["dup"] is not None:
        dup = 1 if row["dup"] else 0
        side = "co" if row["pair_co_revealed"] else "not"
        c["pairs"] = 1
        c["dups"] = dup
        c[f"pairs_{side}"] = 1
        c[f"dups_{side}"] = dup
    # A word that is both OOV and a duplicate is one broken word, counted once.
    c["broken"] = 1 if row["oov"] is True or row["dup"] is True else 0
    return c


def _add_types(types: Mapping[str, set], row: Mapping[str, Any]) -> None:
    """Add one word row to its sample's sets of distinct norms (see the module doc)."""
    if row["skip"] in EXCLUDED:
        return
    norm = row["norm"]
    types["words"].add(norm)
    if row["oov"] is not None:
        types["scored"].add(norm)
        if row["oov"]:
            types["oov"].add(norm)
    if row["oov"] is True or row["dup"] is True:
        types["broken"].add(norm)


def _set_type_counters(unit: dict[str, float], types: Mapping[str, set]) -> None:
    """Store a sample's type-level rates as (rate, defined) counter pairs: summed over samples,
    their ratio is the macro average over the samples that have a rate."""
    for name, num, den in (("oov_type", "oov", "scored"), ("combined_type", "broken", "words")):
        defined = bool(types[den])
        unit[f"{name}_sum"] = len(types[num]) / len(types[den]) if defined else 0.0
        unit[f"{name}_n"] = 1.0 if defined else 0.0


PAIRED_RATES = ("oov_rate", "oov_type_rate", "dup_rate", "combined_rate", "combined_type_rate")


def sample_rates(unit: Mapping[str, float]) -> dict[str, float | None]:
    """The rates of ONE sample (its counters from `cell_units`), None when undefined: token-level
    oov_rate, dup_rate and combined_rate, and the two type-level rates."""
    return {name: BOOT_STATS[name](unit) for name in PAIRED_RATES}


def _fmt(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return value


GROUP_KEYS = ("model", "setting", "seed")
META_KEYS = ("experiment", "run_id", "cell_id", "git_sha", "scorer")
SUMMARY_COLUMNS = (
    *GROUP_KEYS,
    "n_samples",
    "n_words",
    "n_multi_token",
    "n_oov_scored",
    "n_co_revealed",
    "n_not_co_revealed",
    "oov_rate",
    "oov_rate_lo",
    "oov_rate_hi",
    "oov_rate_co",
    "oov_rate_co_lo",
    "oov_rate_co_hi",
    "oov_rate_not",
    "oov_rate_not_lo",
    "oov_rate_not_hi",
    "oov_diff",
    "oov_diff_lo",
    "oov_diff_hi",
    "n_pairs",
    "n_pairs_co",
    "dup_rate",
    "dup_rate_lo",
    "dup_rate_hi",
    "dup_rate_co",
    "dup_rate_co_lo",
    "dup_rate_co_hi",
    "dup_rate_not",
    "dup_rate_not_lo",
    "dup_rate_not_hi",
    "combined_rate",
    "combined_rate_lo",
    "combined_rate_hi",
    "oov_type_rate",
    "oov_type_rate_lo",
    "oov_type_rate_hi",
    "combined_type_rate",
    "combined_type_rate_lo",
    "combined_type_rate_hi",
    "kept_tokens_per_reveal_fwd",
    "generated_tokens_per_decode_nfe",
    *META_KEYS,
)


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _fmt(row.get(k)) for k in columns})
    return path


def cell_units(rows: Sequence[Mapping[str, Any]]) -> tuple[dict, dict, dict]:
    """Per cell (model, setting, seed) key: {sample_id: counters} (type-level counters
    included), the cell's meta fields, and {sample_id: sample row}."""
    units: dict[tuple, dict[str, dict[str, float]]] = defaultdict(dict)
    types: dict[tuple, dict[str, dict[str, set]]] = defaultdict(dict)
    samples: dict[tuple, dict[str, Mapping[str, Any]]] = defaultdict(dict)
    meta: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        key = tuple(row[k] for k in GROUP_KEYS)
        sid = row["sample_id"]
        meta.setdefault(key, {k: row.get(k) for k in META_KEYS})
        unit = units[key].setdefault(sid, dict.fromkeys(COUNTERS, 0.0))
        sets = types[key].setdefault(sid, {name: set() for name in TYPE_SETS})
        if row["kind"] == "sample":
            samples[key][sid] = row
            unit["n_generated"] += row["n_generated"]
            unit["nfe_decode"] += row["nfe_decode"]
            unit["n_kept"] += row.get("n_kept", 0)
            unit["n_kept_fwds"] += row.get("n_kept_fwds", 0)
        elif row["kind"] == "word":
            for name, value in _word_counts(row).items():
                unit[name] += value
            _add_types(sets, row)
    for key, per_sample in units.items():
        for sid, unit in per_sample.items():
            _set_type_counters(unit, types[key][sid])
    return dict(units), meta, dict(samples)


def summary_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One summary dict per (model, setting, seed), sorted by that key."""
    units, meta, _ = cell_units(rows)
    out = []
    for key in sorted(units, key=lambda k: tuple(str(x) for x in k)):
        per_sample = units[key]
        total = _sum(list(per_sample.values()))
        summary: dict[str, Any] = dict(zip(GROUP_KEYS, key, strict=True))
        summary.update(meta[key])
        summary.update(
            n_samples=len(per_sample),
            n_words=int(total["words"]),
            n_multi_token=int(total["multi"]),
            n_oov_scored=int(total["multi_scored"]),
            n_co_revealed=int(total["multi_co"]),
            n_not_co_revealed=int(total["multi_not"]),
            n_pairs=int(total["pairs"]),
            n_pairs_co=int(total["pairs_co"]),
        )
        for name, stat in POINT_STATS.items():
            summary[name] = stat(total)
        reps = bootstrap_replicates(per_sample, list(BOOT_STATS.values()))
        for name, rep in zip(BOOT_STATS, reps, strict=True):
            summary[f"{name}_lo"], summary[f"{name}_hi"] = percentile_ci(rep)
        out.append(summary)
    return out


PER_SAMPLE_COLUMNS = (
    "run_id",
    "sample_id",
    "n_kept",
    "n_kept_fwds",
    "n_words",
    *PAIRED_RATES,
    "kept_tokens_per_reveal_fwd",
)


def per_sample_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One dict per scored sample (all cells, sorted by run id then sample id): its kept-token
    counts and the per-sample rates of `sample_rates` (None when undefined). Same definitions
    as summary.csv, just not pooled: the data behind a per-prompt plot."""
    units, meta, samples = cell_units(rows)
    out = []
    for key in sorted(units, key=lambda k: tuple(str(x) for x in k)):
        for sid in sorted(units[key]):
            unit = units[key][sid]
            out.append(
                {
                    "run_id": meta[key]["run_id"],
                    "sample_id": sid,
                    "n_kept": int(unit["n_kept"]),
                    "n_kept_fwds": int(unit["n_kept_fwds"]),
                    "n_words": samples.get(key, {}).get(sid, {}).get("n_words"),
                    **sample_rates(unit),
                    "kept_tokens_per_reveal_fwd": POINT_STATS["kept_tokens_per_reveal_fwd"](unit),
                }
            )
    return sorted(out, key=lambda r: (str(r["run_id"]), r["sample_id"]))


def aggregate(
    exp: str,
    *,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    cells: Mapping[str, str] | None = None,
    log: Callable[[str], None] | None = None,
    spec: Any = None,
    runs_dir: Path | None = None,
) -> Path:
    """Write results/<exp>/summary.csv and results/<exp>/paired.csv from
    results/<exp>/metrics/*.jsonl; returns the summary path. Pass `cells` ({run_id: cell_id},
    `metrics.broken_words.spec_cells(spec)`) to read only the spec's current cells (the CLI
    always does). `log` gets one line per paired.csv row that is not paired (status != ok).
    With the experiment `spec` (and its `runs_dir`, default runs/), also writes
    results/<exp>/report.json (`analysis/report.py`), the same rows plus the per-sample rates,
    the cell status and the provenance."""
    from dllm_planners.analysis.paired import paired_rows, write_paired_rows  # imports this

    rows = list(read_rows(exp, results_root, cells))
    out = experiment_dir(exp, results_root)
    summary = summary_rows(rows)
    # summary first: a pairing error must not cost the summary
    path = _write_csv(out / "summary.csv", SUMMARY_COLUMNS, summary)
    paired = paired_rows(rows)
    write_paired_rows(out / "paired.csv", paired, log=log)
    if spec is not None:
        from dllm_planners.analysis.report import build_report, write_report

        report = build_report(spec, rows, summary=summary, paired=paired, runs_dir=runs_dir)
        write_report(out, report)
    return path


POOL_COLUMNS = ("stratum", "model", "setting", "seed", "pool_size", "n_selected")
ANNOTATION_COLUMNS = ("key", "word", "context", "label")
KEY_COLUMNS = (
    "key",
    "stratum",
    "reason",
    "experiment",
    "run_id",
    "cell_id",
    "model",
    "setting",
    "seed",
    "sample_id",
    "position",
    "word",
    "norm",
)


def _round_robin(pool: Sequence[Mapping[str, Any]], n: int, rng: random.Random) -> list:
    """Up to n rows spread evenly over conditions (model, setting, seed): each condition's rows
    are shuffled, then one row per condition is taken in turn."""
    by_cond: dict[tuple, list] = defaultdict(list)
    for row in pool:
        by_cond[tuple(str(row[k]) for k in GROUP_KEYS)].append(row)
    queues = []
    for cond in sorted(by_cond):
        rows = list(by_cond[cond])
        rng.shuffle(rows)
        queues.append(rows)
    picked: list = []
    while len(picked) < n and any(queues):
        for queue in queues:
            if queue and len(picked) < n:
                picked.append(queue.pop())
    return picked


def _condition(row: Mapping[str, Any]) -> tuple:
    return tuple(row[k] for k in GROUP_KEYS)


def _pool_rows(
    words: Sequence[Mapping[str, Any]],
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
    chosen: Sequence[tuple[str, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    """Per stratum and condition (model, setting, seed): how many words the stratum's pool holds
    and how many of them went to the sheet. Every condition that has words gets a row in every
    stratum (0 when its pool is empty), so the sampling fractions can be read off directly."""
    conditions = sorted({_condition(r) for r in words}, key=lambda c: tuple(str(x) for x in c))
    rows = []
    for stratum, pool in pools.items():
        in_pool = Counter(_condition(r) for r in pool)
        selected = Counter(_condition(r) for s, r in chosen if s == stratum)
        for cond in conditions:
            rows.append(
                {
                    **dict(zip(GROUP_KEYS, cond, strict=True)),
                    "stratum": stratum,
                    "pool_size": in_pool[cond],
                    "n_selected": selected[cond],
                }
            )
    return rows


def export_annotation(
    exp: str,
    n_flagged: int,
    n_random: int,
    *,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    seed: int = 0,
    cells: Mapping[str, str] | None = None,
) -> Path:
    """Write a blinded annotation sheet and its key.

    Strata: `flagged` (OOV or duplicate words) and `random` (scored multi-token words that are
    neither; the two pools do not overlap). Each stratum is spread evenly over conditions; then
    both are shuffled together, so the sheet does not show the condition and does not label the
    stratum (flagged words can still look broken to the annotator). Keys are opaque
    (seeded random hex); `annotation_key.csv` joins them back to the run, sample, word and
    stratum. Columns of annotation.csv: key, word, context (the sentence from output_text, the
    word marked [[like this]]), label (empty). Allowed labels: ok, broken, duplicated, foreign,
    name_or_number, unclear (described in annotation_labels.txt). Fewer rows are written when a
    pool is smaller than asked. `annotation_pools.csv` lists, per stratum and condition,
    the pool size and how many words went to the sheet (what weighting the recall of a
    stratified sample needs); it names the conditions, so it stays out of the repo like
    the key."""
    if n_flagged < 0 or n_random < 0:
        raise ValueError("n_flagged and n_random must be >= 0")
    words = [r for r in read_rows(exp, results_root, cells) if r["kind"] == "word"]
    flagged = [r for r in words if r["oov"] is True or r["dup"] is True]
    clean = [
        r
        for r in words
        if r["multi_token"] and r["skip"] is None and r["oov"] is False and r["dup"] is not True
    ]
    rng = random.Random(seed)
    chosen = [("flagged", r) for r in _round_robin(flagged, n_flagged, rng)]
    chosen += [("random", r) for r in _round_robin(clean, n_random, rng)]
    pools = _pool_rows(words, {"flagged": flagged, "random": clean}, chosen)
    rng.shuffle(chosen)
    keys: set[str] = set()
    sheet, key_rows = [], []
    for stratum, row in chosen:
        key = f"w{rng.getrandbits(40):010x}"
        while key in keys:
            key = f"w{rng.getrandbits(40):010x}"
        keys.add(key)
        reason = "+".join(n for n in ("oov", "dup") if row[n] is True)
        sheet.append({"key": key, "word": row["word"], "context": row["context"], "label": None})
        key_rows.append({**row, "key": key, "stratum": stratum, "reason": reason})
    out = experiment_dir(exp, results_root)
    _write_csv(out / "annotation_key.csv", KEY_COLUMNS, key_rows)
    _write_csv(out / "annotation_pools.csv", POOL_COLUMNS, pools)
    help_text = "Allowed values of the `label` column of annotation.csv:\n" + "".join(
        f"- {label}: {LABEL_HELP[label]}\n" for label in LABELS
    )
    (out / "annotation_labels.txt").write_text(help_text, encoding="utf-8", newline="\n")
    return _write_csv(out / "annotation.csv", ANNOTATION_COLUMNS, sheet)
