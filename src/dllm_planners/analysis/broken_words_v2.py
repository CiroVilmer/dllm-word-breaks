"""Aggregates and the annotation sheet of the `broken_words@2` rows (`metrics/broken_words_v2.py`).

- `aggregate_v2(exp)` -> `results/<exp>/summary_broken_words_v2.csv`: one row per (model, setting,
  seed, lang, tau), for every tau the rows carry (`by_tau`). Rates are per 100 words and pooled
  over samples (ratios of sums):
  - `broken_per_100_words`: broken words / scored words (every word not excluded);
  - `broken_per_100_multi`: broken multi-token words / multi-token words;
  - per subtype (primary subtype, so they add up to the broken count): `non_word`, `splice`,
    `duplicate` per 100 words; `truncation` (a sub-label of non_word) and `foreign` (not broken)
    per 100 words too. `n_duplicate_sentence_start`: duplicates that start a sentence, the ones
    the opt-in `dup_skip_sentence_start` reading would drop.
  95% CIs of the two broken rates: the percentile bootstrap clustered by prompt of
  `analysis/aggregate.py` (2,000 resamples, `random.Random(0)`).
- `export_annotation_v2(exp, lang, ...)` -> `results/<exp>/annotation_v2_<lang>.csv`, blinded,
  with the columns of the v1 sheet (key, word, context, label) and v1's labels; the help text of
  `foreign` names the other language. Strata (one population per gate statistic):
  - `flagged`: broken multi-token words without a skip reason;
  - `random`: the other multi-token words without a skip reason (not broken; foreign ones
    included, so a broken word that was called foreign counts against recall). `flagged` +
    `random` is the population of the gate's recall (scored multi-token words), weighted by
    the pool sizes;
  - `flagged_other`: broken words outside that population (single-token or skipped
    duplicates); they count toward precision only, their unflagged counterparts are never
    sampled.
  `n_flagged` is split between `flagged` and `flagged_other` in proportion to their pools. Key
  and pool sizes go to
  `annotation_key_v2_<lang>.csv` and `annotation_pools_v2_<lang>.csv` (gitignored).

PROVISIONAL [hypothesis: definitions not validated against human annotation; the CIs describe
prompt-to-prompt variation of one prompt set and seed only]. The v1 files (summary.csv,
paired.csv, report.json, annotation.csv) are never written here."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dllm_planners.analysis.aggregate import (
    ANNOTATION_COLUMNS,
    GROUP_KEYS,
    LABELS,
    POOL_COLUMNS,
    _pool_rows,
    _round_robin,
    _sum,
    _write_csv,
    bootstrap_replicates,
    percentile_ci,
)
from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT, experiment_dir
from dllm_planners.metrics.broken_words_v2 import OTHER_LANG, TAU, read_scored_rows, tau_key
from dllm_planners.metrics.words import EXCLUDED

SUMMARY_NAME = "summary_broken_words_v2.csv"
LANG_NAMES = {
    "es": "Spanish",
    "en": "English",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "bn": "Bengali",
    "sw": "Swahili",
    "te": "Telugu",
}
SUBTYPES = ("non_word", "splice", "duplicate")
COUNTERS = (
    "words",
    "multi",
    "broken",
    "broken_multi",
    "non_word",
    "splice",
    "duplicate",
    "truncation",
    "foreign",
    "duplicate_sentence_start",
)
V2_GROUP_KEYS = (*GROUP_KEYS, "lang", "tau")
META_KEYS = ("experiment", "run_id", "cell_id", "git_sha", "scorer")
SUMMARY_COLUMNS = (
    *V2_GROUP_KEYS,
    "n_samples",
    "n_words",
    "n_multi_token",
    "n_broken",
    "n_broken_multi",
    "broken_per_100_words",
    "broken_per_100_words_lo",
    "broken_per_100_words_hi",
    "broken_per_100_multi",
    "broken_per_100_multi_lo",
    "broken_per_100_multi_hi",
    "n_non_word",
    "n_splice",
    "n_duplicate",
    "n_truncation",
    "n_foreign",
    "n_duplicate_sentence_start",
    "non_word_per_100_words",
    "splice_per_100_words",
    "duplicate_per_100_words",
    "truncation_per_100_words",
    "foreign_per_100_words",
    *META_KEYS,
)


def _per100(num: str, den: str):
    def stat(t: Mapping[str, float]) -> float | None:
        return 100.0 * t[num] / t[den] if t[den] else None

    return stat


BOOT_STATS = {
    "broken_per_100_words": _per100("broken", "words"),
    "broken_per_100_multi": _per100("broken_multi", "multi"),
}
POINT_STATS = {
    **BOOT_STATS,
    **{f"{n}_per_100_words": _per100(n, "words") for n in (*SUBTYPES, "truncation", "foreign")},
}


def word_class(row: Mapping[str, Any], tau: float) -> Mapping[str, Any]:
    """The classification fields of a word row at one tau (`by_tau`). A tau the rows were not
    scored at is a ValueError naming the ones they have (rescore with `score --tau`)."""
    try:
        return row["by_tau"][tau_key(tau)]
    except KeyError:
        have = ", ".join(sorted(row["by_tau"]))
        raise ValueError(
            f"the rows were not scored at tau {tau} (they have {have}); rescore with "
            f"`bench.py score --metric broken_words@2 --tau {tau}`"
        ) from None


def word_counts(row: Mapping[str, Any], tau: float) -> dict[str, float]:
    c = dict.fromkeys(COUNTERS, 0.0)
    if row["skip"] in EXCLUDED:
        return c
    cls = word_class(row, tau)
    c["words"] = 1
    multi = bool(row["multi_token"])
    c["multi"] = 1 if multi else 0
    if cls["broken"]:
        c["broken"] = 1
        c["broken_multi"] = 1 if multi else 0
        c[cls["subtype"]] = 1
        if cls["subtype"] == "duplicate" and row.get("dup_sentence_start"):
            c["duplicate_sentence_start"] = 1
    c["truncation"] = 1 if cls["truncation"] is True else 0
    c["foreign"] = 1 if cls["foreign"] is True else 0
    return c


def row_taus(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    """Every tau present in the word rows' `by_tau`, sorted."""
    keys = {k for r in rows if r["kind"] == "word" for k in r["by_tau"]}
    return sorted(float(k) for k in keys)


def summary_rows_v2(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One summary dict per (model, setting, seed, lang, tau), sorted by that key."""
    out = []
    for tau in row_taus(rows):
        units: dict[tuple, dict[str, dict[str, float]]] = defaultdict(dict)
        meta: dict[tuple, dict[str, Any]] = {}
        for row in rows:
            key = (*(row[k] for k in GROUP_KEYS), row["lang"], tau)
            meta.setdefault(key, {k: row.get(k) for k in META_KEYS})
            unit = units[key].setdefault(row["sample_id"], dict.fromkeys(COUNTERS, 0.0))
            if row["kind"] == "word":
                for name, value in word_counts(row, tau).items():
                    unit[name] += value
        for key in units:
            per_sample = units[key]
            total = _sum(list(per_sample.values()))
            summary: dict[str, Any] = dict(zip(V2_GROUP_KEYS, key, strict=True))
            summary.update(meta[key])
            summary.update(
                n_samples=len(per_sample),
                n_words=int(total["words"]),
                n_multi_token=int(total["multi"]),
                n_broken=int(total["broken"]),
                n_broken_multi=int(total["broken_multi"]),
                **{
                    f"n_{n}": int(total[n])
                    for n in (*SUBTYPES, "truncation", "foreign", "duplicate_sentence_start")
                },
            )
            for name, stat in POINT_STATS.items():
                summary[name] = stat(total)
            reps = bootstrap_replicates(per_sample, list(BOOT_STATS.values()))
            for name, rep in zip(BOOT_STATS, reps, strict=True):
                summary[f"{name}_lo"], summary[f"{name}_hi"] = percentile_ci(rep)
            out.append(summary)
    return sorted(out, key=lambda s: tuple(str(s[k]) for k in V2_GROUP_KEYS))


def aggregate_v2(
    exp: str,
    *,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    cells: Mapping[str, str] | None = None,
) -> Path:
    """Write results/<exp>/summary_broken_words_v2.csv from metrics/broken_words@2/*.jsonl."""
    rows = list(read_scored_rows(exp, results_root, cells))
    path = experiment_dir(exp, results_root) / SUMMARY_NAME
    return _write_csv(path, SUMMARY_COLUMNS, summary_rows_v2(rows))


def label_help(lang: str) -> dict[str, str]:
    """v1's label descriptions, with `foreign` naming the sheet's language and the other one."""
    other, this = LANG_NAMES[OTHER_LANG[lang]], LANG_NAMES[lang]
    return {
        "ok": "a correct word of the language in this context",
        "broken": "a deformed, truncated or invented word",
        "duplicated": "a word wrongly repeated from the previous word",
        "foreign": f"a word of another language (e.g. {other}) where {this} is expected",
        "name_or_number": "a proper name, number, code or symbol (not judged)",
        "unclear": "cannot decide",
    }


KEY_COLUMNS_V2 = (
    "key",
    "stratum",
    "reason",
    "tau",
    "experiment",
    "run_id",
    "cell_id",
    "model",
    "setting",
    "seed",
    "lang",
    "sample_id",
    "position",
    "word",
    "norm",
)


def export_annotation_v2(
    exp: str,
    lang: str,
    n_flagged: int,
    n_random: int,
    *,
    tau: float = TAU,
    results_root: Path = DEFAULT_RESULTS_ROOT,
    seed: int = 0,
    cells: Mapping[str, str] | None = None,
) -> Path:
    """Write the blinded sheet of one language (see the module doc); returns its path."""
    if n_flagged < 0 or n_random < 0:
        raise ValueError("n_flagged and n_random must be >= 0")
    if lang not in LANG_NAMES:
        raise ValueError(f"unknown language {lang!r}")
    words = [
        r
        for r in read_scored_rows(exp, results_root, cells)
        if r["kind"] == "word" and r["lang"] == lang and r["skip"] not in EXCLUDED
    ]

    def scored(r: Mapping[str, Any]) -> bool:
        return bool(r["multi_token"]) and r["skip"] is None

    broken = [r for r in words if word_class(r, tau)["broken"]]
    flagged = [r for r in broken if scored(r)]
    other = [r for r in broken if not scored(r)]
    clean = [r for r in words if scored(r) and not word_class(r, tau)["broken"]]
    n_main = round(n_flagged * len(flagged) / len(broken)) if broken else 0
    rng = random.Random(seed)
    chosen = [("flagged", r) for r in _round_robin(flagged, n_main, rng)]
    chosen += [("flagged_other", r) for r in _round_robin(other, n_flagged - n_main, rng)]
    chosen += [("random", r) for r in _round_robin(clean, n_random, rng)]
    pools = _pool_rows(words, {"flagged": flagged, "flagged_other": other, "random": clean}, chosen)
    rng.shuffle(chosen)
    keys: set[str] = set()
    sheet, key_rows = [], []
    for stratum, row in chosen:
        key = f"w{rng.getrandbits(40):010x}"
        while key in keys:
            key = f"w{rng.getrandbits(40):010x}"
        keys.add(key)
        cls = word_class(row, tau)
        reason = cls["subtype"] or ("foreign" if cls["foreign"] else "")
        sheet.append({"key": key, "word": row["word"], "context": row["context"], "label": None})
        key_rows.append({**row, "key": key, "stratum": stratum, "reason": reason, "tau": tau})
    out = experiment_dir(exp, results_root)
    _write_csv(out / f"annotation_key_v2_{lang}.csv", KEY_COLUMNS_V2, key_rows)
    _write_csv(out / f"annotation_pools_v2_{lang}.csv", POOL_COLUMNS, pools)
    helps = label_help(lang)
    help_text = f"Allowed values of the `label` column of annotation_v2_{lang}.csv:\n" + "".join(
        f"- {label}: {helps[label]}\n" for label in LABELS
    )
    (out / f"annotation_labels_v2_{lang}.txt").write_text(help_text, encoding="utf-8", newline="\n")
    return _write_csv(out / f"annotation_v2_{lang}.csv", ANNOTATION_COLUMNS, sheet)
