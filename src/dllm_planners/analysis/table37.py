"""Table 37 (the paper's only decision label) and the checkpoint-0 power recompute, from items rows
(`analysis/items.py`, `results/<exp>/items.csv`). Spec: `specs/comparison_experiment/worker/
prompt-final.md` "Decision and statistics" and "Power recompute"; spec-final §2.8 and Q3a.2;
preregistration §4. Research note: vault/10-research/investigations/2026-11-08-launch-readiness.md
(plan 2026-11-08-launch-readiness, Task 6). [hypothesis: not reviewed by a human.]

- Primary metric (Ciro, 2026-11-10, after the checkpoint 0 pilot): WORD BREAKS = `bw_non_word` +
  `bw_splice` per 100 scored words (`bw_words`); duplicates are left out (subtypes are exclusive,
  duplicate > splice > non_word, so a word counted as a duplicate is never a word break).
  `metric="all"` is the old pooled metric (`bw_broken`, every subtype), kept as a sensitivity.
  Duplicates are reported apart, never inside the label: repetition = `bw_duplicate` per 100
  words, and the loop-sample rate = share of samples whose duplicates are >= `LOOP_DUP_FRACTION`
  (15%) of their scored words (from the rows only: a "run of identical words" needs the text,
  which the rows do not hold). [hypothesis: the 15% cut is a convention, not calibrated.]
  `metric="word_break"` also drops IFEval items that ask for a response language other than
  their own (`exclude_response_language`).
- Contrast (spec-final Q3a.2): Fast-dLLM v2, the metric above per 100 words,
  (BW_es(k_high) - BW_es(k_low)) - (BW_en(k_high) - BW_en(k_low)),
  built with `QUESTIONS["Q3a.2"].build`. "Pooled" = 100 x sum broken / sum words over the UNION
  of the items of MGSM, FLORES+ and IFEval per cell, recomputed on every resample (Ciro,
  2026-11-08, decision 5); the per-benchmark contrasts are printed beside it, descriptive.
  [hypothesis: the pooled rate weighs each benchmark by its scored words, so long-output
  benchmarks dominate it; measurable on the pilot from the per-benchmark rows.]
- Cells: one setting per k, the plain top-k cell of the model (`rate_kind` topk, co-reveal
  grouping; grouping arms at the same k are left out). Zero or several such settings raise
  (e.g. batch 16 and batch 8 cells both present).
- Bootstrap: paired over items (the `pair` id, so es and en of an item are drawn together),
  stratified by benchmark (every resample keeps each benchmark's draw count), 10,000
  resamples, seed 0 (`contrasts.bootstrap_contrast(strata=...)`).
- Label (pooled row only; prompt-final: "the only label in the whole deliverable"): `decide`
  with precedence "no-first", margin 1: "no" if the 90% CI is strictly inside (-1, +1), else
  "yes" if the 95% CI is above 0, "reverse" if below 0, else "inconclusive".
  `effect_below_delta` marks "No (effect below delta)". Per-benchmark rows carry no label.
- Validation status per language (`validation_status`): "validated" iff table 36 gives
  precision >= 0.80 and Cohen's kappa >= 0.60 in that language; "failed validation" when any
  value present misses its bar; "unvalidated" otherwise (controller ruling 2026-11-09).
  Table 36's "absent: ..." and "undefined" read as missing. `exploratory` is True on the
  pooled row when either language failed (prompt-final: "the label is exploratory"), null on
  the unlabelled rows. Recall is never read.
- Rows: split "main" or "sub<N>" only ("pilot" and "full" hold the pilot items); benchmarks
  MGSM, FLORES+ and IFEval only; a pooled contrast with no scored pair raises.
- Zipf tau: the rows' `bw_tau` must equal `tau` (1.5 primary, 2.0 sensitivity); rows of the
  other tau are rebuilt from the stored broken_words@2 rows with `items.rows_at_tau`, never
  rescored.
- Power recompute (`power_recompute`): on the pilot rows (split "pilot"), the same stratified
  bootstrap twice: at the pilot sizes (`se_pilot_pooled`) and with `draw_sizes` = the main n
  per benchmark (MGSM 200, FLORES+ 962, IFEval 491), which gives the SE at the main n
  (`se_full`) including the shift of word weights between benchmarks. For a single stratum this
  is preregistration §4 rule 1, SE_boot x sqrt(n_pilot / n_main) [measured on synthetic rows:
  within 3%, tests/unit/test_table37.py; a hypothesis for real pilot rows]. SDE = (z_{1-alpha/
  (2m)} + z_0.80) x se_full (spec-final §2.8) at m = 1 and m = 5 (the Q3a.2 family), and the
  "No" reach (z_0.95 + z_0.90) x se_full. Printed beside the margin of 1; it stops nothing.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from dllm_planners.analysis import contrasts as C
from dllm_planners.analysis.items import contrast_rows_pooled

MARGIN = 1.0  # word breaks (primary) or broken words per 100 words
# The detector stamp the items rows must carry in `bw_scorer` (`metrics.broken_words_v2.SCORER`).
# ONE place to change when the detector gets a new row stamp/version (see `_check_stamp`).
ACCEPTED_BW_SCORER = "broken_words@2"
METRICS = {"word_break": "word_break_per_100", "all": "broken_per_100"}
DEFAULT_METRIC = "word_break"
LOOP_DUP_FRACTION = 0.15  # a sample is a degenerate loop when duplicates / words >= this
STRATA = ("mgsm", "flores", "ifeval")
MAIN_DRAW_SIZES: dict[str, int] = {"mgsm": 200, "flores": 962, "ifeval": 491}
HOLM_M = 5  # Q3a.2 family (model x benchmark), spec-final Q3a.2
PRECISION_BAR = 0.80
KAPPA_BAR = 0.60
LANGS = ("es", "en")
QUESTION = C.QUESTIONS["Q3a.2"]
_MAIN_SPLIT = re.compile(r"^(main|sub\d+)$")

TABLE_COLUMNS = (
    "scope",
    "model",
    "setting_low",
    "setting_high",
    "tau",
    "estimate",
    "ci90_low",
    "ci90_high",
    "ci95_low",
    "ci95_high",
    "se",
    "n_pairs",
    "n_dropped_null",
    "n_dropped_unpaired",
    "n_excluded_pairs",
    "metric",
    "label",
    "effect_below_delta",
    "reason",
    "exploratory",
    "validation_es",
    "validation_en",
    "n_resamples",
    "seed",
    "margin",
)
DESCRIPTIVE_COLUMNS = (
    "scope",
    "setting",
    "lang",
    "n_samples",
    "words",
    "word_break",
    "word_break_per_100",
    "duplicate",
    "repetition_per_100",
    "loop_samples",
    "loop_sample_rate",
)
SDE_COLUMNS = (
    "contrast",
    "model",
    "setting_low",
    "setting_high",
    "tau",
    "estimate_pilot",
    "se_pilot_pooled",
    "se_full",
    "sde_m1",
    "sde_m5",
    "holm_m",
    "no_reach",
    "margin",
    "n_pilot",
    "n_full",
    "n_pilot_by_stratum",
    "n_full_by_stratum",
    "n_dropped_null",
    "n_excluded_pairs",
    "metric",
    "n_resamples",
    "seed",
)

Status = Literal["unvalidated", "validated", "failed validation"]


def validation_status(precision: float | None, kappa: float | None) -> Status:
    """prompt-final "Validation status of the metric" (controller ruling 2026-11-09, spec over
    brief): "failed validation" when any present value is below its bar (precision 0.80,
    kappa 0.60, both inclusive); "validated" when both are present and pass; "unvalidated"
    otherwise (a value missing and none failing: labels not complete yet)."""
    if (precision is not None and precision < PRECISION_BAR) or (
        kappa is not None and kappa < KAPPA_BAR
    ):
        return "failed validation"
    if precision is not None and kappa is not None:
        return "validated"
    return "unvalidated"


_RANGES = {"precision": (0.0, 1.0), "kappa": (-1.0, 1.0)}


def _validation_value(name: str, value: Any) -> float | None:
    """A table 36 statistic as a number or None. Table 36's strings ("absent: ...", kappa
    "undefined") are None; a numeric string (CSV) is parsed; anything else, or a number out
    of range (precision [0, 1], kappa [-1, 1]), raises ValueError."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text == "undefined" or text.startswith("absent"):
            return None
        try:
            value = float(text)
        except ValueError:
            raise ValueError(f"validation {name}: not a number: {value!r}") from None
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"validation {name}: not a finite number: {value!r}")
    lo, hi = _RANGES[name]
    if not lo <= value <= hi:
        raise ValueError(f"validation {name}: {value} outside [{lo:g}, {hi:g}]")
    return float(value)


def normalize_validation(
    validation: Mapping[str, Any] | None,
) -> dict[str, dict[str, float | None]]:
    """{lang: {"precision": p, "kappa": k}} with every value checked (`_validation_value`);
    a language absent gets None for both. Unknown languages raise."""
    validation = dict(validation or {})
    unknown = sorted(map(str, set(validation) - set(LANGS)))
    if unknown:
        raise ValueError(f"validation: unknown language(s) {unknown}; expected {LANGS}")
    out = {}
    for lang in LANGS:
        stats = validation.get(lang) or {}
        if not isinstance(stats, Mapping):
            raise ValueError(f"validation {lang}: expected an object, got {stats!r}")
        out[lang] = {name: _validation_value(name, stats.get(name)) for name in _RANGES}
    return out


def read_validation(path: Path) -> dict[str, dict[str, float | None]]:
    """A validation file: JSON {lang: {precision, kappa}}, or a CSV of table 36 rows (columns
    `lang`, `precision`, `kappa`; the `analysis/table36.py` row layout, its strings allowed)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        if not {"lang", "precision", "kappa"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: a table 36 CSV needs columns lang, precision, kappa")
        data: dict[str, Any] = {}
        for row in reader:
            if row["lang"] in data:
                raise ValueError(f"{path}: two rows for language {row['lang']!r}")
            data[row["lang"]] = {"precision": row["precision"], "kappa": row["kappa"]}
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as err:
            raise ValueError(f"{path}: not JSON ({err})") from None
        if not isinstance(data, Mapping):
            raise ValueError(f"{path}: expected a JSON object {{lang: {{precision, kappa}}}}")
    return normalize_validation(data)


def is_plain_topk(row: Mapping[str, Any], model: str, ks: Iterable[int] | None = None) -> bool:
    """A row of `model`'s plain top-k cells (rate kind topk, co-reveal grouping; grouping arms
    at the same k are not), optionally at one of `ks`."""
    return (
        row["model"] == model
        and row["rate_kind"] == "topk"
        and row["grouping_rule"] in (None, "co-reveal")
        and (ks is None or row["k"] in tuple(ks))
    )


def _setting(rows: Sequence[Mapping[str, Any]], model: str, k: int) -> str:
    found = {r["setting"] for r in rows if is_plain_topk(r, model, (k,))}
    if len(found) != 1:
        raise ValueError(
            f"{model} k={k}: need exactly one plain top-k (co-reveal) setting, found "
            f"{sorted(found) or 'none'}"
        )
    return found.pop()


def _select(
    rows: Iterable[Mapping[str, Any]],
    *,
    model: str,
    k_low: int,
    k_high: int,
    tau: float,
    langs: Sequence[str] = LANGS,
) -> tuple[list[Mapping[str, Any]], str, str]:
    """The model's rows of the two plain top-k settings in `langs` (table 37: es and en; the H4
    analysis, `analysis/gap_h4.py`, passes more languages), with the benchmark and tau checks."""
    rows = list(rows)
    low, high = _setting(rows, model, k_low), _setting(rows, model, k_high)
    picked = [
        r
        for r in rows
        if r["model"] == model and r["setting"] in (low, high) and r["lang"] in tuple(langs)
    ]
    benches = {r["benchmark"] for r in picked}
    if benches - set(STRATA):
        raise ValueError(
            f"benchmarks {sorted(map(str, benches - set(STRATA)))} are not table 37's "
            f"{STRATA}: filter the rows"
        )
    taus = {r["bw_tau"] for r in picked if r["bw_words"] is not None}
    if taus - {float(tau)}:
        raise ValueError(
            f"rows carry broken words at Zipf tau {sorted(taus)}, not {tau}: rebuild them with "
            "items.rows_at_tau (scripts/table37.py --tau does)"
        )
    return picked, low, high


def _check_metric(metric: str) -> str:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}: {sorted(METRICS)}")
    return metric


def _check_stamp(rows: Sequence[Mapping[str, Any]]) -> None:
    """Rows with broken words must carry `bw_scorer == ACCEPTED_BW_SCORER`: a table never mixes
    detector versions (an unscored row has null counts and is kept for the null-drop count)."""
    found = {r["bw_scorer"] for r in rows if r["bw_words"] is not None}
    if found - {ACCEPTED_BW_SCORER}:
        raise ValueError(
            f"rows carry detector stamp(s) {sorted(map(str, found))}, table 37 accepts only "
            f"{ACCEPTED_BW_SCORER!r} (table37.ACCEPTED_BW_SCORER): rescore and rebuild the rows"
        )


def word_break_count(row: Mapping[str, Any]) -> int | None:
    """non_word + splice of one items row, None when either count is null."""
    a, b = row.get("bw_non_word"), row.get("bw_splice")
    return None if a is None or b is None else int(a) + int(b)


def exclude_response_language(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], list[dict[str, Any]]]:
    """Drop IFEval items that ask for a response language other than the item's own, and the
    pair of each (both languages, every setting), so the paired contrast stays balanced.
    Source of truth: the row's `ifeval_has_language_instr`, set at scoring from the lm-eval doc's
    instruction ids (`language:response_language`, `es:language:response_language` for IFEval_es;
    `scoring/quality.py`); the dataset jsonl does not store instruction ids. In
    `datasets/ifeval-v1.jsonl` no item asks for its own language (`metrics/response_language.py`;
    62 of 1,082 ask for another one [measured 2026-11-02]), so the flag equals "asks for another
    language". An IFEval row with a null flag raises (items rows built without it). Returns
    (kept rows, excluded [{item_id, pair, lang}] of the flagged items, sorted)."""
    flagged: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["benchmark"] != "ifeval":
            continue
        flag = r.get("ifeval_has_language_instr")
        if flag is None:
            raise ValueError(
                f"{r['item_id']}: ifeval_has_language_instr is null, cannot apply the response-"
                "language exclusion: rebuild items.csv (`bench.py rows`)"
            )
        if flag:
            flagged[r["item_id"]] = {"item_id": r["item_id"], "pair": r["pair"], "lang": r["lang"]}
    pairs = {v["pair"] for v in flagged.values()}
    kept = [r for r in rows if not (r["benchmark"] == "ifeval" and r["pair"] in pairs)]
    return kept, sorted(flagged.values(), key=lambda v: v["item_id"])


def _prepare(
    rows: Sequence[Mapping[str, Any]], metric: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rows copied with `bw_word_break`, the stamp checked, and (word_break only) the response-
    language exclusion applied. Returns (rows, excluded items)."""
    _check_metric(metric)
    _check_stamp(rows)
    excluded: list[dict[str, Any]] = []
    if metric == "word_break":
        rows, excluded = exclude_response_language(rows)
    return [{**r, "bw_word_break": word_break_count(r)} for r in rows], excluded


def descriptive(
    rows: Sequence[Mapping[str, Any]], langs: Sequence[str] = LANGS
) -> list[dict[str, Any]]:
    """Per scope (pooled + each benchmark), setting and language: word breaks per 100 words,
    repetition (duplicates per 100 words) and the loop-sample rate (`LOOP_DUP_FRACTION`).
    Descriptive, never labelled. Rows with a null count are skipped. `rows` come from
    `_prepare`. `langs`: the languages, in print order (table 37: es, en)."""
    usable = [
        r
        for r in rows
        if None not in (r["bw_words"], r["bw_word_break"], r["bw_duplicate"]) and r["bw_words"] > 0
    ]
    out = []
    for scope in ("pooled", *STRATA):
        part = usable if scope == "pooled" else [r for r in usable if r["benchmark"] == scope]
        for setting in sorted({r["setting"] for r in part}):
            for lang in langs:
                cell = [r for r in part if r["setting"] == setting and r["lang"] == lang]
                if not cell:
                    continue
                words = sum(r["bw_words"] for r in cell)
                wb = sum(r["bw_word_break"] for r in cell)
                dup = sum(r["bw_duplicate"] for r in cell)
                loops = sum(
                    1 for r in cell if r["bw_duplicate"] >= LOOP_DUP_FRACTION * r["bw_words"]
                )
                out.append(
                    {
                        "scope": scope,
                        "setting": setting,
                        "lang": lang,
                        "n_samples": len(cell),
                        "words": words,
                        "word_break": wb,
                        "word_break_per_100": 100 * wb / words,
                        "duplicate": dup,
                        "repetition_per_100": 100 * dup / words,
                        "loop_samples": loops,
                        "loop_sample_rate": loops / len(cell),
                    }
                )
    return out


SCORE_COLUMNS = (
    "experiment",
    "model",
    "setting",
    "lang",
    "n_items",
    "score",
    "metric",
    "ci95_low",
    "ci95_high",
    "n_resamples",
    "seed",
)
SCORE_MEAN = "mean quality_primary"
SCORE_CHRF = "corpus chrF++"


def _score_ci(values: Any, n_resamples: int, seed: int, chrf: bool) -> tuple[float, float]:
    """Percentile 95% interval of a cell's score from a bootstrap over its items: each resample
    is a multinomial draw of n items with replacement (`numpy.random.default_rng(seed)`); the
    score is the mean (0/1 scores) or corpus chrF++ of the summed sentence statistics."""
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_resamples).astype(np.float64)
    reps = C.chrf_f_score(counts @ values) if chrf else counts @ values / n
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(lo), float(hi)


def quality_scores(
    rows: Iterable[Mapping[str, Any]], *, n_resamples: int = 0, seed: int = C.BOOT_SEED
) -> list[dict[str, Any]]:
    """Task score per experiment, model, setting and language. Descriptive; any split; no label.
    MGSM (exact match) and IFEval (prompt-level strict) rows: the mean of the 0/1
    `quality_primary` over the rows with a score (metric `mean quality_primary`). FLORES+ rows
    (null `quality_primary`, per-sentence `chrf_stats`): corpus chrF++ (0-100) of the summed
    statistics (metric `corpus chrF++`, `contrasts.chrf_f_score`). A row with neither gives
    nothing. With `n_resamples` > 0, `ci95_low`/`ci95_high` are the percentile 95% interval of a
    bootstrap over the cell's items (`_score_ci`, `seed`); otherwise they are null. The source of
    the batch-effect check's MGSM score: `summary.csv` holds no task score."""
    groups: dict[tuple, list[Any]] = {}
    for r in rows:
        if r["quality_primary"] is not None:
            value, metric = float(r["quality_primary"]), SCORE_MEAN
        elif r.get("chrf_stats") is not None:
            value, metric = [float(v) for v in r["chrf_stats"]], SCORE_CHRF
        else:
            continue
        key = (r["experiment"], r["model"], r["setting"], r["lang"], metric)
        groups.setdefault(key, []).append(value)
    out = []
    for key, values in sorted(groups.items()):
        chrf = key[4] == SCORE_CHRF
        if chrf:
            score = float(C.chrf_f_score([[sum(col) for col in zip(*values, strict=True)]])[0])
        else:
            score = sum(values) / len(values)
        lo = hi = None
        if n_resamples > 0:
            lo, hi = _score_ci(values, n_resamples, seed, chrf)
        out.append(
            dict(
                zip(SCORE_COLUMNS[:4], key[:4], strict=True),
                n_items=len(values),
                score=score,
                metric=key[4],
                ci95_low=lo,
                ci95_high=hi,
                n_resamples=n_resamples if n_resamples > 0 else None,
                seed=seed if n_resamples > 0 else None,
            )
        )
    return out


def _weights(model: str, low: str, high: str, lang: str = "es", ref: str = "en") -> dict:
    """(BW_lang(high) - BW_lang(low)) - (BW_ref(high) - BW_ref(low)); table 37: es minus en."""
    return QUESTION.build(
        k_es=(model, high, lang),
        k1_es=(model, low, lang),
        k_en=(model, high, ref),
        k1_en=(model, low, ref),
    )


def _bootstrap(
    rows,
    *,
    model,
    low,
    high,
    n_resamples,
    seed,
    draw_sizes=None,
    metric=DEFAULT_METRIC,
    weights=None,
    stats=None,
    keep_replicates=False,
):
    """Paired bootstrap, stratified by benchmark, of table 37's contrast or, with `weights`
    ({(model, setting, lang): w}), of any contrast of the same cells (the H4 analysis).
    `stats`: the `items.CONTRAST_STATS` layout, default the metric's (`METRICS`)."""
    out, strata, dropped = contrast_rows_pooled(rows, stats or METRICS[metric])
    if not out:
        return None, strata, dropped
    result = C.bootstrap_contrast(
        out,
        weights if weights is not None else _weights(model, low, high),
        C.broken_words_per_100(),
        n_resamples=n_resamples,
        seed=seed,
        strata=strata,
        draw_sizes=draw_sizes,
        keep_replicates=keep_replicates,
    )
    return result, strata, dropped


def table37(
    rows: Iterable[Mapping[str, Any]],
    *,
    model: str,
    k_low: int,
    k_high: int,
    tau: float,
    n_resamples: int = C.N_RESAMPLES,
    seed: int = C.BOOT_SEED,
    validation: Mapping[str, Mapping[str, float | None]] | None = None,
    metric: str = DEFAULT_METRIC,
    details: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Rows `pooled`, `mgsm`, `flores`, `ifeval` (module doc). A benchmark without rows gives a
    row with n_pairs 0 and null numbers. `validation`: {lang: {"precision": p, "kappa": k}}
    from table 36 (`normalize_validation`); a language absent is "unvalidated". Only rows of
    split "main" or "sub<N>" are accepted: "pilot" and "full" (the unsuffixed dataset, which
    holds the pilot items) raise, since the 50 pilot items per benchmark stay out of the main
    analysis (prompt-final "Data"). A pooled contrast with no pair (e.g. broken_words@2 never
    scored, every bw_* null) raises. `metric`: "word_break" (default, primary) or "all" (old
    pooled metric, sensitivity). `details`, when given, is filled with `excluded_items` (the
    response-language exclusion, `exclude_response_language`) and `descriptive`
    (`descriptive` rows)."""
    picked, low, high = _select(rows, model=model, k_low=k_low, k_high=k_high, tau=tau)
    bad = sorted({str(r["split"]) for r in picked if not _MAIN_SPLIT.match(str(r["split"]))})
    if bad:
        raise ValueError(
            f"table 37 is computed on main rows (split 'main' or 'sub<N>'); got split(s) {bad} "
            "('full' and 'pilot' hold the pilot items)"
        )
    picked, excluded = _prepare(picked, metric)
    n_excl_pairs = len({e["pair"] for e in excluded})
    if details is not None:
        details["excluded_items"] = excluded
        details["descriptive"] = descriptive(picked)
    checked = normalize_validation(validation)
    status = {lang: validation_status(**checked[lang]) for lang in LANGS}
    exploratory = "failed validation" in status.values()
    out = []
    for scope in ("pooled", *STRATA):
        part = picked if scope == "pooled" else [r for r in picked if r["benchmark"] == scope]
        res, _, dropped = _bootstrap(
            part,
            model=model,
            low=low,
            high=high,
            n_resamples=n_resamples,
            seed=seed,
            metric=metric,
        )
        row: dict[str, Any] = dict.fromkeys(TABLE_COLUMNS)
        row.update(
            scope=scope,
            model=model,
            setting_low=low,
            setting_high=high,
            tau=float(tau),
            n_pairs=0,
            n_dropped_null=dropped,
            n_dropped_unpaired=0,
            n_excluded_pairs=n_excl_pairs if scope in ("pooled", "ifeval") else 0,
            metric=metric,
            exploratory=exploratory if scope == "pooled" else None,
            validation_es=status["es"],
            validation_en=status["en"],
            n_resamples=n_resamples,
            seed=seed,
            margin=MARGIN,
        )
        if res is None and scope == "pooled":
            raise ValueError(
                f"no pair with broken words for {model} {low}/{high} ({dropped} row(s) with null "
                "bw_*): run `bench.py score --metric broken_words@2` and `bench.py rows` first"
            )
        if res is not None:
            row.update(
                estimate=res.estimate,
                ci90_low=res.eq_low,
                ci90_high=res.eq_high,
                ci95_low=res.ci_low,
                ci95_high=res.ci_high,
                se=res.se,
                n_pairs=res.n_units,
                n_dropped_unpaired=len(set().union(*res.dropped.values())),
            )
            if scope == "pooled":
                dec = C.decide(res, QUESTION.yes_when, delta=MARGIN, precedence="no-first")
                row.update(
                    label=dec.label.value,
                    effect_below_delta=dec.effect_below_delta,
                    reason=dec.reason,
                )
        out.append(row)
    return out


def power_recompute(
    pilot_rows: Iterable[Mapping[str, Any]],
    *,
    model: str,
    k_low: int,
    k_high: int,
    tau: float,
    draw_sizes: Mapping[str, int] = MAIN_DRAW_SIZES,
    n_resamples: int = C.N_RESAMPLES,
    seed: int = C.BOOT_SEED,
    holm_m: int = HOLM_M,
    metric: str = DEFAULT_METRIC,
) -> dict[str, Any]:
    """SDE of the pooled table 37 contrast at the main n from the pilot's stratified bootstrap
    SE (module doc). The strata present must be exactly `draw_sizes`' (a stratum without a draw
    size would silently keep its pilot n), and every selected row must be a pilot row."""
    picked, low, high = _select(pilot_rows, model=model, k_low=k_low, k_high=k_high, tau=tau)
    splits = {r["split"] for r in picked}
    if splits != {"pilot"}:
        raise ValueError(f"power recompute needs pilot rows only (split 'pilot'), got {splits}")
    picked, excluded = _prepare(picked, metric)
    kw = {
        "model": model,
        "low": low,
        "high": high,
        "n_resamples": n_resamples,
        "seed": seed,
        "metric": metric,
    }
    pilot, strata, dropped = _bootstrap(picked, **kw)
    present = set(strata.values())
    if pilot is None or present != set(draw_sizes):
        raise ValueError(
            f"pilot strata {sorted(present)} differ from the draw_sizes strata {sorted(draw_sizes)}"
        )
    full, _, _ = _bootstrap(picked, draw_sizes=dict(draw_sizes), **kw)
    if pilot.se is None or full.se is None:
        raise ValueError("undefined bootstrap SE (too few defined replicates)")
    m1 = C.sde_from_se(full.se, n_tests=1)
    mh = C.sde_from_se(full.se, n_tests=holm_m)
    return {
        "contrast": f"Q3a.2 pooled {metric}, es minus en, k_high minus k_low",
        "model": model,
        "setting_low": low,
        "setting_high": high,
        "tau": float(tau),
        "estimate_pilot": pilot.estimate,
        "se_pilot_pooled": pilot.se,
        "se_full": full.se,
        "sde_m1": m1.sde,
        "sde_m5": mh.sde,
        "holm_m": holm_m,
        "no_reach": m1.no_reach,
        "margin": MARGIN,
        "n_pilot": pilot.n_units,
        "n_full": sum(full.strata_sizes.values()),
        "n_pilot_by_stratum": json.dumps(pilot.strata_items, sort_keys=True),
        "n_full_by_stratum": json.dumps(full.strata_sizes, sort_keys=True),
        "n_dropped_null": dropped,
        "n_excluded_pairs": len({e["pair"] for e in excluded}),
        "metric": metric,
        "n_resamples": n_resamples,
        "seed": seed,
    }


# --- output ------------------------------------------------------------------------------------


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Path:
    """UTF-8 CSV, null -> empty, written through a temp file and a rename."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_cell(row[c]) for c in columns])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8", newline="")
    os.replace(tmp, path)
    return path


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}"


def _ci(lo: float | None, hi: float | None) -> str:
    return "n/a" if lo is None or hi is None else f"[{lo:+.2f}, {hi:+.2f}]"


def label_text(row: Mapping[str, Any]) -> str:
    """The printed label: "No (effect below delta)" for that variant, "(exploratory)" after any
    label when a language failed validation; empty for descriptive rows."""
    if row["label"] is None:
        return ""
    text = row["label"].capitalize()
    if row["effect_below_delta"]:
        text += " (effect below delta)"
    if row["reason"]:
        text += f" ({row['reason']})"
    if row["exploratory"]:
        text += " (exploratory)"
    return text


def markdown(rows: Sequence[Mapping[str, Any]], details: Mapping[str, Any] | None = None) -> str:
    first = rows[0]
    name = "word breaks (non_word + splice)" if first["metric"] == "word_break" else "broken words"
    lines = [
        f"Table 37: {first['model']} {first['setting_high']} vs {first['setting_low']}, rise in "
        f"{name} per 100 words, Spanish minus English (Q3a.2).",
        "",
        "| Scope | Estimate | 90% CI | 95% CI | Pairs | Label | Validation |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['scope']} | {_num(r['estimate'])} | {_ci(r['ci90_low'], r['ci90_high'])} | "
            f"{_ci(r['ci95_low'], r['ci95_high'])} | {r['n_pairs']} | {label_text(r)} | "
            f"es: {r['validation_es']}, en: {r['validation_en']} |"
        )
    dropped = ", ".join(f"{r['scope']} {r['n_dropped_null']}" for r in rows)
    lines += [
        "",
        f"Zipf tau {first['tau']}; paired bootstrap stratified by benchmark, "
        f"{first['n_resamples']} resamples, seed {first['seed']}; margin {first['margin']:g} "
        "per 100 words. Only the pooled row is labelled (No first, then Yes, "
        "Reverse, Inconclusive); the per-benchmark rows are descriptive. Rows dropped for null "
        f"broken words: {dropped}.",
    ]
    if details is not None:
        lines += _details_lines(first, details)
    return "\n".join(lines) + "\n"


def _details_lines(first: Mapping[str, Any], details: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    excluded = details.get("excluded_items") or []
    if first["metric"] == "word_break":
        ids = ", ".join(e["item_id"] for e in excluded) or "none"
        lines += [
            "",
            f"IFEval response-language exclusion: {len(excluded)} item(s) ask for a response "
            f"language other than their own, {first['n_excluded_pairs']} pair(s) dropped from "
            f"the word-break metric. Excluded ids: {ids}.",
        ]
    desc = details.get("descriptive") or []
    if desc:
        lines += [
            "",
            "Repetition (duplicates per 100 words) and loop-sample rate (share of samples whose "
            f"duplicates are >= {LOOP_DUP_FRACTION:.0%} of their words), descriptive, no label:",
            "",
            "| Scope | Setting | Lang | Samples | Word breaks/100 | Repetition/100 | Loops |",
            "|---|---|---|---|---|---|---|",
        ]
        for d in desc:
            lines.append(
                f"| {d['scope']} | {d['setting']} | {d['lang']} | {d['n_samples']} | "
                f"{d['word_break_per_100']:.2f} | {d['repetition_per_100']:.2f} | "
                f"{d['loop_samples']} ({d['loop_sample_rate']:.1%}) |"
            )
    return lines


def sde_lines(power: Mapping[str, Any]) -> list[str]:
    """The printed lines; the first is "SDE m=1: x.xx vs margin 1" (prompt-final)."""
    return [
        f"SDE m=1: {power['sde_m1']:.2f} vs margin {power['margin']:g}",
        f"SDE m={power['holm_m']} (Holm, Q3a.2 family): {power['sde_m5']:.2f}",
        f"No reach (z0.95 + z0.90) x SE: {power['no_reach']:.2f}",
        f"SE pilot {power['se_pilot_pooled']:.4f} -> SE at main n {power['se_full']:.4f} "
        f"(pilot {power['n_pilot_by_stratum']}, main {power['n_full_by_stratum']})",
    ]


__all__ = [
    "ACCEPTED_BW_SCORER",
    "DEFAULT_METRIC",
    "DESCRIPTIVE_COLUMNS",
    "LOOP_DUP_FRACTION",
    "MAIN_DRAW_SIZES",
    "MARGIN",
    "METRICS",
    "SCORE_COLUMNS",
    "SDE_COLUMNS",
    "TABLE_COLUMNS",
    "descriptive",
    "exclude_response_language",
    "is_plain_topk",
    "label_text",
    "markdown",
    "normalize_validation",
    "read_validation",
    "power_recompute",
    "quality_scores",
    "sde_lines",
    "table37",
    "validation_status",
    "word_break_count",
    "write_csv",
]
