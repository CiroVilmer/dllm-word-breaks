"""Checkpoint 4 analysis (issue #27, planner vs model): the preregistered contrasts of
`specs/comparison_experiment/checkpoint-4/preregistration.md` §3-§7, from typed items rows
(`analysis/items.py` `read_items_csv`). Section 8 (mechanism) is not here: it is written after
the run. CPU only. [hypothesis: not reviewed by a human.]

Fixed by the preregistration:

- Cells (§7): (experiment, setting, lang); roles L2R (`ptau1.0-b16`, cp4), PARD (`ptau0.9-b16`:
  MGSM cp3, FLORES+ cp4, IFEval cp3 or cp4 by the conditional rule), the PARD MGSM replicate
  (cp4, negative control against cp3), k = 1 and threshold 0.9 (cp1), Qwen (`ar-gen-b16`, cp3).
- Signs (§3): Q1 margin_es = score_es(L2R) - score_es(PARD); Q2 = margin_es - margin_en; word
  breaks reversed (PARD - L2R), so positive always means PARD is worse.
  G(X) = (en - es)_X - (en - es)_Qwen; G(PARD) = Q2 + G(L2R).
- Metrics: MGSM and IFEval accuracy in pp (mean `quality_primary` x 100); FLORES+ corpus chrF++
  recomputed per resample; word breaks = (non_word + splice) per 100 `bw_words`, pooled, Zipf
  tau 1.5, IFEval response-language exclusion on word breaks only (§5).
- Labels (§5): paired bootstrap over `pair`, 10,000 resamples, seed 0; effect-first label used,
  no-first label printed beside it; relevant = 95% CI lower bound above the relevance threshold;
  category relevant / present / below δ / reverse / inconclusive; thresholds below.
- Readings (§6, revised 2026-11-20, §13): no table here picks a direction; the team does.
  Reading 1: the FLORES+ Q1 and Q2 score categories pick a row that says what holds in
  translation, plus the extra word-break row when the FLORES+ Spanish word-break margin is
  "present". Reading 2: `threshold_reading`, each contrast's 95% CI read against its relevance
  threshold. Reading 3: `dose`. Reading 4: `decomposition`.
- Sensitivities (§5): Q2 on the log-odds scale (accuracy), and Q1 and Q2 without the pairs
  that reach the token cap.

Choices not fixed by the spec (the agent's, not reviewed):

- `p_relevant`: one-sided bootstrap p of H0 effect <= threshold,
  (1 + #{replicate <= threshold}) / (B + 1) over the defined replicates.
- Predicted side: positive for every Q1, Q2 and word-break contrast (the sign convention).
  The negative control (replicate - cp3) has no predicted side: a significant difference
  either way is "differs".
- Word breaks carry no "relevant" flag (no threshold), so their top category is "present".
- The IFEval exclusion drops a pair when any row of the benchmark (any cell, any language)
  flags it (`table37.exclude_response_language` on all the benchmark's cells together).
- The decomposition runs on the pairs present in all six cells (L2R, PARD, Qwen x es, en), so
  its three bootstraps share every draw; the identity is checked on the estimates and on every
  replicate. It is computed for scores only. The share I / G(PARD) is NaN when G(PARD) is 0;
  its CI uses the replicates where G(PARD) is non-zero, and is undefined when fewer than half
  are.
- The IFEval sensitivity (pairs with `ifeval_has_language_instr` true removed) covers the
  IFEval Q1 and Q2 score contrasts and the pooled MGSM + IFEval ones.
- Rows with a null statistic are dropped and counted; items missing in one cell of a contrast
  are dropped by the bootstrap and counted (`n_unpaired`).
- Rows whose broken words are at a Zipf tau other than 1.5, or from another detector than
  `broken_words@2`, raise.
- `dose`: tokens per forward = sum of `n_content` over sum of `n_content_fwds`; "same output"
  is a proxy from items.csv (equal score statistics and equal `n_content` in L2R and PARD),
  an upper bound on the token-identical share.
- The log-odds contrast is undefined (NaN) when a cell's accuracy is 0 or 1; its CI uses the
  defined replicates.
- A pair counts as truncated when any of its L2R or PARD rows, in either language, has
  `truncated` true.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dllm_planners.analysis import contrasts as C
from dllm_planners.analysis.table37 import (
    ACCEPTED_BW_SCORER,
    exclude_response_language,
    word_break_count,
)

BENCHMARKS = ("mgsm", "flores", "ifeval")
ACCURACY_BENCHMARKS = ("mgsm", "ifeval")
LANGS = ("es", "en")
BW_TAU = 1.5  # §3: Zipf tau of broken_words@2

L2R, PARD, PARD_REP, K1, TAU, QWEN = "l2r", "pard", "pard-rep", "k1", "tau", "qwen"
ROLE_NAMES = {
    L2R: "L2R (threshold-prefix tau 1.0)",
    PARD: "PARD tau 0.9",
    PARD_REP: "PARD tau 0.9, replicate",
    K1: "k = 1",
    TAU: "threshold tau 0.9",
    QWEN: "Qwen2.5-7B-Instruct AR",
}
SETTINGS = {
    L2R: "ptau1.0-b16",
    PARD: "ptau0.9-b16",
    PARD_REP: "ptau0.9-b16",
    K1: "k1-b16",
    TAU: "tau0.9-b16",
    QWEN: "ar-gen-b16",
}
SQUARE_ROLES = (K1, TAU, PARD, L2R)
PARD_IFEVAL_CHOICES = ("cp3", "cp4")

# §5 table "Thresholds, labels and tests", in each metric's own units (accuracy in pp).
ACCURACY, CHRF, WORD_BREAKS = "accuracy_pp", "chrf", "word_breaks"
RELEVANCE_THRESHOLD: dict[str, float | None] = {ACCURACY: 2.0, CHRF: 1.0, WORD_BREAKS: None}
EQUIVALENCE_DELTA: dict[str, float] = {ACCURACY: 5.0, CHRF: 1.0, WORD_BREAKS: 0.25}
UNITS = {ACCURACY: "pp", CHRF: "chrF++", WORD_BREAKS: "breaks per 100 words"}

RELEVANT, PRESENT, BELOW, REVERSE, INCONCLUSIVE, DIFFERS = (
    "relevant",
    "present",
    "below δ",
    "reverse",
    "inconclusive",
    "differs",
)


class MissingCellError(ValueError):
    """A cell (experiment, setting, lang) the analysis needs is absent."""


def cell_sources(pard_ifeval: str) -> dict[tuple[str, str], tuple[str, str]]:
    """(benchmark, role) -> (experiment, setting), §7 and the `--pard-ifeval` rule."""
    if pard_ifeval not in PARD_IFEVAL_CHOICES:
        raise ValueError(f"pard_ifeval must be one of {PARD_IFEVAL_CHOICES}, got {pard_ifeval!r}")
    src: dict[tuple[str, str], tuple[str, str]] = {}
    for bench in BENCHMARKS:
        src[(bench, L2R)] = (f"cp4-dllm-{bench}", SETTINGS[L2R])
        src[(bench, K1)] = (f"cp1-main-{bench}", SETTINGS[K1])
        src[(bench, TAU)] = (f"cp1-main-{bench}", SETTINGS[TAU])
        src[(bench, QWEN)] = (f"cp3-ar-{bench}", SETTINGS[QWEN])
    src[("mgsm", PARD)] = ("cp3-dllm-mgsm", SETTINGS[PARD])
    src[("mgsm", PARD_REP)] = ("cp4-dllm-mgsm", SETTINGS[PARD_REP])
    src[("flores", PARD)] = ("cp4-dllm-flores", SETTINGS[PARD])
    src[("ifeval", PARD)] = (f"{pard_ifeval}-dllm-ifeval", SETTINGS[PARD])
    return src


def _check_bw(rows: Sequence[Mapping[str, Any]], where: str) -> None:
    scored = [r for r in rows if r.get("bw_words") is not None]
    taus = {r["bw_tau"] for r in scored}
    if taus - {BW_TAU}:
        raise ValueError(
            f"{where}: broken words at Zipf tau {sorted(map(str, taus))}, not {BW_TAU}: rebuild "
            "the rows with items.rows_at_tau"
        )
    stamps = {r["bw_scorer"] for r in scored}
    if stamps - {ACCEPTED_BW_SCORER}:
        raise ValueError(
            f"{where}: detector stamp(s) {sorted(map(str, stamps))}, not {ACCEPTED_BW_SCORER!r}"
        )


def select_cells(
    rows_by_experiment: Mapping[str, Sequence[Mapping[str, Any]] | None],
    sources: Mapping[tuple[str, str], tuple[str, str]],
    *,
    allow_missing: bool = False,
) -> tuple[dict[tuple[str, str], list[Mapping[str, Any]]], list[dict[str, str]]]:
    """Rows per (benchmark, role), es and en, from each experiment's typed rows (None = no file).
    A missing file, setting or language raises `MissingCellError`, or with `allow_missing` is
    skipped and listed in the returned `absent` rows."""
    cells: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    absent: list[dict[str, str]] = []
    for (bench, role), (exp, setting) in sources.items():
        rows = rows_by_experiment.get(exp)
        problem = None
        if rows is None:
            problem = f"no items.csv for experiment {exp}"
        else:
            picked = [r for r in rows if r["setting"] == setting and r["lang"] in LANGS]
            langs = {r["lang"] for r in picked}
            if not picked:
                problem = f"experiment {exp} has no rows of setting {setting}"
            elif langs != set(LANGS):
                problem = (
                    f"experiment {exp} setting {setting} lacks lang {sorted(set(LANGS) - langs)}"
                )
            else:
                benches = {r["benchmark"] for r in picked}
                if benches != {bench}:
                    raise ValueError(
                        f"experiment {exp} setting {setting}: benchmark {sorted(benches)}, "
                        f"expected {bench}"
                    )
                _check_bw(picked, f"{exp} {setting}")
                cells[(bench, role)] = picked
        if problem is not None:
            if not allow_missing:
                raise MissingCellError(
                    f"missing cell {bench}/{ROLE_NAMES[role]}: {problem} (use --allow-missing to "
                    "skip it)"
                )
            absent.append(
                {
                    "benchmark": bench,
                    "role": role,
                    "experiment": exp,
                    "setting": setting,
                    "reason": problem,
                }
            )
    return cells, absent


# --- statistics rows ---------------------------------------------------------------------------


def metric_key(bench: str, kind: str) -> str:
    if kind == "wb":
        return WORD_BREAKS
    return CHRF if bench == "flores" else ACCURACY


def metric_for(key: str) -> C.Metric:
    if key == ACCURACY:
        return C.mean_metric("accuracy", scale=100.0, name=ACCURACY)
    if key == CHRF:
        return C.chrf_metric()
    return C.broken_words_per_100()


def _row_stats(row: Mapping[str, Any], bench: str, kind: str) -> tuple[float, ...] | None:
    if kind == "wb":
        wb, words = word_break_count(row), row.get("bw_words")
        return None if wb is None or words is None else (float(wb), float(words))
    if bench == "flores":
        stats = row.get("chrf_stats")
        return None if stats is None else tuple(float(v) for v in stats)
    q = row.get("quality_primary")
    return None if q is None else (float(q),)


@dataclass
class StatRows:
    rows: list[dict[str, Any]]
    strata: dict[str, str]
    dropped_null: int
    excluded_pairs: tuple[str, ...]


def stat_rows(
    cells: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    benches: Sequence[str],
    roles: Sequence[str],
    kind: str,
    *,
    drop_language_instr: bool = False,
    pairs: set[str] | None = None,
) -> StatRows:
    """`contrasts` rows, cell = (role, lang), item = `pair`, over one or more benchmarks (strata =
    benchmark). kind "score" or "wb". Word breaks on IFEval apply the response-language
    exclusion; `drop_language_instr` applies it to scores too (the §5 sensitivity). `pairs`
    restricts to those pair ids."""
    out: list[dict[str, Any]] = []
    strata: dict[str, str] = {}
    dropped = 0
    excluded: set[str] = set()
    for bench in benches:
        all_rows = [r for (b, _), rs in cells.items() if b == bench for r in rs]
        flagged: set[str] = set()
        if bench == "ifeval" and (kind == "wb" or drop_language_instr):
            kept, ex = exclude_response_language(all_rows)
            flagged = {e["pair"] for e in ex}
            excluded |= flagged
        for role in roles:
            for r in cells[(bench, role)]:
                if r["pair"] in flagged or (pairs is not None and r["pair"] not in pairs):
                    continue
                stats = _row_stats(r, bench, kind)
                if stats is None:
                    dropped += 1
                    continue
                if strata.setdefault(r["pair"], bench) != bench:
                    raise ValueError(f"pair {r['pair']!r} sits in two benchmarks")
                out.append(
                    {
                        "item": r["pair"],
                        "cell": (role, r["lang"]),
                        "stats": stats,
                        "seed": r.get("seed"),
                    }
                )
    return StatRows(out, strata, dropped, tuple(sorted(excluded)))


# --- contrast weights --------------------------------------------------------------------------


def q1_weights(kind: str) -> dict[Hashable, float]:
    """Q1, Spanish margin: L2R - PARD on scores, PARD - L2R on word breaks."""
    if kind == "wb":
        return C.difference((PARD, "es"), (L2R, "es"))
    return C.difference((L2R, "es"), (PARD, "es"))


def q2_weights(kind: str) -> dict[Hashable, float]:
    """Q2, interaction = margin_es - margin_en (same per-metric sign as Q1)."""
    if kind == "wb":
        return C.interaction((PARD, "es"), (L2R, "es"), (PARD, "en"), (L2R, "en"))
    return C.interaction((L2R, "es"), (PARD, "es"), (L2R, "en"), (PARD, "en"))


def g_weights(role: str) -> dict[Hashable, float]:
    """G(X) = (en - es)_X - (en - es)_Qwen."""
    return C.interaction((role, "en"), (role, "es"), (QWEN, "en"), (QWEN, "es"))


def control_weights(lang: str) -> dict[Hashable, float]:
    """Negative control: PARD replicate (cp4) - PARD (cp3), one language."""
    return C.difference((PARD_REP, lang), (PARD, lang))


# --- labels ------------------------------------------------------------------------------------


def p_above(replicates: Any, threshold: float) -> float | None:
    """One-sided bootstrap p of H0: effect <= threshold."""
    import numpy as np

    reps = np.asarray(replicates, dtype=np.float64)
    reps = reps[~np.isnan(reps)]
    if reps.size == 0:
        return None
    return float((1 + np.sum(reps - threshold <= 0)) / (reps.size + 1))


def category(effect_first: C.Label, relevant: bool | None, predicted: bool = True) -> str:
    """The derived category from the effect-first label and the relevant flag."""
    if not predicted:
        return {
            C.Label.YES: DIFFERS,
            C.Label.REVERSE: DIFFERS,
            C.Label.NO: BELOW,
        }.get(effect_first, INCONCLUSIVE)
    if relevant:
        return RELEVANT
    return {
        C.Label.YES: PRESENT,
        C.Label.REVERSE: REVERSE,
        C.Label.NO: BELOW,
    }.get(effect_first, INCONCLUSIVE)


AT_LEAST, ABOVE_ZERO_OPEN, ABOVE_ZERO_BELOW, BELOW_THRESHOLD, CANNOT_TELL, BELOW_ZERO = (
    "at least {t}",
    "above 0, size not resolved against {t}",
    "above 0, below {t}",
    "below {t}, 0 not excluded",
    "cannot tell 0 from {t}",
    "below 0",
)


def threshold_reading(
    ci_low: float | None, ci_high: float | None, threshold: float | None, unit: str
) -> str | None:
    """§6 reading 2: the 95% CI against 0 and the relevance threshold. None without a
    threshold or a CI."""
    if threshold is None or ci_low is None or ci_high is None:
        return None
    t = f"{threshold:g} {unit}"
    if ci_low > threshold:
        return AT_LEAST.format(t=t)
    if ci_high < 0:
        return BELOW_ZERO
    if ci_low > 0:
        return (ABOVE_ZERO_BELOW if ci_high < threshold else ABOVE_ZERO_OPEN).format(t=t)
    return (BELOW_THRESHOLD if ci_high < threshold else CANNOT_TELL).format(t=t)


def no_first_text(d: C.Decision) -> str:
    text = d.label.value
    if d.effect_below_delta:
        text += " (effect below δ)"
    return text


def summarize(result: C.ContrastResult, key: str, *, predicted: bool = True) -> dict[str, Any]:
    """Estimate, CIs, SE, n, both labels, the relevant flag and the category of one contrast.
    The predicted side is positive (§3 sign convention)."""
    delta = EQUIVALENCE_DELTA[key]
    threshold = RELEVANCE_THRESHOLD[key] if predicted else None
    ef = C.decide(result, C.Direction.POSITIVE, delta=delta, precedence="effect-first")
    nf = C.decide(result, C.Direction.POSITIVE, delta=delta, precedence="no-first")
    relevant: bool | None = None
    p_rel = None
    reading = None
    if threshold is not None:
        relevant = ef.reason is None and result.ci_low is not None and result.ci_low > threshold
        if result.replicates is not None:
            p_rel = p_above(result.replicates, threshold)
        if ef.reason is None:
            reading = threshold_reading(result.ci_low, result.ci_high, threshold, UNITS[key])
    return {
        "metric": key,
        "unit": UNITS[key],
        "estimate": result.estimate,
        "ci95_low": result.ci_low,
        "ci95_high": result.ci_high,
        "ci90_low": result.eq_low,
        "ci90_high": result.eq_high,
        "se": result.se,
        "p_value": result.p_value,
        "n_items": result.n_units,
        "n_unpaired": sum(len(v) for v in result.dropped.values()),
        "relevance_threshold": threshold,
        "delta": delta,
        "relevant": relevant,
        "p_relevant": p_rel,
        "threshold_reading": reading,
        "label_effect_first": ef.label.value,
        "label_no_first": no_first_text(nf),
        "label_reason": ef.reason,
        "category": category(ef.label, relevant, predicted),
    }


# --- analysis ----------------------------------------------------------------------------------


@dataclass
class Config:
    n_resamples: int = C.N_RESAMPLES
    seed: int = C.BOOT_SEED


def _has(cells: Mapping[tuple[str, str], Any], benches: Iterable[str], roles: Iterable[str]):
    return all((b, r) in cells for b in benches for r in roles)


def _boot(sr: StatRows, weights, key: str, cfg: Config, *, pooled: bool) -> C.ContrastResult:
    return C.bootstrap_contrast(
        sr.rows,
        weights,
        metric_for(key),
        n_resamples=cfg.n_resamples,
        seed=cfg.seed,
        keep_replicates=True,
        strata=sr.strata if pooled else None,
    )


CONTRAST_COLUMNS = (
    "table",
    "scope",
    "question",
    "role",
    "metric",
    "unit",
    "estimate",
    "ci95_low",
    "ci95_high",
    "ci90_low",
    "ci90_high",
    "se",
    "p_value",
    "n_items",
    "n_unpaired",
    "n_dropped_null",
    "n_excluded_pairs",
    "relevance_threshold",
    "delta",
    "relevant",
    "p_relevant",
    "threshold_reading",
    "label_effect_first",
    "label_no_first",
    "label_reason",
    "category",
)

SCORE_ROLE = {
    "flores": "tested",
    "ifeval": "bound",
    "mgsm": "descriptive; bound",
    "mgsm+ifeval": "bound (pooled)",
}
WB_ROLE = {"flores": "tested (secondary)", "ifeval": "descriptive", "mgsm": "descriptive"}


def _scope_benches(scope: str) -> tuple[str, ...]:
    return ACCURACY_BENCHMARKS if scope == "mgsm+ifeval" else (scope,)


def _contrast_row(table, scope, question, role, res, key, sr, *, predicted=True) -> dict:
    return {
        "table": table,
        "scope": scope,
        "question": question,
        "role": role,
        **summarize(res, key, predicted=predicted),
        "n_dropped_null": sr.dropped_null,
        "n_excluded_pairs": len(sr.excluded_pairs),
    }


def q_contrasts(cells, cfg: Config, *, kind: str, sensitivity: bool = False) -> list[dict]:
    """Q1 and Q2 per benchmark (+ the pooled MGSM + IFEval accuracy for scores). With
    `sensitivity`, only IFEval and the pooled scope, without language-instruction pairs."""
    if kind == "wb":
        scopes = list(BENCHMARKS)
    elif sensitivity:
        scopes = ["ifeval", "mgsm+ifeval"]
    else:
        scopes = [*BENCHMARKS, "mgsm+ifeval"]
    table = "word_breaks" if kind == "wb" else ("ifeval_sensitivity" if sensitivity else "scores")
    out = []
    for scope in scopes:
        benches = _scope_benches(scope)
        if not _has(cells, benches, (L2R, PARD)):
            continue
        sr = stat_rows(cells, benches, (L2R, PARD), kind, drop_language_instr=sensitivity)
        key = metric_key(benches[0], kind)
        role = (WB_ROLE if kind == "wb" else SCORE_ROLE)[scope]
        if sensitivity:
            role = "sensitivity"
        for q, w in (("Q1", q1_weights(kind)), ("Q2", q2_weights(kind))):
            res = _boot(sr, w, key, cfg, pooled=len(benches) > 1)
            out.append(_contrast_row(table, scope, q, role, res, key, sr))
    return out


def negative_control(cells, cfg: Config) -> list[dict]:
    """MGSM PARD replicate (cp4) - PARD (cp3), per language, score and word breaks."""
    if not _has(cells, ("mgsm",), (PARD, PARD_REP)):
        return []
    out = []
    for kind in ("score", "wb"):
        sr = stat_rows(cells, ("mgsm",), (PARD, PARD_REP), kind)
        key = metric_key("mgsm", kind)
        for lang in LANGS:
            res = _boot(sr, control_weights(lang), key, cfg, pooled=False)
            out.append(
                _contrast_row(
                    "negative_control",
                    "mgsm",
                    f"replicate - cp3, {lang}",
                    "negative control",
                    res,
                    key,
                    sr,
                    predicted=False,
                )
            )
    return out


DECOMP_COLUMNS = (
    "scope",
    "metric",
    "unit",
    "n_items",
    "g_pard",
    "g_pard_ci95_low",
    "g_pard_ci95_high",
    "g_l2r",
    "g_l2r_ci95_low",
    "g_l2r_ci95_high",
    "interaction",
    "interaction_ci95_low",
    "interaction_ci95_high",
    "identity_gap",
    "identity_max_replicate_gap",
    "identity_ok",
    "share",
    "share_ci95_low",
    "share_ci95_high",
    "share_n_defined",
)
IDENTITY_TOL = 1e-6


def share_interval(
    num: float, den: float, num_reps: Any, den_reps: Any, ci_level: float = C.CI_LEVEL
) -> tuple[float, float | None, float | None, int]:
    """num / den with a percentile CI from paired replicates; NaN-safe (den 0 -> NaN; the CI
    uses replicates with a non-zero finite denominator, None when fewer than half are)."""
    import numpy as np

    share = num / den if den != 0 else math.nan
    n = np.asarray(num_reps, dtype=np.float64)
    d = np.asarray(den_reps, dtype=np.float64)
    ok = np.isfinite(n) & np.isfinite(d) & (d != 0)
    ratios = n[ok] / d[ok]
    if ratios.size == 0 or ratios.size < d.size / 2:
        return share, None, None, int(ratios.size)
    a = (1 - ci_level) / 2
    lo, hi = np.quantile(ratios, [a, 1 - a])
    return share, float(lo), float(hi), int(ratios.size)


def decomposition(cells, cfg: Config) -> list[dict]:
    """G(PARD), G(L2R), I = Q2 and the share I / G(PARD), per benchmark and pooled accuracy."""
    import numpy as np

    out = []
    roles = (L2R, PARD, QWEN)
    for scope in [*BENCHMARKS, "mgsm+ifeval"]:
        benches = _scope_benches(scope)
        if not _has(cells, benches, roles):
            continue
        full = stat_rows(cells, benches, roles, "score")
        by_cell: dict[Any, set[str]] = {}
        for r in full.rows:
            by_cell.setdefault(r["cell"], set()).add(r["item"])
        common = set.intersection(*by_cell.values()) if len(by_cell) == 6 else set()
        if not common:
            continue
        sr = stat_rows(cells, benches, roles, "score", pairs=common)
        key = metric_key(benches[0], "score")
        pooled = len(benches) > 1
        gp = _boot(sr, g_weights(PARD), key, cfg, pooled=pooled)
        gl = _boot(sr, g_weights(L2R), key, cfg, pooled=pooled)
        it = _boot(sr, q2_weights("score"), key, cfg, pooled=pooled)
        gap = gp.estimate - (it.estimate + gl.estimate)
        rep_gap = float(np.nanmax(np.abs(gp.replicates - (it.replicates + gl.replicates))))
        share, lo, hi, n_def = share_interval(
            it.estimate, gp.estimate, it.replicates, gp.replicates
        )
        out.append(
            {
                "scope": scope,
                "metric": key,
                "unit": UNITS[key],
                "n_items": gp.n_units,
                "g_pard": gp.estimate,
                "g_pard_ci95_low": gp.ci_low,
                "g_pard_ci95_high": gp.ci_high,
                "g_l2r": gl.estimate,
                "g_l2r_ci95_low": gl.ci_low,
                "g_l2r_ci95_high": gl.ci_high,
                "interaction": it.estimate,
                "interaction_ci95_low": it.ci_low,
                "interaction_ci95_high": it.ci_high,
                "identity_gap": gap,
                "identity_max_replicate_gap": rep_gap,
                "identity_ok": abs(gap) < IDENTITY_TOL and rep_gap < IDENTITY_TOL,
                "share": share,
                "share_ci95_low": lo,
                "share_ci95_high": hi,
                "share_n_defined": n_def,
            }
        )
    return out


# --- readings (§6) ----------------------------------------------------------------------------

# Row -> (what the FLORES+ labels say, what they do not say).
FLORES_ROWS = {
    1: (
        "In translation, PARD's parallel commits cost Spanish at least 1 chrF++, and more than "
        "they cost English",
        "Translation only: the size in accuracy is reading 2",
    ),
    2: (
        "In translation, PARD's parallel commits cost Spanish at least 1 chrF++; the difference "
        "between the two languages is under 1 chrF++",
        "Translation only: the size in accuracy is reading 2",
    ),
    3: (
        "A cost exists in Spanish translation; it is not shown to reach 1 chrF++",
        "Not evidence of an effect of 2 to 3 accuracy points",
    ),
    4: (
        "In translation, PARD is within 1 chrF++ of L2R in Spanish, and the two languages "
        "differ by less than 1 chrF++",
        "Does not place the MGSM or IFEval deficit in the model: FLORES+ outputs are short and "
        "PARD commits few tokens in parallel there (reading 3)",
    ),
    5: ("Not resolved", "Estimates and intervals only"),
}
TEAM_DECISION = (
    "No row picks the direction: the team decides it with the professor from the four readings "
    "of §6"
)
WB_EXTRA_READING = (
    "The planner affects Spanish text quality even where scores do not move. A rule with PARD's "
    "speed and L2R's break rate becomes a candidate target, subject to the metric's validation"
)


def flores_reading(q1: str | None, q2: str | None, wb_q1: str | None = None) -> dict[str, Any]:
    """§6 reading 1: the row of the FLORES+ Q1 and Q2 score categories (None = absent), plus
    the extra word-break row when the FLORES+ Spanish word-break margin is present. A "present"
    Q1 that is not "relevant" has its own row (3)."""
    if q1 == RELEVANT and q2 in (RELEVANT, PRESENT):
        row = 1
    elif q1 == RELEVANT and q2 == BELOW:
        row = 2
    elif q1 == PRESENT and q2 in (RELEVANT, PRESENT, BELOW):
        row = 3
    elif q1 == BELOW and q2 == BELOW:
        row = 4
    else:
        row = 5
    says, does_not_say = FLORES_ROWS[row]
    extra = wb_q1 == PRESENT
    return {
        "flores_q1": q1,
        "flores_q2": q2,
        "flores_wb_q1": wb_q1,
        "row": row,
        "says": says,
        "does_not_say": does_not_say,
        "direction": TEAM_DECISION,
        "word_break_row": extra,
        "word_break_reading": WB_EXTRA_READING if extra else None,
    }


DOSE_COLUMNS = (
    "benchmark",
    "lang",
    "n_pairs",
    "tokens_per_forward_l2r",
    "tokens_per_forward_pard",
    "share_same_output_proxy",
)


def _tokens_per_forward(rows: Sequence[Mapping[str, Any]]) -> float | None:
    pairs = [
        (r["n_content"], r["n_content_fwds"])
        for r in rows
        if r.get("n_content") is not None and r.get("n_content_fwds") is not None
    ]
    fwds = sum(f for _, f in pairs)
    return sum(t for t, _ in pairs) / fwds if fwds else None


def dose(cells) -> list[dict]:
    """§6 reading 3: how much PARD commits in parallel on each benchmark, and how often its
    output can differ from L2R's. Per benchmark and language: tokens per forward of each
    decoder, and the share of pairs whose L2R and PARD rows have equal score statistics and
    equal `n_content` (identical tokens imply both, so it bounds the identical share above)."""
    out = []
    for bench in BENCHMARKS:
        if not _has(cells, (bench,), (L2R, PARD)):
            continue
        for lang in LANGS:
            l2r = {r["pair"]: r for r in cells[(bench, L2R)] if r["lang"] == lang}
            pard = {r["pair"]: r for r in cells[(bench, PARD)] if r["lang"] == lang}
            common = sorted(set(l2r) & set(pard))
            same = sum(
                1
                for p in common
                if _row_stats(l2r[p], bench, "score") == _row_stats(pard[p], bench, "score")
                and l2r[p].get("n_content") == pard[p].get("n_content")
            )
            out.append(
                {
                    "benchmark": bench,
                    "lang": lang,
                    "n_pairs": len(common),
                    "tokens_per_forward_l2r": _tokens_per_forward(list(l2r.values())),
                    "tokens_per_forward_pard": _tokens_per_forward(list(pard.values())),
                    "share_same_output_proxy": same / len(common) if common else None,
                }
            )
    return out


# --- sensitivities (§5) ------------------------------------------------------------------------

LOGODDS_COLUMNS = (
    "scope",
    "question",
    "n_items",
    "log_odds",
    "ci95_low",
    "ci95_high",
    "additive_pp",
    "same_sign",
    "n_defined",
)


def logit_metric() -> C.Metric:
    """log(p / (1 - p)) of a cell's accuracy p (stats = (correct,)); NaN when p is 0 or 1."""

    def agg(sums: Any, n: Any) -> Any:
        import numpy as np

        p = sums[:, 0] / n
        ok = (p > 0) & (p < 1)
        safe = np.where(ok, p, 0.5)
        return np.where(ok, np.log(safe / (1 - safe)), np.nan)

    return C.Metric("logit_accuracy", 1, "log_odds", agg)


def logodds_sensitivity(cells, cfg: Config) -> list[dict]:
    """Q2 on the log-odds scale, MGSM and IFEval: the es and en baselines differ, so an
    interaction in pp can change sign on another scale. `same_sign` compares it with the
    additive estimate. Q1 is not here: a single difference keeps its sign on any scale."""
    out = []
    for bench in ACCURACY_BENCHMARKS:
        if not _has(cells, (bench,), (L2R, PARD)):
            continue
        sr = stat_rows(cells, (bench,), (L2R, PARD), "score")
        w = q2_weights("score")
        res = C.bootstrap_contrast(
            sr.rows, w, logit_metric(), n_resamples=cfg.n_resamples, seed=cfg.seed
        )
        add = _boot(sr, w, ACCURACY, cfg, pooled=False).estimate
        defined = not math.isnan(res.estimate)
        out.append(
            {
                "scope": bench,
                "question": "Q2",
                "n_items": res.n_units,
                "log_odds": res.estimate,
                "ci95_low": res.ci_low,
                "ci95_high": res.ci_high,
                "additive_pp": add,
                "same_sign": (res.estimate > 0) == (add > 0) if defined and add != 0 else None,
                "n_defined": res.n_defined,
            }
        )
    return out


def truncated_pairs(cells, bench: str) -> set[str]:
    return {r["pair"] for role in (L2R, PARD) for r in cells[(bench, role)] if r.get("truncated")}


def truncation_sensitivity(cells, cfg: Config) -> list[dict]:
    """Q1 and Q2 on scores, per benchmark, without the pairs that reach the token cap in any
    L2R or PARD row: a few over-long outputs can carry a corpus chrF++ or accuracy margin."""
    out = []
    for bench in BENCHMARKS:
        if not _has(cells, (bench,), (L2R, PARD)):
            continue
        cut = truncated_pairs(cells, bench)
        keep = {r["pair"] for role in (L2R, PARD) for r in cells[(bench, role)]} - cut
        if not keep:
            continue
        sr = stat_rows(cells, (bench,), (L2R, PARD), "score", pairs=keep)
        key = metric_key(bench, "score")
        for q, w in (("Q1", q1_weights("score")), ("Q2", q2_weights("score"))):
            res = _boot(sr, w, key, cfg, pooled=False)
            row = _contrast_row("truncation_sensitivity", bench, q, "sensitivity", res, key, sr)
            row["n_excluded_pairs"] = len(cut)
            out.append(row)
    return out


# --- descriptive -------------------------------------------------------------------------------

SQUARE_COLUMNS = (
    "benchmark",
    "lang",
    "role",
    "experiment",
    "setting",
    "score",
    "unit",
    "n_score",
    "word_breaks_per_100",
    "n_word_breaks",
)
LENGTH_COLUMNS = (
    "benchmark",
    "role",
    "experiment",
    "setting",
    "lang",
    "n_items",
    "mean_n_generated",
    "mean_n_content",
    "mean_out_words",
    "share_truncated",
)


def _score(rows: Sequence[Mapping[str, Any]], bench: str) -> tuple[float | None, int]:
    stats = [s for r in rows if (s := _row_stats(r, bench, "score")) is not None]
    if not stats:
        return None, 0
    if bench == "flores":
        summed = [[sum(col) for col in zip(*stats, strict=True)]]
        return float(C.chrf_f_score(summed)[0]), len(stats)
    return 100.0 * sum(s[0] for s in stats) / len(stats), len(stats)


def square(cells, sources) -> list[dict]:
    """Order x parallelism square (k1, tau, PARD, L2R): score and word breaks per cell."""
    out = []
    for bench in BENCHMARKS:
        bench_rows = [r for (b, _), rs in cells.items() if b == bench for r in rs]
        flagged: set[str] = set()
        if bench == "ifeval":
            flagged = {e["pair"] for e in exclude_response_language(bench_rows)[1]}
        for lang in LANGS:
            for role in SQUARE_ROLES:
                if (bench, role) not in cells:
                    continue
                rows = [r for r in cells[(bench, role)] if r["lang"] == lang]
                score, n_score = _score(rows, bench)
                wb = [
                    s
                    for r in rows
                    if r["pair"] not in flagged and (s := _row_stats(r, bench, "wb")) is not None
                ]
                words = sum(s[1] for s in wb)
                exp, setting = sources[(bench, role)]
                out.append(
                    {
                        "benchmark": bench,
                        "lang": lang,
                        "role": role,
                        "experiment": exp,
                        "setting": setting,
                        "score": score,
                        "unit": UNITS[metric_key(bench, "score")],
                        "n_score": n_score,
                        "word_breaks_per_100": 100 * sum(s[0] for s in wb) / words
                        if words
                        else None,
                        "n_word_breaks": len(wb),
                    }
                )
    return out


def _mean(values: Iterable[Any]) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def lengths(cells, sources) -> list[dict]:
    """Mean generated and content tokens, mean output words, share truncated, per cell and
    language."""
    out = []
    for (bench, role), rows in sorted(cells.items()):
        exp, setting = sources[(bench, role)]
        for lang in LANGS:
            part = [r for r in rows if r["lang"] == lang]
            trunc = [r["truncated"] for r in part if r.get("truncated") is not None]
            out.append(
                {
                    "benchmark": bench,
                    "role": role,
                    "experiment": exp,
                    "setting": setting,
                    "lang": lang,
                    "n_items": len(part),
                    "mean_n_generated": _mean(r.get("n_generated") for r in part),
                    "mean_n_content": _mean(r.get("n_content") for r in part),
                    "mean_out_words": _mean(r.get("out_words") for r in part),
                    "share_truncated": sum(trunc) / len(trunc) if trunc else None,
                }
            )
    return out


TOKEN_IDENTITY_NOTE = (
    "Token identity between L2R and PARD cannot be computed from items.csv (it holds no token "
    "ids). It belongs to the exploratory mechanism analysis (preregistration §8), from the run "
    "directories; "
    "scripts/batch_agreement.py refuses two runs with different settings. The dose table gives "
    "an upper bound of the identical share."
)


def analyze(
    cells: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    sources: Mapping[tuple[str, str], tuple[str, str]],
    cfg: Config | None = None,
) -> dict[str, Any]:
    """Every table of the checkpoint 4 analysis (§3-§7)."""
    cfg = cfg or Config()
    scores = q_contrasts(cells, cfg, kind="score")
    wb = q_contrasts(cells, cfg, kind="wb")

    def cat(rows, q):
        hit = [r for r in rows if r["scope"] == "flores" and r["question"] == q]
        return hit[0]["category"] if hit else None

    return {
        "scores": scores,
        "word_breaks": wb,
        "ifeval_sensitivity": q_contrasts(cells, cfg, kind="score", sensitivity=True),
        "negative_control": negative_control(cells, cfg),
        "decomposition": decomposition(cells, cfg),
        "flores_reading": flores_reading(cat(scores, "Q1"), cat(scores, "Q2"), cat(wb, "Q1")),
        "dose": dose(cells),
        "logodds_sensitivity": logodds_sensitivity(cells, cfg),
        "truncation_sensitivity": truncation_sensitivity(cells, cfg),
        "square": square(cells, sources),
        "lengths": lengths(cells, sources),
    }


__all__ = [
    "BENCHMARKS",
    "CONTRAST_COLUMNS",
    "Config",
    "DECOMP_COLUMNS",
    "DOSE_COLUMNS",
    "EQUIVALENCE_DELTA",
    "FLORES_ROWS",
    "LENGTH_COLUMNS",
    "LOGODDS_COLUMNS",
    "MissingCellError",
    "RELEVANCE_THRESHOLD",
    "SQUARE_COLUMNS",
    "TOKEN_IDENTITY_NOTE",
    "analyze",
    "category",
    "cell_sources",
    "decomposition",
    "dose",
    "flores_reading",
    "g_weights",
    "lengths",
    "logodds_sensitivity",
    "negative_control",
    "q1_weights",
    "q2_weights",
    "q_contrasts",
    "select_cells",
    "share_interval",
    "square",
    "stat_rows",
    "summarize",
    "threshold_reading",
    "truncation_sensitivity",
]
