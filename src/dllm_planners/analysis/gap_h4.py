"""H4: the word-break rise from k = 1 to k = 4 in five MGSM languages (es, en, de, fr, ru), from
items rows (`results/<exp>/items.csv`) and the per-word broken_words@2 rows. Contract:
`specs/paper_gaps/preregistration.md` §3 (§3.2 outcome, §3.3 test, §3.4 descriptive readings,
§3.6 scores, §3.9 code fixed before the data are read). [hypothesis: not reviewed by a human.]

- Metric: table 37's word_break (non_word + splice per 100 scored words, duplicates excluded),
  ratio of sums over items, at Zipf tau 1.5 (`analysis/table37.py`, its `_prepare` and
  `_bootstrap`). The word-break metric has no human validation ("metric unvalidated").
- Δ_L = rate_L(k_high) - rate_L(k_low) per language; C_L = Δ_L - Δ_en for L in es, de, fr, ru.
  C_es is table 37's MGSM contrast (`excess_rise(lang="es")`).
- Bootstrap: paired over the problem id (`pair`), 10,000 resamples, seed 0, through table 37's
  stratified path (one stratum, MGSM). Only problems present (with broken words) in every
  language and both settings are kept, so every contrast of a model resamples the same sorted
  ids with the same generator: the five language versions of a problem are drawn together.
- Labels: `contrasts.decide_family` over the family of four languages (Holm), direction
  positive (Q3a.2's), margin 1 per 100 words, precedence "no-first". The label read is the
  Holm one (`label_holm`); `effect_below_delta` marks "No (effect below delta)".
- Descriptive, never labelled: per cell the rate with its 95% CI, words, share of multi-token
  words (`bw_multi / bw_words`), duplicates per 100 words and loop-sample rate (table 37's
  `descriptive`), MGSM accuracy (`mgsm_final_correct` = final_answer, `quality_primary` =
  flexible-extract); the rise per 100 multi-token words (`broken_per_100_multi`, every
  subtype); Spearman rho between Δ_L and m_L over the five languages (no p-value).
- Word mix (§3.4): per word token-count group (1, 2, 3+ tokens, the word row's `n_tokens`), word
  breaks per 100 words per language and setting; for C_L a Kitagawa-Oaxaca split into a
  composition part and a within-group part, with English's group rates as the reference and
  with L's. A group with no words in a cell gets rate 0 (as the prototype
  `specs/paper_gaps/evidence/h4_word_mix/decompose.py`); such draws are counted. The share
  (composition / C_L) only for a language labelled "yes"; its CI is over the draws with
  C_L > 0, and the draws with C_L <= 0 are counted and reported.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dllm_planners.analysis import contrasts as C
from dllm_planners.analysis import table37 as T

LANGS = ("es", "en", "de", "fr", "ru")
REF = "en"
FAMILY = ("es", "de", "fr", "ru")
GROUPS = ("1", "2", "3+")
METRIC = "word_break"
_MAIN_SPLIT = re.compile(r"^(main|sub\d+)$")

CELL_COLUMNS = (
    "model",
    "setting",
    "lang",
    "n_samples",
    "words",
    "word_break",
    "word_break_per_100",
    "ci95_low",
    "ci95_high",
    "multi_token_words",
    "multi_token_share",
    "three_plus_share",
    "repetition_per_100",
    "loop_samples",
    "loop_sample_rate",
    "acc_final_answer",
    "n_final_answer",
    "acc_flexible_extract",
    "n_flexible_extract",
    "token_cost_ratio",
)
RISE_COLUMNS = (
    "model",
    "lang",
    "quantity",
    "estimate",
    "ci95_low",
    "ci95_high",
    "se",
    "n_pairs",
)
CONTRAST_COLUMNS = (
    "model",
    "lang",
    "ref",
    "setting_low",
    "setting_high",
    "estimate",
    "ci90_low",
    "ci90_high",
    "ci95_low",
    "ci95_high",
    "se",
    "p_value",
    "p_holm",
    "holm_m",
    "label",
    "label_unadjusted",
    "effect_below_delta",
    "reason",
    "n_pairs",
    "margin",
    "n_resamples",
    "seed",
)
GROUP_COLUMNS = (
    "model",
    "setting",
    "lang",
    "group",
    "words",
    "word_share",
    "word_break",
    "word_break_per_100",
    "ci95_low",
    "ci95_high",
)
PART_COLUMNS = (
    "model",
    "lang",
    "reference",
    "part",
    "estimate",
    "ci95_low",
    "ci95_high",
    "n_draws_used",
    "n_draws_c_le_0",
    "n_draws_empty_group",
)


@dataclass
class Prepared:
    """The model's rows of the two settings in `langs`, restricted to complete problems."""

    rows: list[dict[str, Any]]
    model: str
    low: str
    high: str
    langs: tuple[str, ...]
    pairs: tuple[str, ...]
    dropped_pairs: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


def prepare(
    rows: Iterable[Mapping[str, Any]],
    *,
    model: str,
    k_low: int = 1,
    k_high: int = 4,
    tau: float = 1.5,
    langs: Sequence[str] = LANGS,
) -> Prepared:
    """Select (table 37's `_select` with `langs`), check main split, add `bw_word_break`
    (`_prepare`), and keep only problems with a scored row in every (setting, language) cell."""
    picked, low, high = T._select(
        rows, model=model, k_low=k_low, k_high=k_high, tau=tau, langs=tuple(langs)
    )
    bad = sorted({str(r["split"]) for r in picked if not _MAIN_SPLIT.match(str(r["split"]))})
    if bad:
        raise ValueError(f"H4 is computed on main rows; got split(s) {bad}")
    prepped, _ = T._prepare(picked, METRIC)
    cells = {(s, lang) for s in (low, high) for lang in langs}
    have: dict[str, set] = {}
    for r in prepped:
        if r["bw_words"] is not None and r["bw_word_break"] is not None:
            have.setdefault(r["pair"], set()).add((r["setting"], r["lang"]))
    missing_cells = cells - {c for v in have.values() for c in v}
    if missing_cells:
        raise ValueError(f"{model}: no scored rows for cell(s) {sorted(missing_cells)}")
    complete = sorted(p for p, v in have.items() if v >= cells)
    every = sorted({r["pair"] for r in prepped})
    keep = set(complete)
    return Prepared(
        rows=[r for r in prepped if r["pair"] in keep],
        model=model,
        low=low,
        high=high,
        langs=tuple(langs),
        pairs=tuple(complete),
        dropped_pairs=tuple(p for p in every if p not in keep),
    )


def _boot(prep: Prepared, weights: Mapping, *, stats=None, keep_replicates=False, **kw):
    res, _, _ = T._bootstrap(
        prep.rows,
        model=prep.model,
        low=prep.low,
        high=prep.high,
        metric=METRIC,
        weights=dict(weights),
        stats=stats,
        keep_replicates=keep_replicates,
        n_resamples=kw.get("n_resamples", C.N_RESAMPLES),
        seed=kw.get("seed", C.BOOT_SEED),
    )
    if res is None:
        raise ValueError(f"{prep.model}: no scored pair for {dict(weights)}")
    return res


def excess_rise(
    prep: Prepared, lang: str, ref: str = REF, *, keep_replicates: bool = False, **kw
) -> C.ContrastResult:
    """C_L = (rate_L(high) - rate_L(low)) - (rate_ref(high) - rate_ref(low)): table 37's
    contrast with es replaced by `lang` (`table37._weights`)."""
    return _boot(
        prep,
        T._weights(prep.model, prep.low, prep.high, lang, ref),
        keep_replicates=keep_replicates,
        **kw,
    )


def rise(prep: Prepared, lang: str, *, stats: str | None = None, **kw) -> C.ContrastResult:
    """Δ_L = rate_L(high) - rate_L(low); `stats="broken_per_100_multi"` gives the rise per 100
    multi-token words (every subtype)."""
    m = prep.model
    return _boot(prep, {(m, prep.high, lang): 1.0, (m, prep.low, lang): -1.0}, stats=stats, **kw)


def cell_rate(prep: Prepared, setting: str, lang: str, **kw) -> C.ContrastResult:
    return _boot(prep, {(prep.model, setting, lang): 1.0}, **kw)


def label_family(results: Mapping[str, C.ContrastResult]) -> dict[str, C.Decision]:
    """Holm over the family (one model's four languages), table 37's margin and precedence."""
    return C.decide_family(results, T.QUESTION, delta=T.MARGIN, precedence="no-first")


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman rho (average ranks for ties); None when a side is constant. Description only."""

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                out[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return out

    if len(x) != len(y) or len(x) < 2:
        raise ValueError("spearman needs two sequences of the same length >= 2")
    rx, ry = ranks(list(x)), ranks(list(y))
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return None if sx == 0 or sy == 0 else sxy / (sx * sy)


# --- word mix ----------------------------------------------------------------------------------


def group_of(n_tokens: Any) -> int:
    n = int(n_tokens)
    if n < 1:
        raise ValueError(f"n_tokens {n_tokens!r} < 1")
    return min(n, 3) - 1


def load_word_rows(
    paths: Iterable[Path], *, model: str, settings: Sequence[str]
) -> list[dict[str, Any]]:
    """The word rows (only the fields the word mix needs) of `model` at `settings`."""
    keep = ("sample_id", "setting", "lang", "skip", "n_tokens", "multi_token", "by_tau", "tau")
    out = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["kind"] != "word" or r["model"] != model or r["setting"] not in settings:
                    continue
                out.append({k: r.get(k) for k in keep})
    return out


def group_counts(
    word_rows: Iterable[Mapping[str, Any]], prep: Prepared, *, tau: float = 1.5
) -> dict[tuple[str, str], Any]:
    """{(setting, lang): array [n_pairs, 3 groups, 2]} of (words, word breaks) per problem, in
    `prep.pairs` order. Each cell's totals must equal the items rows' `bw_words` and
    `bw_word_break` (the same words, the same classification)."""
    import numpy as np

    from dllm_planners.analysis.broken_words_v2 import word_counts

    pair_of = {r["item_id"]: r["pair"] for r in prep.rows}
    index = {p: i for i, p in enumerate(prep.pairs)}
    cells = {(s, lang) for s in (prep.low, prep.high) for lang in prep.langs}
    out = {c: np.zeros((len(prep.pairs), len(GROUPS), 2)) for c in cells}
    for r in word_rows:
        key = (r["setting"], r["lang"])
        pair = pair_of.get(r["sample_id"])
        if key not in out or pair is None:
            continue
        c = word_counts(r, tau)
        if not c["words"]:
            continue
        g = group_of(r["n_tokens"])
        a = out[key][index[pair], g]
        a[0] += 1
        a[1] += c["non_word"] + c["splice"]
    for (setting, lang), arr in out.items():
        cell = [r for r in prep.rows if r["setting"] == setting and r["lang"] == lang]
        words = sum(r["bw_words"] for r in cell)
        wb = sum(r["bw_word_break"] for r in cell)
        got_w, got_b = arr[:, :, 0].sum(), arr[:, :, 1].sum()
        if (got_w, got_b) != (words, wb):
            raise ValueError(
                f"{prep.model} {setting} {lang}: word rows give {got_w:g} words / {got_b:g} word "
                f"breaks, items rows {words} / {wb}"
            )
    return out


def _mix(sums: Any) -> tuple[Any, Any, Any]:
    """sums [..., G, 2] -> shares [..., G], group rates per 100 [..., G] (0 when a group is
    empty), empty flag [...]."""
    import numpy as np

    w, b = sums[..., 0], sums[..., 1]
    total = w.sum(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        shares = np.where(total > 0, w / total, 0.0)
        rates = np.where(w > 0, 100.0 * b / w, 0.0)
    return shares, rates, (w == 0).any(axis=-1)


def _parts(lo_l, hi_l, lo_r, hi_r) -> tuple[dict[str, Any], Any]:
    """The decomposition of C_L from summed counts [..., G, 2] of the four cells."""

    def rate(s, r):
        return (s * r).sum(axis=-1)

    (s_ll, r_ll, e1), (s_hl, r_hl, e2) = _mix(lo_l), _mix(hi_l)
    (s_lr, r_lr, e3), (s_hr, r_hr, e4) = _mix(lo_r), _mix(hi_r)
    d_l = rate(s_hl, r_hl) - rate(s_ll, r_ll)
    d_r = rate(s_hr, r_hr) - rate(s_lr, r_lr)
    c = d_l - d_r
    cf_l = rate(s_hl, r_hr) - rate(s_ll, r_lr)  # L's word mix, ref's group rates
    cf_r = rate(s_hr, r_hl) - rate(s_lr, r_ll)  # ref's word mix, L's group rates
    parts = {
        "delta_lang": d_l,
        "delta_ref": d_r,
        "c": c,
        "composition@ref_rates": cf_l - d_r,
        "within@ref_rates": d_l - cf_l,
        "composition@lang_rates": d_l - cf_r,
        "within@lang_rates": cf_r - d_r,
    }
    return parts, e1 | e2 | e3 | e4


def bootstrap_draws(n: int, *, n_resamples: int = C.N_RESAMPLES, seed: int = C.BOOT_SEED) -> Any:
    """[n_resamples, n] draw counts: the same generator and order as `bootstrap_contrast` with
    one stratum (`default_rng([seed, 2, 0])`), so the word-mix replicates share C_L's draws
    (checked in `word_mix` against the contrast's replicates)."""
    import numpy as np

    g = np.random.default_rng([seed, 2, 0])
    idx = g.choice(n, size=(n_resamples, n), replace=True)
    return C._counts(idx, n)


def word_mix(
    counts: Mapping[tuple[str, str], Any],
    prep: Prepared,
    *,
    labels: Mapping[str, str] | None = None,
    contrast_replicates: Mapping[str, Any] | None = None,
    family: Sequence[str] = FAMILY,
    ref: str = REF,
    n_resamples: int = C.N_RESAMPLES,
    seed: int = C.BOOT_SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, bool]]:
    """(group rows, part rows, {lang: draws equal the contrast's}) of §3.4. `labels` (C_L's
    Holm label per language) decides where the share is reported."""
    import numpy as np

    n = len(prep.pairs)
    weights = bootstrap_draws(n, n_resamples=n_resamples, seed=seed)  # [B, n]
    flat = {c: a.reshape(n, -1) for c, a in counts.items()}
    boot = {c: (weights @ f).reshape(n_resamples, len(GROUPS), 2) for c, f in flat.items()}
    full = {c: a.sum(axis=0) for c, a in counts.items()}

    def ci(v):
        v = np.asarray(v)
        v = v[~np.isnan(v)]
        if v.size == 0:
            return None, None
        lo, hi = np.quantile(v, [0.025, 0.975])
        return float(lo), float(hi)

    groups = []
    for setting in (prep.low, prep.high):
        for lang in prep.langs:
            shares, rates, _ = _mix(full[(setting, lang)])
            b_w, b_b = boot[(setting, lang)][..., 0], boot[(setting, lang)][..., 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                b_rates = np.where(b_w > 0, 100.0 * b_b / b_w, np.nan)
            for g, name in enumerate(GROUPS):
                w, b = full[(setting, lang)][g]
                lo, hi = ci(b_rates[:, g])
                groups.append(
                    {
                        "model": prep.model,
                        "setting": setting,
                        "lang": lang,
                        "group": name,
                        "words": int(w),
                        "word_share": float(shares[g]),
                        "word_break": int(b),
                        "word_break_per_100": float(rates[g]) if w > 0 else None,
                        "ci95_low": lo,
                        "ci95_high": hi,
                    }
                )
    parts_out = []
    matched: dict[str, bool] = {}
    for lang in family:
        cells = [(prep.low, lang), (prep.high, lang), (prep.low, ref), (prep.high, ref)]
        point, _ = _parts(*(full[c] for c in cells))
        reps, empty = _parts(*(boot[c] for c in cells))
        c_reps = reps["c"]
        if contrast_replicates is not None and lang in contrast_replicates:
            matched[lang] = bool(np.allclose(c_reps, contrast_replicates[lang], atol=1e-9))
        le0 = int(np.sum(c_reps <= 0))
        n_empty = int(np.sum(empty))
        for ref_name, suffix in (("ref rates (en)", "ref_rates"), ("lang rates", "lang_rates")):
            for part in ("composition", "within"):
                key = f"{part}@{suffix}"
                lo, hi = ci(reps[key])
                parts_out.append(
                    {
                        "model": prep.model,
                        "lang": lang,
                        "reference": ref_name,
                        "part": part,
                        "estimate": float(point[key]),
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "n_draws_used": n_resamples,
                        "n_draws_c_le_0": le0,
                        "n_draws_empty_group": n_empty,
                    }
                )
            if labels is not None and labels.get(lang) == "yes":
                pos = c_reps > 0
                share = reps[f"composition@{suffix}"][pos] / c_reps[pos]
                lo, hi = ci(share)
                parts_out.append(
                    {
                        "model": prep.model,
                        "lang": lang,
                        "reference": ref_name,
                        "part": "share (composition / C_L)",
                        "estimate": float(point[f"composition@{suffix}"] / point["c"]),
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "n_draws_used": int(pos.sum()),
                        "n_draws_c_le_0": le0,
                        "n_draws_empty_group": n_empty,
                    }
                )
    return groups, parts_out, matched


# --- the whole analysis ------------------------------------------------------------------------


def _accuracy(cell: Sequence[Mapping[str, Any]], col: str) -> tuple[float | None, int]:
    vals = [float(r[col]) for r in cell if r.get(col) is not None]
    return (sum(vals) / len(vals) if vals else None), len(vals)


def analyze(
    prep: Prepared,
    counts: Mapping[tuple[str, str], Any] | None = None,
    *,
    family: Sequence[str] = FAMILY,
    ref: str = REF,
    token_cost: Mapping[str, float] | None = None,
    n_resamples: int = C.N_RESAMPLES,
    seed: int = C.BOOT_SEED,
) -> dict[str, Any]:
    """Every H4 table of one model (module doc). `counts` from `group_counts` (None: no word
    mix and no 3+ share)."""
    kw = {"n_resamples": n_resamples, "seed": seed}
    desc = {
        (d["setting"], d["lang"]): d
        for d in T.descriptive(prep.rows, prep.langs)
        if d["scope"] == "pooled"
    }
    cells = []
    for setting in (prep.low, prep.high):
        for lang in prep.langs:
            cell = [r for r in prep.rows if r["setting"] == setting and r["lang"] == lang]
            res = cell_rate(prep, setting, lang, **kw)
            d = desc[(setting, lang)]
            multi = sum(r["bw_multi"] for r in cell)
            three = None
            if counts is not None:
                arr = counts[(setting, lang)].sum(axis=0)
                three = float(arr[2, 0] / arr[:, 0].sum())
            acc_f, n_f = _accuracy(cell, "mgsm_final_correct")
            acc_x, n_x = _accuracy(cell, "quality_primary")
            cells.append(
                {
                    "model": prep.model,
                    "setting": setting,
                    "lang": lang,
                    "n_samples": d["n_samples"],
                    "words": d["words"],
                    "word_break": d["word_break"],
                    "word_break_per_100": res.estimate,
                    "ci95_low": res.ci_low,
                    "ci95_high": res.ci_high,
                    "multi_token_words": multi,
                    "multi_token_share": multi / d["words"],
                    "three_plus_share": three,
                    "repetition_per_100": d["repetition_per_100"],
                    "loop_samples": d["loop_samples"],
                    "loop_sample_rate": d["loop_sample_rate"],
                    "acc_final_answer": acc_f,
                    "n_final_answer": n_f,
                    "acc_flexible_extract": acc_x,
                    "n_flexible_extract": n_x,
                    "token_cost_ratio": (token_cost or {}).get(lang),
                }
            )
    rises = []
    delta = {}
    for lang in prep.langs:
        for quantity, stats in (
            ("delta_word_break", None),
            ("delta_broken_per_100_multi", "broken_per_100_multi"),
        ):
            res = rise(prep, lang, stats=stats, **kw)
            if stats is None:
                delta[lang] = res.estimate
            rises.append(
                {
                    "model": prep.model,
                    "lang": lang,
                    "quantity": quantity,
                    "estimate": res.estimate,
                    "ci95_low": res.ci_low,
                    "ci95_high": res.ci_high,
                    "se": res.se,
                    "n_pairs": res.n_units,
                }
            )
    results = {lang: excess_rise(prep, lang, ref, keep_replicates=True, **kw) for lang in family}
    decisions = label_family(results)
    contrasts = []
    for lang in family:
        res, dec = results[lang], decisions[lang]
        contrasts.append(
            {
                "model": prep.model,
                "lang": lang,
                "ref": ref,
                "setting_low": prep.low,
                "setting_high": prep.high,
                "estimate": res.estimate,
                "ci90_low": res.eq_low,
                "ci90_high": res.eq_high,
                "ci95_low": res.ci_low,
                "ci95_high": res.ci_high,
                "se": res.se,
                "p_value": res.p_value,
                "p_holm": dec.p_holm,
                "holm_m": dec.holm_m,
                "label": dec.label_holm.value if dec.label_holm is not None else None,
                "label_unadjusted": dec.label.value,
                "effect_below_delta": dec.effect_below_delta,
                "reason": dec.reason,
                "n_pairs": res.n_units,
                "margin": T.MARGIN,
                "n_resamples": n_resamples,
                "seed": seed,
            }
        )
    m_low = {c["lang"]: c["multi_token_share"] for c in cells if c["setting"] == prep.low}
    three_low = {c["lang"]: c["three_plus_share"] for c in cells if c["setting"] == prep.low}
    order = list(prep.langs)
    rho = {
        "delta_vs_multi_token_share": spearman([delta[x] for x in order], [m_low[x] for x in order])
    }
    if counts is not None:
        rho["delta_vs_three_plus_share"] = spearman(
            [delta[x] for x in order], [three_low[x] for x in order]
        )
    if token_cost and all(x in token_cost for x in order):
        rho["delta_vs_token_cost_ratio"] = spearman(
            [delta[x] for x in order], [token_cost[x] for x in order]
        )
    groups: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    matched: dict[str, bool] = {}
    if counts is not None:
        groups, parts, matched = word_mix(
            counts,
            prep,
            labels={c["lang"]: c["label"] for c in contrasts},
            contrast_replicates={x: results[x].replicates for x in family},
            family=family,
            ref=ref,
            **kw,
        )
    return {
        "model": prep.model,
        "setting_low": prep.low,
        "setting_high": prep.high,
        "n_pairs": len(prep.pairs),
        "dropped_pairs": list(prep.dropped_pairs),
        "cells": cells,
        "rises": rises,
        "contrasts": contrasts,
        "spearman": rho,
        "groups": groups,
        "parts": parts,
        "word_mix_draws_match_contrast": matched,
    }


# --- output ------------------------------------------------------------------------------------


def _f(v: Any, fmt: str = "+.2f") -> str:
    return "n/a" if v is None else format(v, fmt)


def _ci(lo: Any, hi: Any) -> str:
    return "n/a" if lo is None or hi is None else f"[{lo:+.2f}, {hi:+.2f}]"


def label_text(c: Mapping[str, Any]) -> str:
    if c["label"] is None:
        return ""
    text = c["label"].capitalize()
    if c["effect_below_delta"]:
        text += " (effect below delta)"
    if c["reason"]:
        text += f" ({c['reason']})"
    return text


def markdown(out: Mapping[str, Any]) -> str:
    m = out["model"]
    lo, hi = out["setting_low"], out["setting_high"]
    L = [
        f"# H4: {m}, {hi} vs {lo}, MGSM, five languages",
        "",
        "Word breaks = non_word + splice per 100 words (broken_words@2, Zipf tau 1.5), **metric "
        "unvalidated** (no human validation; outside es and en the detector is also untested). "
        f"[measured: `scripts/gap_h4.py`, {out['n_pairs']} problems per language, "
        f"{len(out['dropped_pairs'])} dropped as incomplete; not reviewed by a human.] "
        "Analysis fixed in `specs/paper_gaps/preregistration.md` §3.",
        "",
        "## C_L = Δ_L − Δ_en (Holm over es, de, fr, ru; margin 1; no-first)",
        "",
        "| L | C_L | 90% CI | 95% CI | p | p Holm | Label (Holm) |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in out["contrasts"]:
        L.append(
            f"| {c['lang']} | {_f(c['estimate'])} | {_ci(c['ci90_low'], c['ci90_high'])} | "
            f"{_ci(c['ci95_low'], c['ci95_high'])} | {_f(c['p_value'], '.4f')} | "
            f"{_f(c['p_holm'], '.4f')} | {label_text(c)} |"
        )
    L += [
        "",
        'A "No" label (90% CI inside ±1) reads "no excess rise of 1 or more per 100 words".',
        "",
        "## Δ_L per language (descriptive)",
        "",
        "| Lang | Δ word breaks/100 | 95% CI | Δ broken/100 multi-token words | 95% CI |",
        "|---|---|---|---|---|",
    ]
    by = {(r["lang"], r["quantity"]): r for r in out["rises"]}
    langs = list(dict.fromkeys(c["lang"] for c in out["cells"]))
    for x in langs:
        a, b = by[(x, "delta_word_break")], by[(x, "delta_broken_per_100_multi")]
        L.append(
            f"| {x} | {_f(a['estimate'])} | {_ci(a['ci95_low'], a['ci95_high'])} | "
            f"{_f(b['estimate'])} | {_ci(b['ci95_low'], b['ci95_high'])} |"
        )
    rho = ", ".join(f"{k} {_f(v, '+.2f')}" for k, v in out["spearman"].items())
    L += [
        "",
        f"Spearman rho over the 5 languages (description only, no p-value): {rho}.",
        "",
        "## Cells (descriptive)",
        "",
        "| Setting | Lang | Samples | Words | Word breaks/100 | 95% CI | m (multi-token) | 3+ "
        "tokens | Dup/100 | Loops | Acc final_answer | Acc flexible-extract |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in out["cells"]:
        L.append(
            f"| {c['setting']} | {c['lang']} | {c['n_samples']} | {c['words']} | "
            f"{c['word_break_per_100']:.2f} | {_ci(c['ci95_low'], c['ci95_high'])} | "
            f"{c['multi_token_share']:.1%} | "
            f"{'n/a' if c['three_plus_share'] is None else format(c['three_plus_share'], '.1%')} | "
            f"{c['repetition_per_100']:.2f} | {c['loop_samples']} ({c['loop_sample_rate']:.1%}) | "
            f"{_f(c['acc_final_answer'], '.3f')} | {_f(c['acc_flexible_extract'], '.3f')} |"
        )
    if out["groups"]:
        L += [
            "",
            "## Word mix: word breaks per 100 words by token-count group (descriptive)",
            "",
            "| Setting | Lang | Group | Words | Share | Word breaks/100 | 95% CI |",
            "|---|---|---|---|---|---|---|",
        ]
        for g in out["groups"]:
            L.append(
                f"| {g['setting']} | {g['lang']} | {g['group']} | {g['words']} | "
                f"{g['word_share']:.1%} | {_f(g['word_break_per_100'], '.2f')} | "
                f"{_ci(g['ci95_low'], g['ci95_high'])} |"
            )
        L += [
            "",
            "## Word mix: parts of C_L (Kitagawa-Oaxaca, descriptive)",
            "",
            "| L | Reference rates | Part | Estimate | 95% CI | Draws used | Draws C_L ≤ 0 |",
            "|---|---|---|---|---|---|---|",
        ]
        for p in out["parts"]:
            L.append(
                f"| {p['lang']} | {p['reference']} | {p['part']} | {_f(p['estimate'])} | "
                f"{_ci(p['ci95_low'], p['ci95_high'])} | {p['n_draws_used']} | "
                f"{p['n_draws_c_le_0']} |"
            )
        empty = {p["lang"]: p["n_draws_empty_group"] for p in out["parts"]}
        L += [
            "",
            "The share is printed only for a language labelled Yes; its CI is over the draws with "
            "C_L > 0. Draws with an empty token-count group in one of the four cells (rate set "
            f"to 0): {empty}. Word-mix draws equal C_L's draws: "
            f"{out['word_mix_draws_match_contrast']}.",
        ]
    return "\n".join(L) + "\n"


__all__ = [
    "CELL_COLUMNS",
    "CONTRAST_COLUMNS",
    "FAMILY",
    "GROUPS",
    "GROUP_COLUMNS",
    "LANGS",
    "PART_COLUMNS",
    "Prepared",
    "REF",
    "RISE_COLUMNS",
    "analyze",
    "cell_rate",
    "excess_rise",
    "group_counts",
    "group_of",
    "label_family",
    "load_word_rows",
    "markdown",
    "prepare",
    "rise",
    "spearman",
    "word_mix",
]
