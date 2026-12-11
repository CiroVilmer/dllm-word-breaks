"""Numbers of Nemotron-Labs-Diffusion-3B (key prefix `nld`), paper sections 3, 4, 6 and 7.

    register(reg)                      # called by build.py
    python paper-acl/analysis/numbers_nemotron.py [--data-root DIR]
        # writes generated/keys_nemotron.md

Sources (all relative to the data root, the main checkout):
- Checkpoint 1 report of record: `results/nemotron/checkpoint-1/tables/report-20261128T231418Z/`
  (RESULT.md, "Tables": the other folder, report-20261128T213529Z, is an interim MGSM-only run).
  Used for every es/en number.
- Checkpoint 2 report of record: `results/nemotron/checkpoint-2/tables/report-20261129T053620Z/`.
  Used for the nine new languages and for T6 (whole family, 11 languages).
- `reports/experiment_2_nemotron/checkpoint_2/report-refs/T1_scores.csv`: the same tool run with the
  experiment 1 reference cells rescored with the final-answer extractor ("cuadro 3" of the
  checkpoint-2 report). Source of the single-extractor accuracies (`gap.*`).
- `results/nemotron/token_cost/token_cost.csv`: token cost relative to English (`mean_ratio`).
- Per-item files for what no published file holds: `results/nemo-a-{mgsm,flores}/items.csv`
  (rise of word breaks from k = 2 to k = 4, NLD gaps) and, for the reference gaps, the stored
  outputs `runs/<run_id>/samples/<item_id>/result.json` of `results/cp3-ar-mgsm` and
  `results/cp4-dllm-mgsm`, rescored here with `mgsm_final_columns`
  (src/dllm_planners/analysis/items.py).

- `results/nemo-b-mgsm11/items.csv` (nine more languages, with `nemo-a-mgsm` for es and en): pooled
  accuracy contrasts, pooled tokens per pass and the Swahili, Bengali, Telugu and Japanese
  diagnostics. The standard extractor of the reference cells is the column `quality_primary`
  (lm-eval `exact_match,flexible-extract`), the final-answer extractor `mgsm_final_correct`.
- B41: share of multi-token words of the FLORES+ references under the Nemotron tokenizer, counted by
  a helper process (`--fertility-counts`) that needs `transformers` and the tokenizer in the local
  Hugging Face cache; offline only, it never downloads. Without them the entries are skipped.

Definitions checked against the per-item files: T2 tokens per forward is the mean over items of
`tpf_content` (= n_content / nfe_to_last_content), not a ratio of sums; T3 word breaks per 100 words
is the pooled ratio 100 * sum(bw_non_word + bw_splice) / sum(bw_words) over the cell's items.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paperlib import (  # noqa: E402
    PAPER_DIR,
    Registry,
    RegistryError,
    index_cells,
    items_files,
    load_items,
    paired_bootstrap,
    pearson,
    ratio_of_sums,
)

CK1 = "results/nemotron/checkpoint-1/tables/report-20261128T231418Z"
CK2 = "results/nemotron/checkpoint-2/tables/report-20261129T053620Z"
REFS = "reports/experiment_2_nemotron/checkpoint_2/report-refs"
TOKEN_COST = "results/nemotron/token_cost/token_cost.csv"
SPEC_MGSM = "configs/experiments/nemo-a-mgsm.yaml"
SPEC_FLORES = "configs/experiments/nemo-a-flores.yaml"
PREREG = "specs/nemotron_experiment/preregistration.md"
CK1_RESULT = "results/nemotron/checkpoint-1/RESULT.md"
SUMMARY_BW_MGSM11 = "results/nemo-b-mgsm11/summary_broken_words_v2.csv"

LANGS = ("en", "es", "de", "fr", "ru", "zh", "ja", "th", "sw", "bn", "te")
ES_EN = ("es", "en")
NEW_LANGS = tuple(lang for lang in LANGS if lang not in ES_EN)
DECODER = {"ar": "AR", "l2r": "L2R", "pard": "PARD t=0.9", "k2": "k=2", "k4": "k=4"}
SETTING = {
    "ar": "ar-b32",
    "l2r": "ptau1.0-b32",
    "pard": "ptau0.9-b32",
    "k2": "k2-b32",
    "k4": "k4-b32",
}
TABLE_MODEL = "Nemotron-3B"
# Correlation subsets (section 7 P3). The 8-language subset (without te, sw, bn) that an earlier
# draft registered was dropped: it was picked because its r rounded to a wanted value.
CORR_SUBSETS = {
    "all": LANGS,
    "ten": tuple(lang for lang in LANGS if lang != "te"),
}
Z975 = 1.959963984540054  # standard normal 97.5th percentile
STD = "quality_primary"  # standard MGSM extractor (lm-eval flexible-extract exact match)
FINAL = "mgsm_final_correct"  # final-answer extractor
NLD_EXPERIMENTS = ("nemo-a-mgsm", "nemo-b-mgsm11")  # es and en, then the nine other languages
DECOMP = "results/comparison-final/checkpoint-4/analysis/tables/decomposition.csv"
DECOMP_COLUMN = {"fdl2r": "g_l2r", "fdpard": "g_pard"}
T35 = "results/comparison-final/checkpoint-0/tables/35.csv"
FLORES_REFS = "datasets/gated/flores-plus-devtest-v1.jsonl"
FLORES_SENTENCES = 1012
FERTILITY_TOKENIZERS = {"nemotron": "nemotron-labs-diffusion-3b", "qwen2.5": "fast-dllm-v2-7b"}
N_RESAMPLES = 10_000
SEED = 0
H_RISE = "H4"  # the k = 1 cell of this model is a pending run
H_GAP = "H5"  # the final-answer extractor is not validated against human labels

# Single-extractor comparison (plan section 5.1, Table 4): model key -> (T1 model, T1 decoder,
# experiment of the per-item file, setting in that file).
GAP_MODELS = {
    "qwen": ("Qwen", "AR", "cp3-ar-mgsm", "ar-gen-b16"),
    "fdl2r": ("Fast-dLLM v2", "L2R", "cp4-dllm-mgsm", "ptau1.0-b16"),
    "fdpard": ("Fast-dLLM v2", "PARD t=0.9", "cp4-dllm-mgsm", "ptau0.9-b16"),
    "nldar": (TABLE_MODEL, "AR", "nemo-a-mgsm", SETTING["ar"]),
    "nldl2r": (TABLE_MODEL, "L2R", "nemo-a-mgsm", SETTING["l2r"]),
    "nldpard": (TABLE_MODEL, "PARD t=0.9", "nemo-a-mgsm", SETTING["pard"]),
}
GAP_REFERENCE = {"fdl2r": "qwen", "fdpard": "qwen", "nldl2r": "nldar", "nldpard": "nldar"}
RESCORE_EXPERIMENTS = (
    "cp3-ar-mgsm",
    "cp4-dllm-mgsm",
)  # no mgsm_final_correct column: rescored here


# ------------------------------------------------------------------ pure helpers (unit-tested)


def table_dir(lang: str) -> str:
    """Report of record that owns a language: checkpoint 1 for es/en, checkpoint 2 otherwise."""
    return CK1 if lang in ES_EN else CK2


def dacc_summary(
    est: Mapping[str, float], lo: Mapping[str, float], hi: Mapping[str, float]
) -> dict:
    """Min and max of the estimates and the languages whose interval excludes zero
    (lo > 0 or hi < 0)."""
    langs = list(est)
    if not langs:
        raise RegistryError("dacc_summary needs at least one language")
    lo_lang = min(langs, key=lambda k: est[k])
    hi_lang = max(langs, key=lambda k: est[k])
    excl = [k for k in langs if lo[k] > 0 or hi[k] < 0]
    return {
        "min": est[lo_lang],
        "min_lang": lo_lang,
        "max": est[hi_lang],
        "max_lang": hi_lang,
        "excl": excl,
    }


def nfe_ratio(pard: float, ar: float) -> float:
    if ar == 0:
        raise RegistryError("nfe_ratio: AR forwards are zero")
    return pard / ar


def subset_correlations(
    x: Mapping[str, float], y: Mapping[str, float], subsets: Mapping[str, Sequence[str]]
) -> dict[str, tuple[float, int]]:
    """Pearson r of x and y over each named language subset -> (r, n)."""
    return {
        name: (pearson([x[k] for k in langs], [y[k] for k in langs]), len(langs))
        for name, langs in subsets.items()
    }


def aligned(cells: Mapping[str, Mapping[str, Mapping[str, str]]]) -> list[str]:
    """Sorted pair ids present in every cell ({name: {pair: row}})."""
    common: set[str] | None = None
    for cell in cells.values():
        common = set(cell) if common is None else common & set(cell)
    if not common:
        raise RegistryError("no pair id is shared by all cells")
    return sorted(common)


def column(cell: Mapping[str, Mapping[str, str]], pairs: Sequence[str], name: str) -> np.ndarray:
    out = np.empty(len(pairs))
    for i, p in enumerate(pairs):
        text = cell[p].get(name, "")
        if text is None or str(text).strip() == "":
            raise RegistryError(f"empty {name} for pair {p}")
        out[i] = float(text)
    return out


def gap_stat(es: np.ndarray, en: np.ndarray) -> Callable[[np.ndarray], float]:
    """English minus Spanish accuracy in pp over paired items (arrays of 0/1, aligned on pairs)."""
    es, en = np.asarray(es, dtype=float), np.asarray(en, dtype=float)

    def stat(idx: np.ndarray) -> float:
        return float(100.0 * (en[idx].mean() - es[idx].mean()))

    return stat


def extra_gap_stat(
    es: np.ndarray, en: np.ndarray, ref_es: np.ndarray, ref_en: np.ndarray
) -> Callable[[np.ndarray], float]:
    """Gap of a model minus the gap of its reference, on the same resampled pairs."""
    g, r = gap_stat(es, en), gap_stat(ref_es, ref_en)
    return lambda idx: g(idx) - r(idx)


def pooled_rate(num: np.ndarray, den: np.ndarray) -> Callable[[np.ndarray], float]:
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)

    def stat(idx: np.ndarray) -> float:
        d = den[idx].sum()
        return float(100.0 * num[idx].sum() / d) if d else float("nan")

    return stat


def rise_stats(
    num: Mapping[tuple[str, str], np.ndarray], den: Mapping[tuple[str, str], np.ndarray]
) -> dict[str, Callable[[np.ndarray], float]]:
    """Rise of the pooled word-break rate from k = 2 to k = 4 per language and its Spanish minus
    English difference. num/den keyed by (decoder, lang) with decoder in {k2, k4}, aligned on
    pairs."""
    rate = {key: pooled_rate(num[key], den[key]) for key in num}

    def rise(lang: str) -> Callable[[np.ndarray], float]:
        return lambda idx: rate[("k4", lang)](idx) - rate[("k2", lang)](idx)

    es, en = rise("es"), rise("en")
    return {"es": es, "en": en, "diff": lambda idx: es(idx) - en(idx)}


def mean_stat(x: np.ndarray) -> Callable[[np.ndarray], float]:
    """Accuracy in pp of an array of 0/1 over the resampled items."""
    x = np.asarray(x, dtype=float)
    return lambda idx: float(100.0 * x[idx].mean())


def diff_stat(a: np.ndarray, b: np.ndarray) -> Callable[[np.ndarray], float]:
    """Accuracy of `a` minus accuracy of `b` in pp over paired items."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return lambda idx: float(100.0 * (a[idx].mean() - b[idx].mean()))


def signed_gap_stat(
    terms: Sequence[tuple[float, np.ndarray, np.ndarray]],
) -> Callable[[np.ndarray], float]:
    """Sum of sign * (English minus Spanish accuracy) over (sign, es, en) terms, on the same
    resampled pairs: a difference of gaps (+1, -1) or a difference of differences of gaps."""
    stats = [(sign, gap_stat(es, en)) for sign, es, en in terms]
    return lambda idx: float(sum(sign * stat(idx) for sign, stat in stats))


def pooled_diff_stat(pard: np.ndarray, ar: np.ndarray) -> Callable[[np.ndarray], float]:
    """Accuracy of `pard` minus accuracy of `ar` in pp, pooled over languages (rows) with the same
    problem ids (columns) resampled for every language."""
    pard, ar = np.asarray(pard, dtype=float), np.asarray(ar, dtype=float)
    return lambda idx: float(100.0 * (pard[:, idx].mean() - ar[:, idx].mean()))


def widest_lower_bound(lo: Mapping[str, float], exclude: Iterable[str] = ()) -> tuple[str, float]:
    """Language with the most negative lower bound (and the bound), leaving some languages out."""
    skip = set(exclude)
    pool = {k: v for k, v in lo.items() if k not in skip}
    if not pool:
        raise RegistryError("widest_lower_bound: no language left")
    lang = min(pool, key=lambda k: pool[k])
    return lang, pool[lang]


def fisher_ci(r: float, n: int) -> tuple[float, float]:
    """95% interval of a correlation from the Fisher z transform (n = number of points)."""
    if n <= 3:
        raise RegistryError("fisher_ci needs n > 3")
    z, se = float(np.arctanh(r)), 1.0 / float(np.sqrt(n - 3))
    return float(np.tanh(z - Z975 * se)), float(np.tanh(z + Z975 * se))


def average_ranks(x: Sequence[float]) -> np.ndarray:
    """Ranks 1..n, ties given the mean of the ranks they span."""
    a = np.asarray(x, dtype=float)
    order = np.argsort(a, kind="stable")
    ranks = np.empty(len(a))
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return pearson(average_ranks(x), average_ranks(y))


def disagreement(std: np.ndarray, final: np.ndarray) -> dict[str, int]:
    """Items where two 0/1 correctness vectors differ: total, right only under the standard
    extractor, right only under the final-answer extractor."""
    s, f = np.asarray(std, dtype=float) >= 0.5, np.asarray(final, dtype=float) >= 0.5
    return {
        "disagree": int((s != f).sum()),
        "stdonly": int((s & ~f).sum()),
        "finalonly": int((~s & f).sum()),
    }


def split_mean(values: np.ndarray, mask: np.ndarray) -> dict[str, tuple[float, int]]:
    """Mean and count of `values` where `mask` is true (key "cut") and where it is false
    ("nocut"); the mean is NaN for an empty group."""
    v, m = np.asarray(values, dtype=float), np.asarray(mask, dtype=bool)
    out = {}
    for name, sel in (("cut", m), ("nocut", ~m)):
        out[name] = (float(v[sel].mean()) if sel.any() else float("nan"), int(sel.sum()))
    return out


def is_true(text: str | None) -> bool:
    return str(text).strip().lower() in ("true", "1", "1.0")


def same_problems(
    cells: Mapping[str, Mapping[str, Mapping[str, str]]], pairs: Sequence[str]
) -> None:
    """Every cell holds exactly `pairs`, and each pair has the same gold answer in every cell:
    the cells score the same problems, so they can be resampled jointly."""
    for name, cell in cells.items():
        if set(cell) != set(pairs):
            raise RegistryError(f"cell {name} does not hold exactly the shared pair ids")
    for p in pairs:
        golds = set()
        for cell in cells.values():
            g = str(cell[p].get("gold_answer", "")).strip()
            try:
                g = str(float(g))
            except ValueError:
                pass
            golds.add(g)
        if len(golds) != 1:
            raise RegistryError(f"pair {p}: gold answers differ across cells: {sorted(golds)}")


def joint_arrays(
    cells: Mapping[str, Mapping[str, Mapping[str, str]]], col: str
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Shared pair ids (problems verified identical) and one array of `col` per cell."""
    pairs = aligned(cells)
    same_problems(cells, pairs)
    return pairs, {k: column(c, pairs, col) for k, c in cells.items()}


def keys_markdown(reg: Registry, prefixes: Iterable[str]) -> str:
    """Markdown table key | display | kind | source of the entries whose key starts with a
    prefix."""
    prefixes = tuple(prefixes)
    lines = ["| key | display | kind | source |", "|---|---|---|---|"]
    for key in sorted(k for k in reg.entries if k.startswith(prefixes)):
        e = reg.entries[key]
        kind = (
            e.kind
            + (f", {e.status}" if e.status != "measured" else "")
            + (f", pending {e.pending}" if e.pending else "")
        )
        lines.append(f"| `{key}` | {e.display} | {kind} | {e.source.replace('|', '/')} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- registration helpers


def cell_ci(
    reg: Registry,
    key: str,
    rel: str,
    where: Mapping[str, str],
    fmt: str,
    *,
    est_suffix: str = "",
    value_col: str = "value",
    pending: str = "",
    note: str = "",
) -> float:
    """Register `key<est_suffix>`, `key.lo`, `key.hi` from the value/ci_lo/ci_hi columns of one row,
    and the interval `key.ci`."""
    value = reg.cell(key + est_suffix, rel, where, value_col, fmt, pending=pending, note=note)
    reg.cell(f"{key}.lo", rel, where, "ci_lo", fmt, pending=pending)
    reg.cell(f"{key}.hi", rel, where, "ci_hi", fmt, pending=pending)
    reg.interval(f"{key}.ci", f"{key}.lo", f"{key}.hi")
    return value


def computed_ci(
    reg: Registry,
    key: str,
    est: tuple[float, float, float],
    fmt: str,
    *,
    source: str,
    files: Sequence[str],
    status: str = "exploratory",
    pending: str = "",
    note: str = "",
    est_suffix: str = "",
    published: Mapping[str, object] | None = None,
) -> None:
    """Register `key<est_suffix>`, `key.lo`, `key.hi` and the interval `key.ci`. `published`
    (see Registry.computed) is checked against the point estimate only."""
    value, lo, hi = est
    reg.computed(
        key + est_suffix,
        value,
        fmt,
        source=source,
        files=files,
        published=published,
        status=status,
        pending=pending,
        note=note,
    )
    reg.computed(f"{key}.lo", lo, fmt, source=source, files=files, status=status, pending=pending)
    reg.computed(f"{key}.hi", hi, fmt, source=source, files=files, status=status, pending=pending)
    reg.interval(f"{key}.ci", f"{key}.lo", f"{key}.hi")


def t_row(bench: str, dec: str, lang: str, **extra: str) -> dict[str, str]:
    return {
        "benchmark": bench,
        "model": TABLE_MODEL,
        "decoder": DECODER[dec],
        "lang": lang,
        **extra,
    }


def row_value(reg: Registry, rel: str, where: Mapping[str, str], col: str = "value") -> str:
    hits = [r for r in reg.csv(rel) if all(r.get(k) == v for k, v in where.items())]
    if len(hits) != 1:
        raise RegistryError(f"{rel}: {len(hits)} rows match {dict(where)}")
    return hits[0][col]


# --------------------------------------------------------------------------- sections


def register_accuracy(reg: Registry) -> None:
    """1. MGSM final-answer accuracy (T1), all 11 languages for AR and PARD, es/en for the rest."""
    note = (
        "MGSM final-answer exact match (mgsm_final_correct, extractor final_answer, "
        "not validated: H5)"
    )
    for lang in LANGS:
        decs = ("ar", "pard", "l2r", "k2", "k4") if lang in ES_EN else ("ar", "pard")
        for dec in decs:
            cell_ci(
                reg,
                f"nld.acc.{dec}.{lang}",
                f"{table_dir(lang)}/T1_scores.csv",
                t_row("mgsm", dec, lang),
                ".1f",
                note=note,
            )


def register_dacc(reg: Registry) -> None:
    """2. PARD minus AR accuracy per language (T6), its min, max and the count excluding zero."""
    rel = f"{CK2}/T6_paired_differences.csv"
    est, lo, hi = {}, {}, {}
    for lang in LANGS:
        where = {
            "comparison": "AR -> diffusion, same weights (Nemotron)",
            "benchmark": "mgsm",
            "decoder": "PARD t=0.9",
            "lang": lang,
        }
        key = f"nld.dacc.{lang}"
        est[lang] = cell_ci(
            reg,
            key,
            rel,
            where,
            "+.1f",
            est_suffix=".est",
            note="paired bootstrap over items, from the tool",
        )
        lo[lang], hi[lang] = reg.value(f"{key}.lo"), reg.value(f"{key}.hi")
    s = dacc_summary(est, lo, hi)
    src = f"{rel}: over nld.dacc.<lang>.est, 11 languages"
    reg.computed(
        "nld.dacc.min",
        s["min"],
        "+.1f",
        source="min " + src,
        files=[rel],
        note=f"language: {s['min_lang']}",
    )
    reg.computed(
        "nld.dacc.max",
        s["max"],
        "+.1f",
        source="max " + src,
        files=[rel],
        note=f"language: {s['max_lang']}",
    )
    reg.computed(
        "nld.dacc.nexcl",
        len(s["excl"]),
        "int",
        source="count of 95% intervals with lo > 0 or hi < 0 in " + src,
        files=[rel],
        note="languages: " + ", ".join(s["excl"]) + " (11 comparisons, no multiplicity correction)",
    )


def register_speed(reg: Registry) -> None:
    """3. T2: tokens per forward (PARD), forwards per answer (AR, PARD), their ratio, forwards
    per word."""
    tpf_note = (
        "T2 tokens/fwd = mean over items of n_content / nfe_to_last_content "
        "(per-item ratio, not a ratio of sums)"
    )
    nfe_note = "T2 NFE = mean over items of nfe_total (prefill + decode + commit)"
    for lang in LANGS:
        rel = f"{table_dir(lang)}/T2_speed.csv"
        cell_ci(
            reg,
            f"nld.tpf.pard.{lang}",
            rel,
            t_row("mgsm", "pard", lang, metric="tokens_per_forward"),
            ".2f",
            note=tpf_note,
        )
        for dec in ("ar", "pard"):
            cell_ci(
                reg,
                f"nld.nfe.{dec}.{lang}",
                rel,
                t_row("mgsm", dec, lang, metric="nfe_total"),
                ".0f",
                note=nfe_note,
            )
        reg.computed(
            f"nld.nfe.ratio.{lang}",
            nfe_ratio(reg.value(f"nld.nfe.pard.{lang}"), reg.value(f"nld.nfe.ar.{lang}")),
            ".2f",
            source=f"nld.nfe.pard.{lang} / nld.nfe.ar.{lang} ({rel})",
            files=[rel],
            note="ratio of two T2 means (full precision)",
        )
        decs = ("ar", "pard", "l2r", "k2", "k4") if lang in ES_EN else ("ar", "pard")
        for dec in decs:
            where = t_row("mgsm", dec, lang, metric="forwards_per_word")
            if row_value(reg, rel, where).strip():
                reg.cell(
                    f"nld.fpw.{dec}.{lang}",
                    rel,
                    where,
                    "value",
                    ".2f",
                    note="T2 fwd/word: mean over items of (decode + commit forwards) / words",
                )


def register_cost(reg: Registry) -> None:
    """4. Token cost of the MGSM question relative to English, both tokenizers."""
    for prefix, tok in (("nld", "nemotron"), ("qwen", "qwen2.5")):
        for lang in LANGS:
            reg.cell(
                f"{prefix}.cost.{lang}",
                TOKEN_COST,
                {"tokenizer_id": tok, "lang": lang},
                "mean_ratio",
                ".2f",
                note="250 parallel MGSM questions per language; ratios equal T5 of both reports",
            )


def register_correlation(reg: Registry) -> None:
    """5. Correlation of PARD tokens per forward and Nemotron token cost over language subsets:
    Pearson r with its Fisher interval, and Spearman rho (registered P5)."""
    tpf = {lang: reg.value(f"nld.tpf.pard.{lang}") for lang in LANGS}
    cost = {lang: reg.value(f"nld.cost.{lang}") for lang in LANGS}
    files = sorted({f"{table_dir(lang)}/T2_speed.csv" for lang in LANGS} | {TOKEN_COST})
    for name, (r, n) in subset_correlations(tpf, cost, CORR_SUBSETS).items():
        langs = ", ".join(CORR_SUBSETS[name])
        src = f"pearson(nld.tpf.pard.<lang>, nld.cost.<lang>) over {langs}"
        computed_ci(
            reg,
            f"nld.corr.{name}",
            (r, *fisher_ci(r, n)),
            "+.2f",
            source=(
                src + f"; interval: Fisher z transform with n = {n} languages "
                "(a bootstrap over problem ids is not possible: the token cost per question "
                "is not stored per item, and the 11 languages are the sample)"
            ),
            files=files,
            note=f"languages: {langs}",
        )
        reg.computed(
            f"nld.corr.{name}.n",
            n,
            "int",
            source=f"languages in nld.corr.{name}",
            files=files,
            status="exploratory",
        )
        xs, ys = [tpf[k] for k in CORR_SUBSETS[name]], [cost[k] for k in CORR_SUBSETS[name]]
        reg.computed(
            f"nld.corr.{name}.spearman",
            spearman(xs, ys),
            "+.2f",
            source=src.replace("pearson", "spearman") + " (average ranks for ties)",
            files=files,
            status="exploratory",
            note=f"languages: {langs}",
        )


def register_truncation(reg: Registry) -> None:
    """6. Outputs cut at the 512-token cap (T4) and what documents the short Telugu outputs."""
    for lang in LANGS:
        for dec in ("ar", "pard"):
            reg.cell(
                f"nld.cut.{dec}.{lang}",
                f"{table_dir(lang)}/T4_length_cuts.csv",
                t_row("mgsm", dec, lang, metric="truncated_pct"),
                "value",
                ".1f",
                note="% of items stopped by the 512-token cap",
            )
    # Telugu outputs are not cut at the cap (nld.cut.*.te is small): they stop early. Forwards per
    # answer (nld.nfe.*.te), scored words and items with no output word document it.
    items = load_items(reg.root, ["nemo-b-mgsm11"])
    files = items_files(["nemo-b-mgsm11"])
    for dec in ("ar", "pard"):
        reg.cell(
            f"nld.te.words.{dec}",
            SUMMARY_BW_MGSM11,
            {"setting": SETTING[dec], "lang": "te", "tau": "1.5"},
            "n_words",
            "int",
            note="words scored by broken_words@2 over the 200 Telugu outputs",
        )
        rows = [r for r in items if r["setting"] == SETTING[dec] and r["lang"] == "te"]
        if len(rows) != 200:
            raise RegistryError(f"nemo-b-mgsm11 {dec} te: {len(rows)} rows, expected 200")
        nowords = sum(1 for r in rows if float(r["out_words"] or 0) == 0)
        n_t2 = float(
            row_value(
                reg,
                f"{CK2}/T2_speed.csv",
                t_row("mgsm", dec, "te", metric="forwards_per_word"),
                "n",
            )
        )
        if nowords != 200 - n_t2:
            raise RegistryError(f"te {dec}: {nowords} items without words, T2 fwd/word n = {n_t2}")
        reg.computed(
            f"nld.te.nowords.{dec}",
            nowords,
            "int",
            source="count of te items with out_words = 0 in results/nemo-b-mgsm11/items.csv",
            files=files,
            note="equals 200 minus the n of T2 fwd/word (checked)",
        )


def register_word_breaks(reg: Registry) -> None:
    """7. Word breaks per 100 words (T3), the k = 2 -> k = 4 rise per language and its es - en
    difference (paired bootstrap), and tokens per forward of k = 2 and k = 4."""
    for bench in ("mgsm", "flores"):
        for dec in ("k2", "k4", "l2r", "pard", "ar"):
            for lang in ES_EN:
                cell_ci(
                    reg,
                    f"nld.wb.{bench}.{dec}.{lang}",
                    f"{CK1}/T3_word_breaks.csv",
                    t_row(bench, dec, lang, metric="broken_per_100"),
                    ".2f",
                    note="broken_words@2, non_word + splice per 100 words, Zipf tau 1.5, pooled",
                )
        for dec in ("k2", "k4"):
            for lang in ES_EN:
                cell_ci(
                    reg,
                    f"nld.tpf.{dec}.{bench}.{lang}",
                    f"{CK1}/T2_speed.csv",
                    t_row(bench, dec, lang, metric="tokens_per_forward"),
                    ".2f",
                )

        exp = f"nemo-a-{bench}"
        idx = index_cells(load_items(reg.root, [exp]))
        cells = {
            (dec, lang): idx[("nemotron-labs-diffusion-3b", bench, SETTING[dec], lang)]
            for dec in ("k2", "k4")
            for lang in ES_EN
        }
        named = {f"{d}.{lang}": c for (d, lang), c in cells.items()}
        pairs = aligned(named)
        num = {
            k: column(c, pairs, "bw_non_word") + column(c, pairs, "bw_splice")
            for k, c in cells.items()
        }
        den = {k: column(c, pairs, "bw_words") for k, c in cells.items()}
        # sanity: the pooled rate on all pairs reproduces the published T3 cell
        for (dec, lang), n in num.items():
            ours = pooled_rate(n, den[(dec, lang)])(np.arange(len(pairs)))
            if abs(ours - reg.value(f"nld.wb.{bench}.{dec}.{lang}")) > 1e-9:
                raise RegistryError(f"{exp} {dec} {lang}: pooled rate {ours} differs from T3")
        files = items_files([exp])
        source = (
            f"{files[0]}: pooled rate(k4) - rate(k2) of "
            "(bw_non_word + bw_splice) / bw_words * 100, "
            f"paired bootstrap over {len(pairs)} pair ids, {N_RESAMPLES} resamples, seed {SEED}"
        )
        for name, stat in rise_stats(num, den).items():
            computed_ci(
                reg,
                f"nld.rise.{bench}.{name}",
                paired_bootstrap(stat, len(pairs), n_resamples=N_RESAMPLES, seed=SEED),
                "+.2f",
                source=source,
                files=files,
                pending=H_RISE,
                note="es - en difference of the rises" if name == "diff" else f"rise in {name}",
            )
        reg.computed(
            f"nld.rise.{bench}.pairs",
            len(pairs),
            "int",
            source=f"pair ids present in k2 and k4, es and en, of {files[0]}",
            files=files,
            status="exploratory",
            pending=H_RISE,
        )


def final_correct_from_runs(
    root: Path, rows: Sequence[Mapping[str, str]]
) -> dict[tuple[str, str], float]:
    """(run_id, item_id) -> mgsm_final_correct, rescored from the stored outputs with the bench's
    own function (`mgsm_final_columns` over result.json `output_text` and the item's gold
    answer)."""
    src = PAPER_DIR.parent / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from dllm_planners.analysis.items import mgsm_final_columns  # noqa: PLC0415

    out = {}
    for r in rows:
        path = root / "runs" / r["run_id"] / "samples" / r["item_id"] / "result.json"
        if not path.exists():
            raise RegistryError(
                f"missing stored output: runs/{r['run_id']}/samples/{r['item_id']}/result.json"
            )
        result = json.loads(path.read_text(encoding="utf-8"))
        got = mgsm_final_columns(r["benchmark"], result["output_text"], r["gold_answer"])[
            "mgsm_final_correct"
        ]
        if got is None:
            raise RegistryError(f"{r['run_id']}/{r['item_id']}: no gold number")
        out[(r["run_id"], r["item_id"])] = float(got)
    return out


def gap_files(manifests: Sequence[str], *models: str) -> list[str]:
    """Per-item files of the experiments behind `models`, plus the run manifests of the rescored
    cells that belong to them."""
    exps = sorted({GAP_MODELS[m][2] for m in models})
    return items_files(exps) + [m for m in manifests if any(GAP_MODELS[x][2] in m for x in models)]


def register_gap(reg: Registry) -> None:
    """8. Single-extractor Spanish-English gap (plan section 5.1, Table 4), then the standard-extractor
    gaps, the planner interaction and the contrast with Nemotron (B18), and the extractor
    disagreement (B35)."""
    rows = load_items(reg.root, ["nemo-a-mgsm", *RESCORE_EXPERIMENTS])
    rescored = final_correct_from_runs(
        reg.root, [r for r in rows if r["experiment"] in RESCORE_EXPERIMENTS]
    )
    for r in rows:
        if r["experiment"] in RESCORE_EXPERIMENTS:
            r["mgsm_final_correct"] = str(rescored[(r["run_id"], r["item_id"])])
    idx = index_cells(rows, key=lambda r: (r["experiment"], r["setting"], r["lang"]))
    t1 = f"{REFS}/T1_scores.csv"
    manifests = sorted(
        {
            f"runs/{r['run_id']}/manifest.json"
            for r in rows
            if r["experiment"] in RESCORE_EXPERIMENTS
        }
    )
    note_acc = (
        "final-answer extractor for every model (Qwen and Fast-dLLM v2 rescored from runs/), "
        "not validated"
    )

    corr: dict[str, dict[str, Mapping[str, Mapping[str, str]]]] = {}
    for model, (t_model, t_dec, exp, setting) in GAP_MODELS.items():
        corr[model] = {lang: idx[(exp, setting, lang)] for lang in ES_EN}
        for lang in ES_EN:
            where = {"benchmark": "mgsm", "model": t_model, "decoder": t_dec, "lang": lang}
            cell_ci(reg, f"gap.{model}.{lang}", t1, where, ".1f", pending=H_GAP, note=note_acc)
            cell = corr[model][lang]
            ours = 100.0 * float(np.mean([float(r["mgsm_final_correct"]) for r in cell.values()]))
            if abs(ours - reg.value(f"gap.{model}.{lang}")) > 1e-9:
                raise RegistryError(
                    f"gap.{model}.{lang}: per-item accuracy {ours} differs from {t1}"
                )

    boot = f"paired bootstrap over pair ids, {N_RESAMPLES} resamples, seed {SEED}"
    for model in GAP_MODELS:
        cells = corr[model]
        pairs = aligned(cells)
        es, en = (column(cells[lang], pairs, "mgsm_final_correct") for lang in ES_EN)
        computed_ci(
            reg,
            f"gap.{model}.gap",
            paired_bootstrap(gap_stat(es, en), len(pairs), n_resamples=N_RESAMPLES, seed=SEED),
            "+.1f",
            source=f"English minus Spanish accuracy, {len(pairs)} pairs, {boot}",
            files=gap_files(manifests, model),
            pending=H_GAP,
        )
    for model, ref in GAP_REFERENCE.items():
        cells = {f"{m}.{lang}": corr[m][lang] for m in (model, ref) for lang in ES_EN}
        pairs = aligned(cells)
        arrays = {k: column(c, pairs, "mgsm_final_correct") for k, c in cells.items()}
        stat = extra_gap_stat(
            arrays[f"{model}.es"], arrays[f"{model}.en"], arrays[f"{ref}.es"], arrays[f"{ref}.en"]
        )
        computed_ci(
            reg,
            f"gap.{model}.extra",
            paired_bootstrap(stat, len(pairs), n_resamples=N_RESAMPLES, seed=SEED),
            "+.1f",
            source=(
                f"gap.{model}.gap minus gap.{ref}.gap, {len(pairs)} pairs shared by the four "
                f"cells, {boot}"
            ),
            files=gap_files(manifests, model, ref),
            pending=H_GAP,
            note=f"reference: {ref}",
        )
    register_gap_std(reg, corr, manifests)
    register_extractor_disagreement(reg, corr, manifests)


def register_gap_std(
    reg: Registry,
    corr: Mapping[str, Mapping[str, Mapping[str, Mapping[str, str]]]],
    manifests: Sequence[str],
) -> None:
    """B18: the gap under the standard extractor for Qwen and Fast-dLLM v2, the extra gap against
    Qwen, the change per language under each extractor, the planner interaction and the contrast
    of the Fast-dLLM v2 widening with Nemotron's change. All on the 200 MGSM problems, which the
    cells of cp3, cp4 and nemo-a share (pair ids and gold answers checked)."""
    boot = f"paired bootstrap over pair ids, {N_RESAMPLES} resamples, seed {SEED}"
    ext_name = {STD: "standard extractor (quality_primary, lm-eval flexible-extract)", FINAL: ""}
    ext_name[FINAL] = (
        "final-answer extractor (mgsm_final_correct; Qwen and Fast-dLLM v2 from runs/)"
    )

    def boot_ci(stat, n):
        return paired_bootstrap(stat, n, n_resamples=N_RESAMPLES, seed=SEED)

    # accuracy and gap under the standard extractor
    for model in ("qwen", "fdl2r", "fdpard"):
        pairs, arr = joint_arrays({f"{model}.{lang}": corr[model][lang] for lang in ES_EN}, STD)
        es, en = arr[f"{model}.es"], arr[f"{model}.en"]
        files = gap_files(manifests, model)
        for lang, a in (("es", es), ("en", en)):
            computed_ci(
                reg,
                f"gap.{model}.std.{lang}",
                boot_ci(mean_stat(a), len(pairs)),
                ".1f",
                source=f"accuracy under the {ext_name[STD]}, {len(pairs)} pairs, {boot}",
                files=files,
            )
        computed_ci(
            reg,
            f"gap.{model}.std.gap",
            boot_ci(gap_stat(es, en), len(pairs)),
            ".1f",
            source=(
                f"English minus Spanish accuracy under the {ext_name[STD]}, "
                f"{len(pairs)} pairs, {boot}"
            ),
            files=files,
        )
    # extra gap against Qwen (the published decomposition holds the same numbers)
    for model in ("fdl2r", "fdpard"):
        names = [f"{m}.{lang}" for m in (model, "qwen") for lang in ES_EN]
        pairs, a = joint_arrays({k: corr[k.split(".")[0]][k.split(".")[1]] for k in names}, STD)
        stat = extra_gap_stat(a[f"{model}.es"], a[f"{model}.en"], a["qwen.es"], a["qwen.en"])
        computed_ci(
            reg,
            f"gap.{model}.std.extra",
            boot_ci(stat, len(pairs)),
            "+.1f",
            source=(
                f"gap.{model}.std.gap minus gap.qwen.std.gap, {len(pairs)} pairs shared by the "
                f"four cells, {boot}"
            ),
            files=gap_files(manifests, model, "qwen"),
            published={"path": DECOMP, "where": {"scope": "mgsm"}, "column": DECOMP_COLUMN[model]},
            note=(
                "published: the checkpoint 4 decomposition (G(L2R) = g_l2r, G(PARD) = g_pard); "
                "it takes the PARD cell from cp3-dllm-mgsm, this one from cp4-dllm-mgsm "
                "(same per-item results)"
            ),
        )
    # change per language against Qwen, both extractors
    for model in ("fdl2r", "fdpard"):
        for col, tag in ((STD, "std"), (FINAL, "final")):
            names = {f"{m}.{lang}": corr[m][lang] for m in (model, "qwen") for lang in ES_EN}
            pairs, a = joint_arrays(names, col)
            for lang in ES_EN:
                computed_ci(
                    reg,
                    f"gap.{model}.d{lang}.{tag}",
                    boot_ci(diff_stat(a[f"{model}.{lang}"], a[f"qwen.{lang}"]), len(pairs)),
                    "+.1f",
                    source=(
                        f"{model} accuracy minus Qwen accuracy in {lang}, {ext_name[col]}, "
                        f"{len(pairs)} pairs, {boot}"
                    ),
                    files=gap_files(manifests, model, "qwen"),
                    pending=H_GAP if col == FINAL else "",
                )
    # planner interaction: extra gap of PARD minus extra gap of L2R
    for col, tag in ((STD, "std"), (FINAL, "final")):
        names = {f"{m}.{lang}": corr[m][lang] for m in ("fdpard", "fdl2r") for lang in ES_EN}
        pairs, a = joint_arrays(names, col)
        stat = signed_gap_stat(
            [(1, a["fdpard.es"], a["fdpard.en"]), (-1, a["fdl2r.es"], a["fdl2r.en"])]
        )
        computed_ci(
            reg,
            f"gap.fdpard.i.{tag}",
            boot_ci(stat, len(pairs)),
            "+.1f",
            source=(
                f"(PARD gap - Qwen gap) - (L2R gap - Qwen gap) = PARD gap - L2R gap, "
                f"{ext_name[col]}, {len(pairs)} pairs, {boot}"
            ),
            files=gap_files(manifests, "fdpard", "fdl2r"),
            pending=H_GAP if col == FINAL else "",
            published=(
                {"path": DECOMP, "where": {"scope": "mgsm"}, "column": "interaction"}
                if col == STD
                else None
            ),
        )
    # Fast-dLLM v2 extra gap minus Nemotron's change from AR to diffusion (final-answer extractor)
    for tag, fd, nld in (("l2r", "fdl2r", "nldl2r"), ("pard", "fdpard", "nldpard")):
        models = (fd, "qwen", nld, "nldar")
        names = {f"{m}.{lang}": corr[m][lang] for m in models for lang in ES_EN}
        pairs, a = joint_arrays(names, FINAL)
        stat = signed_gap_stat(
            [
                (1, a[f"{fd}.es"], a[f"{fd}.en"]),
                (-1, a["qwen.es"], a["qwen.en"]),
                (-1, a[f"{nld}.es"], a[f"{nld}.en"]),
                (1, a["nldar.es"], a["nldar.en"]),
            ]
        )
        value, lo, hi = boot_ci(stat, len(pairs))
        expect = reg.value(f"gap.{fd}.extra") - reg.value(f"gap.{nld}.extra")
        if abs(value - expect) > 1e-9:
            raise RegistryError(f"gap.fdvsnld.{tag}: {value} differs from {expect}")
        computed_ci(
            reg,
            f"gap.fdvsnld.{tag}",
            (value, lo, hi),
            "+.1f",
            source=(
                f"(gap.{fd}.extra) - (gap.{nld}.extra), i.e. (Fast-dLLM v2 {tag.upper()} gap - "
                f"Qwen gap) - (Nemotron {tag.upper()} gap - Nemotron AR gap), final-answer "
                f"extractor, the {len(pairs)} problem ids resampled jointly across the eight "
                f"cells ({boot}); the pair ids and gold answers of cp3-ar-mgsm, cp4-dllm-mgsm "
                "and nemo-a-mgsm are identical, checked per pair"
            ),
            files=gap_files(manifests, fd, "qwen") + items_files(["nemo-a-mgsm"]),
            pending=H_GAP,
        )


def register_extractor_disagreement(
    reg: Registry,
    corr: Mapping[str, Mapping[str, Mapping[str, Mapping[str, str]]]],
    manifests: Sequence[str],
) -> None:
    """B35: items where the standard and the final-answer extractor disagree on correctness, per
    MGSM cell, and Nemotron's accuracy under the standard extractor."""
    for model in ("qwen", "fdl2r", "fdpard", "nldar", "nldpard"):
        for lang in ES_EN:
            cell = corr[model][lang]
            pairs = sorted(cell)
            std, final = column(cell, pairs, STD), column(cell, pairs, FINAL)
            d = disagreement(std, final)
            files = gap_files(manifests, model)
            base = f"extr.disagree.mgsm.{model}.{lang}"
            src = f"items where {STD} and {FINAL} differ in correctness, {GAP_MODELS[model][2]}"
            for suffix, value, what in (
                ("", d["disagree"], "all"),
                (".stdonly", d["stdonly"], "right only under the standard extractor"),
                (".finalonly", d["finalonly"], "right only under the final-answer extractor"),
            ):
                reg.computed(
                    base + suffix,
                    value,
                    "int",
                    source=f"{src} ({what})",
                    files=files,
                    status="exploratory",
                    pending=H_GAP,
                )
            reg.computed(
                base + ".n",
                len(pairs),
                "int",
                source=f"items in the cell, {GAP_MODELS[model][2]}",
                files=files,
                status="exploratory",
            )
            if model in ("nldar", "nldpard"):
                dec = "ar" if model == "nldar" else "pard"
                computed_ci(
                    reg,
                    f"nld.accstd.{dec}.{lang}",
                    paired_bootstrap(
                        mean_stat(std), len(pairs), n_resamples=N_RESAMPLES, seed=SEED
                    ),
                    ".1f",
                    source=(
                        f"accuracy under the standard extractor ({STD}, lm-eval flexible-extract), "
                        f"{len(pairs)} pairs, paired bootstrap over pair ids, {N_RESAMPLES} "
                        f"resamples, seed {SEED}"
                    ),
                    files=files,
                    note="documents why the standard extractor is not used for Nemotron",
                )


# --------------------------------------------------------------------------- Nemotron per-item sections


def load_nld(reg: Registry) -> dict[tuple, dict[str, Mapping[str, str]]]:
    """(experiment, setting, lang) -> {pair: row} for nemo-a-mgsm (es, en) and nemo-b-mgsm11."""
    rows = load_items(reg.root, list(NLD_EXPERIMENTS))
    return index_cells(rows, key=lambda r: (r["experiment"], r["setting"], r["lang"]))


def nld_cell(idx: Mapping[tuple, Any], dec: str, lang: str) -> Mapping[str, Mapping[str, str]]:
    exp = NLD_EXPERIMENTS[0] if lang in ES_EN else NLD_EXPERIMENTS[1]
    return idx[(exp, SETTING[dec], lang)]


def nld_files(langs: Iterable[str]) -> list[str]:
    exps = sorted({NLD_EXPERIMENTS[0] if lang in ES_EN else NLD_EXPERIMENTS[1] for lang in langs})
    return items_files(exps)


def register_dacc_pooled(reg: Registry, nld: Mapping[tuple, Any]) -> None:
    """B23: PARD minus AR accuracy pooled over the ten languages without Telugu, the 200 problem ids
    resampled jointly across languages; the widest lower bound of the per-language intervals."""
    ten = CORR_SUBSETS["ten"]
    cells = {f"{dec}.{lang}": nld_cell(nld, dec, lang) for dec in ("ar", "pard") for lang in ten}
    pairs, arr = joint_arrays(cells, FINAL)
    ar = np.vstack([arr[f"ar.{lang}"] for lang in ten])
    pard = np.vstack([arr[f"pard.{lang}"] for lang in ten])
    for i, lang in enumerate(ten):  # the per-item data reproduce the published cells
        for dec, m in (("ar", ar), ("pard", pard)):
            if abs(100.0 * m[i].mean() - reg.value(f"nld.acc.{dec}.{lang}")) > 1e-6:
                raise RegistryError(f"nld.acc.{dec}.{lang}: per-item accuracy differs from T1")
        if abs(100.0 * (pard[i].mean() - ar[i].mean()) - reg.value(f"nld.dacc.{lang}.est")) > 1e-6:
            raise RegistryError(f"nld.dacc.{lang}.est: per-item difference differs from T6")
    computed_ci(
        reg,
        "nld.dacc.pooled10",
        paired_bootstrap(
            pooled_diff_stat(pard, ar), len(pairs), n_resamples=N_RESAMPLES, seed=SEED
        ),
        "+.1f",
        source=(
            "PARD minus AR final-answer accuracy pooled over " + ", ".join(ten) + f" ({len(pairs)} "
            f"problem ids resampled jointly across the languages, {N_RESAMPLES} resamples, "
            f"seed {SEED})"
        ),
        files=nld_files(ten),
        pending=H_GAP,
        est_suffix=".est",
        note="Telugu left out",
    )
    lo = {lang: reg.value(f"nld.dacc.{lang}.lo") for lang in ten}
    rel = f"{CK2}/T6_paired_differences.csv"
    for suffix, exclude, what in (("", (), "the ten languages"), (".nobn", ("bn",), "nine, no bn")):
        lang, value = widest_lower_bound(lo, exclude)
        reg.computed(
            f"nld.dacc.lo.min{suffix}",
            value,
            "+.1f",
            source=f"min over nld.dacc.<lang>.lo of {what} ({rel})",
            files=[rel],
            note=f"language: {lang}; the lower bound of the 95% interval, not the estimate",
        )


def tpf_arrays(cell: Mapping[str, Mapping[str, str]]) -> tuple[np.ndarray, np.ndarray, int]:
    """n_content and nfe_to_last_content of the items that have content (the others have no
    forward to count), and how many items were left out."""
    num, den, skipped = [], [], 0
    for p in sorted(cell):
        r = cell[p]
        if str(r.get("nfe_to_last_content", "")).strip() == "":
            skipped += 1
            continue
        num.append(float(r["n_content"]))
        den.append(float(r["nfe_to_last_content"]))
    return np.array(num), np.array(den), skipped


def register_pooled_tpf(reg: Registry, nld: Mapping[tuple, Any]) -> None:
    """B28: PARD tokens per forward pass as a ratio of sums (sum of n_content over sum of
    nfe_to_last_content), per language; the T2 cell is the mean of the per-item ratios."""
    for lang in LANGS:
        num, den, skipped = tpf_arrays(nld_cell(nld, "pard", lang))
        computed_ci(
            reg,
            f"nld.tpf.pooled.pard.{lang}",
            paired_bootstrap(
                ratio_of_sums(num, den, scale=1.0), len(num), n_resamples=N_RESAMPLES, seed=SEED
            ),
            ".2f",
            source=(
                "sum(n_content) / sum(nfe_to_last_content) over the PARD items, "
                f"{len(num)} items, bootstrap over items, {N_RESAMPLES} resamples, seed {SEED}"
            ),
            files=nld_files([lang]),
            note=(
                "pooled definition; T2 (nld.tpf.pard.<lang>) is the mean of per-item "
                f"tpf_content; items without content left out: {skipped}"
            ),
        )


def register_diagnostics(reg: Registry, nld: Mapping[tuple, Any]) -> None:
    """B34: Swahili and Bengali tokens per pass for outputs cut at the length cap and not cut,
    Swahili duplicates, and the items without an extracted answer in Telugu and Bengali."""
    for lang in ("sw", "bn"):
        cell = nld_cell(nld, "pard", lang)
        pairs = sorted(cell)
        mask = np.array([is_true(cell[p]["truncated"]) for p in pairs])
        if abs(100.0 * mask.mean() - reg.value(f"nld.cut.pard.{lang}")) > 1e-9:
            raise RegistryError(f"{lang}: truncated flags differ from T4")
        tpf = column(cell, pairs, "tpf_content")
        if abs(tpf.mean() - reg.value(f"nld.tpf.pard.{lang}")) > 1e-9:
            raise RegistryError(f"{lang}: mean tpf_content differs from T2")
        files = nld_files([lang])
        for name, (mean, n) in split_mean(tpf, mask).items():
            what = "hit" if name == "cut" else "did not hit"
            reg.computed(
                f"nld.tpf.pard.{lang}.{name}",
                mean,
                ".2f",
                source=(
                    f"mean of per-item tpf_content (the T2 definition) of the PARD outputs that "
                    f"{what} the 512-token cap (truncated), {NLD_EXPERIMENTS[1]}"
                ),
                files=files,
                status="exploratory",
            )
            reg.computed(
                f"nld.tpf.pard.{lang}.{name}.n",
                n,
                "int",
                source=f"PARD outputs that {what} the cap, {lang}",
                files=files,
                status="exploratory",
            )
        if lang == "sw":
            dup, words = column(cell, pairs, "bw_duplicate"), column(cell, pairs, "bw_words")
            for name, sel in (("cut", mask), ("nocut", ~mask)):
                reg.computed(
                    f"nld.dup.pard.{lang}.{name}",
                    pooled_rate(dup[sel], words[sel])(np.arange(int(sel.sum()))),
                    ".1f",
                    source=(
                        "100 * sum(bw_duplicate) / sum(bw_words) over the PARD outputs that "
                        f"{'hit' if name == 'cut' else 'did not hit'} the cap ({int(sel.sum())} "
                        "items), broken_words@2 duplicates per 100 words"
                    ),
                    files=files,
                    status="exploratory",
                )
    for lang in ("te", "bn"):
        for dec in ("ar", "pard"):
            cell = nld_cell(nld, dec, lang)
            missing = sum(1 for r in cell.values() if str(r["mgsm_final_answer"]).strip() == "")
            files = nld_files([lang])
            reg.computed(
                f"nld.noans.{dec}.{lang}",
                missing,
                "int",
                source=f"items with an empty mgsm_final_answer (no number extracted), {dec}",
                files=files,
                status="exploratory",
                pending=H_GAP,
            )
            reg.computed(
                f"nld.noans.{dec}.{lang}.n",
                len(cell),
                "int",
                source=f"items in the cell, {dec} {lang}",
                files=files,
                status="exploratory",
            )


# --------------------------------------------------------------------------- B41: fertility


def fertility_counts_helper(flores: Path, src: Path) -> dict:
    """Per-sentence word counts under each tokenizer (run by `--fertility-counts` in a process that
    has `transformers`): {tokenizer: {lang: {"revision", "words": [...], "multi": [...]}}}, the
    sentences sorted by pair id. Offline: nothing is downloaded."""
    import os  # noqa: PLC0415

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from dllm_planners.tokenization.fertility import word_token_stats  # noqa: PLC0415
    from dllm_planners.tokenization.loading import load_tokenizer_specs  # noqa: PLC0415

    refs: dict[str, dict[str, str]] = {"es": {}, "en": {}}
    for line in flores.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["lang"] in refs:
            refs[row["lang"]][row["pair"]] = row["reference"]
    specs = load_tokenizer_specs({k: (v, k) for k, v in FERTILITY_TOKENIZERS.items()})
    out: dict = {}
    for key, spec in specs.items():
        out[key] = {}
        for lang, by_pair in refs.items():
            stats = [
                word_token_stats(by_pair[p], spec.offsets(by_pair[p])) for p in sorted(by_pair)
            ]
            out[key][lang] = {
                "revision": spec.revision,
                "words": [x.words for x in stats],
                "multi": [x.multi_token_words for x in stats],
            }
    return out


def fertility_counts(reg: Registry) -> dict | None:
    """Run the helper in the current interpreter (if it has `transformers`) or in the data root's
    virtual environment; None, with a warning, when neither works."""
    import importlib.util  # noqa: PLC0415
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    flores = reg.root / FLORES_REFS
    if not flores.exists():
        print(f"warning: {FLORES_REFS} missing, B41 skipped", file=sys.stderr)
        return None
    candidates = []
    if importlib.util.find_spec("transformers") is not None:
        candidates.append(sys.executable)
    candidates += [
        str(reg.root / ".venv" / "Scripts" / "python.exe"),
        str(reg.root / ".venv" / "bin" / "python"),
    ]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    for exe in candidates:
        if not Path(exe).exists() and exe != sys.executable:
            continue
        run = subprocess.run(
            [
                exe,
                str(Path(__file__).resolve()),
                "--fertility-counts",
                str(flores),
                "--src",
                str(PAPER_DIR.parent / "src"),
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        if run.returncode == 0:
            return json.loads(run.stdout.strip().splitlines()[-1])
        print(
            f"warning: fertility helper failed with {exe}: {run.stderr.strip()[-300:]}",
            file=sys.stderr,
        )
    print(
        "warning: no interpreter with transformers and the tokenizers cached; B41 skipped",
        file=sys.stderr,
    )
    return None


def register_fertility_counts(reg: Registry, counts: Mapping[str, Any]) -> None:
    """B41: share of multi-token words of the es and en FLORES+ references under the Nemotron
    tokenizer (the method of scripts/fertility.py: word = letter run, multi-token = at least two
    tokens), with a bootstrap over the sentences. The same method under the Qwen tokenizer must
    reproduce the published table 35 counts, or this raises."""
    for lang in ES_EN:
        q = counts["qwen2.5"][lang]
        row = find_published(reg, T35, {"tokenizer_id": "qwen2.5", "lang": lang})
        if (sum(q["words"]), sum(q["multi"])) != (int(row["words"]), int(row["multi_token_words"])):
            raise RegistryError(f"fertility method does not reproduce {T35} for qwen2.5 {lang}")
    nld = counts["nemotron"]
    words = {lang: np.array(nld[lang]["words"], dtype=float) for lang in ES_EN}
    multi = {lang: np.array(nld[lang]["multi"], dtype=float) for lang in ES_EN}
    n = len(words["es"])
    if n != len(words["en"]) or n != FLORES_SENTENCES:
        raise RegistryError(f"fertility: {n} es sentences, {len(words['en'])} en")
    rev = nld["es"]["revision"][:8]
    src = (
        f"{FLORES_REFS}: 100 * multi-token words / words over the {n} devtest references, "
        f"Nemotron-Labs-Diffusion-3B tokenizer (revision {rev}), method of scripts/fertility.py "
        f"(checked against {T35} for the Qwen tokenizer); bootstrap over sentences, "
        f"{N_RESAMPLES} resamples, seed {SEED}"
    )
    rate = {lang: pooled_rate(multi[lang], words[lang]) for lang in ES_EN}
    for lang in ES_EN:
        computed_ci(
            reg,
            f"fert.nld.{lang}.multi",
            paired_bootstrap(rate[lang], n, n_resamples=N_RESAMPLES, seed=SEED),
            ".1f",
            source=src,
            files=[FLORES_REFS],
            status="measured",
            note="the same sentence index is the same pair id in es and en",
        )

    def ratio(idx: np.ndarray) -> float:
        return rate["es"](idx) / rate["en"](idx)

    computed_ci(
        reg,
        "fert.nld.ratio.multi",
        paired_bootstrap(ratio, n, n_resamples=N_RESAMPLES, seed=SEED),
        ".1f",
        source="es share / en share of fert.nld.<lang>.multi; " + src,
        files=[FLORES_REFS],
        status="measured",
    )


def find_published(reg: Registry, rel: str, where: Mapping[str, str]) -> Mapping[str, str]:
    hits = [r for r in reg.csv(rel) if all(r.get(k) == v for k, v in where.items())]
    if len(hits) != 1:
        raise RegistryError(f"{rel}: {len(hits)} rows match {dict(where)}")
    return hits[0]


def register_fertility(reg: Registry) -> None:
    counts = fertility_counts(reg)
    if counts is not None:
        register_fertility_counts(reg, counts)


def register_design(reg: Registry) -> None:
    """9. Design constants stated by the specs and the preregistration."""
    reg.literal("nld.design.batch", 32, "int", rel=SPEC_MGSM, pattern=r"batch: \[32\]")
    reg.literal("nld.design.block", 32, "int", rel=PREREG, pattern=r"blocks of 32")
    reg.literal(
        "nld.design.tau",
        0.9,
        ".1f",
        rel=SPEC_MGSM,
        pattern=r"tau: \[1\.0, 0\.9\]",
        note="PARD threshold",
    )
    reg.literal("nld.design.maxnew", 512, "int", rel=SPEC_MGSM, pattern=r"max_new_tokens: 512")
    reg.literal(
        "nld.design.items", 200, "int", rel=SPEC_MGSM, pattern=r"200 main pairs per language"
    )
    reg.literal(
        "nld.design.flores.maxnew", 128, "int", rel=SPEC_FLORES, pattern=r"max_new_tokens: 128"
    )
    reg.literal(
        "nld.design.flores.items",
        962,
        "int",
        rel=SPEC_FLORES,
        pattern=r"962 main pairs per language",
    )
    reg.literal(
        "nld.design.resamples", 10_000, "int", rel=CK1_RESULT, pattern=r"10,000 resamples, seed 0"
    )


def register(reg: Registry) -> None:
    register_accuracy(reg)
    register_dacc(reg)
    register_speed(reg)
    register_cost(reg)
    register_correlation(reg)
    register_truncation(reg)
    register_word_breaks(reg)
    register_gap(reg)
    nld = load_nld(reg)
    register_dacc_pooled(reg, nld)
    register_pooled_tpf(reg, nld)
    register_diagnostics(reg, nld)
    register_fertility(reg)
    register_design(reg)
    register_training_data(reg)


# Spanish in the pretraining data that NLD-3B adopts (fu2026nemotron, Sec. 5.1: the Nemotron Nano 2
# pretraining dataset). Our language census of the public Translated-Diverse-QA component of
# nvidia/Nemotron-CC-v2 (revision 2669787c), tokens counted with the NLD-3B tokenizer and a cluster
# bootstrap over sampled row groups (method: vault/10-research/investigations/
# 2026-12-01-training-data-nemotron-fastdllm.md). It describes that public component, not what NLD
# sampled from it, which its paper does not state.
CENSUS = "reports/experiment_2_nemotron/training_data/data/census_by_language.csv"


def register_training_data(reg: Registry) -> None:
    where = {"language": "es"}
    note = (
        "Translated-Diverse-QA of nvidia/Nemotron-CC-v2 @2669787c, NLD-3B tokenizer; 95% cluster "
        "bootstrap over the 6 sampled row groups per language code (2,000 resamples)."
    )
    for suffix, col in (
        ("", "tokens_nld3b_B"),
        (".lo", "tokens_nld3b_B_lo"),
        (".hi", "tokens_nld3b_B_hi"),
    ):
        reg.cell(f"nld.train.es.tokens{suffix}", CENSUS, where, col, ".1f", note=note)
    reg.interval("nld.train.es.tokens.ci", "nld.train.es.tokens.lo", "nld.train.es.tokens.hi")
    reg.cell("nld.train.es.share", CENSUS, where, "tokens_nld3b_share", ".1f", scale=100, note=note)
    reg.cell("nld.train.es.docs", CENSUS, where, "documents", ".1f", scale=1e-6, note=note)
    reg.computed(
        "nld.train.langs",
        len(reg.csv(CENSUS)),
        "int",
        source=f"rows of {CENSUS} (one per language; zh joins the codes cn and zh)",
        files=[CENSUS],
    )


PREFIXES = ("nld.", "qwen.", "gap.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write generated/keys_nemotron.md")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--fertility-counts", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--src", type=Path, default=PAPER_DIR.parent / "src", help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, default=PAPER_DIR / "generated" / "keys_nemotron.md")
    args = ap.parse_args(argv)
    if args.fertility_counts is not None:  # helper mode of register_fertility
        print(json.dumps(fertility_counts_helper(args.fertility_counts, args.src)))
        return 0
    reg = Registry(args.data_root)
    register(reg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Nemotron number keys\n\nGenerated by `analysis/numbers_nemotron.py`. Do not edit.\n\n"
    )
    args.out.write_text(header + keys_markdown(reg, PREFIXES), encoding="utf-8")
    print(f"{len(reg.entries)} entries -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
