"""Tables T1-T6 and figures A1-A3, B1-B3 of the Nemotron language-curve experiment (design
`vault/10-research/investigations/2026-11-26-nemotron-language-curve-design.md` §7).

Inputs are `items.csv` rows (`analysis.items.read_items_csv`) of the Nemotron runs and of the
experiment 1 reference runs (Fast-dLLM v2, Qwen), plus the `scripts/token_cost.py` rows. Every
value is raw per cell with a CI95 from the repo's paired-bootstrap engine
(`analysis.contrasts.bootstrap_contrast`, unit = `pair`, 10,000 resamples, seed 0, corpus chrF++
recomputed on each resample). Differences appear only in T6 (paired by item), under three names:
"AR -> diffusion, same weights" (Nemotron AR vs a Nemotron decoder), "L2R -> diffusion decoder,
same weights" (Nemotron L2R vs a Nemotron decoder: the statistic of the L2R gate, preregistration
section 5) and "Qwen -> Fast-dLLM v2" (different weights, objective and tuning data).
[hypothesis: not reviewed by a human]

MGSM score (T1, T6, figures A1, A2, B1): the PRIMARY score is the final-answer extractor
(`scoring.extractors.final_answer`, items column `mgsm_final_correct`), decided 2026-11-28 because
Nemotron ends most MGSM answers with LaTeX `$$ \\boxed{N} $$`, which lm-eval `flexible-extract` (the
last regex match, `$$`) scores as 0.05-0.37 where the extractor gives 0.79-0.92 [measured:
vault/30-experiments/2026-11-28-nemotron-smoke.md section 4]. The extractor is NOT yet validated
against human labels [hypothesis: it misreads less than flexible-extract]: its scores are
extractor-dependent, not ground truth. T1 also carries the `flexible-extract` mean
(`quality_primary`, the experiment 1 scorer) as the secondary columns `secondary_*`. Items.csv
files built before `mgsm_final_correct` existed are refused: rerun `bench.py rows`.

Cell = (model, decoder, lang) within one benchmark. Decoder label from the row: AR, `k=N`
(top-k co-reveal; other groupings are suffixed), `L2R` (threshold-prefix tau = 1), `PARD t=T`.
Rows of different prompt conditions or experiments must be filtered by the caller.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from dllm_planners.analysis import contrasts as C

N_RESAMPLES = 10_000
BOOT_SEED = 0

# Data tiers (fixed, design §2): tier 2 = de, es, fr, ja, zh; tier 1 = ru, th; tier 0 = bn, sw, te.
TIERS: dict[str, int] = {
    "de": 2,
    "es": 2,
    "fr": 2,
    "ja": 2,
    "zh": 2,
    "ru": 1,
    "th": 1,
    "bn": 0,
    "sw": 0,
    "te": 0,
}
REFERENCE_LANG = "en"
# B1 order: reference first, then tier 2 -> 0 (alphabetical inside a tier).
LANG_ORDER: tuple[str, ...] = (
    REFERENCE_LANG,
    *sorted(TIERS, key=lambda lang: (-TIERS[lang], lang)),
)
# broken_words@2 lexicons: the 8 supported languages; bn has wordfreq only, sw and te Hunspell only.
BW_LANGS: tuple[str, ...] = ("en", "de", "es", "fr", "ru", "bn", "sw", "te")
WEAK_LEXICON = {"bn": "wordfreq only", "sw": "Hunspell only", "te": "Hunspell only"}

# Forwards per word (T2): languages with no whitespace word boundaries have no word count; in bn
# and te the word is the `broken_words@2` word (items.py `out_words(lang=...)`). A test pins these
# two tuples to `metrics.broken_words_v2.UNSUPPORTED_LANGS` / `MARK_JOINED_LANGS`.
NO_WORD_LANGS: tuple[str, ...] = ("ja", "th", "zh")
MARK_WORD_LANGS: tuple[str, ...] = ("bn", "te")
NO_WORD_NOTE = "absent: no whitespace word boundaries, so no word count"
MARK_WORD_NOTE = "word = letter run with its combining marks (the broken_words@2 word)"

MODEL_NAMES = (("nemotron", "Nemotron-3B"), ("fast-dllm", "Fast-dLLM v2"), ("qwen", "Qwen"))
NEMOTRON, FAST, QWEN = "Nemotron-3B", "Fast-dLLM v2", "Qwen"
AR = "AR"

SCORE_BENCHES = ("mgsm", "flores")
MGSM_PRIMARY = "mgsm_final_correct"  # scoring.extractors.final_answer vs the gold number
MGSM_SECONDARY = "quality_primary"  # lm-eval flexible-extract, the experiment 1 scorer
PRIMARY_SCORER = {"mgsm": "final_answer (exact match, pp)", "flores": "chrF++ (corpus)"}
SCORE_LABEL = {"mgsm": "exact match, final answer (pp)", "flores": "corpus chrF++"}
SECONDARY_SCORER = {"mgsm": "flexible-extract (exact match, pp)"}

Stats = Callable[[Mapping[str, Any]], "tuple[float, ...] | None"]
Cell = tuple[str, str, str]  # (model, decoder, lang)


def model_name(row: Mapping[str, Any]) -> str:
    key = str(row["model"]).lower()
    for needle, name in MODEL_NAMES:
        if needle in key:
            return name
    return str(row["model"])


def decoder_label(row: Mapping[str, Any]) -> str:
    kind = row.get("rate_kind")
    if kind == "autoregressive" or row.get("paradigm") == "autoregressive":
        return AR
    if kind == "topk":
        label = f"k={int(row['k'])}"
        grouping = row.get("grouping_rule")
        return label if grouping in (None, "co-reveal") else f"{label} {grouping}"
    if kind == "threshold-prefix":
        tau = float(row["tau"])
        return "L2R" if tau >= 1.0 else f"PARD t={tau:g}"
    if kind == "threshold":
        return f"threshold t={float(row['tau']):g}"
    raise ValueError(f"unknown rate_kind {kind!r} (run {row.get('run_id')})")


def bench_of(row: Mapping[str, Any]) -> str:
    b = str(row["benchmark"]).lower()
    for name in (*SCORE_BENCHES, "ifeval"):
        if b.startswith(name):
            return name
    return b


def is_pard(decoder: str) -> bool:
    return decoder.startswith("PARD")


# --- per-row statistics ----------------------------------------------------------------------


def _num(*keys: str) -> Stats:
    def stats(row: Mapping[str, Any]) -> tuple[float, ...] | None:
        vals = [row.get(k) for k in keys]
        return None if any(v is None for v in vals) else tuple(float(v) for v in vals)

    return stats


def _wb(row: Mapping[str, Any]) -> tuple[float, ...] | None:
    a, b, words = row.get("bw_non_word"), row.get("bw_splice"), row.get("bw_words")
    return None if a is None or b is None or words is None else (float(a + b), float(words))


def _truncated(row: Mapping[str, Any]) -> tuple[float, ...] | None:
    v = row.get("truncated")
    return None if v is None else (1.0 if v else 0.0,)


def _chrf(row: Mapping[str, Any]) -> tuple[float, ...] | None:
    s = row.get("chrf_stats")
    return None if s is None else tuple(float(v) for v in s)


def score_stats(bench: str) -> Stats:
    """Primary per-row statistic: chrF++ sufficient statistics (FLORES+), the final-answer
    extractor's 0/1 (MGSM)."""
    return _chrf if bench == "flores" else _num(MGSM_PRIMARY)


def check_final_answer_columns(rows: Iterable[Mapping[str, Any]]) -> None:
    """Refuse MGSM rows without `mgsm_final_correct` (an items.csv built before the column
    existed): no silent fall back to flexible-extract."""
    stale = sorted(
        {_source(r) for r in rows if bench_of(r) == "mgsm" and r.get(MGSM_PRIMARY) is None}
    )
    if stale:
        raise ValueError(
            f"MGSM rows without {MGSM_PRIMARY} in {', '.join(stale)}: the items.csv was built "
            "before the final-answer score existed (or has no gold answer); rerun "
            "`scripts/bench.py rows <spec>` for it"
        )


def score_metric(bench: str) -> C.Metric:
    return C.chrf_metric() if bench == "flores" else C.mean_metric("mean", 100.0, "score_pp")


def _source(row: Mapping[str, Any]) -> str:
    return str(row.get("_source") or row.get("experiment") or "unknown source")


def _stat_rows(rows: Iterable[Mapping[str, Any]], stats: Stats) -> list[dict[str, Any]]:
    """Contrast rows; a repeated (cell, pair, seed) raises, naming both sources (`_source` =
    the items.csv path set by the CLI, else the `experiment` column)."""
    out = []
    seen: dict[tuple, str] = {}
    for r in rows:
        s = stats(r)
        if s is None:
            continue
        cell = (model_name(r), decoder_label(r), r["lang"])
        key = (cell, r["pair"], r.get("seed"))
        if key in seen:
            raise ValueError(
                f"duplicate row for cell {cell}, pair {r['pair']!r}, seed {r.get('seed')!r}: "
                f"in {seen[key]} and in {_source(r)}; pass each reference cell from one "
                "items.csv only"
            )
        seen[key] = _source(r)
        out.append({"item": r["pair"], "cell": cell, "stats": s, "seed": r.get("seed")})
    return out


def cell_values(
    rows: Sequence[Mapping[str, Any]],
    metric: C.Metric,
    stats: Stats,
    *,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOT_SEED,
) -> dict[Cell, dict[str, Any]]:
    """cell -> {value, ci_lo, ci_hi, n} (raw, bootstrap over pairs)."""
    srows = _stat_rows(rows, stats)
    out: dict[Cell, dict[str, Any]] = {}
    for cell in sorted({r["cell"] for r in srows}):
        res = C.bootstrap_contrast(
            [r for r in srows if r["cell"] == cell],
            {cell: 1.0},
            metric,
            n_resamples=n_resamples,
            seed=seed,
        )
        out[cell] = {
            "value": res.estimate,
            "ci_lo": res.ci_low,
            "ci_hi": res.ci_high,
            "n": res.n_items[cell],
        }
    return out


def _lang_key(lang: str) -> int:
    return LANG_ORDER.index(lang) if lang in LANG_ORDER else len(LANG_ORDER)


# metric name -> (metric factory(bench), per-row stats factory(bench))
Spec = Mapping[str, "tuple[Callable[[str], C.Metric], Callable[[str], Stats]]"]


def _table(
    rows: Sequence[Mapping[str, Any]],
    spec: Spec,
    *,
    benches: Sequence[str] | None = None,
    langs: Sequence[str] | None = None,
    n_resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """One output row per (benchmark, model, decoder, lang, metric)."""
    out: list[dict[str, Any]] = []
    for bench in sorted({bench_of(r) for r in rows}):
        if benches is not None and bench not in benches:
            continue
        brows = [r for r in rows if bench_of(r) == bench and (langs is None or r["lang"] in langs)]
        for name, (metric, stats) in spec.items():
            values = cell_values(
                brows, metric(bench), stats(bench), n_resamples=n_resamples, seed=seed
            )
            for (model, dec, lang), v in values.items():
                out.append(
                    {
                        "benchmark": bench,
                        "model": model,
                        "decoder": dec,
                        "lang": lang,
                        "metric": name,
                        **v,
                    }
                )
    out.sort(
        key=lambda r: (r["benchmark"], r["metric"], r["model"], r["decoder"], _lang_key(r["lang"]))
    )
    return out


def t1_scores(rows, *, n_resamples=N_RESAMPLES, seed=BOOT_SEED):
    """Score per cell. `value`/`ci_lo`/`ci_hi`: the PRIMARY score, `primary_scorer` names it:
    MGSM exact match (pp) of the final-answer extractor (`mgsm_final_correct`), corpus chrF++ on
    FLORES+. MGSM rows also carry the `secondary_*` columns: the lm-eval `flexible-extract` mean
    (pp, `quality_primary`) with its CI95 and n, kept for compatibility with experiment 1
    [hypothesis: the primary extractor is unvalidated against human labels]."""
    check_final_answer_columns(r for r in rows if bench_of(r) == "mgsm")
    spec = {"score": (score_metric, score_stats)}
    out = _table(rows, spec, benches=SCORE_BENCHES, n_resamples=n_resamples, seed=seed)
    mgsm_rows = [r for r in rows if bench_of(r) == "mgsm"]
    secondary = cell_values(
        mgsm_rows,
        score_metric("mgsm"),
        _num(MGSM_SECONDARY),
        n_resamples=n_resamples,
        seed=seed,
    )
    for r in out:
        r["primary_scorer"] = PRIMARY_SCORER[r["benchmark"]]
        if r["benchmark"] == "mgsm":
            v = secondary.get((r["model"], r["decoder"], r["lang"]))
            r["secondary_scorer"] = SECONDARY_SCORER["mgsm"]
            r["secondary_value"] = v["value"] if v else None
            r["secondary_ci_lo"] = v["ci_lo"] if v else None
            r["secondary_ci_hi"] = v["ci_hi"] if v else None
            r["secondary_n"] = v["n"] if v else 0
    return out


def t2_speed(rows, *, n_resamples=N_RESAMPLES, seed=BOOT_SEED):
    """Tokens per forward (mean of tpf_content), forwards per token (pooled), forwards per word,
    NFE per item.

    Forwards per word (decode + commit forwards over the output words) is computed only where
    the word count is valid (final review B, Important 2): `\\p{L}+` words in es, en, de, fr, ru
    and sw, the `broken_words@2` word (a letter run with its combining marks) in bn and te, whose
    vowel signs `\\p{L}+` splits. In ja, th and zh (no whitespace word boundaries) it is absent:
    one row per cell with value, CI and n empty (n = 0) and the reason in `note`."""

    def mean(name):
        return lambda _b: C.mean_metric("mean", name=name)

    spec = {
        "tokens_per_forward": (mean("tpf"), lambda _b: _num("tpf_content")),
        "forwards_per_token": (
            lambda _b: C.pooled_ratio("ratio", name="fpt"),
            lambda _b: _num("nfe_to_last_content", "n_content"),
        ),
        "forwards_per_word": (mean("fpw"), lambda _b: _num("nfe_gen_per_word")),
        "nfe_total": (mean("nfe"), lambda _b: _num("nfe_total")),
    }
    out = _table(rows, spec, n_resamples=n_resamples, seed=seed)
    for r in out:
        if r["metric"] == "forwards_per_word" and r["lang"] in MARK_WORD_LANGS:
            r["note"] = MARK_WORD_NOTE
    cells = {(r["benchmark"], r["model"], r["decoder"], r["lang"]) for r in out}
    for bench, model, dec, lang in cells:
        if lang in NO_WORD_LANGS:
            out.append(
                {
                    "benchmark": bench,
                    "model": model,
                    "decoder": dec,
                    "lang": lang,
                    "metric": "forwards_per_word",
                    "value": None,
                    "ci_lo": None,
                    "ci_hi": None,
                    "n": 0,
                    "note": NO_WORD_NOTE,
                }
            )
    out.sort(
        key=lambda r: (r["benchmark"], r["metric"], r["model"], r["decoder"], _lang_key(r["lang"]))
    )
    return out


def t3_word_breaks(rows, *, n_resamples=N_RESAMPLES, seed=BOOT_SEED):
    """Broken words per 100 words (non_word + splice), the 8 languages with a lexicon."""
    spec = {"broken_per_100": (lambda _b: C.broken_words_per_100(), lambda _b: _wb)}
    out = _table(rows, spec, langs=BW_LANGS, n_resamples=n_resamples, seed=seed)
    for r in out:
        r["lexicon"] = WEAK_LEXICON.get(r["lang"], "full")
    return out


def t4_length_cuts(rows, *, n_resamples=N_RESAMPLES, seed=BOOT_SEED):
    """Percent of outputs cut by the length limit (truncated)."""
    spec = {
        "truncated_pct": (
            lambda _b: C.mean_metric("mean", 100.0, "truncated_pct"),
            lambda _b: _truncated,
        )
    }
    return _table(rows, spec, n_resamples=n_resamples, seed=seed)


def t5_token_cost(cost_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Token cost per tokenizer and language (ratio to en, CI95 from `scripts/token_cost.py`)."""
    out = []
    for r in cost_rows:
        out.append(
            {
                "tokenizer": r.get("tokenizer_id", r.get("tokenizer")),
                "models": r.get("models", ""),
                "lang": r["lang"],
                "ratio": float(r.get("mean_ratio", r.get("ratio"))),
                "ci_lo": float(r["ci_lo"]),
                "ci_hi": float(r["ci_hi"]),
                "median": float(r.get("median_ratio", r.get("median"))),
            }
        )
    out.sort(key=lambda r: (str(r["tokenizer"]), _lang_key(r["lang"])))
    return out


# --- T6: paired differences ------------------------------------------------------------------

AR_TO_DIFFUSION = "AR -> diffusion, same weights (Nemotron)"
L2R_TO_DIFFUSION = "L2R -> diffusion decoder, same weights (Nemotron)"
QWEN_TO_FAST = "Qwen -> Fast-dLLM v2 (different weights)"
L2R = "L2R"  # `decoder_label` of threshold-prefix with tau >= 1


def t6_differences(rows, *, n_resamples=N_RESAMPLES, seed=BOOT_SEED):
    """Paired-by-pair score differences (decoder minus anchor), per benchmark and language, on
    the PRIMARY score (MGSM: `mgsm_final_correct`, the final-answer extractor; FLORES+: chrF++).
    `AR_TO_DIFFUSION`: Nemotron AR -> each Nemotron diffusion decoder (L2R included).
    `L2R_TO_DIFFUSION`: Nemotron L2R -> each other Nemotron diffusion decoder (PARD, top-k): the
    interval that decides the L2R gate, same weights, one pair of items per language.
    `QWEN_TO_FAST`: Qwen AR -> each Fast-dLLM v2 decoder. Cells whose anchor is missing are
    skipped."""
    check_final_answer_columns(r for r in rows if bench_of(r) == "mgsm")
    out: list[dict[str, Any]] = []
    for bench in SCORE_BENCHES:
        srows = _stat_rows([r for r in rows if bench_of(r) == bench], score_stats(bench))
        cells = {r["cell"] for r in srows}
        metric = score_metric(bench)
        for name, diff_model, anchor_model, anchor_dec in (
            (AR_TO_DIFFUSION, NEMOTRON, NEMOTRON, AR),
            (L2R_TO_DIFFUSION, NEMOTRON, NEMOTRON, L2R),
            (QWEN_TO_FAST, FAST, QWEN, AR),
        ):
            for cell in sorted(cells, key=lambda c: (c[1], _lang_key(c[2]))):
                model, dec, lang = cell
                if model != diff_model or dec in (AR, anchor_dec):
                    continue
                anchor = (anchor_model, anchor_dec, lang)
                if anchor not in cells:
                    continue
                res = C.bootstrap_contrast(
                    [r for r in srows if r["cell"] in (cell, anchor)],
                    C.difference(cell, anchor),
                    metric,
                    n_resamples=n_resamples,
                    seed=seed,
                )
                out.append(
                    {
                        "comparison": name,
                        "benchmark": bench,
                        "decoder": dec,
                        "lang": lang,
                        "anchor": f"{anchor_model} {anchor_dec}",
                        "value": res.estimate,
                        "ci_lo": res.ci_low,
                        "ci_hi": res.ci_high,
                        "n": res.n_units,
                    }
                )
    return out


# --- IO --------------------------------------------------------------------------------------


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return path


def select_tokenizer(cost_rows: Sequence[Mapping[str, Any]], needle: str) -> list[dict[str, Any]]:
    """T5 rows of the tokenizer whose id or models field contains `needle`."""
    needle = needle.lower()
    keep = [
        r for r in t5_token_cost(cost_rows) if needle in f"{r['tokenizer']} {r['models']}".lower()
    ]
    if not keep:
        raise ValueError(f"no tokenizer matching {needle!r} in the token-cost rows")
    return keep


# --- figures ---------------------------------------------------------------------------------

LANG_COLORS = {"es": "#eb6834", "en": "#2a78d6"}
MODEL_MARKERS = {NEMOTRON: "o", FAST: "s", QWEN: "^"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _by_key(table: Sequence[Mapping[str, Any]], metric: str) -> dict[tuple, Mapping[str, Any]]:
    return {
        (r["benchmark"], r["model"], r["decoder"], r["lang"]): r
        for r in table
        if r["metric"] == metric
    }


def _err(rows: Sequence[Mapping[str, Any]]) -> list[list[float]]:
    lo = [max(r["value"] - r["ci_lo"], 0.0) if r["ci_lo"] is not None else 0.0 for r in rows]
    hi = [max(r["ci_hi"] - r["value"], 0.0) if r["ci_hi"] is not None else 0.0 for r in rows]
    return [lo, hi]


def _save(fig, out_dir: Path, name: str, data: Sequence[Mapping[str, Any]]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    _plt().close(fig)
    return [png, write_csv(out_dir / f"{name}.csv", data)]


def _panels(t1: Sequence[Mapping[str, Any]]):
    plt = _plt()
    benches = [b for b in SCORE_BENCHES if any(r["benchmark"] == b for r in t1)] or ["mgsm"]
    fig, axes = plt.subplots(1, len(benches), figsize=(5 * len(benches), 3.8), squeeze=False)
    return fig, benches, axes[0]


def fig_a1(t1, out_dir: Path) -> list[Path]:
    """Es/en score per cell (model x decoder), one panel per benchmark."""
    fig, benches, axes = _panels(t1)
    data: list[Mapping[str, Any]] = []
    for ax, bench in zip(axes, benches, strict=True):
        rows = [r for r in t1 if r["benchmark"] == bench and r["lang"] in LANG_COLORS]
        cells = sorted({(r["model"], r["decoder"]) for r in rows})
        for i, (model, dec) in enumerate(cells):
            for lang, dx in (("es", -0.12), ("en", 0.12)):
                hit = [
                    r for r in rows if (r["model"], r["decoder"], r["lang"]) == (model, dec, lang)
                ]
                if hit:
                    ax.errorbar(
                        [i + dx],
                        [hit[0]["value"]],
                        yerr=_err(hit),
                        fmt=MODEL_MARKERS.get(model, "o"),
                        color=LANG_COLORS[lang],
                        label=lang,
                    )
                    data.append(hit[0])
        ax.set_xticks(
            range(len(cells)), [f"{m}\n{d}" for m, d in cells], rotation=60, ha="right", fontsize=6
        )
        ax.set_ylabel(SCORE_LABEL[bench])
        ax.set_title(bench.upper())
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                dict(zip(labels, handles, strict=True)).values(), dict.fromkeys(labels), fontsize=7
            )
    return _save(fig, out_dir, "A1_scores_es_en", data)


def fig_a2(t1, t2, out_dir: Path) -> list[Path]:
    """Score against forwards per token, per language (quality/cost frontier)."""
    fpt = _by_key(t2, "forwards_per_token")
    fig, benches, axes = _panels(t1)
    data: list[dict[str, Any]] = []
    for ax, bench in zip(axes, benches, strict=True):
        for r in t1:
            x = fpt.get((bench, r["model"], r["decoder"], r["lang"]))
            if r["benchmark"] != bench or r["lang"] not in LANG_COLORS or x is None:
                continue
            ax.errorbar(
                [x["value"]],
                [r["value"]],
                yerr=_err([r]),
                xerr=_err([x]),
                fmt=MODEL_MARKERS.get(r["model"], "o"),
                color=LANG_COLORS[r["lang"]],
            )
            data.append(
                {
                    "benchmark": bench,
                    "model": r["model"],
                    "decoder": r["decoder"],
                    "lang": r["lang"],
                    "forwards_per_token": x["value"],
                    "fpt_ci_lo": x["ci_lo"],
                    "fpt_ci_hi": x["ci_hi"],
                    "score": r["value"],
                    "scorer": PRIMARY_SCORER[bench],
                    "score_ci_lo": r["ci_lo"],
                    "score_ci_hi": r["ci_hi"],
                }
            )
        ax.set_xlabel("forwards per token")
        ax.set_ylabel(SCORE_LABEL[bench])
        ax.set_title(bench.upper())
    return _save(fig, out_dir, "A2_score_vs_forwards", data)


A3_DECODERS = ("L2R", "PARD", "k=2", "k=4")  # design section 7, A3 (PARD: every tau)


def _a3_rank(decoder: str) -> int | None:
    """Position of a decoder in `A3_DECODERS` (every PARD tau shares the PARD slot), or None."""
    if is_pard(decoder):
        return A3_DECODERS.index("PARD")
    return A3_DECODERS.index(decoder) if decoder in A3_DECODERS else None


def fig_a3(t3, out_dir: Path) -> list[Path]:
    """Word breaks per 100 words, es and en, one panel per benchmark: the decoders of the design
    (L2R, PARD, top-k with k = 2 and k = 4, co-reveal) for Nemotron and Fast-dLLM v2."""
    rows = [
        r
        for r in t3
        if r["lang"] in LANG_COLORS
        and r["model"] in (NEMOTRON, FAST)
        and _a3_rank(r["decoder"]) is not None
    ]
    fig, benches, axes = _panels(rows)
    data: list[Mapping[str, Any]] = []
    for ax, bench in zip(axes, benches, strict=True):
        panel = [r for r in rows if r["benchmark"] == bench]
        decs = sorted({r["decoder"] for r in panel}, key=lambda d: (_a3_rank(d), d))
        for r in panel:
            dx = (-0.2 if r["model"] == NEMOTRON else 0.2) + (-0.05 if r["lang"] == "es" else 0.05)
            ax.errorbar(
                [decs.index(r["decoder"]) + dx],
                [r["value"]],
                yerr=_err([r]),
                fmt=MODEL_MARKERS[r["model"]],
                color=LANG_COLORS[r["lang"]],
            )
            data.append(r)
        ax.set_xticks(range(len(decs)), decs, rotation=30, ha="right")
        ax.set_ylabel("broken words per 100 words")
        ax.set_title(
            f"{bench.upper()}: Nemotron (circle), Fast-dLLM v2 (square); es orange, en blue",
            fontsize=7,
        )
    return _save(fig, out_dir, "A3_word_breaks", data)


def fig_b1(t1, out_dir: Path) -> list[Path]:
    """MGSM score per language ordered by data tier: Nemotron AR and PARD, with Fast-dLLM v2 PARD
    and Qwen AR marks in es and en."""
    plt = _plt()
    rows = [r for r in t1 if r["benchmark"] == "mgsm"]
    langs = [lang for lang in LANG_ORDER if any(r["lang"] == lang for r in rows)]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    data: list[Mapping[str, Any]] = []
    series = (
        ("Nemotron AR", lambda r: r["model"] == NEMOTRON and r["decoder"] == AR, "o-", "#6b6b6b"),
        (
            "Nemotron PARD",
            lambda r: r["model"] == NEMOTRON and is_pard(r["decoder"]),
            "s-",
            "#2a78d6",
        ),
    )
    for label, pick, fmt, color in series:
        pts = sorted((r for r in rows if pick(r)), key=lambda r: langs.index(r["lang"]))
        if pts:
            ax.errorbar(
                [langs.index(r["lang"]) for r in pts],
                [r["value"] for r in pts],
                yerr=_err(pts),
                fmt=fmt,
                color=color,
                label=label,
                capsize=2,
            )
            data += pts
    marks = (
        ("Fast-dLLM v2 PARD", lambda r: r["model"] == FAST and is_pard(r["decoder"]), "D"),
        ("Qwen AR", lambda r: r["model"] == QWEN and r["decoder"] == AR, "^"),
    )
    for label, pick, marker in marks:
        pts = [r for r in rows if pick(r)]
        if pts:
            ax.scatter(
                [langs.index(r["lang"]) for r in pts],
                [r["value"] for r in pts],
                marker=marker,
                color="#eb6834",
                label=label,
                zorder=3,
            )
            data += pts
    ax.set_xticks(
        range(len(langs)),
        [f"{lang}\n(tier {TIERS.get(lang, 'ref')})" for lang in langs],
        fontsize=7,
    )
    ax.set_ylabel("MGSM exact match, final answer (pp)")
    ax.legend(fontsize=7)
    return _save(fig, out_dir, "B1_mgsm_by_tier", data)


def fig_b2(t3, out_dir: Path) -> list[Path]:
    """PARD word breaks in the 8 supported languages; Fast-dLLM v2 PARD (es, en) as reference."""
    plt = _plt()
    rows = [
        r
        for r in t3
        if is_pard(r["decoder"]) and r["lang"] in BW_LANGS and r["benchmark"] == "mgsm"
    ]
    langs = [
        lang for lang in LANG_ORDER if lang in BW_LANGS and any(r["lang"] == lang for r in rows)
    ]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    data: list[Mapping[str, Any]] = []
    for model, color, dx in ((NEMOTRON, "#2a78d6", -0.08), (FAST, "#eb6834", 0.08)):
        pts = [r for r in rows if r["model"] == model]
        if pts:
            ax.errorbar(
                [langs.index(r["lang"]) + dx for r in pts],
                [r["value"] for r in pts],
                yerr=_err(pts),
                fmt="o",
                color=color,
                label=f"{model} PARD",
                capsize=2,
            )
            data += pts
    ax.set_xticks(
        range(len(langs)), [lang + ("*" if lang in WEAK_LEXICON else "") for lang in langs]
    )
    ax.set_ylabel("broken words per 100 words")
    ax.set_xlabel("* weaker lexicon: bn wordfreq only; sw, te Hunspell only")
    ax.legend(fontsize=7)
    return _save(fig, out_dir, "B2_pard_word_breaks", data)


B3_MODELS = ((NEMOTRON, "o", "#2a78d6"), (FAST, "D", "#eb6834"))


def fig_b3(
    t2, cost_by_model: Mapping[str, Sequence[Mapping[str, Any]]], out_dir: Path
) -> list[Path]:
    """PARD tokens per forward against token cost, one point per language and model. Each model's
    PARD rows are joined to the token cost of its own tokenizer (`cost_by_model[model]`: Nemotron
    to the Nemotron tokenizer, Fast-dLLM v2 to the Qwen2.5 one); a model without an entry has no
    points. The model is in the plot (marker and colour) and in the exported CSV."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.8))
    data = []
    for model, marker, color in B3_MODELS:
        cost = {r["lang"]: r for r in cost_by_model.get(model, ())}
        rows = [
            r
            for r in t2
            if r["metric"] == "tokens_per_forward"
            and r["model"] == model
            and is_pard(r["decoder"])
            and r["benchmark"] == "mgsm"
            and r["lang"] in cost
        ]
        for n, r in enumerate(rows):
            c = cost[r["lang"]]
            ax.errorbar(
                [c["ratio"]],
                [r["value"]],
                yerr=_err([r]),
                xerr=[[c["ratio"] - c["ci_lo"]], [c["ci_hi"] - c["ratio"]]],
                fmt=marker,
                color=color,
                label=f"{model} PARD" if n == 0 else None,
            )
            ax.annotate(
                r["lang"],
                (c["ratio"], r["value"]),
                fontsize=7,
                xytext=(3, 3),
                textcoords="offset points",
            )
            data.append(
                {
                    "model": model,
                    "decoder": r["decoder"],
                    "lang": r["lang"],
                    "tokenizer": c["tokenizer"],
                    "token_cost": c["ratio"],
                    "cost_ci_lo": c["ci_lo"],
                    "cost_ci_hi": c["ci_hi"],
                    "tokens_per_forward": r["value"],
                    "tpf_ci_lo": r["ci_lo"],
                    "tpf_ci_hi": r["ci_hi"],
                }
            )
    ax.set_xlabel("token cost (tokens / tokens in en, own tokenizer)")
    ax.set_ylabel("PARD tokens per forward")
    if data:
        ax.legend(fontsize=7)
    return _save(fig, out_dir, "B3_tpf_vs_token_cost", data)


def write_absent(path: Path, what: str, reason: str) -> Path:
    """A one-line text file that says which output is absent and why (a table or figure whose
    input does not exist is reported, never silently left out)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{what} absent: {reason}\n", encoding="utf-8")
    return path


def build_report(
    rows: Sequence[Mapping[str, Any]],
    cost_rows: Sequence[Mapping[str, Any]] | None,
    out_dir: Path,
    *,
    tokenizer: str = "nemotron",
    fast_tokenizer: str = "qwen2.5",
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOT_SEED,
    figures: bool = True,
    token_cost_absent: str = "no token-cost rows were given",
) -> list[Path]:
    """Write T1-T6 (CSV) and, unless `figures` is False, A1-A3 and B1-B3 (PNG + CSV). `tokenizer`
    and `fast_tokenizer`: substrings of the token-cost tokenizer id for the Nemotron and the
    Fast-dLLM v2 points of B3 (each model uses its own tokenizer's cost).

    `cost_rows` is optional: T1-T4 and T6 use only the item rows. With `cost_rows` None, T5 and
    figure B3 (the two outputs that need the token cost) are absent, each with a one-line
    `<name>.absent.txt` holding `token_cost_absent`, and every other output is written."""
    kw = {"n_resamples": n_resamples, "seed": seed}
    t1, t2, t3 = t1_scores(rows, **kw), t2_speed(rows, **kw), t3_word_breaks(rows, **kw)
    t4, t6 = t4_length_cuts(rows, **kw), t6_differences(rows, **kw)
    tables = [
        ("T1_scores.csv", t1),
        ("T2_speed.csv", t2),
        ("T3_word_breaks.csv", t3),
        ("T4_length_cuts.csv", t4),
        ("T6_paired_differences.csv", t6),
    ]
    if cost_rows is not None:
        tables.insert(4, ("T5_token_cost.csv", t5_token_cost(cost_rows)))
    written = [write_csv(out_dir / name, table) for name, table in tables]
    if cost_rows is None:
        written.append(write_absent(out_dir / "T5_token_cost.absent.txt", "T5", token_cost_absent))
    if figures:
        written += fig_a1(t1, out_dir) + fig_a2(t1, t2, out_dir) + fig_a3(t3, out_dir)
        written += fig_b1(t1, out_dir) + fig_b2(t3, out_dir)
        if cost_rows is None:
            written.append(
                write_absent(out_dir / "B3_tpf_vs_token_cost.absent.txt", "B3", token_cost_absent)
            )
        else:
            cost_by_model = {NEMOTRON: select_tokenizer(cost_rows, tokenizer)}
            try:  # Fast-dLLM v2 reference points need the Qwen2.5 tokenizer rows; none: no points
                cost_by_model[FAST] = select_tokenizer(cost_rows, fast_tokenizer)
            except ValueError:
                pass
            written += fig_b3(t2, cost_by_model, out_dir)
    return written
