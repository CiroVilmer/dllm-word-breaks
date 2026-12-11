"""Experiment 1, second module: numbers added after review round 1 (same-machine grouping
contrasts, the k = 4 arms, the mechanism table, frontier excess with intervals, the word-break
square, registered FLORES+ tests, FLORES+ rescored on the translation line, language fidelity,
tokens per pass of each arm, batch identity, and the within-word commit order).

It runs after `numbers_exp1` and reuses its helpers (`collect`, `bootstrap`, `ratio_stat`, ...).
Published CSV cells are read verbatim (`reg.cell`); what no published file holds is computed
here from the per-item files (`reg.computed`, status "exploratory"); arithmetic on registered
values is `reg.derived`. Every computed value that has a published counterpart is checked
against it when the registry is built.

Bootstraps are paired percentile bootstraps over item pairs (es and en of a pair drawn together),
10,000 resamples, seed 0, stratified by benchmark when several benchmarks are pooled, with the
draw sequence of `paperlib.paired_bootstrap` (`numbers_exp1.bootstrap`). The published arm
contrasts (`checkpoint-2/plots/data/contrasts.csv`) use `dllm_planners.analysis.contrasts`, a
different draw sequence: the point estimates are identical, the interval ends differ in the
second or third decimal.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numbers_exp1 as E
import numpy as np
from paperlib import (
    Registry,
    RegistryError,
    ifeval_language_exclusion,
    index_cells,
    items_files,
    load_items,
)

# --------------------------------------------------------------------------- constants

EXP_ARMS = ["cp2-arms-mgsm", "cp2-arms-ifeval"]
EXP_ALL = E.EXP1 + EXP_ARMS

FDV2 = E.FDV2
LANGS = E.LANGS
EXPL = E.EXPL
H2 = E.H2
CONTRASTS2 = E.CONTRASTS2
SQUARE_STEPS = E.SQUARE_STEPS
SQUARE_EFFECTS = E.SQUARE_EFFECTS

CP1PLOTS = f"{E.CP}/checkpoint-1/plots/data"
MECH1 = f"{CP1PLOTS}/mechanism.csv"
MECH2 = f"{E.CP2}/plots/data/mechanism.csv"
CELLS3 = f"{E.CP}/checkpoint-3/plots/data/cells.csv"
WBQ = f"{E.CP4A}/tables/word_breaks.csv"
FLRES = f"{E.CP4A}/flores/rescored_contrasts.csv"
FID = "results/cp4-dllm-mgsm/summary_language_fidelity.csv"

# Sibling checkout that holds the word rows of checkpoint 1 (they are not under the main
# checkout's results/: only the k = 2 reference rows were copied there). Optional input of B44.
SIBLING = "../dllm-planners-analysis"

ARM_SETTINGS = {
    "plain": "k2-b16",
    "opw": "k2-gopw-b16",
    "rp": "k2-grp-b16",
    "nap": "k2-gnap-b16",
    "sb": "k2-gsb-b16",
}
K4_SETTINGS = {"plain": "k4-b16", "opw": "k4-gopw-b16", "rp": "k4-grp-b16"}
SRC_BOOT = "paired bootstrap over item pairs (es and en drawn together), 10,000 resamples, seed 0"
SRC_BOOT_STRATA = SRC_BOOT + ", stratified by benchmark"
SRC_WB = "word breaks = 100 * sum(bw_non_word + bw_splice) / sum(bw_words) (ratio of sums), Zipf tau 1.5, IFEval response-language exclusion (28 pairs)"


def _kw(**extra: str) -> dict[str, str]:
    """Registration keywords of an exploratory entry."""
    return {"status": EXPL, **extra}


def _have(reg: Registry, key: str) -> bool:
    return key in reg.entries


def _same(reg: Registry, value: float, key: str, tol: float = 1e-9) -> None:
    """Fail the build when a value recomputed here differs from an entry already registered."""
    ref = reg.value(key)
    if not abs(ref - value) <= tol:
        raise RegistryError(f"cross-check failed: computed {value!r} vs registered {key} = {ref!r}")


def _pair_set(p: E.Paired) -> str:
    return f"{p.n} pairs"


# --------------------------------------------------------------------------- generic statistics


def rate_stat(p: E.Paired, tag: str, lang: str) -> Callable[[np.ndarray], np.ndarray]:
    """Word breaks per 100 words of cell `tag` in `lang`."""
    return E.ratio_stat(p.v[f"{tag}.{lang}.num"], p.v[f"{tag}.{lang}.words"])


def contrast_stats(
    p: E.Paired, contrasts: Mapping[str, tuple[str, str]], langs: Sequence[str] = LANGS
) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Statistics `rate.<tag>.<lang>` for every cell used and `<name>.<lang>` = rate(a) - rate(b)
    for each contrast name -> (a, b)."""
    out: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    tags = {t for ab in contrasts.values() for t in ab}
    for lang in langs:
        for t in sorted(tags):
            out[f"rate.{t}.{lang}"] = rate_stat(p, t, lang)
        for name, (a, b) in contrasts.items():
            out[f"{name}.{lang}"] = E.combine(
                np.subtract, out[f"rate.{a}.{lang}"], out[f"rate.{b}.{lang}"]
            )
    return out


def score_contrast_stats(
    p: E.Paired, contrasts: Mapping[str, tuple[str, str]]
) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """`score.<tag>.<lang>` (mean, pp) and `<name>.<lang>` = score(a) - score(b), pp."""
    out: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    tags = {t for ab in contrasts.values() for t in ab}
    for lang in LANGS:
        for t in sorted(tags):
            out[f"score.{t}.{lang}"] = E.mean_stat(p.v[f"{t}.{lang}.q"], 100.0)
        for name, (a, b) in contrasts.items():
            out[f"{name}.{lang}"] = E.combine(
                np.subtract, out[f"score.{a}.{lang}"], out[f"score.{b}.{lang}"]
            )
    return out


def _contrast_entries(
    reg: Registry,
    base: str,
    res: Mapping[str, tuple[float, float, float]],
    name: str,
    lang: str,
    a: str,
    b: str,
    *,
    source: str,
    files: Sequence[str],
    fmt: str = "+.2f",
    ab_fmt: str = ".2f",
    published_a: Mapping[str, object] | None = None,
    published_b: Mapping[str, object] | None = None,
    rate_prefix: str = "rate",
    **kw: str,
) -> None:
    """`base.est/.lo/.hi/.ci` of a contrast and `base.a` / `base.b` = the two cell values."""
    E._computed_ci(
        reg,
        base,
        res[f"{name}.{lang}"],
        fmt,
        source=source,
        files=files,
        est_key=f"{base}.est",
        **kw,
    )
    reg.computed(
        f"{base}.a",
        res[f"{rate_prefix}.{a}.{lang}"][0],
        ab_fmt,
        source=source + " (cell a)",
        files=files,
        published=published_a,
        **kw,
    )
    reg.computed(
        f"{base}.b",
        res[f"{rate_prefix}.{b}.{lang}"][0],
        ab_fmt,
        source=source + " (cell b)",
        files=files,
        published=published_b,
        **kw,
    )


# --------------------------------------------------------------------------- B10


def register_b10(reg: Registry, idx: Mapping, excl: set[str]) -> None:
    """Same-machine grouping contrasts at k = 2: one-per-word minus shifted-boundary placebo
    (published cells) and minus no-adjacent-pair (computed; no published row)."""
    note_sb = "both cells ran on Franco's VM (checkpoint 2); one-per-word minus shifted-boundary placebo; Zipf tau 1.5; IFEval exclusion for word breaks, none for scores; the CI is the published contrasts.csv one (different bootstrap draws than the computed entries of this module)"
    for scope in ("pooled", "mgsm", "ifeval"):
        for lang in LANGS:
            w = {
                "a": ARM_SETTINGS["opw"],
                "b": ARM_SETTINGS["sb"],
                "outcome": "word_breaks_per_100",
                "tau": "1.5",
                "scope": scope,
                "lang": lang,
            }
            base = f"armsb.opw.wb.{scope}.{lang}"
            E._cell_ci(
                reg,
                base,
                CONTRASTS2,
                w,
                ("estimate", "ci95_low", "ci95_high"),
                "+.2f",
                est_key=f"{base}.est",
                note=note_sb,
            )
            reg.cell(f"{base}.a", CONTRASTS2, w, "value_a", ".2f", note=note_sb)
            reg.cell(f"{base}.b", CONTRASTS2, w, "value_b", ".2f", note=note_sb)
    for b, outcome in (
        ("mgsm", "score_pp (exact match)"),
        ("ifeval", "score_pp (prompt-level strict)"),
    ):
        for lang in LANGS:
            w = {
                "a": ARM_SETTINGS["opw"],
                "b": ARM_SETTINGS["sb"],
                "outcome": outcome,
                "scope": b,
                "lang": lang,
            }
            base = f"armsb.opw.score.{b}.{lang}"
            E._cell_ci(
                reg,
                base,
                CONTRASTS2,
                w,
                ("estimate", "ci95_low", "ci95_high"),
                "+.1f",
                est_key=f"{base}.est",
                note=note_sb,
            )

    cells = {"opw": (FDV2, ARM_SETTINGS["opw"]), "nap": (FDV2, ARM_SETTINGS["nap"])}
    for scope, benches in (
        ("pooled", ("mgsm", "ifeval")),
        ("mgsm", ("mgsm",)),
        ("ifeval", ("ifeval",)),
    ):
        files = items_files([f"cp2-arms-{b}" for b in benches])
        p = E.collect(idx, cells, benches, E.WB_FIELDS, excl)
        strata = p.strata if len(benches) > 1 else None
        res = E.bootstrap(contrast_stats(p, {"d": ("opw", "nap")}), p.n, strata=strata)
        src = (
            f"{', '.join(files)}: settings {ARM_SETTINGS['opw']} minus {ARM_SETTINGS['nap']} (both ran on "
            f"Franco's VM, checkpoint 2); {SRC_WB}; {_pair_set(p)} ({scope}); "
            f"{SRC_BOOT_STRATA if strata is not None else SRC_BOOT}"
        )
        for lang in LANGS:
            where = {
                "a": ARM_SETTINGS["opw"],
                "b": ARM_SETTINGS["sb"],
                "outcome": "word_breaks_per_100",
                "tau": "1.5",
                "scope": scope,
                "lang": lang,
            }
            where_nap = {**where, "a": ARM_SETTINGS["nap"], "b": "k2-b16"}
            _check_pairs(reg, p.n, where)
            _contrast_entries(
                reg,
                f"armnap.opw.wb.{scope}.{lang}",
                res,
                "d",
                lang,
                "opw",
                "nap",
                source=src,
                files=files,
                published_a={"path": CONTRASTS2, "where": where, "column": "value_a", "tol": 1e-4},
                published_b={
                    "path": CONTRASTS2,
                    "where": where_nap,
                    "column": "value_a",
                    "tol": 1e-4,
                },
                **_kw(
                    note="one-per-word minus no-adjacent-pair; a and b equal the published cells"
                ),
            )


def _check_pairs(reg: Registry, n: int, where: Mapping[str, str]) -> None:
    """The pair count of a computed contrast equals the published contrast's `n_items`."""
    from paperlib import find_row, to_float  # noqa: PLC0415

    row = find_row(reg.csv(CONTRASTS2), where, reg.path(CONTRASTS2))
    if int(round(to_float(row["n_items"]))) != n:
        raise RegistryError(f"pair count {n} differs from {CONTRASTS2} n_items {row['n_items']}")


# --------------------------------------------------------------------------- B11


def _check_cell_counts(
    reg: Registry, p: E.Paired, tag: str, setting: str, benches: Sequence[str]
) -> None:
    """Words and word breaks per benchmark equal checkpoint 3's cells.csv (IFEval exclusion)."""
    from paperlib import find_row, to_float  # noqa: PLC0415

    for b in benches:
        mask = p.strata == b
        for lang in LANGS:
            row = find_row(
                reg.csv(CELLS3),
                {"benchmark": b, "setting": setting, "lang": lang},
                reg.path(CELLS3),
            )
            for col, key in (("words", "words"), ("word_breaks", "num")):
                got = float(p.v[f"{tag}.{lang}.{key}"][mask].sum())
                if abs(got - to_float(row[col])) > 0.5:
                    raise RegistryError(
                        f"{b} {setting} {lang}: {col} {got} differs from {CELLS3} ({row[col]})"
                    )


def register_b11(reg: Registry, idx: Mapping, excl: set[str]) -> None:
    """The k = 4 arms: word-break rates of plain top-k k = 4, one-per-word and random-paced, the
    contrasts between them (MGSM + IFEval) and the MGSM / IFEval score contrasts."""
    cells = {t: (FDV2, s) for t, s in K4_SETTINGS.items()}
    files = items_files(["cp1-main-mgsm", "cp1-main-ifeval", "cp3-dllm-mgsm", "cp3-dllm-ifeval"])
    where_cells = (
        "plain k = 4 (k4-b16) from cp1-main-* (checkpoint 1, Ciro's VM); one-per-word and "
        "random-paced (k4-gopw-b16, k4-grp-b16) from cp3-dllm-* (checkpoint 3, Franco's VM)"
    )
    p = E.collect(idx, cells, ("mgsm", "ifeval"), E.WB_FIELDS, excl)
    for t, s in K4_SETTINGS.items():
        _check_cell_counts(reg, p, t, s, ("mgsm", "ifeval"))
    contrasts = {
        "opw": ("opw", "plain"),
        "rp": ("rp", "plain"),
        "oprp": ("opw", "rp"),
    }
    res = E.bootstrap(contrast_stats(p, contrasts), p.n, strata=p.strata)
    src = f"items.csv, MGSM + IFEval: {where_cells}; {SRC_WB}; {_pair_set(p)}; {SRC_BOOT_STRATA}"
    for lang in LANGS:
        for t in K4_SETTINGS:
            E._computed_ci(
                reg,
                f"arm4.rate.{t}.wb.mi.{lang}",
                res[f"rate.{t}.{lang}"],
                ".2f",
                source=src,
                files=files,
                **_kw(
                    note="the three cells ran on two machines (plain k = 4: checkpoint 1; arms: checkpoint 3); token identity across VMs not measured"
                ),
            )
        for key, name, a, b, note in (
            (
                f"arm4.opw.wb.mi.{lang}",
                "opw",
                "opw",
                "plain",
                "one-per-word minus plain top-k k = 4; the two cells ran on different VMs (not the same machine)",
            ),
            (
                f"arm4.rp.wb.mi.{lang}",
                "rp",
                "rp",
                "plain",
                "random-paced minus plain top-k k = 4; the two cells ran on different VMs (not the same machine)",
            ),
            (
                f"arm4rp.opw.wb.mi.{lang}",
                "oprp",
                "opw",
                "rp",
                "one-per-word minus random-paced at k = 4; both cells ran on Franco's VM (checkpoint 3): the same-machine contrast",
            ),
        ):
            _contrast_entries(
                reg, key, res, name, lang, a, b, source=src, files=files, **_kw(note=note)
            )
    reg.computed(
        "arm4.pairs.mi",
        p.n,
        "int",
        source=src + " (pairs)",
        files=files,
        **_kw(),
    )

    # Scores (all items, no exclusion): MGSM exact match, IFEval prompt-level strict.
    for b, name in (("mgsm", "MGSM exact match"), ("ifeval", "IFEval prompt-level strict")):
        ps = E.collect(idx, cells, (b,), {"q": E.f_score})
        for t, s in K4_SETTINGS.items():
            if t == "plain":
                exp = f"cp1-main-{b}"
                rel, sel = E.SCORES1, {"experiment": exp, "setting": s}
            else:
                exp = f"cp3-dllm-{b}"
                rel, sel = E.SCORES3, {"experiment": exp, "setting": s}
            for lang in LANGS:
                E._crosscheck(
                    reg,
                    float(ps.v[f"{t}.{lang}.q"].mean()),
                    rel,
                    {**sel, "lang": lang},
                    "score",
                    tol=1e-9,
                    what=f"score {exp} {s} {lang}",
                )
        res_s = E.bootstrap(
            score_contrast_stats(ps, {"opw": ("opw", "plain"), "rp": ("rp", "plain")}), ps.n
        )
        src_s = (
            f"items.csv quality_primary ({name}), mean difference in pp over {_pair_set(ps)}, no exclusion: "
            f"{where_cells}; paired bootstrap over pairs, 10,000 resamples, seed 0"
        )
        files_s = items_files([f"cp1-main-{b}", f"cp3-dllm-{b}"])
        fmt = "+.1f"
        for arm in ("opw", "rp"):
            for lang in LANGS:
                _contrast_entries(
                    reg,
                    f"arm4.{arm}.score.{b}.{lang}",
                    res_s,
                    arm,
                    lang,
                    arm,
                    "plain",
                    source=src_s,
                    files=files_s,
                    fmt=fmt,
                    ab_fmt=".1f",
                    rate_prefix="score",
                    **_kw(note="arm minus plain top-k k = 4; different VMs"),
                )


# --------------------------------------------------------------------------- B12


MECH_CELLS = (
    ("k1", MECH1, "k1-b16", "plain top-k k = 1"),
    ("k2", MECH2, "k2-b16", "plain top-k k = 2 (co-reveal)"),
    ("opw", MECH2, "k2-gopw-b16", "one-per-word, k = 2"),
    ("rp", MECH2, "k2-grp-b16", "random-paced, k = 2"),
    ("nap", MECH2, "k2-gnap-b16", "no-adjacent-pair, k = 2"),
    ("sb", MECH2, "k2-gsb-b16", "shifted-boundary placebo, k = 2"),
    ("k4", MECH1, "k4-b16", "plain top-k k = 4"),
)
MECH_BINS = ("1", "2", "3+")


def mechanism_groups(bins: Mapping[str, tuple[float, float]]) -> dict[str, float]:
    """Groups of one mechanism row set. `bins` maps the bin label ('1', '2', '3+') to
    (n_multi_words, word_breaks). Bin '1' holds the multi-token words with no two pieces
    committed in the same forward pass; the other bins hold the words with co-committed pieces.
    Returns totals, the co-committed share and the break rate per 100 multi-token words."""
    n_all = sum(n for n, _ in bins.values())
    b_all = sum(b for _, b in bins.values())
    n_no, b_no = bins.get("1", (0.0, 0.0))
    n_co = n_all - n_no
    b_co = b_all - b_no
    out = {
        "total": n_all,
        "breaks.all": b_all,
        "breaks.notco": b_no,
        "breaks.notco.share": 100.0 * b_no / b_all if b_all else float("nan"),
        "rate.notco": 100.0 * b_no / n_no if n_no else float("nan"),
        "rate.all": 100.0 * b_all / n_all if n_all else float("nan"),
    }
    if len(bins) > 1:
        out |= {
            "cocommit.n": n_co,
            "cocommit.share": 100.0 * n_co / n_all if n_all else float("nan"),
            "breaks.co": b_co,
            "rate.co": 100.0 * b_co / n_co if n_co else float("nan"),
        }
    return out


def register_b12(reg: Registry) -> None:
    """Mechanism: per bin cells of the two mechanism files, then derived totals and shares."""
    for cell, rel, setting, label in MECH_CELLS:
        scope = (
            "MGSM + IFEval (checkpoint 2 file; IFEval exclusion)"
            if rel == MECH2
            else "MGSM + FLORES+ + IFEval (checkpoint 1 file; IFEval exclusion)"
        )
        note = f"{label}; {scope}; bins by the largest number of a word's pieces revealed in the same forward pass (1 = no co-committed pieces); observational"
        for lang in LANGS:
            present = [
                b
                for b in MECH_BINS
                if any(
                    r["setting"] == setting and r["lang"] == lang and r["bin"] == b
                    for r in reg.csv(rel)
                )
            ]
            if "1" not in present:
                raise RegistryError(f"{rel}: no bin 1 row for {setting} {lang}")
            for b in present:
                bn = b.replace("+", "")
                w = {"setting": setting, "lang": lang, "bin": b}
                reg.cell(f"mech.{cell}.{lang}.b{bn}.n", rel, w, "n_multi_words", "int", note=note)
                reg.cell(
                    f"mech.{cell}.{lang}.b{bn}.breaks", rel, w, "word_breaks", "int", note=note
                )
            _mech_groups(reg, cell, lang, present, note)


# Derived keys of one mechanism cell: (key suffix, format, formula in words, needs co-commit bins).
MECH_DERIVED = (
    ("total", "int", "sum of n_multi_words over the bins", False),
    ("breaks.all", "int", "sum of word_breaks over the bins", False),
    ("breaks.notco", "int", "word_breaks of bin 1", False),
    ("breaks.notco.share", ".1f", "100 * breaks in bin 1 / all breaks", False),
    ("rate.notco", ".1f", "100 * word_breaks / n_multi_words of bin 1", False),
    ("rate.all", ".1f", "100 * all breaks / all multi-token words", False),
    ("cocommit.n", "int", "n_multi_words of the bins above 1", True),
    ("cocommit.share", ".1f", "100 * words in bins above 1 / all multi-token words", True),
    ("breaks.co", "int", "word_breaks of the bins above 1", True),
    ("rate.co", ".1f", "100 * breaks / words of the bins above 1", True),
)


def _mech_value(present: Sequence[str], key: str, vals: Sequence[float]) -> float:
    n = len(present)
    return mechanism_groups({present[i]: (vals[i], vals[n + i]) for i in range(n)})[key]


def _mech_groups(reg: Registry, cell: str, lang: str, present: Sequence[str], note: str) -> None:
    """Derived totals, shares and rates of one mechanism cell and language from its bin cells."""
    bins = [b.replace("+", "") for b in present]
    inputs = [f"mech.{cell}.{lang}.b{b}.n" for b in bins] + [
        f"mech.{cell}.{lang}.b{b}.breaks" for b in bins
    ]
    for key, fmt, how, needs_co in MECH_DERIVED:
        if needs_co and len(present) < 2:
            continue
        reg.derived(
            f"mech.{cell}.{lang}.{key}",
            lambda *v, key=key: _mech_value(present, key, v),
            inputs,
            fmt,
            how=how,
            note=note,
        )


# --------------------------------------------------------------------------- B13


def register_b13(reg: Registry, idx: Mapping, excl: set[str], files: list[str]) -> None:
    """Frontier excess with intervals: Spanish minus English word-break rate of L2R and PARD,
    each frontier decoder minus the Qwen AR model per language, and L2R on MGSM + IFEval."""
    for dec in ("l2r", "pard"):
        cells = {"x": E.DECODERS[dec], "qwen": E.DECODERS["qwen"]}
        p = E.collect(idx, cells, E.BENCHES, E.WB_FIELDS, excl)
        stats = contrast_stats(p, {"vs": ("x", "qwen")})
        stats["gap"] = E.combine(np.subtract, stats["rate.x.es"], stats["rate.x.en"])
        stats["gapvs"] = E.combine(
            np.subtract,
            stats["gap"],
            E.combine(np.subtract, stats["rate.qwen.es"], stats["rate.qwen.en"]),
        )
        res = E.bootstrap(stats, p.n, strata=p.strata)
        for lang in LANGS:
            _same(reg, res[f"rate.x.{lang}"][0], f"wb.pooled.{dec}.{lang}", tol=1e-9)
        src = (
            f"items.csv, MGSM + FLORES+ + IFEval: {E.DECODERS[dec][1]} vs {E.DECODERS['qwen'][1]} "
            f"(PARD IFEval/MGSM cells from cp3, FLORES+ from cp4); {SRC_WB}; {_pair_set(p)} present in the "
            f"decoder and the Qwen cell; {SRC_BOOT_STRATA}"
        )
        est, lo, hi = res["gap"]
        files_d = files
        reg.computed(
            f"wb.pooled.{dec}.gapci.lo",
            lo,
            "+.2f",
            source=src + ": Spanish minus English rate, CI95 low",
            files=files_d,
            **_kw(note=f"point estimate {est:+.4f} = wb.pooled.{dec}.es - wb.pooled.{dec}.en"),
        )
        reg.computed(
            f"wb.pooled.{dec}.gapci.hi",
            hi,
            "+.2f",
            source=src + ": Spanish minus English rate, CI95 high",
            files=files_d,
            **_kw(),
        )
        reg.interval(
            f"wb.pooled.{dec}.gapci", f"wb.pooled.{dec}.gapci.lo", f"wb.pooled.{dec}.gapci.hi"
        )
        E._computed_ci(
            reg,
            f"wb.pooled.{dec}.gapvsqwen",
            res["gapvs"],
            "+.2f",
            source=src + ": (es - en) rate of the decoder minus (es - en) rate of Qwen",
            files=files_d,
            est_key=f"wb.pooled.{dec}.gapvsqwen.est",
            **_kw(),
        )
        for lang in LANGS:
            E._computed_ci(
                reg,
                f"wb.pooled.{dec}.vsqwen.{lang}",
                res[f"vs.{lang}"],
                "+.2f",
                source=src + f": {lang} rate of the decoder minus the Qwen rate (same pairs)",
                files=files_d,
                est_key=f"wb.pooled.{dec}.vsqwen.{lang}.est",
                **_kw(),
            )

    # L2R on MGSM + IFEval (the scope of the arms), Spanish per 100 words.
    p = E.collect(idx, {"x": E.DECODERS["l2r"]}, ("mgsm", "ifeval"), E.WB_FIELDS, excl)
    res = E.bootstrap(E.wb_stats(p, "x"), p.n, strata=p.strata, n_resamples=E.N_BOOT)
    src = (
        f"C2 (exploratory): items.csv, {E.DECODERS['l2r'][1]}, MGSM + IFEval, {SRC_WB.split(', Zipf')[0]}, "
        f"IFEval exclusion; paired bootstrap stratified by benchmark, {E.N_BOOT:,} resamples, seed 0"
    )
    for lang in LANGS:
        key = f"c2.mi.l2r.{lang}.perword"
        if _have(reg, key):  # registered by numbers_exp1 in a later revision
            continue
        E._computed_ci(reg, key, res[f"{lang}.perword"], ".2f", source=src, files=files, **_kw())


# --------------------------------------------------------------------------- B14, B15


def square_wb_stats(p: E.Paired) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Word-break version of the order x parallelism square: the four steps (rate(a) - rate(c)
    in word breaks per 100 words) and the two averaged effects, per language and es minus en."""
    rate = {
        (t, lang): rate_stat(p, t, lang) for t in ("k1", "thr", "l2r", "pard") for lang in LANGS
    }
    step: dict[tuple[str, str], Callable[[np.ndarray], np.ndarray]] = {}
    for name, (a, c) in SQUARE_STEPS.items():
        for lang in LANGS:
            step[(name, lang)] = E.combine(np.subtract, rate[(a, lang)], rate[(c, lang)])
    for name, (s1, s2) in SQUARE_EFFECTS.items():
        for lang in LANGS:
            step[(name, lang)] = E.combine(
                lambda x, y: 0.5 * (x + y), step[(s1, lang)], step[(s2, lang)]
            )
    out: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    for lang in LANGS:
        for t in ("k1", "thr", "l2r", "pard"):
            out[f"rate.{t}.{lang}"] = rate[(t, lang)]
    for name in list(SQUARE_STEPS) + list(SQUARE_EFFECTS):
        out[f"{name}.es"] = step[(name, "es")]
        out[f"{name}.en"] = step[(name, "en")]
        out[f"{name}.diff"] = E.combine(np.subtract, step[(name, "es")], step[(name, "en")])
    return out


def interaction_stats(p: E.Paired) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Order x parallelism interaction on the score (pp) = parallelism under confidence order
    (threshold minus k = 1) minus parallelism at the frontier (PARD minus L2R), per language and
    es minus en. Equals orderone - ordermany (L2R - k = 1 minus PARD - Threshold)."""
    st = E.square_stats(p)
    out: dict[str, Callable[[np.ndarray], np.ndarray]] = {}
    for k in ("es", "en", "diff"):
        out[k] = E.combine(np.subtract, st[f"parconf.{k}"], st[f"parfront.{k}"])
    return out


def register_b14_b15(reg: Registry, idx: Mapping, excl: set[str], files: list[str]) -> None:
    cells = {d: E.DECODERS[d] for d in ("k1", "thr", "l2r", "pard")}
    note = "k1 and threshold ran on Ciro's VM (checkpoint 1), L2R and PARD on Franco's VM (checkpoints 3-4)"
    p = E.collect(idx, cells, E.BENCHES, E.WB_FIELDS, excl)
    stats = square_wb_stats(p)
    res = E.bootstrap(stats, p.n, strata=p.strata)
    src = (
        f"items.csv, MGSM + FLORES+ + IFEval, cells k1-b16, tau0.9-b16, ptau1.0-b16, ptau0.9-b16 on the "
        f"pairs present in all four; {SRC_WB}; word-break version of the square (rate(a) - rate(b) in "
        f"word breaks per 100 words; par = mean of Threshold - k1 and PARD - L2R; order = mean of PARD - "
        f"Threshold and L2R - k1); {_pair_set(p)}; {SRC_BOOT_STRATA}"
    )
    for lang in LANGS:  # the cells' own rates must be the registered ones
        for t, dec in (("l2r", "l2r"), ("pard", "pard")):
            _same(reg, res[f"rate.{t}.{lang}"][0], f"wb.pooled.{dec}.{lang}", tol=1e-9)
        _same(reg, res[f"rate.k1.{lang}"][0], f"wb.pooled.k1.{lang}", tol=1e-4)
        _same(reg, res[f"rate.thr.{lang}"][0], f"wb.pooled.thr.{lang}", tol=1e-4)
    for name in list(SQUARE_STEPS) + list(SQUARE_EFFECTS):
        for k in ("es", "en", "diff"):
            E._computed_ci(
                reg,
                f"sq.wb.{name}.{k}",
                res[f"{name}.{k}"],
                "+.2f",
                source=src,
                files=files,
                **_kw(pending=H2, note=note),
            )
    reg.computed("sq.wb.pairs", p.n, "int", source=src, files=files, **_kw(pending=H2))
    for lang in LANGS:
        _contrast_entries(
            reg,
            f"pvt.wb.pooled3.{lang}",
            res,
            "ordermany",
            lang,
            "pard",
            "thr",
            source=src
            + "; PARD minus Threshold tau 0.9 (the step 'order at several tokens per step')",
            files=files,
            **_kw(
                pending=H2,
                note="PARD (checkpoint 3 and 4, Franco's VM) minus threshold (checkpoint 1, Ciro's VM), three benchmarks",
            ),
        )

    # B15: interaction on MGSM accuracy, same pair set and method as the sq.* entries.
    pm = E.collect(idx, cells, ("mgsm",), {"q": E.f_score})
    res_i = E.bootstrap(interaction_stats(pm), pm.n)
    src_i = (
        "C3 (exploratory): items.csv MGSM quality_primary (official score), pairs in all four cells "
        "(k1-b16, tau0.9-b16, ptau1.0-b16, ptau0.9-b16) and both languages; interaction = (Threshold - "
        "k1) - (PARD - L2R), pp; paired bootstrap over pairs, 10,000 resamples, seed 0"
    )
    for k in ("es", "en", "diff"):
        E._computed_ci(
            reg,
            f"sq.inter.{k}",
            res_i[k],
            "+.1f",
            source=src_i,
            files=files,
            **_kw(pending=H2, note=note),
        )
        if _have(reg, f"sq.parconf.{k}") and _have(reg, f"sq.parfront.{k}"):
            diff = reg.value(f"sq.parconf.{k}") - reg.value(f"sq.parfront.{k}")
            if abs(diff - res_i[k][0]) > 1e-9:
                raise RegistryError(
                    f"sq.inter.{k}: {res_i[k][0]} != sq.parconf - sq.parfront = {diff}"
                )


# --------------------------------------------------------------------------- B16, B17, B21, B22


def register_b16_b17(reg: Registry) -> None:
    note = "L2R vs PARD, same weights; word breaks per 100 words (IFEval exclusion); paired bootstrap over pairs, 10,000 resamples, seed 0 (checkpoint 4 analysis); the file also holds a label column (not registered: a label is text)"
    for scope in ("mgsm", "flores", "ifeval"):
        for q in ("Q1", "Q2"):
            w = {"scope": scope, "question": q}
            base = f"{q.lower()}wb.{scope}"
            E._cell_ci(
                reg,
                base,
                WBQ,
                w,
                ("estimate", "ci95_low", "ci95_high"),
                "+.2f",
                est_key=f"{base}.est",
                note=note
                + (
                    "; registered test (secondary) on FLORES+"
                    if scope == "flores"
                    else "; descriptive"
                ),
            )
            reg.cell(f"{base}.pairs", WBQ, w, "n_items", "int")
    for scope, csv_scope in (
        ("mgsm", "mgsm"),
        ("flores", "flores"),
        ("ifeval", "ifeval"),
        ("mi", "mgsm+ifeval"),
    ):
        w = {"scope": csv_scope}
        E._cell_ci(
            reg,
            f"decomp.{scope}.share",
            E.DECOMP,
            w,
            ("share", "share_ci95_low", "share_ci95_high"),
            ".2f",
            note="share of the Spanish gap that is the interaction, I / G(PARD); bootstrap resamples with a defined share are in .ndef",
        )
        reg.cell(
            f"decomp.{scope}.ndef",
            E.DECOMP,
            w,
            "share_n_defined",
            "int",
            note="resamples (of 10,000) in which G(PARD) was not zero and the share was defined",
        )


def register_b21(reg: Registry) -> None:
    cut = (
        "FLORES+ chrF++ rescored on the translation line (checkpoint 4 flores_rescore.py): the official text is the first line "
        "of the output; if that first line ends with ':' and a later non-empty line exists, the first non-empty later line is "
        "scored instead, else the official text; descriptive sensitivity, not the official score; paired bootstrap over 962 "
        "pairs, es and en drawn together, 2,000 resamples, seed 0"
    )
    for dec, label in (
        ("l2r", "G(l2r) = gap(l2r) - gap(qwen)"),
        ("pard", "G(pard) = gap(pard) - gap(qwen)"),
    ):
        base = f"flores.gap.{dec}.tline"
        E._cell_ci(
            reg,
            base,
            FLRES,
            {"cut": "translation_line", "contrast": label},
            ("estimate", "ci95_low", "ci95_high"),
            "+.2f",
            est_key=f"{base}.est",
            note="extra Spanish deficit vs Qwen in chrF++: (en - es)_X - (en - es)_Qwen; " + cut,
        )
    for q, label in (("q1", "Q1 = L2R - PARD (es)"), ("q2", "Q2 = Q1_es - Q1_en")):
        base = f"{q}.flores.tline"
        E._cell_ci(
            reg,
            base,
            FLRES,
            {"cut": "translation_line", "contrast": label},
            ("estimate", "ci95_low", "ci95_high"),
            "+.2f",
            est_key=f"{base}.est",
            note=cut,
        )


def register_b22(reg: Registry) -> None:
    note = (
        "language_fidelity@1, reading strip_math (primary: math spans, LaTeX and numbers removed before LCB's line-level "
        "check), subset all (all 200 items; MGSM has no prompt asking for another language), share of responses whose every "
        "kept line passes (LCB's LPR), CI95 prompt-clustered bootstrap 2,000 resamples; fastText lid.176, threshold 0.3; "
        "Qwen not scored (no summary_language_fidelity.csv in cp3-ar-mgsm)"
    )
    for dec in ("l2r", "pard"):
        setting = E.DECODERS[dec][1]
        for lang in LANGS:
            E._cell_ci(
                reg,
                f"fid.mgsm.{dec}.{lang}",
                FID,
                {"setting": setting, "lang": lang, "reading": "strip_math", "subset": "all"},
                ("lpr", "lpr_lo", "lpr_hi"),
                ".1f",
                scale=100.0,
                note=note,
            )


# --------------------------------------------------------------------------- B36, B40, B47


def flores_cut_counts(cell: Mapping[str, Mapping[str, str]]) -> tuple[int, int]:
    """(items whose first-newline cut changed the scored text, items) of one FLORES+ cell."""
    n_cut = sum(
        1 for r in cell.values() if str(r["flores_newline_cut"]).strip().lower() in ("true", "1")
    )
    return n_cut, len(cell)


def register_b36(reg: Registry, idx: Mapping, files: list[str]) -> None:
    src = "items.csv flores_newline_cut (the first-newline cut changed the stripped text), all 962 FLORES+ pairs, no exclusion"
    for dec in ("k1", "k4", "thr", "l2r", "pard", "qwen"):
        model, setting = E.DECODERS[dec]
        for lang in LANGS:
            n_cut, n = flores_cut_counts(idx[(model, "flores", setting, lang)])
            reg.computed(
                f"flores.cut.{dec}.{lang}.n",
                n_cut,
                "int",
                source=f"{src}: count, cell {setting}",
                files=files,
                **_kw(),
            )
            reg.computed(
                f"flores.cut.{dec}.{lang}",
                100.0 * n_cut / n,
                ".1f",
                source=f"{src}: share of {n} outputs (%), cell {setting}",
                files=files,
                **_kw(
                    note="the column differs from flores_newline_chars_dropped > 0 only where a trailing newline was dropped (k2, k4, k8, a few cells)"
                ),
            )


def cell_ratio_to_last(
    idx: Mapping, model: str, setting: str, benches: Sequence[str], lang: str
) -> float:
    """Table 38's tokens per pass: sum(n_content) / sum(nfe_to_last_content) over the items whose
    `nfe_to_last_content` is non-empty and non-zero (forwards up to the one that revealed the
    last content token)."""
    s_num = s_den = 0.0
    for b in benches:
        for r in idx[(model, b, setting, lang)].values():
            d = E.fnum(r["nfe_to_last_content"])
            if d and not np.isnan(d):
                s_num += E.fnum(r["n_content"])
                s_den += d
    if not s_den:
        raise RegistryError(f"cannot form tokens per pass for {(model, setting, lang)}")
    return s_num / s_den


def register_b40(reg: Registry, idx: Mapping) -> None:
    scopes = {"mgsm": ("mgsm",), "ifeval": ("ifeval",), "mi": ("mgsm", "ifeval")}
    t38_scope = {"mgsm": "mgsm", "ifeval": "ifeval", "mi": "pooled"}
    files = items_files(["cp1-main-mgsm", "cp1-main-ifeval"] + EXP_ARMS)
    for scope, benches in scopes.items():
        for arm, setting in ARM_SETTINGS.items():
            for lang in LANGS:
                w = {"scope": t38_scope[scope], "setting": setting, "lang": lang}
                cell = " (plain = top-k k = 2 from cp1-main-*, Ciro's VM; arms: cp2-arms-*, Franco's VM)"
                reg.computed(
                    f"tpf.{scope}.arm.{arm}.{lang}",
                    E.cell_ratio(idx, FDV2, setting, benches, lang, "n_content", "n_content_fwds"),
                    ".3f",
                    source="items.csv: sum(n_content) / sum(n_content_fwds), all items of the cell (the definition of the tpf.* entries)"
                    + cell,
                    files=files,
                    **_kw(
                        note="differs from table 38's tpf_content (tpfl.* entries): that one divides by the forwards up to the last content token"
                    ),
                )
                reg.computed(
                    f"tpfl.{scope}.arm.{arm}.{lang}",
                    cell_ratio_to_last(idx, FDV2, setting, benches, lang),
                    ".3f",
                    source="items.csv: sum(n_content) / sum(nfe_to_last_content) over the items with a last-content forward (table 38's tpf_content)"
                    + cell,
                    files=files,
                    published={"path": E.T38, "where": w, "column": "tpf_content", "tol": 1e-4},
                    **_kw(note="MGSM + IFEval for scope mi (table 38 scope pooled)"),
                )
                if arm != "plain":
                    reg.cell(
                        f"shortfall.{scope}.arm.{arm}.{lang}",
                        E.T38,
                        w,
                        "shortfall_step_rate",
                        ".1f",
                        scale=100.0,
                        note="share (%) of decode steps in which the grouping rule left fewer than k positions to reveal (table 38)",
                    )
    for b in E.BENCHES:
        for lang in LANGS:
            reg.cell(
                f"dose.same.{b}.{lang}",
                E.DOSE,
                {"benchmark": b, "lang": lang},
                "share_same_output_proxy",
                ".1f",
                scale=100.0,
                note="share (%) of items whose PARD and L2R outputs are the same (proxy used by the checkpoint 4 dose table)",
            )


def register_b47(reg: Registry) -> None:
    for scope in ("mgsm", "flores", "ifeval", "pooled"):
        for dec in ("k1", "k4", "thr"):
            reg.derived(
                f"fpw.ratio.{scope}.{dec}",
                lambda es, en: es / en,
                [f"fpw.{scope}.{dec}.es", f"fpw.{scope}.{dec}.en"],
                ".2f",
                how="Spanish over English forward passes per output word",
            )


# --------------------------------------------------------------------------- B48


def register_b48(reg: Registry) -> None:
    t = E.CP0T
    plan = [
        ("batchid.k1", f"{t}/batch-effect-k1.json", "top-k k = 1, MGSM pilot, 50 es + 50 en items"),
        ("batchid.k4", f"{t}/batch-effect-k4.json", "top-k k = 4, MGSM pilot, 50 es + 50 en items"),
    ] + [
        (
            f"batchid.qwen.{lang}",
            f"{t}/extra-ar-b1-vs-b16-{lang}.json",
            f"Qwen2.5-7B AR (hf-generate), MGSM {lang}, items both sides hold",
        )
        for lang in E.LANGS
    ]
    plan += [
        (
            f"batchid.nocache.{lang}",
            f"{t}/check-d-nocache-{lang}.json",
            f"Fast-dLLM v2 threshold tau 0.9 without the block cache, MGSM {lang}, items both sides hold",
        )
        for lang in E.LANGS
    ]
    for base, rel, what in plan:
        d = json.loads(reg.path(rel).read_text(encoding="utf-8"))
        nulls = sum(1 for v in d["first_diff_token"].values() if v is None)
        if nulls != d["n_identical"]:
            raise RegistryError(
                f"{rel}: n_identical {d['n_identical']} but {nulls} items without a first difference"
            )
        src = f"{rel} (batch_agreement.py: token ids of batch 1 vs batch 16; {what})"
        reg.computed(
            f"{base}.identical", d["n_identical"], "int", source=src + " n_identical", files=[rel]
        )
        reg.computed(f"{base}.n", d["n_items"], "int", source=src + " n_items", files=[rel])
        reg.computed(
            f"{base}.share",
            100.0 * d["share_identical"],
            ".1f",
            source=src + " share_identical * 100",
            files=[rel],
        )


# --------------------------------------------------------------------------- B44

# Skips that the word-break metric leaves out of its multi-token count (metrics/words.py EXCLUDED).
SKIP_EXCLUDED = frozenset({"special", "cut_by_length", "no_letters", "other_script"})


def word_order_counts(
    lines: Sequence[str] | Path, keep: set[str] | None = None
) -> Counter[tuple[str, str, str]]:
    """Counts over the multi-token word rows of a broken_words@2 JSONL (a path or lines):
    (lang, 'in' | 'out', 'n' | 'breaks'). A word is out of order when some piece was
    committed in a strictly earlier forward pass than a piece to its left (`reveal_fwds`
    decreases somewhere); otherwise it is in order (pieces committed in the same pass do not make
    a word out of order). A break is a non_word or splice subtype, as in the word-break
    rate. Words skipped by the metric's exclusions and samples outside `keep` are left out."""
    counts: Counter[tuple[str, str, str]] = Counter()

    def rows():
        if isinstance(lines, Path):
            with open(lines, encoding="utf-8") as fh:
                yield from fh
        else:
            yield from lines

    for line in rows():
        if '"multi_token": true' not in line:  # cheap filter before parsing
            continue
        d = json.loads(line)
        if d.get("kind") != "word" or not d.get("multi_token") or d.get("skip") in SKIP_EXCLUDED:
            continue
        if keep is not None and d["sample_id"] not in keep:
            continue
        fwd = d["reveal_fwds"]
        out = any(fwd[i] > fwd[j] for i in range(len(fwd)) for j in range(i + 1, len(fwd)))
        side = "out" if out else "in"
        counts[(d["lang"], side, "n")] += 1
        counts[(d["lang"], side, "breaks")] += int(d.get("subtype") in ("non_word", "splice"))
    return counts


def order_summary(counts: Mapping[tuple[str, str, str], int], lang: str) -> dict[str, float]:
    n_in, n_out = counts[(lang, "in", "n")], counts[(lang, "out", "n")]
    b_in, b_out = counts[(lang, "in", "breaks")], counts[(lang, "out", "breaks")]
    n, b = n_in + n_out, b_in + b_out
    return {
        "n": n,
        "out": n_out,
        "out.share": 100.0 * n_out / n,
        "breaks": b,
        "breaks.out": b_out,
        "breaks.out.share": 100.0 * b_out / b if b else float("nan"),
        "rate.in": 100.0 * b_in / n_in if n_in else float("nan"),
        "rate.out": 100.0 * b_out / n_out if n_out else float("nan"),
    }


def register_b44(reg: Registry, idx: Mapping, excl: set[str]) -> None:
    """Commit order inside words, from the per-word rows. One-per-word k = 2: cp2-arms rows in
    the data root. Top-k k = 1: the cp1-main rows, which live only in the sibling checkout
    `dllm-planners-analysis` (gitignored); skipped when that checkout is absent."""
    sources = {
        "k1": (
            "k1-b16",
            [
                f"{SIBLING}/results/cp1-main-{b}/metrics/broken_words@2/cp1-main-{b}-fast-dllm-v2-7b-k1-b16-s0.jsonl"
                for b in ("mgsm", "ifeval")
            ],
            "plain top-k k = 1 (cp1-main-*; word rows read from the sibling checkout dllm-planners-analysis, not the main checkout)",
        ),
        "opw": (
            "k2-gopw-b16",
            [
                f"results/cp2-arms-{b}/metrics/broken_words@2/cp2-arms-{b}-fast-dllm-v2-7b-k2-gopw-b16-s0.jsonl"
                for b in ("mgsm", "ifeval")
            ],
            "one-per-word, k = 2 (cp2-arms-*)",
        ),
    }
    for cell, (setting, rels, label) in sources.items():
        if not all((reg.root / r).exists() for r in rels):
            continue
        keep = {
            row["item_id"]
            for b in ("mgsm", "ifeval")
            for lang in LANGS
            for pair, row in idx[(FDV2, b, setting, lang)].items()
            if not (b == "ifeval" and pair in excl)
        }
        counts: Counter[tuple[str, str, str]] = Counter()
        for rel in rels:
            counts += word_order_counts(reg.root / rel, keep)
        for lang in LANGS:  # the break counts must equal items.csv (IFEval exclusion)
            n_items = sum(
                E.f_wbnum(row)
                for b in ("mgsm", "ifeval")
                for pair, row in idx[(FDV2, b, setting, lang)].items()
                if not (b == "ifeval" and pair in excl)
            )
            got = counts[(lang, "in", "breaks")] + counts[(lang, "out", "breaks")]
            if got != n_items:
                raise RegistryError(
                    f"{cell} {lang}: {got} word breaks in the word rows vs {n_items} in items.csv"
                )
        src = (
            f"{label}: per-word rows (broken_words@2 JSONL, reveal_fwds), MGSM + IFEval, IFEval exclusion; multi-token words "
            "without the metric's excluded skips; out of order = some piece committed in a strictly earlier forward pass than a "
            "piece to its left; break = non_word or splice (det2, Zipf tau 1.5); the break counts equal items.csv"
        )
        for lang in LANGS:
            for key, value in order_summary(counts, lang).items():
                fmt = ".1f" if key.endswith("share") or key.startswith("rate") else "int"
                reg.computed(
                    f"order.{cell}.{lang}.{key}",
                    value,
                    fmt,
                    source=src,
                    files=list(rels),
                    **_kw(note="descriptive, no interval; rates are per 100 multi-token words"),
                )


# --------------------------------------------------------------------------- entry point


def register(reg: Registry) -> None:
    rows = load_items(reg.root, EXP_ALL)
    idx = index_cells(rows)
    excl = ifeval_language_exclusion(idx)
    files = items_files(E.EXP1)
    register_b10(reg, idx, excl)
    register_b11(reg, idx, excl)
    register_b12(reg)
    register_b13(reg, idx, excl, files)
    register_b14_b15(reg, idx, excl, files)
    register_b16_b17(reg)
    register_b21(reg)
    register_b22(reg)
    register_b36(reg, idx, items_files(["cp1-main-flores", "cp3-ar-flores", "cp4-dllm-flores"]))
    register_b40(reg, idx)
    register_b47(reg)
    register_b48(reg)
    register_b44(reg, idx, excl)
