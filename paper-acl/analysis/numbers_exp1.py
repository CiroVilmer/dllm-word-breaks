"""Numbers of experiment 1 (Fast-dLLM v2 7B, Qwen2.5-7B AR, LLaDA-8B): paper sections 1, 3-6
and Limitations.

`register(reg)` adds every number to the registry. Published CSV cells are read verbatim
(`reg.cell`); only what no published file holds is computed here from the per-item files
`results/<experiment>/items.csv` (`reg.computed`, status "exploratory"), with the same
definitions the published tables state in their notes:

- word breaks per 100 words = 100 * sum(bw_non_word + bw_splice) / sum(bw_words) over items,
  ratio of sums, with the IFEval response-language exclusion (28 pairs);
- tokens per forward = sum(n_content) / sum(n_content_fwds), all items of the cell;
- forwards per output word = sum(nfe_gen) / sum(out_words), all items of the cell;
- MGSM and IFEval scores = mean(quality_primary) in percentage points.

Bootstraps are paired percentile bootstraps over item pairs (es and en of a pair drawn
together), vectorized in chunks, 10,000 resamples, seed 0. Two draw schemes exist: "paperlib"
(the draw sequence of `paperlib.paired_bootstrap`; C1, C2, C3, LLaDA) and "t37" (the draws of
`dllm_planners.analysis.contrasts.bootstrap_contrast` as table 37 calls it: strata in sorted
label order, one generator `default_rng([seed, 2, stratum index])` per stratum). Every
table-37-style contrast computed here (Threshold, untruncated, loop-free, ratios) uses "t37", and
the same code reproduces the published k = 4 row of table 37 to the last printed digit before it
is applied to another cell (`_crosscheck` in `register_t37_family`).
The exploratory analyses C1, C2 and C3 are ports of `exploratory/*.py`.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from paperlib import (
    Registry,
    RegistryError,
    find_row,
    ifeval_language_exclusion,
    index_cells,
    items_files,
    load_items,
)

# --------------------------------------------------------------------------- constants

CP = "results/comparison-final"
CP0T = f"{CP}/checkpoint-0/tables"
CP1T = f"{CP}/checkpoint-1/tables"
CP2 = f"{CP}/checkpoint-2"
CP3T = f"{CP}/checkpoint-3/tables"
CP4 = f"{CP}/checkpoint-4"
CP4A = f"{CP4}/analysis"

T35 = f"{CP0T}/35.csv"
T40 = f"{CP0T}/table40.csv"
T37 = f"{CP1T}/table37.csv"
T42 = f"{CP1T}/table42.csv"
SCORES1 = f"{CP1T}/main/scores.csv"
K2DESC = f"{CP1T}/ksweep-k2/table37_descriptive.csv"
K8DESC = f"{CP1T}/ksweep-k8/table37_descriptive.csv"
K8T37 = f"{CP1T}/ksweep-k8/table37.csv"
SCOREREL = f"{CP}/checkpoint-1/plots/data/score_relative.csv"
MECH1 = f"{CP}/checkpoint-1/plots/data/mechanism.csv"
T38 = f"{CP2}/tables/table38.csv"
CONTRASTS2 = f"{CP2}/plots/data/contrasts.csv"
PVT = f"{CP3T}/pard_vs_threshold.csv"
T39 = f"{CP3T}/table39.csv"
SCORES3 = f"{CP3T}/scores.csv"
SCORES4 = f"{CP4}/tables/scores.csv"
REPLICATE = f"{CP4}/tables/replicate-mgsm.json"
Q4 = f"{CP4A}/tables/scores.csv"
DECOMP = f"{CP4A}/tables/decomposition.csv"
DOSE = f"{CP4A}/tables/dose.csv"
SQUARE = f"{CP4A}/tables/square.csv"
NEGCTRL = f"{CP4A}/tables/negative_control.csv"
FL_PRE = f"{CP4A}/flores/preambles.csv"
FL_CON = f"{CP4A}/flores/contrasts.csv"
LANGDATA = f"{CP4A}/nemotron/language.csv"

FDV2 = "fast-dllm-v2-7b"
QWEN = "qwen2.5-7b-instruct-ar"
LLADA = "llada-8b-instruct"

# Experiment order matters: the first experiment that holds a cell owns it (index_cells).
# PARD on MGSM is in cp3 and in its cp4 replicate (token-identical): cp3 owns it, as in
# checkpoint 4's analysis (--pard-ifeval cp3) and table 39.
EXP1 = [
    "cp1-main-mgsm",
    "cp1-main-ifeval",
    "cp1-main-flores",
    "cp3-dllm-mgsm",
    "cp3-dllm-ifeval",
    "cp4-dllm-mgsm",
    "cp4-dllm-ifeval",
    "cp4-dllm-flores",
    "cp3-ar-mgsm",
    "cp3-ar-ifeval",
    "cp3-ar-flores",
]
EXP_LLADA = ["cp1-llada-mgsm", "cp1-llada-flores"]

DECODERS = {
    "k1": (FDV2, "k1-b16"),
    "k2": (FDV2, "k2-b16"),
    "k4": (FDV2, "k4-b16"),
    "thr": (FDV2, "tau0.9-b16"),
    "l2r": (FDV2, "ptau1.0-b16"),
    "pard": (FDV2, "ptau0.9-b16"),
    "qwen": (QWEN, "ar-gen-b16"),
}
BENCHES = ("mgsm", "flores", "ifeval")
SCOPES = {
    "pooled": BENCHES,
    "mi": ("mgsm", "ifeval"),
    "mgsm": ("mgsm",),
    "flores": ("flores",),
    "ifeval": ("ifeval",),
}
LANGS = ("es", "en")
ARMS = {"opw": "k2-gopw-b16", "nap": "k2-gnap-b16", "rp": "k2-grp-b16", "sb": "k2-gsb-b16"}
# LLaDA control: one token per step (k = 1) vs about four (k = 4), steps = cap / k.
LLADA_CELLS = {"mgsm": ("steps512", "steps128"), "flores": ("steps128", "steps32")}

N_BOOT = 10_000
SEED = 0
LOOP_FRACTION = 0.15  # a sample loops when duplicates >= 15% of its words (analysis/table37.py)
H2 = "H2"
EXPL = "exploratory"

# --------------------------------------------------------------------------- per-item fields


def fnum(text: object) -> float:
    """Float of an items.csv field; empty -> NaN."""
    s = "" if text is None else str(text).strip()
    return float(s) if s else float("nan")


def f_wbnum(r: Mapping[str, str]) -> float:
    return fnum(r["bw_non_word"]) + fnum(r["bw_splice"])


def f_words(r: Mapping[str, str]) -> float:
    return fnum(r["bw_words"])


def f_multi(r: Mapping[str, str]) -> float:
    return fnum(r["bw_multi"])


def f_score(r: Mapping[str, str]) -> float:
    return fnum(r["quality_primary"])


def f_dup(r: Mapping[str, str]) -> float:
    return fnum(r["bw_duplicate"])


def f_loop(r: Mapping[str, str]) -> float:
    """1 when the sample loops: duplicates >= LOOP_FRACTION of its words (table37.descriptive)."""
    words, dup = f_words(r), f_dup(r)
    if np.isnan(words) or np.isnan(dup):
        return float("nan")
    return float(words > 0 and dup >= LOOP_FRACTION * words)


def f_trunc(r: Mapping[str, str]) -> float:
    """1 when the sample stopped at the token cap (items.csv `truncated`)."""
    s = str(r["truncated"]).strip().lower()
    return {"true": 1.0, "1": 1.0, "1.0": 1.0, "false": 0.0, "0": 0.0, "0.0": 0.0}.get(
        s, float("nan")
    )


WB_FIELDS = {"num": f_wbnum, "words": f_words, "multi": f_multi}
# word-break fields plus the flags of the sensitivity analyses (loops, truncation)
SENS_FIELDS = {**WB_FIELDS, "dup": f_dup, "loop": f_loop, "trunc": f_trunc}

# --------------------------------------------------------------------------- bootstrap


@dataclass(frozen=True)
class Boot:
    """Point estimate (all items), 95% and 90% percentile ends and the SD of the replicates."""

    est: float
    lo: float
    hi: float
    lo90: float
    hi90: float
    se: float

    @property
    def ci95(self) -> tuple[float, float, float]:
        return (self.est, self.lo, self.hi)

    @property
    def ci90(self) -> tuple[float, float, float]:
        return (self.est, self.lo90, self.hi90)


def _strata_array(n: int, strata: Sequence[object] | None) -> np.ndarray:
    if strata is None:
        return np.zeros(n, dtype=np.int64)
    s = np.asarray(strata)
    if len(s) != n:
        raise RegistryError("strata length differs from n")
    return s


def _draws_paperlib(n: int, strata: Sequence[object] | None, seed: int):
    """Draw sequence of `paperlib.paired_bootstrap`: one rng, per resample one draw per stratum
    in order of first appearance."""
    rng = np.random.default_rng(seed)
    s = _strata_array(n, strata)
    groups = [np.flatnonzero(s == g) for g in dict.fromkeys(s.tolist())]

    def draw(m: int) -> np.ndarray:
        block = np.empty((m, n), dtype=np.int64)
        for i in range(m):
            block[i] = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        return block

    return draw


def _draws_t37(n: int, strata: Sequence[object] | None, seed: int):
    """Draws of `contrasts.bootstrap_contrast(strata=...)` as table 37 uses it: strata in sorted
    label order, items of a stratum in id order, one generator `default_rng([seed, 2, s])` per
    stratum, `choice` of the stratum size per resample. Needs `strata` in the order of the pair
    ids within each stratum (`collect` sorts the pairs of a benchmark)."""
    s = _strata_array(n, strata)
    labels = sorted(set(s.tolist()))
    blocks = [
        (np.flatnonzero(s == lab), np.random.default_rng([seed, 2, i]))
        for i, lab in enumerate(labels)
    ]

    def draw(m: int) -> np.ndarray:
        return np.concatenate(
            [mem[g.choice(len(mem), size=(m, len(mem)), replace=True)] for mem, g in blocks],
            axis=1,
        )

    return draw


def bootstrap_ext(
    stats: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    n: int,
    *,
    strata: Sequence[object] | None = None,
    n_resamples: int = N_BOOT,
    seed: int = SEED,
    chunk: int = 1000,
    scheme: str = "paperlib",
) -> dict[str, Boot]:
    """Percentile bootstrap of several statistics on shared draws. Each stat maps an index
    array (1-D: one sample; 2-D: one resample per row) to a value per row. `scheme`: "paperlib"
    or "t37" (module doc). NaN replicates are left out of the percentiles and of the SD."""
    if n <= 0:
        raise RegistryError("bootstrap needs at least one item")
    if scheme == "paperlib":
        draw = _draws_paperlib(n, strata, seed)
    elif scheme == "t37":
        draw = _draws_t37(n, strata, seed)
    else:
        raise RegistryError(f"unknown bootstrap scheme {scheme!r}")
    full = np.arange(n)
    reps = {k: np.empty(n_resamples) for k in stats}
    done = 0
    while done < n_resamples:
        m = min(chunk, n_resamples - done)
        block = draw(m)
        for k, stat in stats.items():
            reps[k][done : done + m] = stat(block)
        done += m
    out = {}
    for k, stat in stats.items():
        ok = reps[k][~np.isnan(reps[k])]
        if ok.size:
            lo, hi = np.percentile(ok, [2.5, 97.5])
            lo90, hi90 = np.percentile(ok, [5.0, 95.0])
            se = float(np.std(ok, ddof=1)) if ok.size > 1 else float("nan")
        else:
            lo = hi = lo90 = hi90 = se = float("nan")
        out[k] = Boot(float(stat(full)), float(lo), float(hi), float(lo90), float(hi90), se)
    return out


def bootstrap(
    stats: Mapping[str, Callable[[np.ndarray], np.ndarray]],
    n: int,
    *,
    strata: Sequence[object] | None = None,
    n_resamples: int = N_BOOT,
    seed: int = SEED,
    chunk: int = 1000,
) -> dict[str, tuple[float, float, float]]:
    """Percentile bootstrap of several statistics on shared draws, "paperlib" scheme: the draw
    sequence of `paperlib.paired_bootstrap`, so a single stat gives the same interval.
    Returns name -> (est, lo, hi)."""
    res = bootstrap_ext(
        stats, n, strata=strata, n_resamples=n_resamples, seed=seed, chunk=chunk, scheme="paperlib"
    )
    return {k: b.ci95 for k, b in res.items()}


def ratio_stat(
    num: np.ndarray, den: np.ndarray, scale: float = 100.0
) -> Callable[[np.ndarray], np.ndarray]:
    """scale * sum(num[idx]) / sum(den[idx]) per row of idx; NaN when the denominator is 0."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)

    def stat(idx: np.ndarray) -> np.ndarray:
        d = den[idx].sum(axis=-1)
        s = num[idx].sum(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(d != 0, scale * s / np.where(d != 0, d, 1.0), np.nan)

    return stat


def mean_stat(v: np.ndarray, scale: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    v = np.asarray(v, dtype=float)
    return lambda idx: scale * v[idx].mean(axis=-1)


def combine(
    f: Callable[..., np.ndarray], *stats: Callable[[np.ndarray], np.ndarray]
) -> Callable[[np.ndarray], np.ndarray]:
    """Statistic f(stat_1(idx), stat_2(idx), ...)."""

    def stat(idx: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return f(*(s(idx) for s in stats))

    return stat


def safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.where(b != 0, a / np.where(b != 0, b, 1.0), np.nan)


# --------------------------------------------------------------------------- paired arrays


@dataclass
class Paired:
    """Per-pair arrays: v['<tag>.<lang>.<field>'], aligned with `pairs` and `strata` (benchmark)."""

    pairs: list[str]
    strata: np.ndarray
    v: dict[str, np.ndarray]

    @property
    def n(self) -> int:
        return len(self.pairs)

    def subset(self, keep: np.ndarray) -> Paired:
        """The pairs where `keep` (bool array of length n) is True, order kept."""
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != (self.n,):
            raise RegistryError("subset mask length differs from the number of pairs")
        return Paired(
            [p for p, k in zip(self.pairs, keep, strict=True) if k],
            self.strata[keep],
            {k: v[keep] for k, v in self.v.items()},
        )


def collect(
    idx: Mapping[tuple, Mapping[str, Mapping[str, str]]],
    cells: Mapping[str, tuple[str, str]],
    benches: Iterable[str],
    fields: Mapping[str, Callable[[Mapping[str, str]], float]],
    exclude: Iterable[str] = (),
    langs: Sequence[str] = LANGS,
) -> Paired:
    """Pairs present in every cell (tag -> (model, setting)) and language, per benchmark in the
    given order (sorted within), minus `exclude` on IFEval. Raises on a missing cell or a field
    that is empty for a kept pair."""
    excl = set(exclude)
    pairs: list[str] = []
    strata: list[str] = []
    values: dict[str, list[float]] = {
        f"{t}.{lg}.{f}": [] for t in cells for lg in langs for f in fields
    }
    for b in benches:
        keys: set[str] | None = None
        for tag, (model, setting) in cells.items():
            for lang in langs:
                cell = idx.get((model, b, setting, lang))
                if not cell:
                    raise RegistryError(f"no items for cell {(model, b, setting, lang)} ({tag})")
                keys = set(cell) if keys is None else keys & set(cell)
        assert keys is not None
        if b == "ifeval":
            keys -= excl
        for p in sorted(keys):
            pairs.append(p)
            strata.append(b)
            for tag, (model, setting) in cells.items():
                for lang in langs:
                    r = idx[(model, b, setting, lang)][p]
                    for fname, fn in fields.items():
                        x = fn(r)
                        if np.isnan(x):
                            raise RegistryError(
                                f"empty {fname} for pair {p} in {(model, b, setting, lang)}"
                            )
                        values[f"{tag}.{lang}.{fname}"].append(x)
    return Paired(
        pairs, np.array(strata), {k: np.asarray(v, dtype=float) for k, v in values.items()}
    )


def cell_ratio(
    idx: Mapping[tuple, Mapping[str, Mapping[str, str]]],
    model: str,
    setting: str,
    benches: Iterable[str],
    lang: str,
    num: str,
    den: str,
) -> float:
    """sum(num) / sum(den) over all items of the cells (no exclusion): tokens per forward
    (n_content / n_content_fwds) and forwards per output word (nfe_gen / out_words)."""
    s_num = s_den = 0.0
    for b in benches:
        cell = idx.get((model, b, setting, lang))
        if not cell:
            raise RegistryError(f"no items for cell {(model, b, setting, lang)}")
        for r in cell.values():
            s_num += fnum(r[num])
            s_den += fnum(r[den])
    if not s_den or np.isnan(s_num) or np.isnan(s_den):
        raise RegistryError(f"cannot form {num}/{den} for {(model, setting, lang)}")
    return s_num / s_den


# --------------------------------------------------------------------------- statistics


def wb_stats(p: Paired, tag: str) -> dict[str, Callable]:
    """C2: word breaks per 100 words and per 100 multi-token words, es and en, and es/en ratios."""
    out: dict[str, Callable] = {}
    for lang in LANGS:
        out[f"{lang}.perword"] = ratio_stat(p.v[f"{tag}.{lang}.num"], p.v[f"{tag}.{lang}.words"])
        out[f"{lang}.permulti"] = ratio_stat(p.v[f"{tag}.{lang}.num"], p.v[f"{tag}.{lang}.multi"])
    for per in ("perword", "permulti"):
        out[f"ratio.{per}"] = combine(safe_ratio, out[f"es.{per}"], out[f"en.{per}"])
    return out


def multi_share(p: Paired, tag: str, lang: str) -> float:
    """Share (%) of multi-token words among the output words."""
    return float(100.0 * p.v[f"{tag}.{lang}.multi"].sum() / p.v[f"{tag}.{lang}.words"].sum())


def c1_stats(p: Paired) -> dict[str, Callable]:
    """C1: score change from k = 1 to k = 4 (pp, k4 - k1) per language and es minus en."""
    d = {lang: 100.0 * (p.v[f"k4.{lang}.q"] - p.v[f"k1.{lang}.q"]) for lang in LANGS}
    return {
        "es": mean_stat(d["es"]),
        "en": mean_stat(d["en"]),
        "diff": mean_stat(d["es"] - d["en"]),
    }


SQUARE_STEPS = {
    "parconf": ("thr", "k1"),  # parallelism under confidence order
    "parfront": ("pard", "l2r"),  # parallelism at the frontier
    "orderone": ("l2r", "k1"),  # order at one token per step
    "ordermany": ("pard", "thr"),  # order at several tokens per step
}
SQUARE_EFFECTS = {"order": ("ordermany", "orderone"), "par": ("parconf", "parfront")}


def square_stats(p: Paired) -> dict[str, Callable]:
    """C3: the four steps of the order x parallelism square (pp) and the two averaged effects,
    per language and es minus en."""
    step = {
        (name, lang): 100.0 * (p.v[f"{a}.{lang}.q"] - p.v[f"{c}.{lang}.q"])
        for name, (a, c) in SQUARE_STEPS.items()
        for lang in LANGS
    }
    for name, (s1, s2) in SQUARE_EFFECTS.items():
        for lang in LANGS:
            step[(name, lang)] = 0.5 * (step[(s1, lang)] + step[(s2, lang)])
    out: dict[str, Callable] = {}
    for name in list(SQUARE_STEPS) + list(SQUARE_EFFECTS):
        out[f"{name}.es"] = mean_stat(step[(name, "es")])
        out[f"{name}.en"] = mean_stat(step[(name, "en")])
        out[f"{name}.diff"] = mean_stat(step[(name, "es")] - step[(name, "en")])
    return out


def llada_stats(p: Paired) -> dict[str, Callable]:
    """LLaDA control: word-break levels of the low (k = 1) and high (k = 4) cells, the rise per
    language and es minus en."""
    out: dict[str, Callable] = {}
    for lang in LANGS:
        for lvl in ("low", "high"):
            out[f"{lvl}.{lang}"] = ratio_stat(p.v[f"{lvl}.{lang}.num"], p.v[f"{lvl}.{lang}.words"])
        out[f"rise.{lang}"] = combine(np.subtract, out[f"high.{lang}"], out[f"low.{lang}"])
    out["rise.diff"] = combine(np.subtract, out["rise.es"], out["rise.en"])
    return out


def t37_stats(p: Paired, hi: str, lo: str = "k1", *, growth: bool = False) -> dict[str, Callable]:
    """Table-37 family on the cells `hi` and `lo` of `p`: the word-break rate per 100 words per
    language and cell (`rate.<tag>.<lang>`), the rise `rise.<lang>` = rate(hi) - rate(lo), the
    published contrast `contrast` = rise(es) - rise(en), the relative rise `rel.<lang>` =
    rate(hi) / rate(lo) and `rel.ratio` = rel(es) / rel(en). With `growth`, the same ratios of the
    per-multi-token rate (`growth.<lang>`, `growth.ratio`)."""
    out: dict[str, Callable] = {}
    for lang in LANGS:
        for tag in (hi, lo):
            out[f"rate.{tag}.{lang}"] = ratio_stat(
                p.v[f"{tag}.{lang}.num"], p.v[f"{tag}.{lang}.words"]
            )
        out[f"rise.{lang}"] = combine(
            np.subtract, out[f"rate.{hi}.{lang}"], out[f"rate.{lo}.{lang}"]
        )
        out[f"rel.{lang}"] = combine(safe_ratio, out[f"rate.{hi}.{lang}"], out[f"rate.{lo}.{lang}"])
    out["contrast"] = combine(np.subtract, out["rise.es"], out["rise.en"])
    out["rel.ratio"] = combine(safe_ratio, out["rel.es"], out["rel.en"])
    if growth:
        for lang in LANGS:
            pm = {
                tag: ratio_stat(p.v[f"{tag}.{lang}.num"], p.v[f"{tag}.{lang}.multi"])
                for tag in (hi, lo)
            }
            out[f"growth.{lang}"] = combine(safe_ratio, pm[hi], pm[lo])
        out["growth.ratio"] = combine(safe_ratio, out["growth.es"], out["growth.en"])
    return out


def untruncated_mask(p: Paired, tags: Iterable[str]) -> np.ndarray:
    """Pairs where no cell (tag x language) of the pair stopped at the token cap."""
    keep = np.ones(p.n, dtype=bool)
    for tag in tags:
        for lang in LANGS:
            keep &= p.v[f"{tag}.{lang}.trunc"] == 0
    return keep


def loop_free_mask(p: Paired, tags: Iterable[str]) -> np.ndarray:
    """Pairs where no cell (tag x language) of the pair holds a looping sample."""
    keep = np.ones(p.n, dtype=bool)
    for tag in tags:
        for lang in LANGS:
            keep &= p.v[f"{tag}.{lang}.loop"] == 0
    return keep


def trunc_counts(
    idx: Mapping[tuple, Mapping[str, Mapping[str, str]]],
    model: str,
    setting: str,
    benches: Iterable[str],
    lang: str,
    exclude: Iterable[str] = (),
) -> tuple[int, int]:
    """(items that stopped at the token cap, items) over all items of the cell(s); the IFEval
    pairs in `exclude` (response-language exclusion) are left out when given."""
    hit = total = 0
    skip = set(exclude)
    for b in benches:
        cell = idx.get((model, b, setting, lang))
        if not cell:
            raise RegistryError(f"no items for cell {(model, b, setting, lang)}")
        for pair, r in cell.items():
            if b == "ifeval" and pair in skip:
                continue
            x = f_trunc(r)
            if np.isnan(x):
                raise RegistryError(f"empty truncated flag in {(model, b, setting, lang)}")
            hit += int(x)
            total += 1
    return hit, total


# --------------------------------------------------------------------------- chrF++

CHRF_COLS = (
    24  # [hyp, ref, match] x (6 character + 2 word n-gram orders), sacrebleu CHRF(word_order=2)
)


def chrf_f_score(sums: np.ndarray, *, char_order: int = 6, word_order: int = 2, beta: int = 2):
    """Corpus chrF++ (0-100) from summed sentence statistics [B, 3 * (char_order + word_order)]
    laid out [hyp, ref, match] per order. Vectorised `sacrebleu.metrics.chrf.CHRF._compute_f_score`
    as `dllm_planners.analysis.contrasts.chrf_f_score` has it (precision and recall averaged
    over the effective orders only)."""
    sums = np.asarray(sums, dtype=np.float64)
    order = char_order + word_order
    hyp, ref, match = sums[:, 0 : 3 * order : 3], sums[:, 1 : 3 * order : 3], sums[:, 2::3]
    effective = (hyp > 0) & (ref > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(effective, match / hyp, 0.0)
        rec = np.where(effective, match / ref, 0.0)
    n_eff = effective.sum(axis=1)
    avg_prec = np.where(n_eff > 0, prec.sum(axis=1) / np.maximum(n_eff, 1), 0.0)
    avg_rec = np.where(n_eff > 0, rec.sum(axis=1) / np.maximum(n_eff, 1), 0.0)
    factor = beta**2
    den = factor * avg_prec + avg_rec
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(avg_prec + avg_rec > 0, 100 * (1 + factor) * avg_prec * avg_rec / den, 0.0)


@cache
def _chrf_vec(text: str) -> tuple[float, ...]:
    vec = tuple(float(v) for v in json.loads(text))
    if len(vec) != CHRF_COLS:
        raise RegistryError(f"chrf_stats holds {len(vec)} numbers, expected {CHRF_COLS}")
    return vec


def f_chrf(i: int) -> Callable[[Mapping[str, str]], float]:
    """Field function: the i-th number of the row's `chrf_stats` (NaN when empty)."""

    def fn(r: Mapping[str, str]) -> float:
        text = str(r.get("chrf_stats", "")).strip()
        return _chrf_vec(text)[i] if text else float("nan")

    return fn


CHRF_FIELDS = {f"c{i}": f_chrf(i) for i in range(CHRF_COLS)}


def chrf_stat(arr: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Statistic corpus chrF++ of the pairs idx, from the per-pair statistics `arr` [n, 24]:
    1-D idx gives one value, 2-D idx one value per row."""
    arr = np.asarray(arr, dtype=float)

    def stat(idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx)
        if idx.ndim == 1:
            return chrf_f_score(arr[idx].sum(axis=0)[None, :])[0]
        m, n = idx.shape
        flat = (idx + np.arange(m)[:, None] * n).ravel()
        counts = np.bincount(flat, minlength=m * n).reshape(m, n).astype(float)
        return chrf_f_score(counts @ arr)

    return stat


def chrf_array(p: Paired, tag: str, lang: str) -> np.ndarray:
    return np.stack([p.v[f"{tag}.{lang}.c{i}"] for i in range(CHRF_COLS)], axis=1)


def c1_chrf_stats(p: Paired) -> dict[str, Callable]:
    """C1 on FLORES+: corpus chrF++ change k = 1 -> 4 (k4 - k1) per language and es minus en."""
    cell = {
        (tag, lang): chrf_stat(chrf_array(p, tag, lang)) for tag in ("k1", "k4") for lang in LANGS
    }
    d = {lang: combine(np.subtract, cell[("k4", lang)], cell[("k1", lang)]) for lang in LANGS}
    return {
        "es": d["es"],
        "en": d["en"],
        "diff": combine(np.subtract, d["es"], d["en"]),
        "k1.es": cell[("k1", "es")],
        "k1.en": cell[("k1", "en")],
        "k4.es": cell[("k4", "es")],
        "k4.en": cell[("k4", "en")],
    }


# --------------------------------------------------------------------------- checked words


def iter_word_rows(path: Path) -> Iterator[dict]:
    """Word rows of a broken_words@2 jsonl (the sample rows are skipped without parsing)."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if '"kind": "word"' in line[:600]:
                yield json.loads(line)


def checked_by_sample(rows: Iterable[Mapping[str, object]]) -> dict[str, list[int]]:
    """sample_id -> [word breaks of all scored words, word breaks among checked multi-token
    words, checked multi-token words], from broken_words@2 word rows. A word is CHECKED when it
    has no skip reason and at least two pieces with text (`multi_token`; the detector dictionary-
    checks only those, `broken_words_v2.classify`); one without revealed pieces is left out, as in
    `plots/make_plots.py derive_mechanism`. A word break is subtype non_word or splice."""
    out: dict[str, list[int]] = {}
    for d in rows:
        if d["skip"] is not None:
            continue
        wb = int(d["subtype"] in ("non_word", "splice"))
        acc = out.setdefault(str(d["sample_id"]), [0, 0, 0])
        acc[0] += wb
        if d["multi_token"] and d["reveal_fwds"]:
            acc[1] += wb
            acc[2] += 1
    return out


# --------------------------------------------------------------------------- registration helpers


def _cell_ci(
    reg: Registry,
    base: str,
    rel: str,
    where: Mapping[str, str],
    cols: tuple[str, str, str],
    fmt: str,
    *,
    est_key: str | None = None,
    scale: float = 1.0,
    **kw: str,
) -> None:
    """Estimate, lo, hi and interval from three columns of one published row."""
    reg.cell(est_key or base, rel, where, cols[0], fmt, scale=scale, **kw)
    reg.cell(f"{base}.lo", rel, where, cols[1], fmt, scale=scale, **kw)
    reg.cell(f"{base}.hi", rel, where, cols[2], fmt, scale=scale, **kw)
    reg.interval(f"{base}.ci", f"{base}.lo", f"{base}.hi")


def _computed_ci(
    reg: Registry,
    base: str,
    est_lo_hi: tuple[float, float, float],
    fmt: str,
    *,
    source: str,
    files: Sequence[str],
    est_key: str | None = None,
    ci_fmt: str | None = None,
    published: Mapping[str, object] | None = None,
    **kw: str,
) -> None:
    est, lo, hi = est_lo_hi
    reg.computed(est_key or base, est, fmt, source=source, files=files, published=published, **kw)
    reg.computed(f"{base}.lo", lo, ci_fmt or fmt, source=source + " (CI95 low)", files=files, **kw)
    reg.computed(f"{base}.hi", hi, ci_fmt or fmt, source=source + " (CI95 high)", files=files, **kw)
    reg.interval(f"{base}.ci", f"{base}.lo", f"{base}.hi")


def _crosscheck(
    reg: Registry,
    value: float,
    rel: str,
    where: Mapping[str, str],
    column: str,
    *,
    scale: float = 1.0,
    tol: float = 1e-4,
    what: str = "",
) -> None:
    """Fail the build when a definition used here does not reproduce a published cell."""
    from paperlib import find_row, to_float  # noqa: PLC0415

    ref = to_float(find_row(reg.csv(rel), where, reg.path(rel))[column]) * scale
    if not abs(ref - value) <= tol:
        raise RegistryError(
            f"cross-check failed ({what}): computed {value!r} vs {rel} {dict(where)} {column} = {ref!r}"
        )


def _score_fmt(bench: str) -> tuple[str, float]:
    """Display format and scale of a task score: pp for MGSM and IFEval, chrF++ for FLORES+."""
    return (".2f", 1.0) if bench == "flores" else (".1f", 100.0)


def _q_fmt(scope: str) -> str:
    """Signed difference format: MGSM lives on a 0.5 pp grid (n = 200); the others need 2 decimals."""
    return "+.1f" if scope == "mgsm" else "+.2f"


# --------------------------------------------------------------------------- sections


def register_fertility(reg: Registry) -> None:
    note = (
        "FLORES+ devtest references; word = \\p{L}+ run; CI95 percentile bootstrap over sentences"
    )
    for tok in ("qwen", "llada"):
        tid = "qwen2.5" if tok == "qwen" else "llada"
        for lang in LANGS:
            w = {"tokenizer_id": tid, "lang": lang}
            _cell_ci(
                reg,
                f"fert.{tok}.{lang}.multi",
                T35,
                w,
                ("pct_multi_token", "multi_ci_lo", "multi_ci_hi"),
                ".1f",
                note=note,
            )
            reg.cell(f"fert.{tok}.{lang}.tpw", T35, w, "tokens_per_word_all", ".2f", note=note)
        reg.cell(
            f"fert.{tok}.ratio.multi",
            T35,
            {"tokenizer_id": tid, "lang": "es"},
            "es_en_ratio_multi",
            ".1f",
            note="% multi-token words, es / en",
        )
    reg.cell("fert.sentences", T35, {"tokenizer_id": "qwen2.5", "lang": "es"}, "sentences", "int")
    for lang in LANGS:
        reg.cell(
            f"fert.{lang}.words", T35, {"tokenizer_id": "qwen2.5", "lang": lang}, "words", "int"
        )


def register_table37(reg: Registry) -> None:
    variants = {
        "t37": (T37, "main contrast: k4-b16 vs k1-b16, Zipf tau 1.5"),
        "t37tau2": (
            f"{CP1T}/table37-tau2.0/table37.csv",
            "sensitivity: same contrast (k4 vs k1) at Zipf tau 2.0",
        ),
        "t37k2": (
            f"{CP1T}/ksweep-k2/table37.csv",
            "k sweep: k2-b16 vs k1-b16 (rise from k = 1 to k = 2), Zipf tau 1.5",
        ),
        "t37k8": (
            K8T37,
            "k sweep: k8-b16 vs k1-b16 (rise from k = 1 to k = 8, a registered secondary), Zipf tau 1.5",
        ),
    }
    for prefix, (rel, what) in variants.items():
        note = f"{what}; rise in word breaks per 100 words, es minus en; paired bootstrap stratified by benchmark"
        for scope in ("pooled", "mgsm", "flores", "ifeval"):
            w = {"scope": scope}
            row_note = note
            if prefix == "t37k8" and scope == "pooled":
                # the label is text and the registry holds numbers: it goes into the note
                row = find_row(reg.csv(rel), w, reg.path(rel))
                row_note += (
                    f"; label of the table row: {row['label']!r}, effect_below_delta "
                    f"{row['effect_below_delta']!r}"
                )
            _cell_ci(
                reg,
                f"{prefix}.{scope}",
                rel,
                w,
                ("estimate", "ci95_low", "ci95_high"),
                "+.2f",
                est_key=f"{prefix}.{scope}.est",
                note=row_note,
            )
            reg.cell(f"{prefix}.{scope}.pairs", rel, w, "n_pairs", "int", note=note)
    reg.cell(
        "t37.excluded",
        T37,
        {"scope": "pooled"},
        "n_excluded_pairs",
        "int",
        note="IFEval pairs dropped by the response-language exclusion",
    )
    reg.cell(
        "t37.margin",
        T37,
        {"scope": "pooled"},
        "margin",
        "int",
        note="preregistered margin, word breaks per 100 words",
    )
    reg.cell("t37.resamples", T37, {"scope": "pooled"}, "n_resamples", "int")
    # Inputs of the registered decision rule (No: 90% CI inside +-margin; Yes: 95% CI above 0).
    w = {"scope": "pooled"}
    dnote = "inputs of the registered decision rule of the pooled table 37 row"
    reg.cell("t37.pooled.se", T37, w, "se", ".3f", note="SD of the bootstrap replicates; " + dnote)
    reg.cell("t37.pooled.ci90.lo", T37, w, "ci90_low", "+.2f", note="CI90 low; " + dnote)
    reg.cell("t37.pooled.ci90.hi", T37, w, "ci90_high", "+.2f", note="CI90 high; " + dnote)
    reg.interval("t37.pooled.ci90.ci", "t37.pooled.ci90.lo", "t37.pooled.ci90.hi")


def register_rates(reg: Registry, idx: Mapping, excl: set[str], files: list[str]) -> None:
    """Word breaks, scores, tokens per forward and forwards per word per decoder and scope."""
    # Cross-check the definitions on the cells table 42 publishes (k1, k4, thr; all scopes).
    for dec in ("k1", "k4", "thr"):
        model, setting = DECODERS[dec]
        for scope in ("mgsm", "flores", "ifeval", "pooled"):
            benches = SCOPES[scope]
            p = collect(idx, {"x": (model, setting)}, benches, WB_FIELDS, excl)
            st = wb_stats(p, "x")
            for lang in LANGS:
                w = {"scope": scope, "setting": setting, "lang": lang}
                _crosscheck(
                    reg,
                    float(st[f"{lang}.perword"](np.arange(p.n))),
                    T42,
                    w,
                    "word_breaks_per_100",
                    what=f"wb {dec} {scope}",
                )
                for col, num, den in (
                    ("tokens_per_forward", "n_content", "n_content_fwds"),
                    ("gen_forwards_per_word", "nfe_gen", "out_words"),
                ):
                    _crosscheck(
                        reg,
                        cell_ratio(idx, model, setting, benches, lang, num, den),
                        T42,
                        w,
                        col,
                        what=f"{col} {dec} {scope}",
                    )

    # k1, k4, thr: everything from table 42.
    t42_note = "table 42: word breaks with the IFEval exclusion; tokens per forward and forwards per word on all items"
    for dec in ("k1", "k4", "thr"):
        setting = DECODERS[dec][1]
        for scope in ("mgsm", "flores", "ifeval", "pooled"):
            for lang in LANGS:
                w = {"scope": scope, "setting": setting, "lang": lang}
                _cell_ci(
                    reg,
                    f"wb.{scope}.{dec}.{lang}",
                    T42,
                    w,
                    ("word_breaks_per_100", "wb_ci95_low", "wb_ci95_high"),
                    ".2f",
                    note=t42_note,
                )
                reg.cell(
                    f"tpf.{scope}.{dec}.{lang}", T42, w, "tokens_per_forward", ".2f", note=t42_note
                )
                reg.cell(
                    f"fpw.{scope}.{dec}.{lang}",
                    T42,
                    w,
                    "gen_forwards_per_word",
                    ".2f",
                    note=t42_note,
                )
                if scope != "pooled":
                    fmt, scale = _score_fmt(scope)
                    _cell_ci(
                        reg,
                        f"score.{scope}.{dec}.{lang}",
                        T42,
                        w,
                        ("score", "score_ci95_low", "score_ci95_high"),
                        fmt,
                        scale=scale,
                    )

    for b in BENCHES:
        reg.cell(
            f"n.{b}",
            T42,
            {"scope": b, "setting": "k1-b16", "lang": "es"},
            "n_items",
            "int",
            note="items per language",
        )
    reg.cell(
        "n.ifeval.wb",
        T37,
        {"scope": "ifeval"},
        "n_pairs",
        "int",
        note="IFEval pairs after the response-language exclusion",
    )

    # k2 (top-k k = 2, checkpoint 1): rates from the k sweep, scores from the worker's scores,
    # forwards per word from table 38 (MGSM, IFEval); the rest computed.
    for scope in ("mgsm", "flores", "ifeval", "pooled"):
        for lang in LANGS:
            reg.cell(
                f"wb.{scope}.k2.{lang}",
                K2DESC,
                {"scope": scope, "setting": "k2-b16", "lang": lang},
                "word_break_per_100",
                ".2f",
                note="IFEval exclusion applied; no CI published",
            )
            reg.cell(
                f"wb.{scope}.k8.{lang}",
                K8DESC,
                {"scope": scope, "setting": "k8-b16", "lang": lang},
                "word_break_per_100",
                ".2f",
                note="k = 8 (a registered secondary); IFEval exclusion applied; no CI published",
            )
    # Repetition and looping at k = 2 and k = 8, pooled (k = 1 and k = 4 are in numbers_extra).
    for k, rel in (("k2", K2DESC), ("k8", K8DESC)):
        for lang in LANGS:
            sel = {"scope": "pooled", "setting": f"{k}-b16", "lang": lang}
            reg.cell(
                f"rep.pooled.{k}.{lang}",
                rel,
                sel,
                "repetition_per_100",
                ".2f",
                note="duplicate words per 100 words; samples with no word are left out of the cell",
            )
            reg.cell(
                f"loop.pooled.{k}.{lang}",
                rel,
                sel,
                "loop_sample_rate",
                ".1f",
                scale=100,
                note="percent of samples whose duplicates are >= 15% of their words",
            )
    for b in BENCHES:
        fmt, scale = _score_fmt(b)
        for lang in LANGS:
            _cell_ci(
                reg,
                f"score.{b}.k2.{lang}",
                SCORES1,
                {"experiment": f"cp1-main-{b}", "setting": "k2-b16", "lang": lang},
                ("score", "ci95_low", "ci95_high"),
                fmt,
                scale=scale,
            )
            if b != "flores":
                reg.cell(
                    f"fpw.{b}.k2.{lang}",
                    T38,
                    {"scope": b, "setting": "k2-b16", "lang": lang},
                    "gen_forwards_per_word",
                    ".2f",
                    note="table 38, co-reveal k = 2 reference row",
                )
                _crosscheck(
                    reg,
                    cell_ratio(idx, FDV2, "k2-b16", (b,), lang, "nfe_gen", "out_words"),
                    T38,
                    {"scope": b, "setting": "k2-b16", "lang": lang},
                    "gen_forwards_per_word",
                    tol=1e-4,
                    what="fpw k2",
                )

    # l2r, pard, qwen: per-benchmark published cells.
    for b in BENCHES:
        fmt, scale = _score_fmt(b)
        for lang in LANGS:
            reg.cell(
                f"wb.{b}.l2r.{lang}",
                SQUARE,
                {"benchmark": b, "lang": lang, "role": "l2r"},
                "word_breaks_per_100",
                ".2f",
                note="square table; no CI published",
            )
            _cell_ci(
                reg,
                f"score.{b}.l2r.{lang}",
                SCORES4,
                {"experiment": f"cp4-dllm-{b}", "setting": "ptau1.0-b16", "lang": lang},
                ("score", "ci95_low", "ci95_high"),
                fmt,
                scale=scale,
            )
            reg.cell(
                f"tpf.{b}.l2r.{lang}",
                DOSE,
                {"benchmark": b, "lang": lang},
                "tokens_per_forward_l2r",
                ".2f",
            )
            reg.cell(
                f"tpf.{b}.pard.{lang}",
                DOSE,
                {"benchmark": b, "lang": lang},
                "tokens_per_forward_pard",
                ".2f",
                note="IFEval PARD cell from cp3-dllm-ifeval",
            )
            if b == "flores":
                reg.cell(
                    f"wb.{b}.pard.{lang}",
                    SQUARE,
                    {"benchmark": b, "lang": lang, "role": "pard"},
                    "word_breaks_per_100",
                    ".2f",
                    note="square table; no CI published",
                )
                _cell_ci(
                    reg,
                    f"score.{b}.pard.{lang}",
                    SCORES4,
                    {"experiment": "cp4-dllm-flores", "setting": "ptau0.9-b16", "lang": lang},
                    ("score", "ci95_low", "ci95_high"),
                    fmt,
                    scale=scale,
                )
            else:
                w = {"benchmark": b, "cell": "pard", "lang": lang}
                _cell_ci(
                    reg,
                    f"wb.{b}.pard.{lang}",
                    T39,
                    w,
                    ("wb_per_100", "wb_ci95_low", "wb_ci95_high"),
                    ".2f",
                    note="PARD from checkpoint 3 (cp3-dllm-*)",
                )
                reg.cell(
                    f"fpw.{b}.pard.{lang}",
                    T39,
                    w,
                    "fwd_per_word",
                    ".2f",
                    note="PARD from checkpoint 3 (cp3-dllm-*)",
                )
                _cell_ci(
                    reg,
                    f"score.{b}.pard.{lang}",
                    SCORES3,
                    {"experiment": f"cp3-dllm-{b}", "setting": "ptau0.9-b16", "lang": lang},
                    ("score", "ci95_low", "ci95_high"),
                    fmt,
                    scale=scale,
                )
            wq = {"benchmark": b, "cell": "qwen", "lang": lang}
            _cell_ci(
                reg,
                f"wb.{b}.qwen.{lang}",
                T39,
                wq,
                ("wb_per_100", "wb_ci95_low", "wb_ci95_high"),
                ".2f",
            )
            reg.cell(f"fpw.{b}.qwen.{lang}", T39, wq, "fwd_per_word", ".2f")
            _cell_ci(
                reg,
                f"score.{b}.qwen.{lang}",
                SCORES3,
                {"experiment": f"cp3-ar-{b}", "setting": "ar-gen-b16", "lang": lang},
                ("score", "ci95_low", "ci95_high"),
                fmt,
                scale=scale,
            )
            # cross-check the per-benchmark rate definition on these cells
            for dec in ("l2r", "pard", "qwen"):
                model, setting = DECODERS[dec]
                p = collect(idx, {"x": (model, setting)}, (b,), WB_FIELDS, excl)
                val = float(wb_stats(p, "x")[f"{lang}.perword"](np.arange(p.n)))
                _crosscheck(
                    reg,
                    val,
                    SQUARE if dec != "qwen" else T39,
                    {"benchmark": b, "lang": lang, "role": dec} if dec != "qwen" else wq,
                    "word_breaks_per_100" if dec != "qwen" else "wb_per_100",
                    what=f"wb {dec} {b}",
                )

    # Computed: what no published file holds.
    src_wb = "items.csv: 100 * sum(bw_non_word + bw_splice) / sum(bw_words), IFEval response-language exclusion, pooled over MGSM, FLORES+ and IFEval; CI95 paired bootstrap stratified by benchmark, 10,000 resamples, seed 0"
    for dec in ("l2r", "pard", "qwen"):
        model, setting = DECODERS[dec]
        p = collect(idx, {"x": (model, setting)}, BENCHES, WB_FIELDS, excl)
        st = wb_stats(p, "x")
        res = bootstrap({lang: st[f"{lang}.perword"] for lang in LANGS}, p.n, strata=p.strata)
        for lang in LANGS:
            _computed_ci(
                reg,
                f"wb.pooled.{dec}.{lang}",
                res[lang],
                ".2f",
                source=src_wb,
                files=files,
                status=EXPL,
                note="PARD cells: MGSM and IFEval from checkpoint 3, FLORES+ from checkpoint 4"
                if dec == "pard"
                else "",
            )
    src_tpf = "items.csv: sum(n_content) / sum(n_content_fwds), all items of the cell"
    src_fpw = "items.csv: sum(nfe_gen) / sum(out_words) (decode + commit forwards per output word, prefill excluded), all items"
    computed_tpf = (
        [("k2", s) for s in ("mgsm", "flores", "ifeval", "pooled")]
        + [(d, "pooled") for d in ("l2r", "pard")]
        + [("qwen", s) for s in ("mgsm", "flores", "ifeval", "pooled")]
    )
    computed_fpw = [
        ("k2", "flores"),
        ("k2", "pooled"),
        ("pard", "flores"),
        ("pard", "pooled"),
        ("qwen", "pooled"),
    ] + [("l2r", s) for s in ("mgsm", "flores", "ifeval", "pooled")]
    for (dec, scope), (num, den, src, kind) in [
        ((d, s), ("n_content", "n_content_fwds", src_tpf, "tpf")) for d, s in computed_tpf
    ] + [((d, s), ("nfe_gen", "out_words", src_fpw, "fpw")) for d, s in computed_fpw]:
        model, setting = DECODERS[dec]
        for lang in LANGS:
            value = cell_ratio(idx, model, setting, SCOPES[scope], lang, num, den)
            note = (
                "AR: one token per forward by construction"
                if (dec == "qwen" and kind == "tpf")
                else ""
            )
            reg.computed(
                f"{kind}.{scope}.{dec}.{lang}",
                value,
                ".2f",
                source=src,
                files=files,
                status=EXPL,
                note=note,
            )


def register_c1(reg: Registry, idx: Mapping, files: list[str]) -> None:
    src = "C1 (exploratory): items.csv quality_primary, mean(k4-b16) - mean(k1-b16) in pp over pairs present in both cells and languages, es minus en; paired bootstrap over pairs, 10,000 resamples, seed 0"
    cells = {"k1": DECODERS["k1"], "k4": DECODERS["k4"]}
    for b in ("mgsm", "ifeval"):
        p = collect(idx, cells, (b,), {"q": f_score})
        res = bootstrap_ext(c1_stats(p), p.n)
        for k in ("es", "en", "diff"):
            _computed_ci(
                reg, f"c1.{b}.{k}", res[k].ci95, "+.1f", source=src, files=files, status=EXPL
            )
        reg.computed(f"c1.{b}.pairs", p.n, "int", source=src, files=files, status=EXPL)
        # 90% interval of the difference: input of the registered decision rule (equivalence)
        src90 = src.replace(
            "paired bootstrap over pairs",
            "CI90 (5th and 95th percentiles) of the same paired bootstrap over pairs",
        )
        d = res["diff"]
        reg.computed(
            f"c1.{b}.diff.ci90.lo",
            d.lo90,
            "+.1f",
            source=src90 + " (low)",
            files=files,
            status=EXPL,
        )
        reg.computed(
            f"c1.{b}.diff.ci90.hi",
            d.hi90,
            "+.1f",
            source=src90 + " (high)",
            files=files,
            status=EXPL,
        )
        reg.interval(f"c1.{b}.diff.ci90.ci", f"c1.{b}.diff.ci90.lo", f"c1.{b}.diff.ci90.hi")

    # FLORES+: the score is a corpus chrF++ (0-100), recomputed on every resample from the
    # per-item statistics `chrf_stats`, so the interval is that of a corpus score and not of a
    # mean. The point values must equal the published scores (table 42).
    src_fl = "C1 (exploratory), FLORES+: items.csv (cp1-main-flores) chrf_stats, corpus chrF++ of k4-b16 minus k1-b16 in points (summed sentence statistics, sacrebleu CHRF word_order 2), per language and es minus en; paired bootstrap over the 962 pairs, 10,000 resamples, seed 0"
    p = collect(idx, cells, ("flores",), CHRF_FIELDS)
    st = c1_chrf_stats(p)
    full = np.arange(p.n)
    for tag in ("k1", "k4"):
        for lang in LANGS:
            _crosscheck(
                reg,
                float(st[f"{tag}.{lang}"](full)),
                T42,
                {"scope": "flores", "setting": DECODERS[tag][1], "lang": lang},
                "score",
                tol=1e-4,
                what=f"chrF++ flores {tag} {lang}",
            )
    res = bootstrap_ext({k: st[k] for k in ("es", "en", "diff")}, p.n)
    for k in ("es", "en", "diff"):
        _computed_ci(
            reg, f"c1.flores.{k}", res[k].ci95, "+.2f", source=src_fl, files=files, status=EXPL
        )
    reg.computed("c1.flores.pairs", p.n, "int", source=src_fl, files=files, status=EXPL)


def register_c2(reg: Registry, idx: Mapping, excl: set[str], files: list[str]) -> None:
    src = (
        "C2 (exploratory): items.csv, word breaks (bw_non_word + bw_splice) per 100 words (bw_words) and per 100 "
        "multi-token words (bw_multi), ratio of sums, IFEval response-language exclusion; es/en ratio; "
        "paired bootstrap stratified by benchmark, 10,000 resamples, seed 0 (as stated in Section 3)"
    )
    note = (
        "denominator: every multi-token output word (>= 2 pieces with text; items.csv bw_multi), "
        "including those the detector skips (digits, acronym, proper noun, url, email, latex, "
        "markup) and never checks; numerator: word breaks (non_word + splice), which only CHECKED "
        "multi-token words can be (broken_words_v2.classify). The rate therefore understates the "
        "break rate among checked multi-token words (see c2.pooled.<decoder>.<lang>.perchecked); "
        "it is not an upper bound"
    )
    plan = [("pooled", d) for d in ("k1", "k4", "thr", "l2r", "pard")] + [("mi", "k1")]
    for scope, dec in plan:
        p = collect(idx, {"x": DECODERS[dec]}, SCOPES[scope], WB_FIELDS, excl)
        res = bootstrap(wb_stats(p, "x"), p.n, strata=p.strata, n_resamples=N_BOOT)
        base = f"c2.{scope}.{dec}"
        for lang in LANGS:
            pub = None
            if scope == "pooled" and dec in ("k1", "k4", "thr"):
                pub = {
                    "path": T42,
                    "where": {"scope": "pooled", "setting": DECODERS[dec][1], "lang": lang},
                    "column": "word_breaks_per_100",
                }
            _computed_ci(
                reg,
                f"{base}.{lang}.perword",
                res[f"{lang}.perword"],
                ".2f",
                source=src,
                files=files,
                status=EXPL,
                published=pub,
            )
            _computed_ci(
                reg,
                f"{base}.{lang}.permulti",
                res[f"{lang}.permulti"],
                ".2f",
                source=src,
                files=files,
                status=EXPL,
                note=note,
            )
        for per in ("perword", "permulti"):
            _computed_ci(
                reg,
                f"{base}.ratio.{per}",
                res[f"ratio.{per}"],
                ".1f",
                source=src,
                files=files,
                status=EXPL,
            )
        reg.computed(f"{base}.pairs", p.n, "int", source=src, files=files, status=EXPL)
    # Share of multi-token words among the output words, per decoder (k = 1 and k = 4 outputs of
    # top-k), the three benchmarks, IFEval exclusion. The k = 1 share (the draft's one) is NOT the
    # exposure at k = 4: use the k = 4 share beside k = 4 rates.
    for dec in ("k1", "k4"):
        p = collect(idx, {"x": DECODERS[dec]}, BENCHES, WB_FIELDS, excl)
        for lang in LANGS:
            reg.computed(
                f"c2.share.{dec}.{lang}",
                multi_share(p, "x", lang),
                ".1f",
                source=f"C2 (exploratory): items.csv, 100 * sum(bw_multi) / sum(bw_words), top-k {dec} ({DECODERS[dec][1]}) outputs, MGSM + FLORES+ + IFEval, IFEval exclusion",
                files=files,
                status=EXPL,
            )


def register_rel_scores(reg: Registry) -> None:
    """Task score of a decoder relative to k = 1 (published plot data, one row per cell)."""
    note = "score of the cell / score of k1-b16 on the same items; CI95 bootstrap over items of the published plot data"
    for scope in BENCHES:
        for tag, setting in (("k2", "k2-b16"), ("k4", "k4-b16"), ("k8", "k8-b16")):
            for lang in LANGS:
                w = {"benchmark": scope, "setting": setting, "lang": lang}
                _cell_ci(
                    reg,
                    f"rel.{scope}.{tag}.{lang}",
                    SCOREREL,
                    w,
                    ("relative", "rel_ci95_low", "rel_ci95_high"),
                    ".3f",
                    note=note,
                )


def register_t37_family(reg: Registry, idx: Mapping, excl: set[str], files: list[str]) -> None:
    """Table-37 contrast and relative rises recomputed from the per-item files, then the same
    code on other cells: Threshold, untruncated pairs, loop-free pairs. The k = 4 row must
    reproduce the published row of table 37 (estimate, CI95, CI90, SE, pairs) before anything
    else is registered."""
    k14 = {"k1": DECODERS["k1"], "k4": DECODERS["k4"]}
    k1thr = {"k1": DECODERS["k1"], "thr": DECODERS["thr"]}
    common = (
        "items.csv (cp1-main-*): word breaks (bw_non_word + bw_splice) per 100 words (bw_words), ratio of sums over the pairs present in every cell and both languages, IFEval response-language exclusion; "
        "paired bootstrap over pairs stratified by benchmark with the draws of table 37 (contrasts.bootstrap_contrast: strata in sorted order, one generator per stratum), 10,000 resamples, seed 0"
    )
    for scope in ("pooled", "mgsm", "flores", "ifeval"):
        benches = SCOPES[scope]
        p = collect(idx, k14, benches, SENS_FIELDS, excl)
        res = bootstrap_ext(
            t37_stats(p, "k4", growth=scope == "pooled"),
            p.n,
            strata=p.strata,
            scheme="t37",
        )
        # The published k = 4 row, reproduced by the same code path.
        w = {"scope": scope}
        c = res["contrast"]
        for what, value, col in (
            ("estimate", c.est, "estimate"),
            ("ci95 low", c.lo, "ci95_low"),
            ("ci95 high", c.hi, "ci95_high"),
            ("ci90 low", c.lo90, "ci90_low"),
            ("ci90 high", c.hi90, "ci90_high"),
            ("se", c.se, "se"),
            ("pairs", float(p.n), "n_pairs"),
        ):
            _crosscheck(reg, value, T37, w, col, tol=1e-8, what=f"table 37 k4 {scope} {what}")
        src = f"relative rise k4/k1 of the word-break rate: {common}"
        for lang in LANGS:
            _computed_ci(
                reg,
                f"rel.{scope}.k4k1.{lang}",
                res[f"rel.{lang}"].ci95,
                ".2f",
                source=src,
                files=files,
                status=EXPL,
                note="rate(k4-b16) / rate(k1-b16), same pair set as table 37",
            )
        _computed_ci(
            reg,
            f"rel.{scope}.k4k1.ratio",
            res["rel.ratio"].ci95,
            ".2f",
            source=src,
            files=files,
            status=EXPL,
            note="Spanish relative rise / English relative rise; 1 = the same factor in both languages",
        )
        if scope == "pooled":
            for lang in LANGS:
                _computed_ci(
                    reg,
                    f"c2.pooled.growth.permulti.{lang}",
                    res[f"growth.{lang}"].ci95,
                    ".2f",
                    source=f"growth of the per-multi-token rate, k4/k1 (word breaks per 100 multi-token words, bw_multi): {common}",
                    files=files,
                    status=EXPL,
                    note="the per-multi-token denominator is bw_multi (see c2.pooled.k4.es.permulti)",
                )
        # Threshold in place of k = 4: same code, same pairs rule.
        pt = collect(idx, k1thr, benches, SENS_FIELDS, excl)
        rt = bootstrap_ext(
            {"contrast": t37_stats(pt, "thr")["contrast"]},
            pt.n,
            strata=pt.strata,
            scheme="t37",
        )
        _computed_ci(
            reg,
            f"t37thr.{scope}",
            rt["contrast"].ci95,
            "+.2f",
            est_key=f"t37thr.{scope}.est",
            source=f"table-37 contrast with Threshold (tau0.9-b16) in place of k = 4: (rate_es(thr) - rate_es(k1)) - (rate_en(thr) - rate_en(k1)); {common}",
            files=files,
            status=EXPL,
            note="same function and draws that reproduce the published k = 4 row (+7.75 pooled)",
        )
        reg.computed(
            f"t37thr.{scope}.pairs",
            pt.n,
            "int",
            source="pairs present in the k1-b16 and tau0.9-b16 cells, both languages, IFEval exclusion",
            files=files,
            status=EXPL,
        )
        if scope != "pooled":
            continue
        # Sensitivities of the k = 4 contrast on subsets of the same pairs.
        for name, mask, what in (
            (
                "t37notrunc",
                untruncated_mask(p, ("k1", "k4")),
                "pairs where none of the four cells (k1, k4 x es, en) stopped at the token cap (items.csv truncated)",
            ),
            (
                "t37noloop",
                loop_free_mask(p, ("k1", "k4")),
                f"pairs where none of the four cells holds a looping sample (bw_duplicate >= {LOOP_FRACTION:.0%} of bw_words, table37.py)",
            ),
        ):
            sub = p.subset(mask)
            rs = bootstrap_ext(
                {"contrast": t37_stats(sub, "k4")["contrast"]},
                sub.n,
                strata=sub.strata,
                scheme="t37",
            )
            _computed_ci(
                reg,
                f"{name}.pooled",
                rs["contrast"].ci95,
                "+.2f",
                est_key=f"{name}.pooled.est",
                source=f"table-37 contrast (k4 vs k1) on {what}; {common}",
                files=files,
                status=EXPL,
                note="a sensitivity: the subset depends on the outcome, so the interval is conditional on it",
            )
            reg.computed(
                f"{name}.pooled.pairs",
                sub.n,
                "int",
                source=f"{what}; of the {p.n} pairs of table 37",
                files=files,
                status=EXPL,
            )
    # Truncation-free accuracy change on MGSM (C1 on the pairs no cell of which hit the cap).
    p = collect(idx, k14, ("mgsm",), {"q": f_score, "trunc": f_trunc})
    sub = p.subset(untruncated_mask(p, ("k1", "k4")))
    res = bootstrap_ext({"diff": c1_stats(sub)["diff"]}, sub.n)
    src = "C1 (exploratory): items.csv quality_primary, mean(k4-b16) - mean(k1-b16) in pp, es minus en, on the MGSM pairs where none of the four cells (k1, k4 x es, en) stopped at the token cap (items.csv truncated); paired bootstrap over pairs, 10,000 resamples, seed 0"
    _computed_ci(
        reg,
        "c1.mgsm.diff.notrunc",
        res["diff"].ci95,
        "+.1f",
        source=src,
        files=files,
        status=EXPL,
        note="a sensitivity: the subset depends on the outcome",
    )
    reg.computed("c1.mgsm.diff.notrunc.pairs", sub.n, "int", source=src, files=files, status=EXPL)


def register_trunc(reg: Registry, idx: Mapping, excl: set[str], files: list[str]) -> None:
    """Share of items that stopped at the token cap: all items of the cell for one benchmark (the
    `n.<bench>` items), the table-37 pair set (IFEval response-language exclusion) for pooled,
    as every other pooled number."""
    for dec in ("k1", "k4"):
        model, setting = DECODERS[dec]
        for scope in ("mgsm", "flores", "ifeval", "pooled"):
            for lang in LANGS:
                pooled = scope == "pooled"
                hit, total = trunc_counts(
                    idx, model, setting, SCOPES[scope], lang, excl if pooled else ()
                )
                src = (
                    f"items.csv: items with truncated = true / all items of {setting} ({', '.join(SCOPES[scope])}; {total} items), "
                    + (
                        "IFEval response-language exclusion (the table-37 pair set)"
                        if pooled
                        else "no exclusion"
                    )
                )
                reg.computed(
                    f"trunc.{scope}.{dec}.{lang}",
                    100.0 * hit / total,
                    ".1f",
                    source=src,
                    files=files,
                    status=EXPL,
                )
                reg.computed(
                    f"trunc.{scope}.{dec}.{lang}.n",
                    hit,
                    "int",
                    source=src + " (count)",
                    files=files,
                    status=EXPL,
                )


def _mech_totals(reg: Registry, setting: str, lang: str) -> tuple[int, int]:
    """(word breaks, checked multi-token words) of one cell from the published mechanism plot data
    (all co-reveal bins summed)."""
    rows = [r for r in reg.csv(MECH1) if r["setting"] == setting and r["lang"] == lang]
    if not rows:
        raise RegistryError(f"{MECH1}: no rows for {setting} {lang}")
    return sum(int(r["word_breaks"]) for r in rows), sum(int(r["n_multi_words"]) for r in rows)


def _cell_sum(
    idx: Mapping, model: str, setting: str, lang: str, field: Callable, excl: set[str]
) -> float:
    """Sum of a field over all items of the three benchmarks, IFEval pairs of `excl` left out."""
    total = 0.0
    for b in BENCHES:
        for pair, r in idx[(model, b, setting, lang)].items():
            if b == "ifeval" and pair in excl:
                continue
            total += field(r)
    return total


def attach_checked(
    reg: Registry, idx: Mapping, p: Paired, dec: str, tag: str = "x"
) -> tuple[list[str], list[str]]:
    """Add the per-pair counts of word breaks (`<tag>.<lang>.cwb`) and checked multi-token words
    (`<tag>.<lang>.cn`) of decoder `dec` to `p` from the per-word rows of its experiments
    (`results/<exp>/metrics/broken_words@2/*.jsonl`). The word breaks of all scored words must
    equal the items.csv count of the pair set. Returns (files read, experiments)."""
    model, setting = DECODERS[dec]
    files: list[str] = []
    exps: list[str] = []
    arrays = {f"{lang}.{k}": np.zeros(p.n) for lang in LANGS for k in ("cwb", "cn", "wball")}
    for b in BENCHES:
        owner = {r["experiment"] for r in idx[(model, b, setting, "es")].values()}
        if len(owner) != 1:
            raise RegistryError(f"cell {(model, b, setting)} spans experiments {owner}")
        exp = owner.pop()
        rel = f"results/{exp}/metrics/broken_words@2/{exp}-{model}-{setting}-s0.jsonl"
        by_sample = checked_by_sample(iter_word_rows(reg.path(rel)))
        files.append(rel)
        exps.append(exp)
        for k, pair in enumerate(p.pairs):
            if p.strata[k] != b:
                continue
            for lang in LANGS:
                sid = idx[(model, b, setting, lang)][pair]["item_id"]
                wball, cwb, cn = by_sample.get(sid, (0, 0, 0))
                arrays[f"{lang}.wball"][k] = wball
                arrays[f"{lang}.cwb"][k] = cwb
                arrays[f"{lang}.cn"][k] = cn
    for lang in LANGS:
        if arrays[f"{lang}.wball"].sum() != p.v[f"{tag}.{lang}.num"].sum():
            raise RegistryError(
                f"{dec} {lang}: word rows hold {arrays[f'{lang}.wball'].sum():.0f} word breaks, items.csv {p.v[f'{tag}.{lang}.num'].sum():.0f}"
            )
        p.v[f"{tag}.{lang}.cwb"] = arrays[f"{lang}.cwb"]
        p.v[f"{tag}.{lang}.cn"] = arrays[f"{lang}.cn"]
    return files, exps


def register_checked(reg: Registry, idx: Mapping, excl: set[str], files: list[str]) -> None:
    """Word breaks per 100 CHECKED multi-token words (multi-token, no skip reason): the only words
    the detector can call a word break. Points of the top-k and Threshold cells from the published
    mechanism plot data; L2R and PARD, and intervals, from the per-word rows (items resampled in
    pairs, stratified by benchmark, 10,000 resamples, seed 0). No per-word rows of the
    checkpoint-1 cells are tracked, so those have no interval."""
    mech_note = "denominator: multi-token words with no skip reason and a revealed piece, the words the detector checks (plots/make_plots.py derive_mechanism); skipped multi-token words (digits, acronym, proper noun, url, ...) are not in it"
    for dec in ("k1", "k2", "k4", "thr"):
        model, setting = DECODERS[dec]
        src = f"{MECH1}: sum of word_breaks / sum of n_multi_words over the co-reveal bins of {setting}, IFEval response-language exclusion, MGSM + FLORES+ + IFEval"
        for lang in LANGS:
            wb, n = _mech_totals(reg, setting, lang)
            # the numerator must be the pooled word-break count of the same cell
            total_wb = _cell_sum(idx, model, setting, lang, f_wbnum, excl)
            if abs(wb - total_wb) > 0.5:
                raise RegistryError(
                    f"{dec} {lang}: mechanism.csv {wb} word breaks vs items.csv {total_wb}"
                )
            multi = _cell_sum(idx, model, setting, lang, f_multi, excl)
            reg.computed(
                f"c2.pooled.{dec}.{lang}.perchecked",
                100.0 * wb / n,
                ".2f",
                source=src,
                files=[MECH1],
                status=EXPL,
                note=mech_note + "; no interval (no per-word rows of checkpoint 1 are tracked)",
            )
            reg.computed(
                f"c2.pooled.{dec}.{lang}.nchecked",
                n,
                "int",
                source=src + " (n_multi_words)",
                files=[MECH1],
                status=EXPL,
            )
            reg.computed(
                f"c2.checked.share.{dec}.{lang}",
                100.0 * n / multi,
                ".1f",
                source=f"{MECH1} n_multi_words / items.csv sum(bw_multi) of {setting}, IFEval exclusion: percent of the multi-token output words the detector checks",
                files=[MECH1, *files],
                status=EXPL,
            )
        reg.derived(
            f"c2.pooled.{dec}.ratio.perchecked",
            lambda es, en: es / en,
            [f"c2.pooled.{dec}.es.perchecked", f"c2.pooled.{dec}.en.perchecked"],
            ".2f",
            how="es / en",
            note="no interval",
        )
    # L2R and PARD: per-word rows.
    for dec in ("l2r", "pard"):
        p = collect(idx, {"x": DECODERS[dec]}, BENCHES, WB_FIELDS, excl)
        word_files, exps = attach_checked(reg, idx, p, dec)
        stats = {
            f"{lang}.perchecked": ratio_stat(p.v[f"x.{lang}.cwb"], p.v[f"x.{lang}.cn"])
            for lang in LANGS
        }
        stats["ratio.perchecked"] = combine(
            safe_ratio, stats["es.perchecked"], stats["en.perchecked"]
        )
        res = bootstrap(stats, p.n, strata=p.strata)
        src = f"per-word rows {', '.join(word_files)} (broken_words@2, tau 1.5) joined to items.csv by item id: 100 * word breaks among checked multi-token words / checked multi-token words; IFEval exclusion; paired bootstrap over pairs stratified by benchmark, 10,000 resamples, seed 0 ({'; '.join(exps)})"
        fl = [*files, *word_files]
        for lang in LANGS:
            _computed_ci(
                reg,
                f"c2.pooled.{dec}.{lang}.perchecked",
                res[f"{lang}.perchecked"],
                ".2f",
                source=src,
                files=fl,
                status=EXPL,
                note=mech_note,
            )
            n = float(p.v[f"x.{lang}.cn"].sum())
            reg.computed(
                f"c2.pooled.{dec}.{lang}.nchecked",
                n,
                "int",
                source=src + " (checked multi-token words)",
                files=fl,
                status=EXPL,
            )
            reg.computed(
                f"c2.checked.share.{dec}.{lang}",
                100.0 * n / float(p.v[f"x.{lang}.multi"].sum()),
                ".1f",
                source=src + "; divided by items.csv sum(bw_multi) of the same pairs",
                files=fl,
                status=EXPL,
            )
        _computed_ci(
            reg,
            f"c2.pooled.{dec}.ratio.perchecked",
            res["ratio.perchecked"],
            ".2f",
            source=src,
            files=fl,
            status=EXPL,
        )


def register_llada(reg: Registry, files_llada: list[str]) -> None:
    rows = load_items(reg.root, EXP_LLADA)
    idx = index_cells(rows)
    src = "LLaDA control (descriptive): items.csv word breaks (bw_non_word + bw_splice) per 100 words, ratio of sums over the 25% seeded subset; rise = high cell (~4 tokens per step) - low cell (1 token per step); CI95 paired bootstrap over pairs, 10,000 resamples, seed 0 (exploratory)"
    for b, (low, high) in LLADA_CELLS.items():
        summary = f"results/cp1-llada-{b}/summary_broken_words_v2.csv"
        p = collect(idx, {"low": (LLADA, low), "high": (LLADA, high)}, (b,), WB_FIELDS)
        res = bootstrap(llada_stats(p), p.n)
        # cross-check the counts against the worker's summary (tau 1.5 rows)
        for lvl, setting in (("low", low), ("high", high)):
            for lang in LANGS:
                w = {"setting": setting, "lang": lang, "tau": "1.5"}
                _crosscheck(
                    reg,
                    float(p.v[f"{lvl}.{lang}.words"].sum()),
                    summary,
                    w,
                    "n_words",
                    tol=0.5,
                    what="llada words",
                )
                from paperlib import find_row  # noqa: PLC0415

                row = find_row(reg.csv(summary), w, reg.path(summary))
                if (
                    abs(
                        float(row["n_non_word"])
                        + float(row["n_splice"])
                        - p.v[f"{lvl}.{lang}.num"].sum()
                    )
                    > 0.5
                ):
                    raise RegistryError(
                        f"llada {b} {setting} {lang}: word-break count differs from {summary}"
                    )
        for lvl in ("low", "high"):
            for lang in LANGS:
                _computed_ci(
                    reg,
                    f"llada.{b}.{lvl}.{lang}",
                    res[f"{lvl}.{lang}"],
                    ".2f",
                    source=src,
                    files=files_llada,
                    status=EXPL,
                    note=f"{b} settings: low {low}, high {high}; point estimates equal checkpoint-1 RESULT.md (hand arithmetic, no CSV)",
                )
                setting = low if lvl == "low" else high
                reg.computed(
                    f"llada.{b}.{lvl}.{lang}.tpf",
                    cell_ratio(idx, LLADA, setting, (b,), lang, "n_content", "n_content_fwds"),
                    ".2f",
                    source="items.csv: sum(n_content) / sum(n_content_fwds)",
                    files=files_llada,
                    status=EXPL,
                )
                fmt, scale = _score_fmt(b)
                _cell_ci(
                    reg,
                    f"llada.{b}.{lvl}.{lang}.score",
                    SCORES1,
                    {"experiment": f"cp1-llada-{b}", "setting": setting, "lang": lang},
                    ("score", "ci95_low", "ci95_high"),
                    fmt,
                    scale=scale,
                )
        for k in ("es", "en", "diff"):
            _computed_ci(
                reg,
                f"llada.{b}.rise.{k}",
                res[f"rise.{k}"],
                "+.2f",
                source=src,
                files=files_llada,
                status=EXPL,
            )
        reg.computed(
            f"llada.{b}.n",
            p.n,
            "int",
            source="items.csv: pairs in both LLaDA cells and languages",
            files=files_llada,
            status=EXPL,
        )


def register_arms(reg: Registry) -> None:
    note = "arms ran on another VM than the k2-b16 reference (token identity across VMs not measured); Zipf tau 1.5; IFEval exclusion for word breaks"
    for arm, setting in ARMS.items():
        for scope in ("pooled", "mgsm", "ifeval"):
            for lang in LANGS:
                w = {
                    "a": setting,
                    "b": "k2-b16",
                    "outcome": "word_breaks_per_100",
                    "tau": "1.5",
                    "scope": scope,
                    "lang": lang,
                }
                base = f"arm.{arm}.wb.{scope}.{lang}"
                _cell_ci(
                    reg,
                    base,
                    CONTRASTS2,
                    w,
                    ("estimate", "ci95_low", "ci95_high"),
                    "+.2f",
                    est_key=f"{base}.est",
                    note=note,
                )
                reg.cell(f"{base}.a", CONTRASTS2, w, "value_a", ".2f", note=note)
                reg.cell(f"{base}.b", CONTRASTS2, w, "value_b", ".2f", note=note)
        for b, outcome in (
            ("mgsm", "score_pp (exact match)"),
            ("ifeval", "score_pp (prompt-level strict)"),
        ):
            for lang in LANGS:
                w = {"a": setting, "b": "k2-b16", "outcome": outcome, "scope": b, "lang": lang}
                base = f"arm.{arm}.score.{b}.{lang}"
                _cell_ci(
                    reg,
                    base,
                    CONTRASTS2,
                    w,
                    ("estimate", "ci95_low", "ci95_high"),
                    "+.1f",
                    est_key=f"{base}.est",
                    note=note,
                )
    for scope in ("pooled", "mgsm", "ifeval"):
        for lang in LANGS:
            w = {
                "a": "k2-gopw-b16",
                "b": "k2-grp-b16",
                "outcome": "word_breaks_per_100",
                "tau": "1.5",
                "scope": scope,
                "lang": lang,
            }
            base = f"armrp.opw.wb.{scope}.{lang}"
            _cell_ci(
                reg,
                base,
                CONTRASTS2,
                w,
                ("estimate", "ci95_low", "ci95_high"),
                "+.2f",
                est_key=f"{base}.est",
                note="one-per-word minus random-paced",
            )
            reg.cell(f"{base}.a", CONTRASTS2, w, "value_a", ".2f")
            reg.cell(f"{base}.b", CONTRASTS2, w, "value_b", ".2f")
        w = {
            "a": "k2-gopw-b16",
            "b": "k2-b16",
            "outcome": "word_breaks_per_100",
            "tau": "1.5",
            "scope": scope,
            "lang": "es",
        }
        reg.cell(
            f"arm.pairs.{scope}",
            CONTRASTS2,
            w,
            "n_items",
            "int",
            note="pooled = MGSM + IFEval after the exclusion",
        )


def register_pvt(reg: Registry) -> None:
    note = "PARD (checkpoint 3, Franco's VM) minus threshold tau 0.9 (checkpoint 1, Ciro's VM); IFEval PARD cell from cp3-dllm-ifeval"
    for scope, csv_scope in (("mi", "pooled"), ("mgsm", "mgsm"), ("ifeval", "ifeval")):
        for lang in LANGS:
            w = {"outcome": "word_breaks_per_100", "tau": "1.5", "scope": csv_scope, "lang": lang}
            base = f"pvt.wb.{scope}.{lang}"
            _cell_ci(
                reg,
                base,
                PVT,
                w,
                ("estimate", "ci95_low", "ci95_high"),
                "+.2f",
                est_key=f"{base}.est",
                pending=H2,
                note=note,
            )
            reg.cell(f"{base}.a", PVT, w, "value_a", ".2f", pending=H2, note=note)
            reg.cell(f"{base}.b", PVT, w, "value_b", ".2f", pending=H2, note=note)
    for b in ("mgsm", "ifeval"):
        for lang in LANGS:
            w = {"outcome": "score_pp", "scope": b, "lang": lang}
            base = f"pvt.score.{b}.{lang}"
            _cell_ci(
                reg,
                base,
                PVT,
                w,
                ("estimate", "ci95_low", "ci95_high"),
                "+.1f",
                est_key=f"{base}.est",
                pending=H2,
                note=note,
            )


def register_c3(reg: Registry, idx: Mapping, files: list[str]) -> None:
    cells = {d: DECODERS[d] for d in ("k1", "thr", "l2r", "pard")}
    p = collect(idx, cells, ("mgsm",), {"q": f_score})
    # cross-check the cell means against the published square
    for d in cells:
        for lang in LANGS:
            _crosscheck(
                reg,
                100.0 * p.v[f"{d}.{lang}.q"].mean(),
                SQUARE,
                {"benchmark": "mgsm", "lang": lang, "role": "tau" if d == "thr" else d},
                "score",
                tol=1e-9,
                what=f"square {d}",
            )
    res = bootstrap(square_stats(p), p.n)
    src = "C3 (exploratory): items.csv MGSM quality_primary (official score), pairs in all four cells (k1-b16, tau0.9-b16, ptau1.0-b16, ptau0.9-b16) and both languages; paired bootstrap over pairs, 10,000 resamples, seed 0"
    note = "k1 and threshold ran on Ciro's VM (checkpoint 1), L2R and PARD on Franco's VM (checkpoints 3-4)"
    for name in list(SQUARE_STEPS) + list(SQUARE_EFFECTS):
        fmt = "+.2f" if name in SQUARE_EFFECTS else "+.1f"
        for k in ("es", "en", "diff"):
            _computed_ci(
                reg,
                f"sq.{name}.{k}",
                res[f"{name}.{k}"],
                fmt,
                source=src,
                files=files,
                status=EXPL,
                pending=H2,
                note=note,
            )
    reg.computed("sq.pairs", p.n, "int", source=src, files=files, status=EXPL, pending=H2)


def register_checkpoint4(reg: Registry) -> None:
    note = "L2R vs PARD, same weights; PARD IFEval cell from cp3-dllm-ifeval; paired bootstrap over pairs, 10,000 resamples, seed 0"
    for scope, csv_scope in (
        ("mgsm", "mgsm"),
        ("flores", "flores"),
        ("ifeval", "ifeval"),
        ("mi", "mgsm+ifeval"),
    ):
        for q in ("Q1", "Q2"):
            w = {"scope": csv_scope, "question": q}
            base = f"{q.lower()}.{scope}"
            _cell_ci(
                reg,
                base,
                Q4,
                w,
                ("estimate", "ci95_low", "ci95_high"),
                _q_fmt(scope),
                est_key=f"{base}.est",
                note=note,
            )
            reg.cell(f"{base}.pairs", Q4, w, "n_items", "int")
        w = {"scope": csv_scope}
        for col, short in (("g_pard", "gpard"), ("g_l2r", "gl2r"), ("interaction", "i")):
            _cell_ci(
                reg,
                f"decomp.{scope}.{short}",
                DECOMP,
                w,
                (col, f"{col}_ci95_low", f"{col}_ci95_high"),
                _q_fmt(scope),
                note="G(X) = (en - es)_X - (en - es)_Qwen; I = Q2; pairs in all six cells",
            )
    reg.cell(
        "q.threshold.pp",
        Q4,
        {"scope": "mgsm", "question": "Q1"},
        "relevance_threshold",
        ".0f",
        note="relevance threshold, accuracy (pp)",
    )
    reg.cell(
        "q.threshold.chrf",
        Q4,
        {"scope": "flores", "question": "Q1"},
        "relevance_threshold",
        ".0f",
        note="relevance threshold, chrF++",
    )
    reg.cell(
        "q.delta.pp",
        Q4,
        {"scope": "mgsm", "question": "Q1"},
        "delta",
        ".0f",
        note="equivalence delta, accuracy (pp)",
    )
    reg.cell(
        "q.delta.chrf",
        Q4,
        {"scope": "flores", "question": "Q1"},
        "delta",
        ".0f",
        note="equivalence delta, chrF++",
    )
    reg.cell(
        "q.delta.wb",
        NEGCTRL,
        {"scope": "mgsm", "question": "replicate - cp3, es", "metric": "word_breaks"},
        "delta",
        ".2f",
        note="equivalence delta, word breaks per 100 words",
    )
    # Replicate identity: PARD MGSM rerun in checkpoint 4 vs checkpoint 3.
    d = json.loads(reg.path(REPLICATE).read_text(encoding="utf-8"))
    nulls = (
        sum(1 for v in d["first_diff_token"].values() if v is None)
        if isinstance(d.get("first_diff_token"), dict)
        else d["n_identical"]
    )
    if nulls != d["n_identical"]:
        raise RegistryError(
            f"{REPLICATE}: n_identical {d['n_identical']} but {nulls} items without a first difference"
        )
    src = f"{REPLICATE} (batch_agreement.py --replicate: token ids of cp3 vs cp4 PARD MGSM runs, both languages)"
    reg.computed(
        "q.replicate.identical",
        d["n_identical"],
        "int",
        source=src + " n_identical",
        files=[REPLICATE],
    )
    reg.computed("q.replicate.n", d["n_items"], "int", source=src + " n_items", files=[REPLICATE])
    reg.computed(
        "q.replicate.share",
        100.0 * d["share_identical"],
        ".1f",
        source=src + " share_identical * 100",
        files=[REPLICATE],
    )
    for lang in LANGS:
        reg.cell(
            f"q.replicate.score.{lang}",
            NEGCTRL,
            {"scope": "mgsm", "question": f"replicate - cp3, {lang}", "metric": "accuracy_pp"},
            "estimate",
            "+.1f",
        )


def register_flores(reg: Registry) -> None:
    note = "Spanish FLORES+ outputs that open with a preamble the official score takes as the translation (vault 2026-11-21-checkpoint4-analysis, section 9.1)"
    for cell in ("l2r", "pard", "k1", "tau", "qwen"):
        key = "thr" if cell == "tau" else cell
        for lang in LANGS:
            reg.cell(
                f"flores.pre.share.{key}.{lang}",
                FL_PRE,
                {"cell": cell, "lang": lang},
                "share",
                ".1f",
                scale=100.0,
                note=note,
            )
    reg.cell("flores.pre.n.l2r.es", FL_PRE, {"cell": "l2r", "lang": "es"}, "n_preamble", "int")
    for subset, short in (("all pairs", "all"), ("no preamble in any cell", "nopre")):
        for g, gk in (("G(L2R)", "l2r"), ("G(PARD)", "pard")):
            w = {"subset": subset, "contrast": g}
            _cell_ci(
                reg,
                f"flores.gap.{gk}.{short}",
                FL_CON,
                w,
                ("estimate", "ci95_low", "ci95_high"),
                "+.2f",
                est_key=f"flores.gap.{gk}.{short}.est",
                note="extra Spanish deficit vs Qwen in chrF++: (en - es)_X - (en - es)_Qwen",
            )
        reg.cell(
            f"flores.gap.pairs.{short}",
            FL_CON,
            {"subset": subset, "contrast": "G(L2R)"},
            "n_pairs",
            "int",
        )


def register_convdata(reg: Registry) -> None:
    rows = reg.csv(LANGDATA)
    n = sum(int(r["n"]) for r in rows if r["field"] == "input")
    es = sum(int(r["es"]) for r in rows)
    src = f"{LANGDATA}: sampled records of the Fast-dLLM v2 adaptation data (8 files x 200 records); n = sum of n over the input rows, es = records detected as Spanish in any field"
    reg.computed("convdata.n", n, "int", source=src, files=[LANGDATA])
    reg.computed("convdata.es", es, "int", source=src, files=[LANGDATA])


def register_limitations(reg: Registry) -> None:
    for lang in LANGS:
        rel = f"{CP0T}/check-d-{lang}.json"
        d = json.loads(reg.path(rel).read_text(encoding="utf-8"))
        nulls = sum(1 for v in d["first_diff_token"].values() if v is None)
        if nulls != d["n_identical"]:
            raise RegistryError(
                f"{rel}: n_identical {d['n_identical']} but {nulls} items without a first difference"
            )
        src = f"{rel} (check d: token ids of batch 1 vs batch 16, Fast-dLLM v2 threshold tau 0.9, MGSM speed pilot, items both sides hold)"
        reg.computed(
            f"batchid.{lang}.share",
            100.0 * d["share_identical"],
            ".1f",
            source=src + " share_identical * 100",
            files=[rel],
        )
        reg.computed(
            f"batchid.{lang}.identical",
            d["n_identical"],
            "int",
            source=src + " n_identical",
            files=[rel],
        )
        reg.computed(f"batchid.{lang}.n", d["n_items"], "int", source=src + " n_items", files=[rel])
        for batch in ("1", "8", "16"):
            w = {"lang": lang, "batch": batch}
            reg.cell(
                f"clock.{lang}.b{batch}",
                T40,
                w,
                "speedup_ar_over_dllm",
                ".2f",
                note="t_AR / t_dLLM (above 1 = dLLM faster), MGSM speed pilot, NVIDIA L4",
            )
            reg.cell(f"clock.{lang}.b{batch}.n", T40, w, "n_items", "int")


# --------------------------------------------------------------------------- entry point


def register(reg: Registry) -> None:
    rows = load_items(reg.root, EXP1)
    idx = index_cells(rows)
    excl = ifeval_language_exclusion(idx)
    files = items_files(EXP1)
    register_fertility(reg)
    register_table37(reg)
    register_rates(reg, idx, excl, files)
    register_c1(reg, idx, files)
    register_c2(reg, idx, excl, files)
    register_rel_scores(reg)
    register_t37_family(reg, idx, excl, files)
    register_trunc(reg, idx, excl, files)
    register_checked(reg, idx, excl, files)
    register_llada(reg, items_files(EXP_LLADA))
    register_arms(reg)
    register_pvt(reg)
    register_c3(reg, idx, files)
    register_checkpoint4(reg)
    register_flores(reg)
    register_convdata(reg)
    register_limitations(reg)
