"""Statistics of the broken-word validation gate (specs/comparison_experiment/decisions/
02-metrics.md §5: precision >= 0.80 with its Wilson lower bound, stratified recall >= 0.80, Cohen's
kappa >= 0.60 on a double-labelled subset). Pure functions, stdlib only.

Human labels are those of the annotation sheet (`analysis/aggregate.LABELS`). For the gate they
are made binary by `binary_label` [hypothesis: our choice, not reviewed]: `broken` and
`duplicated` are positive (the word is broken), `ok` and `foreign` negative, and
`name_or_number` and `unclear` are not judged (None), so they leave every count."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

POSITIVE = frozenset({"broken", "duplicated"})
NEGATIVE = frozenset({"ok", "foreign"})
NOT_JUDGED = frozenset({"name_or_number", "unclear"})
Z_95 = 1.959963984540054


def binary_label(label: str | None) -> bool | None:
    """True for a broken word, False for a correct one, None when not judged or empty."""
    label = (label or "").strip()
    if label in POSITIVE:
        return True
    if label in NEGATIVE:
        return False
    if label in NOT_JUDGED or not label:
        return None
    raise ValueError(f"unknown label {label!r}")


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion k / n (two-sided; z = 1.96 for 95%):
    (p + z²/2n ± z·sqrt(p(1-p)/n + z²/4n²)) / (1 + z²/n). Wilson (1927), JASA 22:209-212."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n and n > 0, got k={k}, n={n}")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Precision:
    k: int  # flagged words a human called broken
    n: int  # flagged words judged
    estimate: float
    lo: float
    hi: float


def precision(labels: Sequence[str | None], z: float = Z_95) -> Precision:
    """Unweighted precision k / n of a flat list of labels (not-judged labels dropped). Only right
    for an equal-probability sample (one sampling cell); for an exported sheet, which spreads
    each stratum evenly over conditions, use `gate_estimates(cells_from_sheet(...))`."""
    judged = [b for b in map(binary_label, labels) if b is not None]
    k, n = sum(judged), len(judged)
    lo, hi = wilson_interval(k, n, z)
    return Precision(k, n, k / n, lo, hi)


@dataclass(frozen=True)
class Stratum:
    pool_size: int  # N_h: words of the stratum in the pool (annotation_pools: pool_size)
    n_judged: int  # n_h: sampled words with a judged label
    n_broken: int  # b_h: of them, called broken by the human
    flagged: bool  # whether the metric flags this stratum's words


def stratified_recall(strata: Sequence[Stratum]) -> float | None:
    """Recall of a stratified sample: each stratum's broken words are estimated as
    N_h · b_h / n_h, and recall = Σ_flagged / Σ_all. Strata: the `flagged` and `random` pools of
    the sheet, one per condition (annotation_pools.csv). The scope is the population those two
    pools cover (for broken_words@2: scored multi-token words); a v2 `flagged_other` stratum
    must NOT be passed here (it counts toward precision only). A stratum with no judged word is an
    error when its pool is not empty (its share cannot be estimated). None when no stratum has
    an estimated broken word."""
    found = total = 0.0
    for s in strata:
        if s.n_judged == 0:
            if s.pool_size:
                raise ValueError(f"stratum with pool {s.pool_size} has no judged word")
            continue
        est = s.pool_size * s.n_broken / s.n_judged
        total += est
        if s.flagged:
            found += est
    return found / total if total else None


def cohen_kappa(a: Sequence[Hashable | None], b: Sequence[Hashable | None]) -> float | None:
    """Cohen's kappa of two raters over the same items, (p_o - p_e) / (1 - p_e) (Cohen 1960).
    Items where either label is None are dropped. None when no item is left or p_e == 1."""
    if len(a) != len(b):
        raise ValueError("the two raters must label the same items")
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
    if not pairs:
        return None
    n = len(pairs)
    p_o = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    p_e = sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)
    return None if p_e == 1 else (p_o - p_e) / (1 - p_e)


def binary_kappa(a: Sequence[str | None], b: Sequence[str | None]) -> float | None:
    """Kappa on the binary broken / not-broken labels (`binary_label`)."""
    return cohen_kappa([binary_label(x) for x in a], [binary_label(y) for y in b])


# --- From an exported sheet to population estimates ------------------------------------------
#
# The sheet does not sample words with equal probability: `aggregate._round_robin` spreads each
# stratum evenly over conditions (model, setting, seed), so small pools are oversampled. Plain
# k / n over the sheet therefore does not estimate the population. The estimators below weight
# each sampling cell h = (stratum, condition) by its pool size N_h (annotation_pools*.csv):
#
# - precision over the flagged population (every stratum whose name starts with "flagged": v1
#   `flagged`; v2 `flagged` + `flagged_other`): P = sum_h N_h p_h / sum_h N_h, p_h = b_h / n_h;
# - recall over the population of `flagged` + `random` (v2: scored multi-token words; v2's
#   `flagged_other` is left out, see analysis/broken_words_v2.py):
#   R = sum_flagged N_h p_h / (sum_flagged N_h p_h + sum_random N_h p_h).
#
# Intervals [hypothesis: our choice; the methods are cited from memory, not re-read in this
# session]:
# - precision: Wilson interval at the Kish effective sample size, n_eff = P(1-P) / Var(P), with
#   the stratified variance Var(P) = sum_h W_h^2 (1 - n_h/N_h) p_h (1-p_h) / n_h, W_h = N_h / N
#   (Cochran 1977, Sampling Techniques, ch. 5; Kish 1965, Survey Sampling; the effective-n idea
#   for intervals of survey proportions is the one of Korn & Graubard 1998, Survey Methodology
#   24). It is an approximation, not exact for a weighted proportion; when Var(P) = 0 (every
#   p_h is 0 or 1) n_eff is the number of judged words;
# - recall (a ratio of weighted sums): stratified bootstrap, the judged words resampled with
#   replacement inside each cell, `n_resamples` replicates, `random.Random(seed)`, percentile
#   interval; precision gets the same bootstrap interval too, for comparison.
# Cells without a judged word (no sheet row, or every label `unclear` / `name_or_number`) but
# with a non-empty pool borrow the pooled rate of their stratum (sum b / sum n over its judged
# cells) and are listed in `borrowed`; when a whole stratum has a pool but no judged word, the
# statistics that need it are unestimable (None) and the stratum is named in `unestimable`.
# Cells with an empty pool weigh nothing.


@dataclass
class Cell:
    stratum: str
    condition: tuple[str, ...]  # (model, setting, seed) as strings
    pool_size: int
    labels: list[bool]  # judged binary labels of the cell's sheet rows (None labels dropped)

    @property
    def n(self) -> int:
        return len(self.labels)

    @property
    def b(self) -> int:
        return sum(self.labels)


def wilson_interval_real(p: float, n: float, z: float = Z_95) -> tuple[float, float]:
    """Wilson interval for a proportion p observed on a (possibly fractional) sample size n."""
    if n <= 0:
        raise ValueError(f"need n > 0, got {n}")
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(max(p * (1 - p), 0.0) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _rates(cells: Sequence[Cell]) -> tuple[dict[int, float], list[int], list[str]]:
    """Per-cell rate p_h (cell index -> rate), the indices that borrowed their stratum's pooled
    rate, and the strata with a pool but no judged word at all."""
    by_stratum: dict[str, list[int]] = {}
    for i, c in enumerate(cells):
        by_stratum.setdefault(c.stratum, []).append(i)
    rates: dict[int, float] = {}
    borrowed: list[int] = []
    unestimable: list[str] = []
    for stratum, idx in by_stratum.items():
        judged_n = sum(cells[i].n for i in idx)
        pooled = sum(cells[i].b for i in idx) / judged_n if judged_n else None
        for i in idx:
            if cells[i].pool_size == 0:
                continue
            if cells[i].n:
                rates[i] = cells[i].b / cells[i].n
            elif pooled is not None:
                rates[i] = pooled
                borrowed.append(i)
            elif stratum not in unestimable:
                unestimable.append(stratum)
    return rates, borrowed, unestimable


def _flagged_idx(cells: Sequence[Cell], rates: Mapping[int, float]) -> list[int]:
    return [i for i, c in enumerate(cells) if c.stratum.startswith("flagged") and i in rates]


def _precision(cells: Sequence[Cell], rates: Mapping[int, float]) -> float | None:
    idx = _flagged_idx(cells, rates)
    total = sum(cells[i].pool_size for i in idx)
    return sum(cells[i].pool_size * rates[i] for i in idx) / total if total else None


def _recall(cells: Sequence[Cell], rates: Mapping[int, float]) -> float | None:
    def weighted(stratum: str) -> float:
        return sum(
            c.pool_size * rates[i]
            for i, c in enumerate(cells)
            if c.stratum == stratum and i in rates
        )

    found, missed = weighted("flagged"), weighted("random")
    return found / (found + missed) if found + missed else None


@dataclass
class GateEstimate:
    precision: float | None
    precision_lo: float | None  # Wilson at the effective sample size
    precision_hi: float | None
    precision_n_eff: float | None
    precision_boot: tuple[float | None, float | None]
    recall: float | None
    recall_boot: tuple[float | None, float | None]
    n_judged: int
    borrowed: list[tuple[str, tuple[str, ...]]]  # cells that took their stratum's pooled rate
    unestimable: list[str]  # strata with a pool and no judged word


def gate_estimates(
    cells: Sequence[Cell], *, n_resamples: int = 2000, seed: int = 0, z: float = Z_95
) -> GateEstimate:
    """Population precision and recall of a stratified sheet (see the comment above)."""
    import random

    rates, borrowed, unestimable = _rates(cells)
    flagged_strata = {c.stratum for c in cells if c.stratum.startswith("flagged")}
    prec_ok = not (set(unestimable) & flagged_strata)
    rec_ok = not (set(unestimable) & {"flagged", "random"})
    precision = _precision(cells, rates) if prec_ok else None
    recall = _recall(cells, rates) if rec_ok else None
    lo = hi = n_eff = None
    if precision is not None:
        idx = _flagged_idx(cells, rates)
        total = sum(cells[i].pool_size for i in idx)
        var = 0.0
        for i in idx:
            c = cells[i]
            if not c.n:
                continue  # a borrowed rate adds no variance term of its own (approximation)
            w = c.pool_size / total
            fpc = max(0.0, 1 - c.n / c.pool_size)
            var += w * w * fpc * rates[i] * (1 - rates[i]) / c.n
        judged = sum(cells[i].n for i in idx)
        n_eff = precision * (1 - precision) / var if var > 0 else float(judged)
        lo, hi = wilson_interval_real(precision, n_eff, z)
    rng = random.Random(seed)
    boots_p: list[float] = []
    boots_r: list[float] = []
    for _ in range(n_resamples):
        resampled = [
            Cell(c.stratum, c.condition, c.pool_size, rng.choices(c.labels, k=c.n) if c.n else [])
            for c in cells
        ]
        r_rates, _, _ = _rates(resampled)
        p = _precision(resampled, r_rates) if prec_ok else None
        r = _recall(resampled, r_rates) if rec_ok else None
        if p is not None:
            boots_p.append(p)
        if r is not None:
            boots_r.append(r)
    return GateEstimate(
        precision,
        lo,
        hi,
        n_eff,
        _percentile(boots_p),
        recall,
        _percentile(boots_r),
        sum(c.n for c in cells),
        [(cells[i].stratum, cells[i].condition) for i in borrowed],
        unestimable,
    )


def _percentile(values: Sequence[float]) -> tuple[float | None, float | None]:
    from dllm_planners.analysis.aggregate import _quantile

    if not values:
        return None, None
    return _quantile(values, 0.025), _quantile(values, 0.975)


def cells_from_sheet(sheet_csv: Path, key_csv: Path, pools_csv: Path) -> list[Cell]:
    """Sampling cells of an exported sheet (v1 annotation.csv or v2 annotation_v2_<lang>.csv)
    once its `label` column is filled: the key joins each sheet row to its stratum and condition,
    the pools file gives every cell's pool size (cells without a sheet row included)."""
    import csv

    def read(path: Path) -> list[dict[str, str]]:
        with open(path, encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    labels = {r["key"]: r.get("label") for r in read(sheet_csv)}
    cells: dict[tuple[str, tuple[str, ...]], Cell] = {}
    for r in read(pools_csv):
        cond = (r["model"], r["setting"], r["seed"])
        cells[(r["stratum"], cond)] = Cell(r["stratum"], cond, int(r["pool_size"]), [])
    for r in read(key_csv):
        cond = (r["model"], r["setting"], r["seed"])
        cell = cells.get((r["stratum"], cond))
        if cell is None:
            raise ValueError(f"key row {r['key']} has no pool row ({r['stratum']}, {cond})")
        if r["key"] not in labels:
            raise ValueError(f"key row {r['key']} is not in the sheet")
        judged = binary_label(labels[r["key"]])
        if judged is not None:
            cell.labels.append(judged)
    return list(cells.values())
