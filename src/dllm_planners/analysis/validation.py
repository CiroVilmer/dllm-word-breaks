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
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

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
    """Precision of the flagged stratum from its human labels (not-judged labels dropped)."""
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
