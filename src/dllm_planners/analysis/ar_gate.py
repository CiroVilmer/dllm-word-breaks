"""AR generate gate: is batch B (or engine X) token-equivalent to batch 1 (or the loop)?

Pure functions over stored outputs (`result.json` `output_ids`); no model, no GPU. Used by
`scripts/ar_gate.py compare`. Research note and the decided rule (Ciro, 2026-11-02):
vault/10-research/investigations/2026-11-02-ar-generate-quality-path.md, decision 8.

Acceptance rule for using batch B > 1 in production (arm G3 against G2):
- d_AB = fraction of items whose outputs differ (not token-identical) between run A (batch 1)
  and run B (batch B), pooled over the items given; d_rep = the same fraction between two runs of
  the same batch-1 cell (arm G2: the run-to-run floor; 0 when no repeat is given).
- Accept iff the one-sided Clopper-Pearson upper bound of d_AB at level `alpha` is <=
  d_rep + `margin`. `margin` is an explicit parameter fixed by a human before the gate runs.
- Guard: among discordant items with a 0/1 score in both runs, the exact two-sided McNemar test
  on wins (B right, A wrong) vs losses (A right, B wrong) must not reject at `alpha`
  (no direction). Score changes are reported as descriptive only.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

LANG_PATTERN = re.compile(r"-(es|en)-")


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq
        for i in range(k + 1)
    ]
    top = max(terms)
    return min(1.0, math.exp(top) * sum(math.exp(t - top) for t in terms))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) Clopper-Pearson upper bound of a proportion k / n: the p with
    P(X <= k | p) = alpha (1.0 when k == n). Bisection, 1e-12."""
    if n <= 0:
        raise ValueError("n must be >= 1")
    if not 0 <= k <= n:
        raise ValueError(f"k must be in [0, {n}], got {k}")
    if k == n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return hi


def mcnemar_exact(wins: int, losses: int) -> float:
    """Exact two-sided McNemar p-value: 2 P(X <= min(w, l)), X ~ Bin(w + l, 1/2), capped at 1.
    1.0 when there are no discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(wins, losses), n, 0.5))


def first_divergence(a: Sequence[int], b: Sequence[int]) -> int | None:
    """Index of the first differing token (a length difference counts at the shorter length);
    None when identical."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


@dataclass(frozen=True)
class Discordance:
    n: int
    identical: int
    discordant: int
    rate: float
    first_divergence: list[int]  # one index per discordant item, sorted
    discordant_items: list[str]

    def quantiles(self) -> dict[str, float] | None:
        xs = self.first_divergence
        if not xs:
            return None

        def q(p: float) -> float:
            pos = (len(xs) - 1) * p
            lo = math.floor(pos)
            hi = min(lo + 1, len(xs) - 1)
            return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)

        return {"min": xs[0], "p25": q(0.25), "p50": q(0.5), "p75": q(0.75), "max": xs[-1]}


def discordance(a: Mapping[str, Sequence[int]], b: Mapping[str, Sequence[int]]) -> Discordance:
    """Token-level discordance over the items both runs hold."""
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("the two runs share no item")
    firsts, bad = [], []
    for item in common:
        j = first_divergence(a[item], b[item])
        if j is not None:
            firsts.append(j)
            bad.append(item)
    n = len(common)
    return Discordance(n, n - len(bad), len(bad), len(bad) / n, sorted(firsts), bad)


@dataclass(frozen=True)
class McNemar:
    n_scored: int  # items with a 0/1 score in both runs
    wins: int  # B right, A wrong
    losses: int  # A right, B wrong
    p_value: float
    score_a: float | None  # mean over the scored items (descriptive)
    score_b: float | None


def mcnemar(correct_a: Mapping[str, int], correct_b: Mapping[str, int]) -> McNemar:
    common = sorted(set(correct_a) & set(correct_b))
    wins = sum(1 for i in common if correct_b[i] and not correct_a[i])
    losses = sum(1 for i in common if correct_a[i] and not correct_b[i])
    n = len(common)
    mean = (lambda c: sum(c[i] for i in common) / n) if n else (lambda _c: None)
    return McNemar(n, wins, losses, mcnemar_exact(wins, losses), mean(correct_a), mean(correct_b))


@dataclass(frozen=True)
class Decision:
    margin: float
    alpha: float
    d_ab: float
    d_ab_upper: float
    d_rep: float
    threshold: float  # d_rep + margin
    discordance_ok: bool
    mcnemar_p: float | None
    mcnemar_ok: bool | None  # None: no scores given
    accept: bool


def decide(
    ab: Discordance,
    rep: Discordance | None,
    *,
    margin: float,
    alpha: float = 0.05,
    scores: McNemar | None = None,
) -> Decision:
    if not 0 <= margin < 1:
        raise ValueError(f"margin must be in [0, 1), got {margin}")
    upper = clopper_pearson_upper(ab.discordant, ab.n, alpha)
    d_rep = rep.rate if rep is not None else 0.0
    ok = upper <= d_rep + margin
    mc_ok = None if scores is None else scores.p_value >= alpha
    return Decision(
        margin=margin,
        alpha=alpha,
        d_ab=ab.rate,
        d_ab_upper=upper,
        d_rep=d_rep,
        threshold=d_rep + margin,
        discordance_ok=ok,
        mcnemar_p=None if scores is None else scores.p_value,
        mcnemar_ok=mc_ok,
        accept=ok and mc_ok is not False,
    )


def by_language(items: Iterable[str], lang_of: Mapping[str, str] | None = None) -> dict[str, list]:
    """Item ids grouped by language: `lang_of` (dataset items) when given, else the `-es-` /
    `-en-` part of the id, else "all"."""
    groups: dict[str, list] = {}
    for item in items:
        if lang_of is not None and item in lang_of:
            lang = lang_of[item]
        else:
            m = LANG_PATTERN.search(item)
            lang = m.group(1) if m else "all"
        groups.setdefault(lang, []).append(item)
    return groups


def as_dict(obj) -> dict:
    return asdict(obj)
