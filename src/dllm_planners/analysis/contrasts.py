"""Contrasts of the comparison experiment (issue #14) on aligned per-item rows: paired bootstrap
over items, decision labels, Holm correction and the smallest detectable effect.

Decided in `specs/comparison_experiment/decisions/02-metrics.md` §3: paired bootstrap over items,
10,000 resamples, 95% CI; corpus-level metrics (chrF++, IFEval instruction-level) recomputed on
every resample; one primary outcome per question, Holm over model x benchmark; "no" when the 90%
CI lies inside +-delta; "reverse" when the CI excludes 0 on the other side; margins delta of
5 pp accuracy, 2 chrF++, 1 broken word per 100 words, 10% on ratios. Everything else here is the
agent's choice [hypothesis: not reviewed by a human], argued in
`vault/10-research/investigations/2026-11-02-contrast-statistics.md`:

- Rows: one per (item, cell[, seed]) with additive per-item statistics `stats` (or a scalar
  `value`). A cell is any hashable label, e.g. ("fast-dllm-v2-7b", "es"). The item id is the
  RESAMPLING UNIT: for an es-en interaction use the id of the parallel pair (same id in es and
  en), so the es and en of one pair are always drawn together.
- Engine: per cell an (n_items x d) matrix aligned to the sorted common ids; each resample is a
  count vector w drawn once and shared by every cell (paired); the cell's metric is computed on
  `w @ stats` (so corpus metrics are recomputed on every resample) and the contrast is
  sum(weight_c * metric_c). Indices: `np.random.default_rng(seed).choice(n, size=(B, n))`, the
  draw of sacrebleu's paired bootstrap (`significance._paired_bs_test`), generated in chunks
  (same stream). Default seed 0 (`prompt-final.md` "Decision and statistics"); pass
  `seed=12345` (sacrebleu's `SACREBLEU_SEED`) to reproduce sacrebleu's draw.
- Strata (paired only): `strata` maps an item id to a stratum (the benchmark in table 37), and
  items are then resampled WITHIN each stratum (every resample keeps each stratum's draw
  count), with the es and en versions of an item drawn together; the metric is still computed
  once on the pooled sums (a pooled ratio is the sum of broken over the sum of words across
  strata). One generator per stratum, `default_rng([seed, 2, stratum_index])` over the sorted
  stratum labels, so the draws do not depend on the chunk size. `draw_sizes` sets a stratum's
  draws per resample (default its size): drawing the full-analysis n from a pilot gives the SE
  at the full n for `sde_from_se`. `strata=None` is the unstratified stream above, unchanged.
- Missing items (paired): the contrast uses the ids present in EVERY cell of the contrast; the
  ids left out of each cell are returned in `dropped`; `strict=True` raises instead.
- Seeds: `seeds="mean"` (default) averages a cell's per-seed stats per item before resampling
  (Miller 2411.00640 §3.1); with chrF++ that pools both seeds' sentence statistics into ONE
  corpus chrF++ (not the mean of per-seed corpus scores). `seeds="resample"` also redraws seeds
  with replacement inside every drawn item (two-stage; no source read). The seed draw is made
  once per drawn item and shared by every multi-seed cell of the contrast (they must carry the
  same seed labels), so Dream's same-seed-per-item design across cells is kept.
- Ratios (forward passes, time): `log_mean()`, the mean per item of log(x); a difference of two
  cells is the mean per-item log ratio (log of the ratio of geometric means). The margin is
  +-log(1.1): a ratio within [1/1.1, 1.1].
- CI: percentile, numpy linear interpolation. p-value: two-sided percentile inversion,
  p = min(1, 2 * min(1 + #{t* <= 0}, 1 + #{t* >= 0}) / (B + 1)), over the defined replicates.
  It is NOT sacrebleu's p-value (that one tests a centred |difference|).
- Inputs: every stat must be finite (a NaN or inf raises). A contrast whose cells have zero
  weight (the Q3a.5 builder when both languages choose the same planner) is exactly 0.
- Labels: "no" = 90% CI strictly inside (-delta, +delta) (open interval); "yes" = 95% CI
  entirely on the predicted side of 0; "reverse" = 95% CI entirely on the other side;
  "inconclusive" otherwise. Default precedence "no-first" (the order of `prompt-final.md`
  "Decision and statistics" and preregistration §2.2, decided by Ciro 2026-11-08): when the
  effect is significant AND inside the margin the label is "no" and
  `Decision.effect_below_delta` is True (the "No (effect below delta)" variant).
  `precedence="effect-first"` is the older order, "yes"/"reverse" win over "no" (Lakens 2017's
  "different and equivalent"). The Holm label requires the Holm-adjusted p < alpha
  for "yes"/"reverse"; Holm does not adjust the equivalence ("no") call. Below `MIN_ITEMS`
  resampled items a contrast is "inconclusive" (reason "too few items"): with tiny n the
  percentile bootstrap gives near-zero-width CIs.
- Question builders (`QUESTIONS[qid].build(**named_cells)`) fix the weight order of each
  question family as `01` words it, so the sign of every contrast is executable, not prose.

numpy is needed at runtime (it is a dev dependency and comes in with the scoring group; it is not
in `[project] dependencies`); it is imported inside the functions, so importing this module
does not need it. sacrebleu is imported only by `chrf_sentence_stats`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from statistics import NormalDist
from typing import Any, Literal

N_RESAMPLES = 10_000
BOOT_SEED = 0
CI_LEVEL = 0.95
EQUIVALENCE_CI_LEVEL = 0.90
ALPHA = 0.05
POWER = 0.80
MIN_ITEMS = 20
# Largest number of float64 values held per chunk of replicates (keeps memory near 160 MB).
_CHUNK_VALUES = 20_000_000

MARGINS: dict[str, float] = {
    "accuracy": 0.05,  # 5 pp, scores in [0, 1]
    "chrf": 2.0,  # chrF++ points, 0-100 scale
    "broken_per_100": 1.0,  # broken words per 100 words
    "ratio": math.log(1.1),  # 10%, on the log scale
}


class Direction(StrEnum):
    """Side of 0 on which a contrast answers "yes"."""

    NEGATIVE = "negative"
    POSITIVE = "positive"


class Label(StrEnum):
    YES = "yes"
    NO = "no"
    REVERSE = "reverse"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class ItemRow:
    """One item of one cell (and one seed). `stats` are additive per-item statistics in the
    metric's layout (`Metric.n_stats`)."""

    item: str
    cell: Hashable
    stats: tuple[float, ...]
    seed: int | None = None


Aggregate = Callable[[Any, Any], Any]  # (sums [B, d], n_units [B]) -> values [B]


@dataclass(frozen=True)
class Metric:
    """How a cell's summed statistics become its score. `kind` is the key of its margin in
    `MARGINS`; `transform` maps a row's stats before seeds are averaged (log for ratios);
    `decomposable` means the cell score is the mean over items of stats[0], so a per-item
    contrast exists (used by the smallest detectable effect)."""

    name: str
    n_stats: int
    kind: str
    aggregate: Aggregate = field(repr=False)
    transform: Callable[[tuple[float, ...]], tuple[float, ...]] | None = field(
        default=None, repr=False
    )
    decomposable: bool = False


def mean_metric(kind: str = "accuracy", scale: float = 1.0, name: str = "mean") -> Metric:
    """Mean over items of a per-item score (stats = (score,)), times `scale`."""

    def agg(sums: Any, n: Any) -> Any:
        return scale * sums[:, 0] / n

    return Metric(name, 1, kind, agg, decomposable=True)


def pooled_ratio(kind: str, scale: float = 1.0, name: str = "pooled_ratio") -> Metric:
    """Ratio of sums, stats = (numerator, denominator), times `scale`: IFEval instruction-level
    accuracy (followed, instructions), broken words per 100 words (broken, words; scale 100).
    A resample whose denominator is 0 is undefined (nan). The kind "broken_per_100" needs
    scale 100 (its margin, 1, is per 100 words): use `broken_words_per_100()`."""
    if kind == "broken_per_100" and scale != 100:
        raise ValueError("kind 'broken_per_100' needs scale=100; use broken_words_per_100()")

    def agg(sums: Any, n: Any) -> Any:
        import numpy as np

        den = sums[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(den > 0, scale * sums[:, 0] / den, np.nan)

    return Metric(name, 2, kind, agg)


def broken_words_per_100() -> Metric:
    """Broken words per 100 words, pooled over items: stats = (broken words, words)."""
    return pooled_ratio("broken_per_100", scale=100.0, name="broken_per_100")


def log_of_mean(kind: str = "relative", name: str = "log_of_mean") -> Metric:
    """log of a cell's mean score (stats = (score,)): a difference of two cells is the log of
    the ratio of their mean scores, a RELATIVE change (e.g. Q3a.1 relative to each language's
    k = 1). `02` defines no margin for it: `decide` needs an explicit delta. A resample whose
    mean is <= 0 is undefined (nan)."""

    def agg(sums: Any, n: Any) -> Any:
        import numpy as np

        mean = sums[:, 0] / n
        safe = np.where(mean > 0, mean, 1.0)
        return np.where(mean > 0, np.log(safe), np.nan)

    return Metric(name, 1, kind, agg)


def _log_stats(stats: tuple[float, ...]) -> tuple[float, ...]:
    (x,) = stats
    if not x > 0:
        raise ValueError(f"log_mean needs a positive value per item, got {x!r}")
    return (math.log(x),)


def log_mean(name: str = "log_mean") -> Metric:
    """Mean over items of log(value): for forward passes or seconds per item. The difference of
    two cells is the mean per-item log ratio; `math.exp` of it is the geometric-mean ratio."""

    def agg(sums: Any, n: Any) -> Any:
        return sums[:, 0] / n

    return Metric(name, 1, "ratio", agg, transform=_log_stats, decomposable=True)


def chrf_f_score(sums: Any, *, char_order: int = 6, word_order: int = 2, beta: int = 2) -> Any:
    """Vectorised `sacrebleu.metrics.chrf.CHRF._compute_f_score` (sacrebleu 2.6.0, default
    `eps_smoothing=False`: precision and recall averaged over the effective orders only) on
    summed statistics [B, 3 * (char_order + word_order)] laid out [hyp, ref, match] per order."""
    import numpy as np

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
        score = np.where(avg_prec + avg_rec > 0, 100 * (1 + factor) * avg_prec * avg_rec / den, 0.0)
    return score


def chrf_metric(char_order: int = 6, word_order: int = 2, beta: int = 2) -> Metric:
    """Corpus chrF++ (sacrebleu `CHRF(word_order=2)`) from per-sentence statistics
    (`chrf_sentence_stats`), recomputed on each resample."""

    def agg(sums: Any, n: Any) -> Any:
        return chrf_f_score(sums, char_order=char_order, word_order=word_order, beta=beta)

    return Metric("chrf", 3 * (char_order + word_order), "chrf", agg)


def chrf_sentence_stats(
    hypotheses: Sequence[str], references: Sequence[str], *, word_order: int = 2
) -> list[tuple[int, ...]]:
    """Per-sentence chrF++ sufficient statistics from sacrebleu (one reference per sentence),
    through `CHRF._extract_corpus_statistics` (private API of the pinned sacrebleu 2.6.0)."""
    from sacrebleu.metrics.chrf import CHRF

    metric = CHRF(word_order=word_order)
    stats = metric._extract_corpus_statistics(list(hypotheses), [list(references)])
    return [tuple(int(v) for v in s) for s in stats]


def ifeval_instruction_stats(followed: Sequence[bool]) -> tuple[int, int]:
    """(instructions followed, instructions) of one IFEval prompt, for `pooled_ratio`: the
    instruction-level accuracy is then pooled over prompts on every resample."""
    return (sum(1 for f in followed if f), len(followed))


# --- weights -----------------------------------------------------------------------------------

Weights = Mapping[Hashable, float]


def difference(a: Hashable, b: Hashable) -> dict[Hashable, float]:
    """Contrast a - b."""
    if a == b:
        raise ValueError("difference of a cell with itself")
    return {a: 1.0, b: -1.0}


def subtract(w1: Weights, w2: Weights) -> dict[Hashable, float]:
    """Contrast w1 - w2 (weights of shared cells add up; zero weights are dropped)."""
    out: dict[Hashable, float] = dict(w1)
    for cell, w in w2.items():
        out[cell] = out.get(cell, 0.0) - w
    return {c: w for c, w in out.items() if w != 0}


def interaction(a1: Hashable, b1: Hashable, a2: Hashable, b2: Hashable) -> dict[Hashable, float]:
    """Difference in differences (a1 - b1) - (a2 - b2): e.g. (dLLM - AR)_es - (dLLM - AR)_en,
    or E3a's (k_es - k1_es) - (k_en - k1_en)."""
    return subtract(difference(a1, b1), difference(a2, b2))


# --- rows --------------------------------------------------------------------------------------


def _row(r: ItemRow | Mapping[str, Any]) -> ItemRow:
    if isinstance(r, ItemRow):
        return r
    if "stats" in r:
        stats = tuple(float(v) for v in r["stats"])
    elif "value" in r:
        stats = (float(r["value"]),)
    else:
        raise ValueError(f"row needs 'stats' or 'value': {dict(r)!r}")
    return ItemRow(str(r["item"]), r["cell"], stats, r.get("seed"))


def _collect(
    rows: Iterable[ItemRow | Mapping[str, Any]], cells: Sequence[Hashable], metric: Metric
) -> dict[Hashable, dict[str, dict[Any, tuple[float, ...]]]]:
    """cell -> item -> seed -> transformed stats, for the cells of the contrast only."""
    wanted = set(cells)
    out: dict[Hashable, dict[str, dict[Any, tuple[float, ...]]]] = {c: {} for c in cells}
    for raw in rows:
        r = _row(raw)
        if r.cell not in wanted:
            continue
        if len(r.stats) != metric.n_stats:
            raise ValueError(
                f"{metric.name} needs {metric.n_stats} stats per row, got {len(r.stats)} "
                f"(item {r.item!r}, cell {r.cell!r})"
            )
        if not all(math.isfinite(v) for v in r.stats):
            raise ValueError(
                f"non-finite stats {r.stats!r} (item {r.item!r}, cell {r.cell!r}, seed {r.seed!r})"
            )
        stats = metric.transform(r.stats) if metric.transform else r.stats
        seeds = out[r.cell].setdefault(r.item, {})
        if r.seed in seeds:
            raise ValueError(f"duplicate row: item {r.item!r}, cell {r.cell!r}, seed {r.seed!r}")
        seeds[r.seed] = stats
    for c, items in out.items():
        if not items:
            raise ValueError(f"no rows for cell {c!r}")
    return out


# --- bootstrap ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class ContrastResult:
    """A contrast sum(weight_c * metric_c) with its paired bootstrap.

    `estimate` is on the full data; `ci_low`/`ci_high` the percentile CI at `ci_level`;
    `eq_low`/`eq_high` the one at `equivalence_ci_level` (the "no" rule); `se` the standard
    deviation of the defined replicates; `p_value` the two-sided percentile p (module doc).
    `n_items[cell]` items used per cell (all equal when paired); `dropped[cell]` ids of that cell
    left out because another cell lacks them (paired only). `unit_contrasts`: the per-item
    contrast (seed-averaged), for decomposable metrics when paired; None otherwise.
    `incomplete_seeds[cell]`: used items whose seed set differs from the cell's most common one
    (e.g. one of Dream's two seeds missing); with seeds='mean' they are averaged over the seeds
    they have, and `strict=True` raises instead.
    `strata_sizes[stratum]`: draws per resample from that stratum (empty without strata);
    `strata_items[stratum]`: items of that stratum in the data. They differ only when
    `draw_sizes` projected the draws to another n: such a result is for `sde_from_se` only and
    `decide` refuses it.
    CIs and p are None when fewer than half of the replicates are defined."""

    metric: str
    kind: str
    weights: tuple[tuple[Hashable, float], ...]
    estimate: float
    cell_values: dict[Hashable, float]
    ci_low: float | None
    ci_high: float | None
    eq_low: float | None
    eq_high: float | None
    se: float | None
    p_value: float | None
    n_items: dict[Hashable, int]
    dropped: dict[Hashable, tuple[str, ...]]
    n_resamples: int
    n_defined: int
    seed: int
    seeds: str
    paired: bool
    ci_level: float
    equivalence_ci_level: float
    incomplete_seeds: dict[Hashable, tuple[str, ...]] = field(default_factory=dict)
    unit_contrasts: tuple[float, ...] | None = field(default=None, repr=False)
    replicates: Any = field(default=None, repr=False)
    strata_sizes: dict[str, int] = field(default_factory=dict)
    strata_items: dict[str, int] = field(default_factory=dict)

    @property
    def n_units(self) -> int:
        """Resampled units (paired: items common to every cell)."""
        return min(self.n_items.values())


def _arrays(
    data: Mapping[str, Mapping[Any, tuple[float, ...]]],
    ids: Sequence[str],
    d: int,
    seeds: str,
    cell: Hashable,
) -> Any:
    """(n, d) seed-averaged stats, or (n, K, d) per-seed stats for seeds='resample'."""
    import numpy as np

    if seeds == "mean":
        out = np.empty((len(ids), d))
        for i, item in enumerate(ids):
            per_seed = data[item]
            out[i] = np.mean([per_seed[s] for s in sorted(per_seed, key=repr)], axis=0)
        return out
    ks = {len(data[item]) for item in ids}
    if len(ks) != 1:
        raise ValueError(f"cell {cell!r}: seeds='resample' needs the same number of seeds per item")
    labels = {tuple(sorted(data[item], key=repr)) for item in ids}
    if len(labels) != 1:
        raise ValueError(f"cell {cell!r}: seeds='resample' needs the same seed labels per item")
    k = ks.pop()
    out = np.empty((len(ids), k, d))
    for i, item in enumerate(ids):
        per_seed = data[item]
        out[i] = [per_seed[s] for s in sorted(per_seed, key=repr)]
    return out


def _seed_labels(data: Mapping[str, Mapping[Any, Any]], ids: Sequence[str]) -> tuple:
    return tuple(sorted(data[ids[0]], key=repr))


def _counts(idx: Any, n: int) -> Any:
    import numpy as np

    c = idx.shape[0]
    flat = (idx + np.arange(c)[:, None] * n).ravel()
    return np.bincount(flat, minlength=c * n).reshape(c, n).astype(np.float64)


def _chunk_sums(arr: Any, idx: Any, seed_idx: Any = None) -> Any:
    """Summed stats [c, d] of one chunk of resamples for one cell, given the item draws and,
    for a multi-seed cell under seeds='resample', the seed draws [c, n, K]."""
    n = arr.shape[0]  # rows of the cell's matrix (idx may hold more draws than rows)
    if arr.ndim == 2:
        return _counts(idx, n) @ arr
    if arr.shape[1] == 1:
        return _counts(idx, n) @ arr[:, 0]
    picked = arr[idx[:, :, None], seed_idx]  # [c, n, k, d]
    return picked.mean(axis=2).sum(axis=1)


def percentile_p_value(replicates: Any) -> float | None:
    """Two-sided bootstrap p-value of H0: contrast = 0, by inversion of the percentile CI:
    min(1, 2 * min(1 + #{t* <= 0}, 1 + #{t* >= 0}) / (B + 1)), over the defined replicates."""
    import numpy as np

    reps = np.asarray(replicates, dtype=np.float64)
    reps = reps[~np.isnan(reps)]
    b = reps.size
    if b == 0:
        return None
    below = int(np.sum(reps <= 0))
    above = int(np.sum(reps >= 0))
    return min(1.0, 2 * min(1 + below, 1 + above) / (b + 1))


def bootstrap_contrast(
    rows: Iterable[ItemRow | Mapping[str, Any]],
    weights: Weights,
    metric: Metric,
    *,
    n_resamples: int = N_RESAMPLES,
    seed: int = BOOT_SEED,
    seeds: str = "mean",
    paired: bool = True,
    strict: bool = False,
    ci_level: float = CI_LEVEL,
    equivalence_ci_level: float = EQUIVALENCE_CI_LEVEL,
    keep_replicates: bool = False,
    strata: Mapping[str, str] | None = None,
    draw_sizes: Mapping[str, int] | None = None,
) -> ContrastResult:
    """Bootstrap the contrast sum(weights[c] * metric(cell c)) over items (module doc).

    `paired=False` resamples each cell's own items independently (a control for tests and for
    cells that do not share items); no items are dropped then. `strata` (paired only) maps
    every common item id to a stratum and resamples within strata; `draw_sizes` overrides a
    stratum's draws per resample (module doc)."""
    import numpy as np

    if seeds not in ("mean", "resample"):
        raise ValueError(f"seeds must be 'mean' or 'resample', got {seeds!r}")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    cells = list(weights)
    if not cells:
        raise ValueError("empty contrast")
    if strata is not None and not paired:
        raise ValueError("strata need paired=True")
    if draw_sizes is not None and strata is None:
        raise ValueError("draw_sizes needs strata")
    data = _collect(rows, cells, metric)

    dropped: dict[Hashable, tuple[str, ...]] = {c: () for c in cells}
    if paired:
        common = sorted(set.intersection(*(set(data[c]) for c in cells)))
        for c in cells:
            dropped[c] = tuple(sorted(set(data[c]) - set(common)))
        if any(dropped.values()) and strict:
            detail = {repr(c): len(v) for c, v in dropped.items() if v}
            raise ValueError(f"items missing in some cells (dropped per cell: {detail})")
        if not common:
            raise ValueError("no item is present in every cell of the contrast")
        if strata is not None:
            missing = [i for i in common if i not in strata]
            if missing:
                raise ValueError(f"no stratum for {len(missing)} item(s), e.g. {missing[0]!r}")
            if any(not strata[i] for i in common):
                raise ValueError("empty stratum label")
            common = sorted(common, key=lambda i: (strata[i], i))  # stratum-major, contiguous
        ids = {c: common for c in cells}
    else:
        ids = {c: sorted(data[c]) for c in cells}
    incomplete: dict[Hashable, tuple[str, ...]] = {}
    for c in cells:
        sets = [frozenset(data[c][i]) for i in ids[c]]
        modal = max(set(sets), key=lambda s: (sets.count(s), sorted(map(repr, s))))
        bad = tuple(i for i, s in zip(ids[c], sets, strict=True) if s != modal)
        if bad:
            incomplete[c] = bad
    if incomplete and strict:
        detail = {repr(c): len(v) for c, v in incomplete.items()}
        raise ValueError(f"items with an incomplete seed set (per cell: {detail})")
    arrays = {c: _arrays(data[c], ids[c], metric.n_stats, seeds, c) for c in cells}
    means = {
        c: (a if a.ndim == 2 else a.mean(axis=1)) for c, a in arrays.items()
    }  # seed-averaged [n, d]

    cell_values = {
        c: float(metric.aggregate(m.sum(axis=0)[None, :], np.array([m.shape[0]]))[0])
        for c, m in means.items()
    }
    estimate = float(sum(weights[c] * cell_values[c] for c in cells))

    unit_contrasts = None
    if paired and metric.decomposable:
        per_item = sum(weights[c] * means[c][:, 0] for c in cells)
        unit_contrasts = tuple(float(v) for v in per_item)

    rng = np.random.default_rng(seed)  # item draws: the same stream as sacrebleu
    blocks: list[tuple[int, int, int, Any]] = []  # (lo, n_rows, n_draws, generator) per stratum
    strata_sizes: dict[str, int] = {}
    if strata is not None:
        sizes: dict[str, int] = {}
        for i in ids[cells[0]]:
            sizes[strata[i]] = sizes.get(strata[i], 0) + 1
        draw_map = dict(draw_sizes or {})
        unknown = sorted(set(draw_map) - set(sizes))
        if unknown:
            raise ValueError(f"draw_sizes has unknown stratum label(s): {unknown}")
        lo = 0
        for s_idx, label in enumerate(sorted(sizes)):
            n_draw = int(draw_map.get(label, sizes[label]))
            if n_draw < 1:
                raise ValueError(f"draw_sizes[{label!r}] must be >= 1, got {n_draw}")
            blocks.append((lo, sizes[label], n_draw, np.random.default_rng([seed, 2, s_idx])))
            strata_sizes[label] = n_draw
            lo += sizes[label]
    # seeds='resample': the multi-seed cells must share their seed labels; paired, one seed draw
    # per drawn item is shared by all of them (separate stream, so chunking does not change it).
    multi = [c for c in cells if arrays[c].ndim == 3 and arrays[c].shape[1] > 1]
    if multi and paired:
        labels = {_seed_labels(data[c], ids[c]) for c in multi}
        if len(labels) != 1:
            raise ValueError(f"seeds='resample' needs the same seed labels in every cell: {labels}")
    seed_rng = np.random.default_rng([seed, 1])
    biggest = max(a.size for a in arrays.values())
    chunk = max(1, min(n_resamples, _CHUNK_VALUES // max(1, biggest)))
    reps = np.empty(n_resamples)
    done = 0
    while done < n_resamples:
        c_size = min(chunk, n_resamples - done)
        total = np.zeros(c_size)
        if paired and blocks:
            idx = np.concatenate(
                [
                    lo + g.choice(n_s, size=(c_size, n_d), replace=True)
                    for lo, n_s, n_d, g in blocks
                ],
                axis=1,
            )
            draws = {c: idx for c in cells}
        elif paired:
            n = len(ids[cells[0]])
            idx = rng.choice(n, size=(c_size, n), replace=True)
            draws = {c: idx for c in cells}
        else:
            draws = {
                c: rng.choice(len(ids[c]), size=(c_size, len(ids[c])), replace=True) for c in cells
            }
        seed_draws: dict[Hashable, Any] = {}
        if multi and paired:
            k = arrays[multi[0]].shape[1]
            shared = seed_rng.integers(0, k, size=(c_size, draws[cells[0]].shape[1], k))
            seed_draws = dict.fromkeys(multi, shared)
        elif multi:
            for c in multi:
                k = arrays[c].shape[1]
                seed_draws[c] = seed_rng.integers(0, k, size=(*draws[c].shape, k))
        for c in cells:
            sums = _chunk_sums(arrays[c], draws[c], seed_draws.get(c))
            n_units = np.full(c_size, float(draws[c].shape[1]))
            total += weights[c] * metric.aggregate(sums, n_units)
        reps[done : done + c_size] = total
        done += c_size

    defined = reps[~np.isnan(reps)]
    n_defined = int(defined.size)
    ok = n_defined >= n_resamples / 2 and n_defined > 0

    def q(level: float) -> tuple[float | None, float | None]:
        if not ok:
            return None, None
        a = (1 - level) / 2
        lo, hi = np.quantile(defined, [a, 1 - a])
        return float(lo), float(hi)

    ci_low, ci_high = q(ci_level)
    eq_low, eq_high = q(equivalence_ci_level)
    return ContrastResult(
        metric=metric.name,
        kind=metric.kind,
        weights=tuple((c, float(weights[c])) for c in cells),
        estimate=estimate,
        cell_values=cell_values,
        ci_low=ci_low,
        ci_high=ci_high,
        eq_low=eq_low,
        eq_high=eq_high,
        se=float(np.std(defined, ddof=1)) if ok and n_defined > 1 else None,
        p_value=percentile_p_value(defined) if ok else None,
        n_items={c: len(ids[c]) for c in cells},
        dropped=dropped,
        n_resamples=n_resamples,
        n_defined=n_defined,
        seed=seed,
        seeds=seeds,
        paired=paired,
        ci_level=ci_level,
        equivalence_ci_level=equivalence_ci_level,
        incomplete_seeds=incomplete,
        unit_contrasts=unit_contrasts,
        replicates=reps if keep_replicates else None,
        strata_sizes=strata_sizes,
        strata_items=dict(sorted(sizes.items())) if strata is not None else {},
    )


# --- decisions ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class QuestionRule:
    """Which side of 0 answers "yes" for one question's primary contrast, and how the contrast
    is built (text, from `specs/comparison_experiment/decisions/01`). `rule` is "label" (yes /
    no / reverse / inconclusive) or "noninferior": a margin check where `yes_when` is the
    harmful side, i.e. call `noninferior(result, rule.yes_when)` (Q3b.1-guard: the guard score
    must not drop below -delta; Q3a.5: the Spanish loss must stay below +delta).
    `build(**cells)` returns the contrast weights from NAMED cells (keyword-only), in the order
    `01` words the question; see the `q_*` builders."""

    qid: str
    contrast: str
    yes_when: Direction
    build: Callable[..., dict[Hashable, float]] = field(repr=False)
    rule: str = "label"


def q_language_gap(
    *, dllm_es: Hashable, ar_es: Hashable, dllm_en: Hashable, ar_en: Hashable
) -> dict[Hashable, float]:
    """(dLLM - AR)_es - (dLLM - AR)_en (Q2.1; Q2.8 with diffusion mode as dllm and AR mode as
    ar; Q2.3-lang on log seconds)."""
    return interaction(dllm_es, ar_es, dllm_en, ar_en)


def q_spanish_vs_english(*, es: Hashable, en: Hashable) -> dict[Hashable, float]:
    """es - en of one model (Q2.2: log forward passes per item)."""
    return difference(es, en)


def q_dllm_vs_ar(*, dllm: Hashable, ar: Hashable) -> dict[Hashable, float]:
    """dLLM - AR in one language (Q2.3-speed: log seconds per item)."""
    return difference(dllm, ar)


def q_prompt_length(
    *,
    dllm_long_es: Hashable,
    ar_long_es: Hashable,
    dllm_short_es: Hashable,
    ar_short_es: Hashable,
    dllm_long_en: Hashable,
    ar_long_en: Hashable,
    dllm_short_en: Hashable,
    ar_short_en: Hashable,
) -> dict[Hashable, float]:
    """Q2.9 on log seconds: growth of log(dLLM / AR) from the short (0-shot) to the long (8-shot)
    prompt, es minus en."""
    growth_es = interaction(dllm_long_es, ar_long_es, dllm_short_es, ar_short_es)
    growth_en = interaction(dllm_long_en, ar_long_en, dllm_short_en, ar_short_en)
    return subtract(growth_es, growth_en)


def q_parallelism_change(
    *, k_es: Hashable, k1_es: Hashable, k_en: Hashable, k1_en: Hashable
) -> dict[Hashable, float]:
    """(score_k - score_k1)_es - (score_k - score_k1)_en: the change from each language's k = 1
    point (Q3a.1 on score, Q3a.2 on broken words per 100 words)."""
    return interaction(k_es, k1_es, k_en, k1_en)


def q_spanish_regret(*, chosen_by_es: Hashable, chosen_by_en: Hashable) -> dict[Hashable, float]:
    """Q3a.5 on Spanish cells: score of the planner chosen on Spanish minus the one chosen on
    English (the loss). The same planner gives the zero contrast {cell: 0.0}, a loss of exactly
    0. The planners are chosen before the bootstrap, so the loss is biased upward."""
    if chosen_by_es == chosen_by_en:
        return {chosen_by_es: 0.0}
    return difference(chosen_by_es, chosen_by_en)


def q_arm_vs_reference(*, arm: Hashable, reference: Hashable) -> dict[Hashable, float]:
    """arm - reference at the same k (Q3b.1 and its guard: reference = `co-reveal`; Q3b.2:
    arm = `one-per-word`, reference = a control)."""
    return difference(arm, reference)


def q_arm_language_gap(
    *, arm_es: Hashable, coreveal_es: Hashable, arm_en: Hashable, coreveal_en: Hashable
) -> dict[Hashable, float]:
    """(arm - co-reveal)_es - (arm - co-reveal)_en (Q3b.3)."""
    return interaction(arm_es, coreveal_es, arm_en, coreveal_en)


QUESTIONS: dict[str, QuestionRule] = {
    r.qid: r
    for r in (
        QuestionRule(
            "Q2.1",
            "score, interaction(dLLM_es, AR_es, dLLM_en, AR_en); dLLM at its operating point",
            Direction.NEGATIVE,
            q_language_gap,
        ),
        QuestionRule(
            "Q2.8",
            "score, interaction(diffusion_es, ARmode_es, diffusion_en, ARmode_en), same weights",
            Direction.NEGATIVE,
            q_language_gap,
        ),
        QuestionRule(
            "Q2.2",
            "log forward passes per item, difference(dLLM_es, dLLM_en)",
            Direction.POSITIVE,
            q_spanish_vs_english,
        ),
        QuestionRule(
            "Q2.3-speed",
            "log seconds per item, difference(dLLM, AR) per language",
            Direction.NEGATIVE,
            q_dllm_vs_ar,
        ),
        QuestionRule(
            "Q2.3-lang",
            "log seconds per item, interaction(dLLM_es, AR_es, dLLM_en, AR_en):"
            " speedup smaller in es",
            Direction.POSITIVE,
            q_language_gap,
        ),
        QuestionRule(
            "Q2.9",
            "log seconds per item, subtract("
            "interaction(LLaDA8_es, Llama8_es, LLaDA0_es, Llama0_es),"
            " interaction(LLaDA8_en, Llama8_en, LLaDA0_en, Llama0_en))",
            Direction.POSITIVE,
            q_prompt_length,
        ),
        QuestionRule(
            "Q3a.1",
            "score, interaction(k_es, k1_es, k_en, k1_en): change = score_k - score_k1 (absolute;"
            " log_of_mean() gives the relative change, no margin in 02)",
            Direction.NEGATIVE,
            q_parallelism_change,
        ),
        QuestionRule(
            "Q3a.2",
            "broken words per 100 words, interaction(k_es, k1_es, k_en, k1_en)",
            Direction.POSITIVE,
            q_parallelism_change,
        ),
        QuestionRule(
            "Q3a.5",
            "Spanish score, difference(planner chosen on es, planner chosen on en): the loss;"
            " the planners are fixed before the bootstrap (not re-selected per resample)",
            Direction.POSITIVE,
            q_spanish_regret,
            rule="noninferior",
        ),
        QuestionRule(
            "Q3b.1",
            "broken words per 100 words in es, difference(one-per-word, co-reveal)",
            Direction.NEGATIVE,
            q_arm_vs_reference,
        ),
        QuestionRule(
            "Q3b.1-guard",
            "guard score in es, difference(one-per-word, co-reveal): must not drop beyond delta",
            Direction.NEGATIVE,
            q_arm_vs_reference,
            rule="noninferior",
        ),
        QuestionRule(
            "Q3b.2",
            "broken words per 100 words, difference(one-per-word, control) at the same k",
            Direction.NEGATIVE,
            q_arm_vs_reference,
        ),
        QuestionRule(
            "Q3b.3",
            "broken words per 100 words, interaction(one-per-word_es, co-reveal_es,"
            " one-per-word_en, co-reveal_en)",
            Direction.NEGATIVE,
            q_arm_language_gap,
        ),
    )
}


@dataclass(frozen=True)
class Decision:
    """`label` from the CIs alone; `label_holm` (when a Holm p is given) requires p_holm < alpha
    for yes/reverse. `significant`: the 95% CI excludes 0; `equivalent`: the 90% CI is inside
    (-delta, +delta). Both true is Lakens's "different and equivalent": under "no-first" the
    label is no and `effect_below_delta` is True; under "effect-first" it says yes or reverse
    and `effect_below_delta` stays False (the flag names the "No (effect below delta)" label)."""

    label: Label
    label_holm: Label | None
    significant: bool
    equivalent: bool
    direction: Direction
    delta: float
    p_value: float | None
    p_holm: float | None
    reason: str | None = None
    holm_m: int | None = None
    effect_below_delta: bool = False


def _margin(result: ContrastResult, delta: float | None) -> float:
    if delta is not None:
        return delta
    if result.kind not in MARGINS:
        raise ValueError(f"no margin for metric kind {result.kind!r}; pass delta")
    return MARGINS[result.kind]


def decide(
    result: ContrastResult,
    direction: Direction | str,
    *,
    delta: float | None = None,
    p_holm: float | None = None,
    alpha: float = ALPHA,
    min_items: int = MIN_ITEMS,
    holm_m: int | None = None,
    precedence: Literal["no-first", "effect-first"] = "no-first",
) -> Decision:
    """Decision label of one contrast (module doc). `delta` defaults to the metric's margin.
    Fewer than `min_items` resampled items, or undefined CIs, give "inconclusive" with a
    `reason`. `precedence`: "no-first" (default) puts "no" before "yes"/"reverse";
    "effect-first" is the older order. A result whose draws per stratum differ from its items
    per stratum (`draw_sizes`, a projection to another n) raises: its CIs describe no data."""
    if precedence not in ("no-first", "effect-first"):
        raise ValueError(f"precedence must be 'no-first' or 'effect-first', got {precedence!r}")
    if result.strata_sizes != result.strata_items:
        raise ValueError(
            f"draws per stratum {result.strata_sizes} differ from the items per stratum "
            f"{result.strata_items}: a draw_sizes-projected result is for sde_from_se only, "
            "never for a label"
        )
    direction = Direction(direction)
    delta = _margin(result, delta)
    lo, hi = result.ci_low, result.ci_high
    reason = None
    if result.n_units < min_items:
        reason = f"too few items ({result.n_units} < {min_items})"
    elif lo is None or hi is None or result.eq_low is None or result.eq_high is None:
        reason = "undefined CI (fewer than half of the replicates defined)"
    if reason is not None:
        return Decision(
            Label.INCONCLUSIVE,
            Label.INCONCLUSIVE if p_holm is not None else None,
            False,
            False,
            direction,
            delta,
            result.p_value,
            p_holm,
            reason,
            holm_m,
        )
    below, above = hi < 0, lo > 0
    significant = below or above
    equivalent = -delta < result.eq_low and result.eq_high < delta
    yes = below if direction is Direction.NEGATIVE else above
    rev = above if direction is Direction.NEGATIVE else below
    effect = Label.YES if yes else Label.REVERSE if rev else None
    fallback = Label.NO if equivalent else Label.INCONCLUSIVE
    if precedence == "no-first":
        label = Label.NO if equivalent else (effect or Label.INCONCLUSIVE)
    else:
        label = effect or fallback
    label_holm = None
    if p_holm is not None:
        wins = (
            effect is not None and p_holm < alpha and not (precedence == "no-first" and equivalent)
        )
        label_holm = effect if wins else fallback
    return Decision(
        label,
        label_holm,
        significant,
        equivalent,
        direction,
        delta,
        result.p_value,
        p_holm,
        None,
        holm_m,
        precedence == "no-first" and significant and equivalent,
    )


def noninferior(
    result: ContrastResult,
    worse: Direction | str,
    *,
    delta: float | None = None,
    min_items: int = MIN_ITEMS,
) -> bool | None:
    """One-sided margin check with the 90% CI (one-sided 5% each way): with `worse` NEGATIVE
    (e.g. a guard score must not drop) True iff eq_low > -delta; with `worse` POSITIVE (e.g. a
    loss must stay within the margin) True iff eq_high < delta. None if the CI is undefined or
    fewer than `min_items` items were resampled. A zero contrast (Q3a.5, same planner) is True."""
    worse = Direction(worse)
    delta = _margin(result, delta)
    if result.weights and all(w == 0 for _, w in result.weights):
        return True
    if result.eq_low is None or result.eq_high is None or result.n_units < min_items:
        return None
    if worse is Direction.NEGATIVE:
        return result.eq_low > -delta
    return result.eq_high < delta


def holm(p_values: Mapping[Hashable, float]) -> dict[Hashable, float]:
    """Holm (1979) step-down adjusted p-values: sorted ascending, p_adj(i) =
    max_{j <= i} min(1, (m - j + 1) * p_(j)) (1-based j). Ties keep input order."""
    keys = sorted(p_values, key=lambda k: p_values[k])
    m = len(keys)
    out: dict[Hashable, float] = {}
    running = 0.0
    for j, k in enumerate(keys):
        running = max(running, min(1.0, (m - j) * p_values[k]))
        out[k] = running
    return {k: out[k] for k in p_values}


def decide_family(
    results: Mapping[Hashable, ContrastResult],
    question: str | QuestionRule,
    *,
    delta: float | Mapping[Hashable, float] | None = None,
    alpha: float = ALPHA,
    min_items: int = MIN_ITEMS,
    precedence: Literal["no-first", "effect-first"] = "no-first",
) -> dict[Hashable, Decision]:
    """Labels for one question over its family (model x benchmark keys): Holm over the
    p-values of every result (an undefined p counts as 1, so m is the whole family and never
    shrinks), then `decide` with that p_holm; `Decision.holm_m` is the m used. `delta` may be
    one value or one per key; by default each result's metric margin. Raises for a
    "noninferior" rule (Q3a.5, Q3b.1-guard): there "yes" would mean the harm happened; use
    `noninferior(result, rule.yes_when)` for those."""
    rule = QUESTIONS[question] if isinstance(question, str) else question
    if rule.rule != "label":
        raise ValueError(
            f"{rule.qid} is a {rule.rule!r} rule; use noninferior(result, {rule.yes_when.value!r})"
        )
    ps = {k: (r.p_value if r.p_value is not None else 1.0) for k, r in results.items()}
    adjusted = holm(ps) if ps else {}
    out = {}
    for k, r in results.items():
        d = delta.get(k) if isinstance(delta, Mapping) else delta
        out[k] = decide(
            r,
            rule.yes_when,
            delta=d,
            p_holm=adjusted[k],
            alpha=alpha,
            min_items=min_items,
            holm_m=len(ps),
            precedence=precedence,
        )
    return out


# --- smallest detectable effect ----------------------------------------------------------------


@dataclass(frozen=True)
class DetectableEffect:
    """Smallest true contrast detected (two-sided, at `alpha` / `n_tests`) with `power`, and the
    smallest margin delta at which a true zero contrast gets "no" (90% CI inside +-delta) with
    `power`, for `n_full` units. `se_full` is the projected standard error."""

    sde: float
    equivalence_margin: float
    se_full: float
    n_pilot: int
    n_full: int
    alpha: float
    power: float
    n_tests: int
    method: str

    @property
    def no_reach(self) -> float:
        """Alias of `equivalence_margin`: the margin below which "no" is out of reach."""
        return self.equivalence_margin


def smallest_detectable_effect(
    pilot: ContrastResult | Sequence[float],
    n_full: int,
    *,
    alpha: float = ALPHA,
    power: float = POWER,
    n_tests: int = 1,
) -> DetectableEffect:
    """From a pilot: SDE = (z_{1-a/2} + z_{power}) * SE_full (Miller 2411.00640 §5 Eq. 10, paired
    form), with a = alpha / n_tests (n_tests = Holm's worst case: the smallest p is compared with
    alpha / m). SE_full = SD(d_i) / sqrt(n_full) from per-unit contrasts d_i (a sequence, or
    `pilot.unit_contrasts` when the metric is decomposable), else the pilot's bootstrap SE times
    sqrt(n_pilot / n_full) (corpus chrF++, pooled ratios). Equivalence margin:
    (z_{1-alpha_eq} + z_{1-(1-power)/2}) * SE_full with alpha_eq = (1 - 0.90) / 2 = 0.05, the
    margin above which a true zero gets "no" with `power`. Assumes a normal estimator and a
    per-unit variance equal in the pilot and the full set; a 50-item variance is itself noisy."""
    z = NormalDist().inv_cdf
    if isinstance(pilot, ContrastResult):
        units = pilot.unit_contrasts
        n_pilot = pilot.n_units
    else:
        units = tuple(float(v) for v in pilot)
        n_pilot = len(units)
    if units is not None:
        if len(units) < 2:
            raise ValueError("need at least 2 pilot units")
        mean = sum(units) / len(units)
        sd = math.sqrt(sum((u - mean) ** 2 for u in units) / (len(units) - 1))
        se_full = sd / math.sqrt(n_full)
        method = "per-unit SD"
    else:
        assert isinstance(pilot, ContrastResult)
        if pilot.se is None:
            raise ValueError("pilot has no bootstrap SE")
        se_full = pilot.se * math.sqrt(n_pilot / n_full)
        method = "bootstrap SE scaled"
    a = alpha / n_tests
    sde = (z(1 - a / 2) + z(power)) * se_full
    eq_alpha = (1 - EQUIVALENCE_CI_LEVEL) / 2
    margin = (z(1 - eq_alpha) + z(1 - (1 - power) / 2)) * se_full
    return DetectableEffect(sde, margin, se_full, n_pilot, n_full, alpha, power, n_tests, method)


def sde_from_se(
    se_full: float, *, n_tests: int = 1, alpha: float = ALPHA, power: float = POWER
) -> DetectableEffect:
    """SDE from a standard error already projected to the full n (e.g. the SE of a stratified
    bootstrap on the pilot with `draw_sizes` at the full per-benchmark n):
    (z_{1-alpha/(2m)} + z_power) * SE with m = `n_tests` (spec-final §2.8; m = 1 unadjusted,
    m = Holm's family size). `equivalence_margin` (property `no_reach`) is
    (z_0.95 + z_0.90) * SE, the smallest margin at which a true zero contrast gets "no" with
    `power`. `n_pilot` and `n_full` are 0 (not known from an SE); method "SE given"."""
    if not (math.isfinite(se_full) and se_full > 0):
        raise ValueError(f"se_full must be a positive finite number, got {se_full!r}")
    if n_tests < 1:
        raise ValueError(f"n_tests must be >= 1, got {n_tests!r}")
    z = NormalDist().inv_cdf
    sde = (z(1 - alpha / n_tests / 2) + z(power)) * se_full
    eq_alpha = (1 - EQUIVALENCE_CI_LEVEL) / 2
    margin = (z(1 - eq_alpha) + z(1 - (1 - power) / 2)) * se_full
    return DetectableEffect(sde, margin, se_full, 0, 0, alpha, power, n_tests, "SE given")
