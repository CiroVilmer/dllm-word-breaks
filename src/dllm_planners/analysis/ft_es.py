"""Result tables of the Nemotron Spanish fine-tune (plan 2026-12-02, Task 10; design
`vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md` §6-§7). CPU only:
reads `items.csv` rows (`analysis/items.py`), optionally joined (`join_rows`) to each sample's
`result.json`, its run manifest (with the adapter block) and its dataset record.
[hypothesis: not reviewed by a human.]

Fixed by the design and the plan:

- Arms: M0 = `nemotron-labs-diffusion-3b`, M1 = `-ft-m1`, M2 = `-ft-m2`; the core cells run PARD
  (`threshold-prefix`) tau 0.9, batch 32 (setting `ptau0.9-b32`). E7 checkpoints are the keys
  `-ft-m1-p25` etc.; D2 cells carry `-cs<s>` in the setting; E2 cells another tau.
- Presentation (§7): each model's values side by side (`side_by_side`), and difference columns
  (M1 - M0, M2 - M0, M2 - M1) with paired 95% CIs (`differences`). A difference is a column next to
  the values, never an "effect".
- Bootstrap: `contrasts.bootstrap_contrast`, paired by item (`item_id`; MGSM-es and MGSM-en are
  separate specs, so an item id is one question in one language), 10,000 resamples, seed 0.
- Metrics (§6, per item from items.csv): accuracy = `mgsm_final_correct` (the `final_answer`
  extractor, a proportion in [0, 1]); flexible-extract accuracy = `quality_primary` (secondary
  column); tokens per forward = mean over items of `tpf_content` (= n_content /
  nfe_to_last_content; null on an empty output, so dropped); forwards per word = pooled
  `nfe_gen` / `out_words` (decode + commit forwards, the repo's cross-batch convention); NFE per
  answer = mean `nfe_total` (prefill included); broken words per 100 words = pooled `bw_broken` /
  `bw_words` (broken_words@2); cap hits = mean `truncated`; content tokens = mean `n_content`;
  output words = mean `out_words`; batch forwards = mean `totals.batch.batch_fwd` of result.json
  (joined rows only); FLORES+ chrF++ (official cut) = corpus chrF++ of `chrf_stats`.
- Q2 (§7): `q2_verdict` on the paired 95% CIs of M2 - M1 for tokens per forward and accuracy, with
  delta = 0.05 as a proportion (5 pp), the boundary inclusive.
- Empty outputs (§6, second Codex review): per arm the empty count and the paired denominators,
  and an all-item metric, content tokens / total NFE of the answer, where an empty output counts 0
  (`empty_output_sensitivity`); `q2` says whether the speed part of the verdict changes with it.
- Audit (design §4, lines 126-130): every discordant M1/M2 item plus 20 concordant ones drawn with
  a seed, blinded; the key and the inclusion probabilities go to a separate, gitignored folder.
  The corrected difference is estimated per stratum with its weights, and the audit sampling enters
  the interval (`audit_corrected_difference`).
- FLORES+ (E5): corpus chrF++ and word breaks recomputed on the extracted translation span
  (`scoring/flores_extract.py`), following
  `reports/experiment_2_nemotron/checkpoint_1/flores_rescore.py` L175-206, plus the cap hits
  (`flores_rescore`).

The agent's choices (not fixed by the spec, not reviewed):

- Verdict tolerance: CI bounds and delta are rounded to `VERDICT_DECIMALS` (9) decimals before
  they are compared, so a bound computed as -0.05000000000000016 reads as -0.05 (within margin),
  and a bound that is 0 up to float noise reads as 0 (the CI "includes 0").
- Empty output = `n_content == 0` (no content token before the first stop), the case where
  `tpf_content` is null.
- Discordance: for an accuracy metric, `a_only` counts paired items where a's per-item score is
  above b's, `b_only` the reverse.
- Agreement: "same answer" needs both `mgsm_final_answer` present and equal (`same_number`); two
  missing answers are counted apart (`both_no_answer`). Identity is reported on the full
  `output_ids` (`identical_output_ids`) and through the first stop token
  (`identical_content_ids`): batched decoding keeps finished rows, so tokens after the stop can
  differ while the answer is token-identical.
- Audit sheet: the question and the two outputs (cut at the stop token) in a per-row random order,
  and an empty `human_answer_1` / `human_answer_2` (the final answer the output gives, or `none`).
  The gold answer, the extracted answers, the arms and the strata stay in the key. A human answer
  is correct when it equals the gold number (`same_number`); a human answer that differs from the
  extracted one is an extraction disagreement, reported apart from math errors.
- Audit interval: two-phase. Each replicate draws the stratum sizes from a multinomial over the N
  paired items (the item sampling that formed the strata) and, within each stratum, the shares of
  d = -1, 0, +1 from Dirichlet(label counts + 1/2) (the audit draw; non-degenerate when every
  label is 0); the replicate is sum_s N*_s (share_+1 - share_-1) / N. Percentile 95% CI, 10,000
  resamples, seed 0 (`audit_corrected_difference`).
- Q3 (forgetting, MGSM-en): `no_detectable_forgetting` when the lower bound of the paired 95% CI
  of arm - M0 accuracy is >= -delta (same rounding and NaN handling as Q2), else
  `forgetting_not_ruled_out`; detection limit = the half-width of that paired CI (a difference
  smaller than it cannot be told from 0 at this n).
- Cells: `check_cells` refuses a model key or setting `cell_label` does not recognise, and cells
  of one benchmark and language that do not cover the same items (design §6: one population).
- E2 curves: points (tokens per forward, accuracy) per model and tau with marginal CIs; the
  comparison at equal tokens per forward is a linear interpolation inside the range every model
  covers (its overlap), point estimates only, no interval: descriptive.
- E7: step and horizon from the adapter's `step.json`, tokens seen = the sum of `tokens` of the
  trainer's `log.jsonl` train records up to that step (null when the training folder did not reach
  the machine that runs the report). `tokens` is the real prompt + target token count of the
  update's examples, not the padded count the trainer logs apart as `tokens_padded`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import subprocess
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dllm_planners.analysis import contrasts as C

DELTA = 0.05  # quality margin, a proportion (5 pp), design §7
N_RESAMPLES = 10_000
SEED = 0
VERDICT_DECIMALS = 9  # bounds and delta are rounded to this before the Q2 comparisons
DIRICHLET_PRIOR = 0.5  # pseudo-count per outcome in the audit interval's phase 2

BASE_MODEL = "nemotron-labs-diffusion-3b"
ARM_MODELS = {"M0": BASE_MODEL, "M1": f"{BASE_MODEL}-ft-m1", "M2": f"{BASE_MODEL}-ft-m2"}
CORE_TAU = 0.9
CORE_BATCH = 32
CORE_SETTING = f"ptau{CORE_TAU}-b{CORE_BATCH}"
DEFAULT_PAIRS: tuple[tuple[str, str], ...] = (("M1", "M0"), ("M2", "M0"), ("M2", "M1"))
CHECKPOINT_PCTS = (25, 50, 75, 100)

Q2_WITHIN = "more_tpf_quality_within_margin"
Q2_LOSS = "more_tpf_quality_loss_not_ruled_out"
Q2_NONE = "no_tpf_difference"
Q2_LESS = "less_tpf"
Q2_UNDEFINED = "undefined"
Q2_VERDICTS = (Q2_WITHIN, Q2_LOSS, Q2_NONE, Q2_LESS, Q2_UNDEFINED)

Row = Mapping[str, Any]
CellKey = Callable[[Row], Hashable | None]

# --- cells ---------------------------------------------------------------------------------------

_MODEL_RE = re.compile(rf"^{re.escape(BASE_MODEL)}-ft-(?P<arm>m[12])(?:-p(?P<pct>\d+))?$")
_SETTING_RE = re.compile(r"^ptau(?P<tau>[0-9.]+)-b(?P<b>\d+)(?:-cs(?P<cs>[0-9.]+))?$")


def model_label(model: str) -> str:
    """M0, M1, M2, M1-p25 ... for the fine-tune keys; any other key unchanged."""
    if model == BASE_MODEL:
        return "M0"
    m = _MODEL_RE.match(model)
    if m is None:
        return model
    arm = m.group("arm").upper()
    return arm if m.group("pct") is None else f"{arm}-p{m.group('pct')}"


def cell_label(row: Row) -> str:
    """The display label of a row's cell: the model label, plus `@tau<t>` for a tau other than the
    core 0.9 (E2), `@cs<s>` for a confidence scale (D2), or `@<setting>` when the setting is not
    PARD at batch 32."""
    label = model_label(str(row["model"]))
    setting = str(row["setting"])
    m = _SETTING_RE.match(setting)
    if m is None or int(m.group("b")) != CORE_BATCH:
        return f"{label}@{setting}"
    if float(m.group("tau")) != CORE_TAU:
        label += f"@tau{m.group('tau')}"
    if m.group("cs") is not None:
        label += f"@cs{m.group('cs')}"
    return label


def _check_scope(rows: Sequence[Row]) -> None:
    """A table never pools benchmarks or languages."""
    for key in ("benchmark", "lang"):
        values = {r.get(key) for r in rows}
        if len(values) > 1:
            raise ValueError(f"rows span several {key} values {sorted(map(str, values))}")


# --- metrics -------------------------------------------------------------------------------------


def _num(value: Any) -> float | None:
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _one(col: str) -> Callable[[Row], tuple[float, ...] | None]:
    def stats(row: Row) -> tuple[float, ...] | None:
        v = _num(row.get(col))
        return None if v is None else (v,)

    return stats


def _two(num: str, den: str) -> Callable[[Row], tuple[float, ...] | None]:
    def stats(row: Row) -> tuple[float, ...] | None:
        a, b = _num(row.get(num)), _num(row.get(den))
        return None if a is None or b is None else (a, b)

    return stats


def _flag(col: str) -> Callable[[Row], tuple[float, ...] | None]:
    def stats(row: Row) -> tuple[float, ...] | None:
        v = row.get(col)
        return None if v is None else (1.0 if v else 0.0,)

    return stats


def _empty_stats(row: Row) -> tuple[float, ...] | None:
    n = row.get("n_content")
    return None if n is None else (1.0 if int(n) == 0 else 0.0,)


def _tpf_all_items(row: Row) -> tuple[float, ...] | None:
    """Content tokens / total NFE of the answer; an empty output counts 0 (design §6)."""
    n, nfe = _num(row.get("n_content")), _num(row.get("nfe_total"))
    if n is None or nfe is None or nfe <= 0:
        return None
    return (n / nfe,)


def _chrf_stats(row: Row) -> tuple[float, ...] | None:
    s = row.get("chrf_stats")
    return None if s is None else tuple(float(v) for v in s)


@dataclass(frozen=True)
class MetricDef:
    name: str
    build: Callable[[], C.Metric]
    stats: Callable[[Row], tuple[float, ...] | None]
    accuracy: bool = False  # discordance is reported for it


METRICS: dict[str, MetricDef] = {
    m.name: m
    for m in (
        MetricDef("accuracy", lambda: C.mean_metric("accuracy", name="accuracy"),
                  _one("mgsm_final_correct"), accuracy=True),
        MetricDef("accuracy_flexible", lambda: C.mean_metric("accuracy", name="accuracy_flexible"),
                  _one("quality_primary"), accuracy=True),
        MetricDef("tpf", lambda: C.mean_metric("ratio", name="tpf"), _one("tpf_content")),
        MetricDef("tpf_all_items", lambda: C.mean_metric("ratio", name="tpf_all_items"),
                  _tpf_all_items),
        MetricDef("forwards_per_word", lambda: C.pooled_ratio("ratio", name="forwards_per_word"),
                  _two("nfe_gen", "out_words")),
        MetricDef("nfe", lambda: C.mean_metric("ratio", name="nfe"), _one("nfe_total")),
        MetricDef("broken_per_100", C.broken_words_per_100, _two("bw_broken", "bw_words")),
        MetricDef("cap_hits", lambda: C.mean_metric("ratio", name="cap_hits"), _flag("truncated")),
        MetricDef("empty", lambda: C.mean_metric("ratio", name="empty"), _empty_stats),
        MetricDef("content_tokens", lambda: C.mean_metric("ratio", name="content_tokens"),
                  _one("n_content")),
        MetricDef("out_words", lambda: C.mean_metric("ratio", name="out_words"), _one("out_words")),
        MetricDef("batch_forwards", lambda: C.mean_metric("ratio", name="batch_forwards"),
                  _one("batch_fwd")),
        MetricDef("chrf", C.chrf_metric, _chrf_stats),
    )
}  # fmt: skip
MGSM_METRICS = (
    "accuracy", "accuracy_flexible", "tpf", "forwards_per_word", "nfe", "broken_per_100",
    "cap_hits", "empty", "content_tokens", "out_words", "batch_forwards",
)  # fmt: skip
FLORES_METRICS = (
    "chrf", "tpf", "forwards_per_word", "nfe", "broken_per_100", "cap_hits", "empty",
    "content_tokens", "out_words", "batch_forwards",
)  # fmt: skip


def _metric(name: str) -> MetricDef:
    if name not in METRICS:
        raise ValueError(f"unknown metric {name!r}: {sorted(METRICS)}")
    return METRICS[name]


@dataclass
class _Boot:
    result: C.ContrastResult | None
    n_rows: dict[Hashable, int]  # rows with a value, per cell
    n_null: dict[Hashable, int]  # rows whose statistic is null, per cell
    stats: dict[Hashable, dict[str, tuple[float, ...]]]  # cell -> item -> stats


def _boot(
    rows: Sequence[Row],
    weights: Mapping[Hashable, float],
    metric: str | MetricDef,
    *,
    cell_key: CellKey,
    n_resamples: int,
    seed: int,
) -> _Boot:
    mdef = metric if isinstance(metric, MetricDef) else _metric(metric)
    stats: dict[Hashable, dict[str, tuple[float, ...]]] = {c: {} for c in weights}
    nulls: dict[Hashable, int] = dict.fromkeys(weights, 0)
    crow = []
    for r in rows:
        cell = cell_key(r)
        if cell not in weights:
            continue
        s = mdef.stats(r)
        if s is None:
            nulls[cell] += 1
            continue
        item = str(r["item_id"])
        if item in stats[cell]:
            raise ValueError(f"two rows for item {item!r} in cell {cell!r}")
        stats[cell][item] = s
        crow.append({"item": item, "cell": cell, "stats": s})
    n_rows = {c: len(v) for c, v in stats.items()}
    common = set.intersection(*(set(v) for v in stats.values())) if stats else set()
    if any(n == 0 for n in n_rows.values()) or not common:
        return _Boot(None, n_rows, nulls, stats)
    res = C.bootstrap_contrast(
        crow, dict(weights), mdef.build(), n_resamples=n_resamples, seed=seed
    )
    return _Boot(res, n_rows, nulls, stats)


def _nan_if_none(v: float | None) -> float:
    return float("nan") if v is None else float(v)


# --- tables --------------------------------------------------------------------------------------


def side_by_side(
    rows: Sequence[Row],
    models: Sequence[str],
    metrics: Sequence[str],
    *,
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """One row per metric; per model its value on all its items with a value, the marginal 95% CI
    (bootstrap over that model's items), `<m>_n` items used and `<m>_null` rows whose statistic is
    null (dropped)."""
    rows = list(rows)
    _check_scope([r for r in rows if cell_key(r) in set(models)])
    out = []
    for metric in metrics:
        line: dict[str, Any] = {"metric": metric}
        for m in models:
            b = _boot(rows, {m: 1.0}, metric, cell_key=cell_key, n_resamples=n_resamples, seed=seed)
            res = b.result
            line[m] = res.estimate if res else None
            line[f"{m}_ci_lo"] = res.ci_low if res else None
            line[f"{m}_ci_hi"] = res.ci_high if res else None
            line[f"{m}_n"] = b.n_rows[m]
            line[f"{m}_null"] = b.n_null[m]
        out.append(line)
    return out


def _discordance(b: _Boot, a: Hashable, c: Hashable) -> tuple[int, int]:
    common = set(b.stats[a]) & set(b.stats[c])
    a_only = sum(1 for i in common if b.stats[a][i][0] > b.stats[c][i][0])
    b_only = sum(1 for i in common if b.stats[c][i][0] > b.stats[a][i][0])
    return a_only, b_only


def difference_row(
    rows: Sequence[Row],
    a: str,
    b: str,
    metric: str,
    *,
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """The paired difference a - b of one metric, with the values of a and b on the paired items,
    the paired 95% CI, the paired denominator, the null rows and unpaired items per side, and for
    accuracy metrics the discordant items in both directions."""
    boot = _boot(
        rows, C.difference(a, b), metric, cell_key=cell_key, n_resamples=n_resamples, seed=seed
    )
    res = boot.result
    common = set(boot.stats[a]) & set(boot.stats[b])
    a_only, b_only = _discordance(boot, a, b) if _metric(metric).accuracy else (None, None)
    return {
        "comparison": f"{a} - {b}",
        "a": a,
        "b": b,
        "metric": metric,
        "value_a": res.cell_values[a] if res else None,
        "value_b": res.cell_values[b] if res else None,
        "difference": res.estimate if res else None,
        "ci_lo": res.ci_low if res else None,
        "ci_hi": res.ci_high if res else None,
        "n_paired": len(common),
        "null_a": boot.n_null[a],
        "null_b": boot.n_null[b],
        "unpaired_a": len(set(boot.stats[a]) - common),
        "unpaired_b": len(set(boot.stats[b]) - common),
        "a_only": a_only,
        "b_only": b_only,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def differences(
    rows: Sequence[Row],
    pairs: Sequence[tuple[str, str]],
    metrics: Sequence[str],
    *,
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """`difference_row` for every (a, b) pair and metric: the difference columns (a - b)."""
    rows = list(rows)
    wanted = {c for p in pairs for c in p}
    _check_scope([r for r in rows if cell_key(r) in wanted])
    return [
        difference_row(rows, a, b, m, cell_key=cell_key, n_resamples=n_resamples, seed=seed)
        for a, b in pairs
        for m in metrics
    ]


# --- Q2 ------------------------------------------------------------------------------------------

CI = tuple[float | None, float | None] | None


def _bounds(ci: CI) -> tuple[float, float] | None:
    if ci is None or len(ci) != 2:
        return None
    lo, hi = ci
    if lo is None or hi is None:
        return None
    lo, hi = float(lo), float(hi)
    if math.isnan(lo) or math.isnan(hi):
        return None
    return round(lo, VERDICT_DECIMALS), round(hi, VERDICT_DECIMALS)


def tpf_side(tpf_ci: CI) -> str:
    """ "more" (CI entirely above 0), "none" (includes 0), "less" (entirely below 0), or
    "undefined"."""
    b = _bounds(tpf_ci)
    if b is None:
        return "undefined"
    lo, hi = b
    if lo > 0:
        return "more"
    if hi < 0:
        return "less"
    return "none"


def check_delta(delta: float) -> float:
    """`delta` is a proportion (0.05 = 5 pp): refuse anything outside the open interval (0, 1),
    since `5` (meant as 5 pp) would read every accuracy loss as within margin. A non-finite value
    is left to the verdict functions, which answer "undefined"."""
    if math.isfinite(delta) and not 0.0 < delta < 1.0:
        raise ValueError(f"delta is a proportion in (0, 1) (0.05 = 5 pp), got {delta!r}")
    return delta


def q2_verdict(tpf_ci: CI, acc_ci: CI, delta: float = DELTA) -> str:
    """Design §7 Q2 on the paired 95% CIs of M2 - M1: tokens per forward and accuracy (a
    proportion). Bounds and delta are rounded to `VERDICT_DECIMALS` decimals first, so the boundary
    -delta is within margin even when float arithmetic lands a hair below it. A NaN or missing
    bound in either CI gives "undefined". `delta` outside (0, 1) raises ValueError."""
    check_delta(delta)
    side = tpf_side(tpf_ci)
    acc = _bounds(acc_ci)
    if side == "undefined" or acc is None or not math.isfinite(delta):
        return Q2_UNDEFINED
    if side == "less":
        return Q2_LESS
    if side == "none":
        return Q2_NONE
    return Q2_WITHIN if acc[0] >= -round(float(delta), VERDICT_DECIMALS) else Q2_LOSS


def q2(
    rows: Sequence[Row],
    *,
    m1: str = "M1",
    m2: str = "M2",
    delta: float = DELTA,
    acc_metric: str = "accuracy",
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict[str, Any]:
    """The Q2 reading: paired M2 - M1 for tokens per forward and accuracy, the verdict, the
    discordant items in both directions, and the same verdict with the all-item tokens-per-forward
    sensitivity (an empty output counts 0) with a flag when the speed part changes."""
    kw = {"cell_key": cell_key, "n_resamples": n_resamples, "seed": seed}
    rows = list(rows)
    tpf = difference_row(rows, m2, m1, "tpf", **kw)
    acc = difference_row(rows, m2, m1, acc_metric, **kw)
    sens = difference_row(rows, m2, m1, "tpf_all_items", **kw)
    tpf_ci = (tpf["ci_lo"], tpf["ci_hi"])
    acc_ci = (acc["ci_lo"], acc["ci_hi"])
    sens_ci = (sens["ci_lo"], sens["ci_hi"])
    return {
        "comparison": f"{m2} - {m1}",
        "delta": delta,
        "tpf_difference": tpf["difference"],
        "tpf_ci_lo": tpf["ci_lo"],
        "tpf_ci_hi": tpf["ci_hi"],
        "tpf_n_paired": tpf["n_paired"],
        "tpf_null_m1": tpf["null_b"],
        "tpf_null_m2": tpf["null_a"],
        "acc_metric": acc_metric,
        "acc_m1": acc["value_b"],
        "acc_m2": acc["value_a"],
        "acc_difference": acc["difference"],
        "acc_ci_lo": acc["ci_lo"],
        "acc_ci_hi": acc["ci_hi"],
        "acc_n_paired": acc["n_paired"],
        "unpaired_m1": acc["unpaired_b"],
        "unpaired_m2": acc["unpaired_a"],
        "m2_only_correct": acc["a_only"],
        "m1_only_correct": acc["b_only"],
        "verdict": q2_verdict(tpf_ci, acc_ci, delta),
        "tpf_all_items_difference": sens["difference"],
        "tpf_all_items_ci_lo": sens["ci_lo"],
        "tpf_all_items_ci_hi": sens["ci_hi"],
        "tpf_all_items_n_paired": sens["n_paired"],
        "verdict_tpf_all_items": q2_verdict(sens_ci, acc_ci, delta),
        "speed_reading_changes": tpf_side(tpf_ci) != tpf_side(sens_ci),
        "n_resamples": n_resamples,
        "seed": seed,
    }


Q3_NONE = "no_detectable_forgetting"
Q3_NOT_RULED_OUT = "forgetting_not_ruled_out"
Q3_VERDICTS = (Q3_NONE, Q3_NOT_RULED_OUT, Q2_UNDEFINED)


def q3_verdict(acc_ci: CI, delta: float = DELTA) -> str:
    """Design §7 Q3: no detectable forgetting when the lower bound of the paired 95% CI of the
    English accuracy (arm - M0, a proportion) is >= -delta; the same rounding and NaN handling as
    `q2_verdict`, and a `delta` outside (0, 1) raises ValueError."""
    check_delta(delta)
    b = _bounds(acc_ci)
    if b is None or not math.isfinite(delta):
        return Q2_UNDEFINED
    return Q3_NONE if b[0] >= -round(float(delta), VERDICT_DECIMALS) else Q3_NOT_RULED_OUT


def q3(
    rows: Sequence[Row],
    *,
    arms: Sequence[str] = ("M1", "M2"),
    base: str = "M0",
    delta: float = DELTA,
    acc_metric: str = "accuracy",
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Q3 per arm against M0 (MGSM-en rows): the paired accuracy difference, its CI and lower
    bound, the label, the detection limit (our choice: the half-width of the paired 95% CI), the
    items that improve and worsen, and, descriptive, the answer and identical-output agreement
    with M0 (joined rows only; null otherwise)."""
    rows = list(rows)
    out = []
    for arm in arms:
        d = difference_row(
            rows, arm, base, acc_metric, cell_key=cell_key, n_resamples=n_resamples, seed=seed
        )
        lo, hi = d["ci_lo"], d["ci_hi"]
        limit = None if _bounds((lo, hi)) is None else (hi - lo) / 2
        line = {
            "comparison": d["comparison"],
            "acc_metric": acc_metric,
            "acc_base": d["value_b"],
            "acc_arm": d["value_a"],
            "acc_difference": d["difference"],
            "acc_ci_lo": lo,
            "acc_ci_hi": hi,
            "lower_bound": lo,
            "delta": delta,
            "verdict": q3_verdict((lo, hi), delta),
            "detection_limit": limit,
            "n_paired": d["n_paired"],
            "unpaired_arm": d["unpaired_a"],
            "unpaired_base": d["unpaired_b"],
            "improved": d["a_only"],
            "worsened": d["b_only"],
        }
        rows_b = [r for r in rows if cell_key(r) == base and "output_ids" in r]
        rows_a = [r for r in rows if cell_key(r) == arm and "output_ids" in r]
        agree = agreement(rows_b, rows_a) if rows_a and rows_b else {}
        for k in ("same_answer_rate", "identical_output_ids_rate", "identical_content_ids_rate"):
            line[k] = agree.get(k)
        line["n_resamples"], line["seed"] = n_resamples, seed
        out.append(line)
    return out


def check_cells(rows: Sequence[Row], *, cell_key: CellKey = cell_label) -> list[str]:
    """Problems that make a table fail open, one message each: a model key or setting that
    `cell_label` does not recognise (its rows would silently drop out of the arms), and cells of
    one (benchmark, language) whose item sets differ (design §6: one population)."""
    problems = []
    for model in sorted({str(r["model"]) for r in rows}):
        if model_label(model) == model:
            problems.append(f"unrecognised model key {model!r}")
    for setting in sorted({str(r["setting"]) for r in rows}):
        m = _SETTING_RE.match(setting)
        if m is None or int(m.group("b")) != CORE_BATCH:
            problems.append(f"unrecognised setting {setting!r} (expected ptau<t>-b32[-cs<s>])")
    groups: dict[tuple[str, str], dict[Hashable, set[str]]] = {}
    for r in rows:
        g = groups.setdefault((str(r["benchmark"]), str(r["lang"])), {})
        g.setdefault(cell_key(r), set()).add(str(r["item_id"]))
    for (bench, lang), cells in sorted(groups.items()):
        sets = {frozenset(v) for v in cells.values()}
        if len(sets) > 1:
            sizes = {str(c): len(v) for c, v in cells.items()}
            problems.append(f"{bench}-{lang}: cells cover different item sets {sizes}")
    return problems


# --- empty outputs -------------------------------------------------------------------------------


def empty_output_sensitivity(
    rows: Sequence[Row],
    pairs: Sequence[tuple[str, str]] = DEFAULT_PAIRS,
    *,
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Per arm ("arm" rows): items, empty outputs, tokens per forward on its non-empty items and the
    all-item metric (content tokens / total NFE, an empty output counts 0) with marginal CIs. Per
    pair ("difference" rows): both metrics' paired a - b, CIs and paired denominators."""
    rows = list(rows)
    kw = {"cell_key": cell_key, "n_resamples": n_resamples, "seed": seed}
    arms = list(dict.fromkeys(c for p in pairs for c in p))
    _check_scope([r for r in rows if cell_key(r) in set(arms)])
    out: list[dict[str, Any]] = []
    for arm in arms:
        arm_rows = [r for r in rows if cell_key(r) == arm]
        if not arm_rows:
            continue
        t = _boot(rows, {arm: 1.0}, "tpf", **kw)
        s = _boot(rows, {arm: 1.0}, "tpf_all_items", **kw)
        out.append(
            {
                "kind": "arm",
                "cell": arm,
                "n_items": len({r["item_id"] for r in arm_rows}),
                "n_empty": sum(1 for r in arm_rows if _empty_stats(r) == (1.0,)),
                "tpf": t.result.estimate if t.result else None,
                "tpf_ci_lo": t.result.ci_low if t.result else None,
                "tpf_ci_hi": t.result.ci_high if t.result else None,
                "tpf_n": t.n_rows[arm],
                "tpf_all_items": s.result.estimate if s.result else None,
                "tpf_all_items_ci_lo": s.result.ci_low if s.result else None,
                "tpf_all_items_ci_hi": s.result.ci_high if s.result else None,
                "tpf_all_items_n": s.n_rows[arm],
            }
        )
    present = {r["cell"] for r in out}
    for a, b in pairs:
        if a not in present or b not in present:
            continue
        t = difference_row(rows, a, b, "tpf", **kw)
        s = difference_row(rows, a, b, "tpf_all_items", **kw)
        out.append(
            {
                "kind": "difference",
                "cell": None,
                "comparison": t["comparison"],
                "tpf_difference": t["difference"],
                "tpf_ci_lo": t["ci_lo"],
                "tpf_ci_hi": t["ci_hi"],
                "tpf_n_paired": t["n_paired"],
                "tpf_null_a": t["null_a"],
                "tpf_null_b": t["null_b"],
                "tpf_all_items_difference": s["difference"],
                "tpf_all_items_ci_lo": s["ci_lo"],
                "tpf_all_items_ci_hi": s["ci_hi"],
                "tpf_all_items_n_paired": s["n_paired"],
            }
        )
    return out


EMPTY_COLUMNS = (
    "kind", "cell", "comparison", "n_items", "n_empty", "tpf", "tpf_ci_lo", "tpf_ci_hi", "tpf_n",
    "tpf_all_items", "tpf_all_items_ci_lo", "tpf_all_items_ci_hi", "tpf_all_items_n",
    "tpf_difference", "tpf_n_paired", "tpf_null_a", "tpf_null_b", "tpf_all_items_difference",
    "tpf_all_items_n_paired",
)  # fmt: skip


# --- agreement -----------------------------------------------------------------------------------


def _content_ids(row: Row) -> list[int]:
    ids = list(row["output_ids"])
    stops = set(row.get("stop_ids") or ())
    k = next((i for i, t in enumerate(ids) if t in stops), None)
    return ids if k is None else ids[: k + 1]


def agreement(joined_base: Sequence[Row], joined_other: Sequence[Row]) -> dict[str, Any]:
    """E3 (design §7): on the items both lists hold, the share with the same extracted answer
    (`mgsm_final_answer`, both present and equal) and with identical `output_ids` (whole, and
    through the first stop token). Rows must be joined (`output_ids`)."""
    from dllm_planners.scoring.extractors import same_number

    def by_item(rows: Sequence[Row]) -> dict[str, Row]:
        out: dict[str, Row] = {}
        for r in rows:
            item = str(r["item_id"])
            if item in out:
                raise ValueError(f"two rows for item {item!r}")
            out[item] = r
        return out

    base, other = by_item(joined_base), by_item(joined_other)
    common = sorted(set(base) & set(other))
    same = none = ident = ident_content = 0
    for i in common:
        x, y = base[i], other[i]
        ax, ay = _num(x.get("mgsm_final_answer")), _num(y.get("mgsm_final_answer"))
        if ax is None and ay is None:
            none += 1
        elif same_number(ax, ay):
            same += 1
        ident += list(x["output_ids"]) == list(y["output_ids"])
        ident_content += _content_ids(x) == _content_ids(y)
    n = len(common)

    def rate(k: int) -> float | None:
        return k / n if n else None

    return {
        "n_paired": n,
        "n_unpaired_base": len(set(base) - set(common)),
        "n_unpaired_other": len(set(other) - set(common)),
        "same_answer": same,
        "same_answer_rate": rate(same),
        "both_no_answer": none,
        "identical_output_ids": ident,
        "identical_output_ids_rate": rate(ident),
        "identical_content_ids": ident_content,
        "identical_content_ids_rate": rate(ident_content),
    }


AGREEMENT_COLUMNS = (
    "base", "other", "n_paired", "n_unpaired_base", "n_unpaired_other", "same_answer",
    "same_answer_rate", "both_no_answer", "identical_output_ids", "identical_output_ids_rate",
    "identical_content_ids", "identical_content_ids_rate",
)  # fmt: skip


# --- joins ---------------------------------------------------------------------------------------


def find_dataset(name: str, datasets_dir: Path) -> Path:
    for path in (datasets_dir / f"{name}.jsonl", datasets_dir / "gated" / f"{name}.jsonl"):
        if path.is_file():
            return path
    raise FileNotFoundError(f"dataset {name!r} not found in {datasets_dir} or its gated/")


def check_model_identity(joined: Iterable[Row]) -> None:
    """Refuse (ValueError, naming the model key and the conflicting values) rows in which one
    model key carries more than one base revision or more than one adapter fingerprint (None =
    no adapter, M0). A table pools the runs of one key (checkpoint 3 adds a tau sweep to
    checkpoint 1's tau = 0.9 rows), so an adapter replaced under the same registry key between
    checkpoints would otherwise be reported as one model."""
    seen: dict[str, dict[str, set[str | None]]] = {}
    for r in joined:
        model = r["manifest"]["model"]
        adapter = model.get("adapter")
        entry = seen.setdefault(str(model["key"]), {"revision": set(), "fingerprint": set()})
        entry["revision"].add(model.get("revision"))
        entry["fingerprint"].add(adapter.get("fingerprint") if adapter else None)
    problems = []
    for key, entry in sorted(seen.items()):
        for what, values in entry.items():
            if len(values) > 1:
                shown = sorted("None" if v is None else str(v) for v in values)
                problems.append(f"model {key!r} has several {what}s across the rows: {shown}")
    if problems:
        raise ValueError("; ".join(problems))


def join_rows(rows: Iterable[Row], runs_dir: Path, *, datasets_dir: Path) -> list[dict[str, Any]]:
    """Each items.csv row joined, by run id and item id, to its sample's `result.json` (`result`),
    its run manifest (`manifest`, `adapter` = the manifest's `model.adapter` or None, `stop_ids`)
    and its dataset record (`record`, a dict). Also sets `output_ids`, `output_text` (cut at the
    first stop token, the text the bench scores), `prompt_text` and `batch_fwd` (the batch's
    forwards, `totals.batch.batch_fwd`, None outside batched engines). Refuses a result whose
    sample id, a manifest whose run id or model, or a dataset whose sha256 does not match the
    row, a row whose `cell_id` differs from the manifest's `experiment.cell_id` (a stale
    items.csv), and a model key with several base revisions or adapter fingerprints
    (`check_model_identity`)."""
    from dllm_planners.data.io import read_dataset
    from dllm_planners.metrics.words import cut_at_stop
    from dllm_planners.trace import io as trace_io

    manifests: dict[str, dict[str, Any]] = {}
    datasets: dict[str, dict[str, Any]] = {}
    out = []
    for r in rows:
        run_id, item = str(r["run_id"]), str(r["item_id"])
        if run_id not in manifests:
            manifests[run_id] = trace_io.read_manifest(Path(runs_dir) / run_id)
        manifest = manifests[run_id]
        if manifest.get("run_id") != run_id or manifest["model"]["key"] != r["model"]:
            raise ValueError(f"{run_id}: manifest run id or model does not match items.csv")
        # a replaced adapter changes the cell id: a stale items.csv joined to a regenerated run
        # directory under the same run id would pass the identity check on the new manifest
        # while its metrics come from the old run
        manifest_cell = (manifest.get("experiment") or {}).get("cell_id")
        if manifest_cell is None or manifest_cell != r.get("cell_id"):
            raise ValueError(
                f"{run_id}: items.csv row has cell_id {r.get('cell_id')!r} but the run manifest "
                f"has {manifest_cell!r} (a stale items.csv, or a run directory regenerated "
                "under the same run id); rebuild items.csv"
            )
        name = str(r["dataset"])
        if name not in datasets:
            items, sha = read_dataset(find_dataset(name, Path(datasets_dir)))
            datasets[name] = {"sha": sha, "items": {i.id: i for i in items}}
        ds = datasets[name]
        if r.get("dataset_sha") is not None and ds["sha"] != r["dataset_sha"]:
            raise ValueError(
                f"dataset {name!r}: sha256 {ds['sha']} but items.csv has {r['dataset_sha']}"
            )
        if item not in ds["items"]:
            raise ValueError(f"dataset {name!r} has no item {item!r}")
        result = trace_io.read_result(Path(runs_dir) / run_id / "samples" / item)
        if result["sample_id"] != item:
            raise ValueError(f"{run_id}/{item}: result.json holds sample {result['sample_id']!r}")
        stop_ids = list(manifest["model"]["stop_ids"])
        _, text = cut_at_stop(result, set(stop_ids))
        batch = (result.get("totals") or {}).get("batch") or {}
        record = ds["items"][item]
        out.append(
            {
                **r,
                "result": result,
                "manifest": manifest,
                "record": {f: getattr(record, f) for f in record.__dataclass_fields__},
                "adapter": manifest["model"].get("adapter"),
                "stop_ids": stop_ids,
                "output_ids": list(result["output_ids"]),
                "output_text": text,
                "prompt_text": result.get("prompt_text"),
                "batch_fwd": batch.get("batch_fwd"),
            }
        )
    check_model_identity(out)
    return out


# --- E7, D2, E2 ----------------------------------------------------------------------------------


def tokens_seen(log_path: Path, step: int) -> int | None:
    """Sum of `tokens` (real prompt + target tokens; not `tokens_padded`) over the trainer's `train`
    records with step <= `step` (the last record of a step wins); None when the log is missing or a
    step in 1..`step` has no record."""
    log_path = Path(log_path)
    if not log_path.is_file():
        return None
    per_step: dict[int, int] = {}
    for line in log_path.read_text("utf-8").splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue  # a torn last line (the trainer drops it on resume)
        if rec.get("kind") == "train" and int(rec["step"]) <= step:
            per_step[int(rec["step"])] = int(rec["tokens"])
    if set(per_step) != set(range(1, step + 1)):
        return None
    return sum(per_step.values())


def _adapter_meta(rows: Sequence[Row], root: Path | None) -> dict[str, Any]:
    adapters = {json.dumps(r.get("adapter"), sort_keys=True) for r in rows if "adapter" in r}
    if len(adapters) != 1:
        return {"step": None, "horizon": None, "tokens_seen": None}
    adapter = json.loads(adapters.pop())
    if not adapter:
        return {"step": None, "horizon": None, "tokens_seen": None}
    step = adapter.get("step")
    horizon = seen = None
    if root is not None:
        path = Path(root) / adapter["path"]
        step_json = path / "step.json"
        if step_json.is_file():
            horizon = json.loads(step_json.read_text("utf-8")).get("horizon")
        if step is not None:
            seen = tokens_seen(path.parent / "log.jsonl", int(step))
    return {"step": step, "horizon": horizon, "tokens_seen": seen}


def e7_table(
    rows: Sequence[Row],
    *,
    artifacts_root: Path | None = None,
    metrics: Sequence[str] = ("tpf", "accuracy"),
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """E7 (Q4): per arm and checkpoint (25, 50, 75, 100 % of the horizon; 100 % is the final M1 or
    M2), the paired difference against M0 for each metric, with the checkpoint's step, horizon and
    training tokens seen (joined rows; see `tokens_seen`)."""
    rows = list(rows)
    out = []
    for arm in ("M1", "M2"):
        for pct in CHECKPOINT_PCTS:
            cell = arm if pct == 100 else f"{arm}-p{pct}"
            cell_rows = [r for r in rows if cell_key(r) == cell]
            if not cell_rows:
                continue
            meta = _adapter_meta(cell_rows, artifacts_root)
            for metric in metrics:
                d = difference_row(
                    rows, cell, "M0", metric, cell_key=cell_key, n_resamples=n_resamples, seed=seed
                )
                out.append({"arm": arm, "pct": pct, "cell": cell, **meta, **d})
    return out


def d2_table(
    rows: Sequence[Row],
    *,
    metrics: Sequence[str] = ("accuracy", "tpf"),
    reference: str = "M2",
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """D2 (design §6.2): the operating points (accuracy, tokens per forward) of M1 with each
    confidence scale, M1 and M2, side by side, and each scaled cell's paired difference against M2
    (does a scale reproduce M2's operating point, with paired uncertainty)."""
    rows = list(rows)
    scaled = sorted({c for r in rows if (c := cell_key(r)) and str(c).startswith("M1@cs")})
    cells = [*scaled, "M1", reference]
    kw = {"cell_key": cell_key, "n_resamples": n_resamples, "seed": seed}
    out = []
    for cell in cells:
        if not any(cell_key(r) == cell for r in rows):
            continue
        line: dict[str, Any] = {"cell": cell}
        for metric in metrics:
            b = _boot(rows, {cell: 1.0}, metric, **kw)
            line[metric] = b.result.estimate if b.result else None
            line[f"{metric}_ci_lo"] = b.result.ci_low if b.result else None
            line[f"{metric}_ci_hi"] = b.result.ci_high if b.result else None
            line[f"{metric}_n"] = b.n_rows[cell]
            if cell in scaled:
                d = difference_row(rows, cell, reference, metric, **kw)
                line[f"{metric}_minus_{reference}"] = d["difference"]
                line[f"{metric}_minus_{reference}_ci_lo"] = d["ci_lo"]
                line[f"{metric}_minus_{reference}_ci_hi"] = d["ci_hi"]
                line[f"{metric}_minus_{reference}_n_paired"] = d["n_paired"]
        out.append(line)
    return out


def _tau_of(cell: str) -> float:
    m = re.search(r"@tau([0-9.]+)", cell)
    return float(m.group(1)) if m else CORE_TAU


def _interp(points: Sequence[tuple[float, float]], x: float) -> float:
    pts = sorted(points)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:], strict=False):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    if len(pts) == 1 and pts[0][0] == x:
        return pts[0][1]
    raise ValueError(f"{x} outside the curve")


def e2_curves(
    rows: Sequence[Row],
    *,
    models: Sequence[str] = ("M0", "M1", "M2"),
    pairs: Sequence[tuple[str, str]] = DEFAULT_PAIRS,
    acc_metric: str = "accuracy",
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> dict[str, list[dict[str, Any]]]:
    """E2 (Q6): `points` = (tau, tokens per forward, accuracy) per model with marginal CIs, and
    `overlap` = accuracy linearly interpolated at the same tokens per forward, only inside the
    range every model covers (the overlap: max of the minima to min of the maxima), at the overlap
    ends and at every point inside it, with the pair differences. Descriptive: no interval on the
    interpolated values. Empty `overlap` when the ranges do not overlap."""
    rows = list(rows)
    kw = {"cell_key": cell_key, "n_resamples": n_resamples, "seed": seed}
    points: list[dict[str, Any]] = []
    curves: dict[str, list[tuple[float, float]]] = {}
    for model in models:
        cells = sorted(
            {
                c
                for r in rows
                if (c := cell_key(r)) and (c == model or c.startswith(f"{model}@tau"))
            },
            key=_tau_of,
        )
        for cell in cells:
            t = _boot(rows, {cell: 1.0}, "tpf", **kw).result
            a = _boot(rows, {cell: 1.0}, acc_metric, **kw).result
            points.append(
                {
                    "model": model,
                    "cell": cell,
                    "tau": _tau_of(cell),
                    "tpf": t.estimate if t else None,
                    "tpf_ci_lo": t.ci_low if t else None,
                    "tpf_ci_hi": t.ci_high if t else None,
                    "accuracy": a.estimate if a else None,
                    "accuracy_ci_lo": a.ci_low if a else None,
                    "accuracy_ci_hi": a.ci_high if a else None,
                }
            )
            if t and a:
                curves.setdefault(model, []).append((t.estimate, a.estimate))
    overlap: list[dict[str, Any]] = []
    if curves and all(m in curves for m in models):
        lo = max(min(x for x, _ in c) for c in curves.values())
        hi = min(max(x for x, _ in c) for c in curves.values())
        if lo <= hi:
            grid = sorted({lo, hi, *(x for c in curves.values() for x, _ in c if lo <= x <= hi)})
            for x in grid:
                line: dict[str, Any] = {"tpf": x}
                for m in models:
                    line[m] = _interp(curves[m], x)
                for a, b in pairs:
                    if a in line and b in line:
                        line[f"{a} - {b}"] = line[a] - line[b]
                overlap.append(line)
    return {"points": points, "overlap": overlap}


# --- eval audit ----------------------------------------------------------------------------------

AUDIT_SHEET_FIELDS = (
    "row_id", "question", "output_1", "output_2", "human_answer_1", "human_answer_2",
)  # fmt: skip
AUDIT_KEY_FIELDS = (
    "row_id", "item_id", "stratum", "inclusion_prob", "output_1_cell", "output_2_cell",
    "gold_answer", "auto_answer_1", "auto_answer_2", "auto_correct_1", "auto_correct_2",
    "row_digest",
)  # fmt: skip
AUDIT_KEY_NAME = "eval_audit_key.csv"
AUDIT_INCLUSION_NAME = "inclusion.json"
DISCORDANT, CONCORDANT = "discordant", "concordant"
NO_ANSWER = "none"
AUDIT_INSTRUCTIONS = """\
Blinded audit of MGSM answers (Nemotron Spanish fine-tune, design section 4).

Each row shows one question and two model outputs, in random order. For each output, write in
human_answer_1 / human_answer_2 the final numeric answer that output gives, or "none" if it gives
no final answer. Do not judge whether it is right: write what it says.
Number format: digits only, an optional leading "-", and "." as the decimal mark. No thousands
separators and no commas: write 1600 (not 1.600 or 1,600) and 3.5 (not 3,5).
Fill every row; leave no cell empty. Do not open the key folder.
"""
_HUMAN_NUMBER = re.compile(r"^-?\d+(?:\.\d+)?$")
_THOUSANDS_LIKE = re.compile(r"^-?\d{1,3}(?:[.,]\d{3})+$")


def git_ignored(path: Path) -> bool:
    """Whether git ignores `path` (`git check-ignore`, run in the repository root)."""
    from dllm_planners.models.registry import ROOT

    probe = subprocess.run(
        ["git", "check-ignore", "-q", str(Path(path).resolve())],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    return probe.returncode == 0


@dataclass(frozen=True)
class AuditPaths:
    sheet: Path
    instructions: Path
    key: Path
    inclusion: Path


def _fmt_num(value: Any) -> str:
    v = _num(value)
    if v is None:
        return ""
    return str(int(v)) if v.is_integer() else repr(v)


def audit_row_digest(question: str, output_1: str, output_2: str) -> str:
    """sha256 of one sheet row's question and its two outputs, in sheet order. Whitespace is
    collapsed first so a spreadsheet round trip (line endings, trailing blanks) does not change
    it. Row ids restart at r000 in every export, so the digest is what binds a labelled sheet to
    its own key."""
    parts = [" ".join(str(x or "").split()) for x in (question, output_1, output_2)]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


def _write_new_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_eval_audit(
    joined: Sequence[Row],
    a: str,
    b: str,
    *,
    n_concordant: int = 20,
    seed: int = SEED,
    out_dir: Path,
    key_dir: Path | None = None,
    cell_key: CellKey = cell_label,
    is_ignored: Callable[[Path], bool] | None = None,
    inputs: Sequence[Mapping[str, Any]] | None = None,
) -> AuditPaths:
    """The blinded audit of cells a and b (joined MGSM rows): every discordant item (the automatic
    accuracy differs) and `n_concordant` concordant items drawn with `random.Random(seed)`. Writes
    `out_dir/sheet.csv` and `INSTRUCTIONS.txt`, and in `key_dir` (apart from the sheet, and
    ignored by git: the key un-blinds the sheet) `eval_audit_key.csv` and `inclusion.json` (stratum
    sizes and inclusion probabilities). Refuses existing files. `is_ignored` defaults to
    `git_ignored`; `key_dir` to `<out_dir>-key/` (as `training/filter.py` `export_audit`).
    `inclusion.json` also records what the key belongs to, for `check_audit_key`: the run ids of
    a and b, the discordant item ids and `inputs` (e.g. the items.csv paths and sha256s)."""
    is_ignored = is_ignored or git_ignored
    out_dir = Path(out_dir)
    key_dir = Path(key_dir) if key_dir is not None else out_dir.with_name(out_dir.name + "-key")
    if key_dir.resolve() == out_dir.resolve() or out_dir.resolve() in key_dir.resolve().parents:
        raise ValueError("the key must go to a folder apart from the sheet's")
    if not is_ignored(key_dir / AUDIT_KEY_NAME):
        raise ValueError(f"{key_dir} is not ignored by git, and the key un-blinds the sheet")
    by_cell: dict[str, dict[str, Row]] = {a: {}, b: {}}
    for r in joined:
        cell = cell_key(r)
        if cell in by_cell and _num(r.get("mgsm_final_correct")) is not None:
            if r["item_id"] in by_cell[cell]:
                raise ValueError(f"two rows for item {r['item_id']!r} in cell {cell!r}")
            by_cell[cell][str(r["item_id"])] = r
    common = sorted(set(by_cell[a]) & set(by_cell[b]))
    if not common:
        raise ValueError(f"no item with an accuracy in both {a!r} and {b!r}")
    disc = [
        i
        for i in common
        if by_cell[a][i]["mgsm_final_correct"] != by_cell[b][i]["mgsm_final_correct"]
    ]
    conc = [i for i in common if i not in set(disc)]
    rng = random.Random(seed)
    drawn = sorted(rng.sample(conc, min(n_concordant, len(conc))))
    prob = {DISCORDANT: 1.0, CONCORDANT: (len(drawn) / len(conc)) if conc else None}
    picked = [(DISCORDANT, i) for i in disc] + [(CONCORDANT, i) for i in drawn]
    rng.shuffle(picked)
    sheet, key = [], []
    for k, (stratum, item) in enumerate(picked):
        order = [a, b] if rng.random() < 0.5 else [b, a]
        x, y = by_cell[order[0]][item], by_cell[order[1]][item]
        row_id = f"r{k:03d}"
        sheet.append(
            {
                "row_id": row_id,
                "question": x.get("prompt_text") or "",
                "output_1": x["output_text"],
                "output_2": y["output_text"],
                "human_answer_1": "",
                "human_answer_2": "",
            }
        )
        key.append(
            {
                "row_id": row_id,
                "item_id": item,
                "stratum": stratum,
                "inclusion_prob": repr(prob[stratum]),
                "output_1_cell": order[0],
                "output_2_cell": order[1],
                "gold_answer": x.get("gold_answer") or "",
                "auto_answer_1": _fmt_num(x.get("mgsm_final_answer")),
                "auto_answer_2": _fmt_num(y.get("mgsm_final_answer")),
                "auto_correct_1": _fmt_num(x.get("mgsm_final_correct")),
                "auto_correct_2": _fmt_num(y.get("mgsm_final_correct")),
                "row_digest": audit_row_digest(
                    sheet[-1]["question"], sheet[-1]["output_1"], sheet[-1]["output_2"]
                ),
            }
        )
    paths = AuditPaths(
        sheet=out_dir / "sheet.csv",
        instructions=out_dir / "INSTRUCTIONS.txt",
        key=key_dir / AUDIT_KEY_NAME,
        inclusion=key_dir / AUDIT_INCLUSION_NAME,
    )
    for p in (paths.sheet, paths.instructions, paths.key, paths.inclusion):
        if p.exists():
            raise FileExistsError(f"{p} exists; the audit files are frozen")
    out_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    _write_new_csv(paths.sheet, AUDIT_SHEET_FIELDS, sheet)
    _write_new_csv(paths.key, AUDIT_KEY_FIELDS, key)
    with paths.instructions.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(AUDIT_INSTRUCTIONS)
    runs = {c: sorted({str(r.get("run_id")) for r in by_cell[c].values()}) for c in (a, b)}
    inclusion = {
        "a": a,
        "b": b,
        "run_ids": runs,
        "inputs": [dict(x) for x in inputs] if inputs is not None else None,
        "discordant_items": disc,
        "seed": seed,
        "n_concordant": n_concordant,
        "n_paired": len(common),
        "strata": {
            DISCORDANT: {"population": len(disc), "sampled": len(disc), "probability": 1.0},
            CONCORDANT: {
                "population": len(conc),
                "sampled": len(drawn),
                "probability": prob[CONCORDANT],
            },
        },
    }
    with paths.inclusion.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(inclusion, indent=2) + "\n")
    return paths


@dataclass(frozen=True)
class AuditLabels:
    a: str
    b: str
    labels: list[dict[str, Any]]  # item_id, stratum, correct_a, correct_b
    inclusion: dict[str, dict[str, Any]]  # stratum -> population, sampled, probability
    extraction_disagreements: dict[str, int]  # cell -> human answer != extracted answer
    meta: dict[str, Any] | None = None  # the whole inclusion.json
    key_rows: list[dict[str, str]] | None = None


def _human_answer(text: str, where: str) -> float | None:
    t = text.strip()
    if not t:
        raise ValueError(f"{where}: unlabelled (write the answer, or {NO_ANSWER!r})")
    if t.lower() == NO_ANSWER:
        return None
    if _THOUSANDS_LIKE.fullmatch(t) or ("," in t and "." in t):
        raise ValueError(
            f"{where}: {text!r} is ambiguous (thousands separator or decimal mark?); write digits "
            "only, '.' as the decimal mark and no thousands separators (1600, 3.5)"
        )
    if not _HUMAN_NUMBER.fullmatch(t):
        raise ValueError(
            f"{where}: {text!r} is neither {NO_ANSWER!r} nor a number written with digits only "
            "and '.' as the decimal mark (1600, 3.5)"
        )
    return float(t)


def read_audit_labels(sheet_path: Path, key_path: Path) -> AuditLabels:
    """A labelled sheet un-blinded through its key (and the `inclusion.json` beside the key): per
    item the human correctness of a and b (human answer == gold), and per cell the outputs whose
    human answer differs from the extractor's (extraction errors, reported apart)."""
    from dllm_planners.scoring.extractors import same_number

    key_path = Path(key_path)
    with Path(sheet_path).open(encoding="utf-8", newline="") as fh:
        sheet_rows = list(csv.DictReader(fh))
    with key_path.open(encoding="utf-8", newline="") as fh:
        key = list(csv.DictReader(fh))
    for name, rows in (("sheet", sheet_rows), ("key", key)):
        ids = [r["row_id"] for r in rows]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"the {name} repeats row ids {dup[:5]}")
    sheet = {r["row_id"]: r for r in sheet_rows}
    inc = json.loads((key_path.parent / AUDIT_INCLUSION_NAME).read_text("utf-8"))
    a, b = inc["a"], inc["b"]
    if set(sheet) != {k["row_id"] for k in key}:
        raise ValueError("the sheet's rows are not the key's rows")
    labels, disagree = [], {a: 0, b: 0}
    for k in key:
        s = sheet[k["row_id"]]
        digest = audit_row_digest(s["question"], s["output_1"], s["output_2"])
        if k.get("row_digest") != digest:
            raise ValueError(
                f"row {k['row_id']}: the sheet's question and outputs do not match the key's "
                "digest (the sheet comes from another export, or its text was edited)"
            )
        gold = _num(k["gold_answer"]) if k["gold_answer"] else None
        correct: dict[str, int] = {}
        for slot in ("1", "2"):
            cell = k[f"output_{slot}_cell"]
            human = _human_answer(s[f"human_answer_{slot}"], f"row {k['row_id']} output {slot}")
            correct[cell] = int(same_number(human, gold))
            auto = _num(k[f"auto_answer_{slot}"]) if k[f"auto_answer_{slot}"] else None
            if not ((human is None and auto is None) or same_number(human, auto)):
                disagree[cell] += 1
        if set(correct) != {a, b}:
            raise ValueError(f"row {k['row_id']}: the key does not name {a!r} and {b!r}")
        labels.append(
            {
                "item_id": k["item_id"],
                "stratum": k["stratum"],
                "correct_a": correct[a],
                "correct_b": correct[b],
            }
        )
    return AuditLabels(a, b, labels, inc["strata"], disagree, meta=inc, key_rows=key)


def _input_shas(xs: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted(str(x.get("sha256")) for x in xs)


def check_audit_key(
    audit: AuditLabels,
    joined: Sequence[Row],
    *,
    inputs: Sequence[Mapping[str, Any]] | None = None,
    cell_key: CellKey = cell_label,
) -> None:
    """Refuse (ValueError) a key that does not belong to these rows: other run ids for a or b,
    other recorded inputs (items.csv sha256s), another discordant set, or a key row whose item,
    stratum or automatic correctness differs from the current rows. A key from an earlier
    evaluation over the same items (a pilot, an older M2) therefore never corrects a new run."""
    meta = audit.meta or {}
    a, b = audit.a, audit.b
    by_cell: dict[str, dict[str, Row]] = {a: {}, b: {}}
    for r in joined:
        cell = cell_key(r)
        if cell in by_cell and _num(r.get("mgsm_final_correct")) is not None:
            by_cell[cell][str(r["item_id"])] = r
    runs = {c: sorted({str(r.get("run_id")) for r in by_cell[c].values()}) for c in (a, b)}
    if meta.get("run_ids") != runs:
        raise ValueError(f"the audit key was drawn from runs {meta.get('run_ids')}, not {runs}")
    recorded = meta.get("inputs")
    if inputs is not None and recorded is not None:
        if _input_shas(recorded) != _input_shas(inputs):
            raise ValueError("the audit key was drawn from other items.csv files (sha256 differ)")
    common = sorted(set(by_cell[a]) & set(by_cell[b]))
    disc = [
        i
        for i in common
        if by_cell[a][i]["mgsm_final_correct"] != by_cell[b][i]["mgsm_final_correct"]
    ]
    if meta.get("discordant_items") != disc:
        raise ValueError("the audit key's discordant items are not the rows' discordant set")
    for k in audit.key_rows or []:
        item = k["item_id"]
        if item not in by_cell[a] or item not in by_cell[b]:
            raise ValueError(f"key row {k['row_id']}: item {item!r} is not in the current rows")
        want = DISCORDANT if item in set(disc) else CONCORDANT
        if k["stratum"] != want:
            raise ValueError(f"key row {k['row_id']}: stratum {k['stratum']!r}, rows say {want!r}")
        for slot in ("1", "2"):
            cell = k[f"output_{slot}_cell"]
            now = _fmt_num(by_cell[cell][item].get("mgsm_final_correct"))
            if k[f"auto_correct_{slot}"] != now:
                raise ValueError(
                    f"key row {k['row_id']}: automatic correctness of {cell} differs from the rows"
                )


def audit_corrected_difference(
    labels: Sequence[Mapping[str, Any]],
    inclusion: Mapping[str, Mapping[str, Any]],
    *,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    ci_level: float = 0.95,
) -> tuple[float, tuple[float, float]]:
    """The human-corrected paired accuracy difference a - b over the N paired items, stratum-
    weighted: sum_s (N_s / n_s) sum_{labelled i in s} (correct_a - correct_b) / N, with a two-phase
    percentile CI so the audit draw enters the interval. Every stratum with population > 0 needs
    exactly its `sampled` labels.

    Interval (our choice, not reviewed by a human): each replicate draws the stratum sizes from
    Multinomial(N, N_s / N) (phase 1, the item sampling that formed the strata) and, per stratum,
    the shares of d = -1, 0, +1 from Dirichlet(label counts + 1/2) (phase 2, the audit draw); the
    replicate is sum_s N*_s (share_+1 - share_-1) / N. A plain resample of the labels is
    degenerate when a stratum's labels are all equal (the expected case: 20 concordant labels with
    no flip give a concordant mean of exactly 0 in every replicate, so the audit would add no
    width although 0 flips in 20 do not rule out a flip rate near 17 %). The 1/2 pseudo-counts
    are the Jeffreys prior of a multinomial [hypothesis: a usual default for proportions, not
    checked here against a source]; it keeps a zero-count outcome possible in every replicate."""
    import numpy as np

    strata = sorted(inclusion)
    diffs: dict[str, list[float]] = {s: [] for s in strata}
    for lab in labels:
        s = lab["stratum"]
        if s not in diffs:
            raise ValueError(f"label in an unknown stratum {s!r}")
        diffs[s].append(float(lab["correct_a"]) - float(lab["correct_b"]))
    pops = {s: int(inclusion[s]["population"]) for s in strata}
    for s in strata:
        want = int(inclusion[s]["sampled"])
        if pops[s] > 0 and not diffs[s]:
            raise ValueError(f"no labels for the {s} stratum (population {pops[s]})")
        if len(diffs[s]) != want:
            raise ValueError(f"{s}: {len(diffs[s])} labels for {want} sampled items")
    n = sum(pops.values())
    if n == 0:
        raise ValueError("no paired items")
    used = [s for s in strata if pops[s] > 0]
    est = sum(pops[s] * float(np.mean(diffs[s])) for s in used) / n
    rng = np.random.default_rng(seed)
    probs = np.array([pops[s] / n for s in used])
    sizes = rng.multinomial(n, probs, size=n_resamples)  # phase 1: stratum sizes [B, S]
    reps = np.zeros(n_resamples)
    for j, s in enumerate(used):
        # phase 2: shares of d = -1, 0, +1 in the stratum ~ Dirichlet(label counts + 1/2)
        d = np.asarray(diffs[s])
        counts = np.array([np.sum(d == v) for v in (-1.0, 0.0, 1.0)], dtype=np.float64)
        if counts.sum() != d.size:
            raise ValueError(f"{s}: per-item differences must be -1, 0 or +1")
        shares = rng.dirichlet(counts + DIRICHLET_PRIOR, size=n_resamples)
        reps += sizes[:, j] * (shares[:, 2] - shares[:, 0])
    reps /= n
    alpha = (1 - ci_level) / 2
    lo, hi = np.quantile(reps, [alpha, 1 - alpha])
    return float(est), (float(lo), float(hi))


# --- FLORES+ rescoring on the extracted span -----------------------------------------------------

FLORES_KINDS = ("first_line", "after_label_line", "inline_label", "no_translation")
_WORD = None


def _word_re():
    global _WORD
    if _WORD is None:
        import regex

        _WORD = regex.compile(r"\p{L}+")
    return _WORD


def source_sentence(prompt_text: str) -> str:
    """The sentence to translate: the first line of the dataset prompt, after its label (as
    `reports/experiment_2_nemotron/checkpoint_1/flores_rescore.py` `source_sentence`)."""
    first = prompt_text.split("\n")[0]
    return first.split(":", 1)[1].strip()


def flores_items(joined: Sequence[Row], *, lexicon: Any = None) -> list[dict[str, Any]]:
    """Per joined FLORES+ row: the extractor's span and kind, chrF++ statistics of the extracted
    and official texts, word breaks (non_word + splice, broken_words@2 at its primary tau) and
    words inside the official and extracted spans, the extracted span's `\\p{L}+` words, the
    decode + commit forwards, and whether the output hit the cap inside the span. Every word of the
    output is scored (no FLORES newline cut) and the span selects them, as checkpoint 1 did."""
    from collections import Counter

    import dllm_planners.metrics.broken_words_v2 as bw
    from dllm_planners.analysis.broken_words_v2 import word_counts
    from dllm_planners.metrics.words import cut_at_stop
    from dllm_planners.scoring.flores import flores_cut, flores_text, score_hypotheses
    from dllm_planners.scoring.flores_extract import extract

    lexicon = lexicon or bw.get_lexicon()
    word = _word_re()
    items, hyps_ex, hyps_off, refs = [], {}, {}, {}
    for k, r in enumerate(joined):
        if r.get("benchmark") != "flores":
            raise ValueError(f"{r.get('run_id')}/{r['item_id']}: not a FLORES+ row")
        manifest, record = r["manifest"], r["record"]
        result = bw.ensure_char_spans(r["result"], manifest)
        stop = set(manifest["model"]["stop_ids"])
        _, text = cut_at_stop(result, stop)
        official = flores_text(result, manifest).hypothesis
        _, s0, e0 = flores_cut(text)
        ex = extract(text, source=source_sentence(record["text"]))
        # score every word: a sample id that is not a FLORES id turns the newline cut off
        scored = {**result, "sample_id": f"rescore-{result['sample_id']}"}
        wrows = [
            w
            for w in bw.score_sample(scored, manifest, lang=record["lang"], lexicon=lexicon)
            if w["kind"] == "word"
        ]

        def span(s: int, e: int, wrows: list = wrows) -> tuple[int, int]:
            acc: Counter = Counter()
            for w in wrows:
                if w["char_start"] >= s and w["char_end"] <= e:
                    acc.update(word_counts(w, w["tau"]))
            return int(acc["words"]), int(acc["non_word"]) + int(acc["splice"])

        ow, obr = span(s0, e0)
        xw, xbr = span(ex.start, ex.end)
        key = str(k)
        hyps_ex[key], hyps_off[key], refs[key] = ex.text, official, record["reference"]
        nfe_gen = _num(r.get("nfe_gen"))
        if nfe_gen is None:
            nfe_gen = float(r["nfe_decode"]) + float(r["nfe_commit"])
        items.append(
            {
                "row": r,
                "item_id": str(r["item_id"]),
                "lang": record["lang"],
                "kind": ex.kind,
                "changed": ex.text != official,
                "span_cut": result.get("stopped_by") == "length" and ex.end >= len(text.rstrip()),
                "cap_hit": result.get("stopped_by") == "length",
                "words": {"official": ow, "extracted": xw},
                "breaks": {"official": obr, "extracted": xbr},
                "out_words_extracted": len(word.findall(ex.text)),
                "nfe_gen": nfe_gen,
                "_key": key,
            }
        )
    for cut, hyps in (("extracted", hyps_ex), ("official", hyps_off)):
        stats = {x.item_id: x.chrf_stats for x in score_hypotheses(hyps, refs).rows}
        for it in items:
            it[f"chrf_{cut}_stats"] = tuple(float(v) for v in stats[it["_key"]])
    for it in items:  # the official cut recomputed here must be the one items.csv scored
        recorded = it["row"].get("chrf_stats")
        if recorded is not None and tuple(map(float, recorded)) != it["chrf_official_stats"]:
            raise ValueError(
                f"{it['row'].get('run_id')}/{it['item_id']}: official chrF++ statistics differ "
                "from items.csv"
            )
    for it in items:
        del it["_key"]
    return items


def _flores_stat_rows(items: Sequence[Mapping[str, Any]], cell_key: CellKey) -> list[dict]:
    """Rows for `_boot` from flores items: the extracted-span statistics under synthetic columns."""
    out = []
    for it in items:
        ow = it["out_words_extracted"]
        out.append(
            {
                **{k: v for k, v in it["row"].items() if k in ("model", "setting", "run_id")},
                "item_id": it["item_id"],
                "benchmark": "flores",
                "lang": it["lang"],
                "_cell": cell_key(it["row"]),
                "_chrf_ex": it["chrf_extracted_stats"],
                "_wb_ex": (float(it["breaks"]["extracted"]), float(it["words"]["extracted"])),
                "_fpw_ex": (it["nfe_gen"] / ow if ow else 0.0, 1.0 if ow else 0.0),
            }
        )
    return out


_FLORES_EX = {
    "chrf_extracted": MetricDef("chrf_extracted", C.chrf_metric, lambda r: r["_chrf_ex"]),
    "wb_extracted": MetricDef("wb_extracted", C.broken_words_per_100, lambda r: r["_wb_ex"]),
    "fpw_extracted": MetricDef(
        "fpw_extracted", lambda: C.pooled_ratio("ratio", name="fpw_extracted"),
        lambda r: r["_fpw_ex"],
    ),
}  # fmt: skip


def _ex_boot(stat_rows, weights, name, n_resamples, seed) -> _Boot:
    return _boot(
        stat_rows,
        weights,
        _FLORES_EX[name],
        cell_key=lambda r: r["_cell"],
        n_resamples=n_resamples,
        seed=seed,
    )


def flores_rescore(
    joined: Sequence[Row],
    *,
    cell_key: CellKey = cell_label,
    lexicon: Any = None,
    items: Sequence[Mapping[str, Any]] | None = None,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Per (cell, language): the extractor's kinds, changed texts, spans cut by the cap
    (`n_span_cut`) and all cap hits; corpus chrF++ on the official cut and on the extracted span;
    word breaks per 100 words (non_word + splice) and forwards per word (decode + commit forwards
    over the span's `\\p{L}+` words, mean over items with words) on both; marginal 95% CIs on the
    extracted-span metrics. Pass `items` (from `flores_items`) to reuse a scoring pass."""
    import numpy as np

    items = list(items) if items is not None else flores_items(joined, lexicon=lexicon)
    stat_rows = _flores_stat_rows(items, cell_key)
    groups: dict[tuple[Hashable, str], list[int]] = {}
    for k, it in enumerate(items):
        groups.setdefault((cell_key(it["row"]), it["lang"]), []).append(k)
    out = []
    for (cell, lang), idx in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        sel = [items[k] for k in idx]
        line: dict[str, Any] = {"cell": cell, "lang": lang, "n": len(sel)}
        for kind in FLORES_KINDS:
            line[f"n_{kind}"] = sum(1 for it in sel if it["kind"] == kind)
        line["n_changed"] = sum(1 for it in sel if it["changed"])
        line["n_span_cut"] = sum(1 for it in sel if it["span_cut"])
        line["n_cap_hits"] = sum(1 for it in sel if it["cap_hit"])
        for cut in ("official", "extracted"):
            m = np.stack([np.asarray(it[f"chrf_{cut}_stats"]) for it in sel])
            line[f"chrf_{cut}"] = float(C.chrf_f_score(m.sum(axis=0)[None, :])[0])
            br = sum(it["breaks"][cut] for it in sel)
            wd = sum(it["words"][cut] for it in sel)
            line[f"wb_{cut}"] = 100 * br / wd if wd else None
            line[f"words_{cut}"] = wd
        ratios = [
            it["nfe_gen"] / it["out_words_extracted"] for it in sel if it["out_words_extracted"]
        ]
        line["fpw_extracted"] = float(np.mean(ratios)) if ratios else None
        rows_g = [stat_rows[k] for k in idx]
        for name in _FLORES_EX:
            b = _ex_boot(rows_g, {cell: 1.0}, name, n_resamples, seed)
            line[f"{name}_ci_lo"] = b.result.ci_low if b.result else None
            line[f"{name}_ci_hi"] = b.result.ci_high if b.result else None
        out.append(line)
    return out


def flores_differences(
    items: Sequence[Mapping[str, Any]],
    pairs: Sequence[tuple[str, str]] = DEFAULT_PAIRS,
    *,
    cell_key: CellKey = cell_label,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Paired differences a - b on the extracted span (chrF++, word breaks, forwards per word), per
    language, with paired 95% CIs and denominators."""
    stat_rows = _flores_stat_rows(items, cell_key)
    cells = {r["_cell"] for r in stat_rows}
    out = []
    for lang in sorted({r["lang"] for r in stat_rows}):
        rows_l = [r for r in stat_rows if r["lang"] == lang]
        for a, b in pairs:
            if a not in cells or b not in cells:
                continue
            for name in _FLORES_EX:
                boot = _ex_boot(rows_l, C.difference(a, b), name, n_resamples, seed)
                res = boot.result
                out.append(
                    {
                        "lang": lang,
                        "comparison": f"{a} - {b}",
                        "metric": name,
                        "value_a": res.cell_values[a] if res else None,
                        "value_b": res.cell_values[b] if res else None,
                        "difference": res.estimate if res else None,
                        "ci_lo": res.ci_low if res else None,
                        "ci_hi": res.ci_high if res else None,
                        "n_paired": len(set(boot.stats[a]) & set(boot.stats[b])),
                    }
                )
    return out


__all__ = [
    "ARM_MODELS",
    "AUDIT_SHEET_FIELDS",
    "CORE_SETTING",
    "DEFAULT_PAIRS",
    "DELTA",
    "METRICS",
    "Q2_VERDICTS",
    "Q3_VERDICTS",
    "agreement",
    "audit_corrected_difference",
    "cell_label",
    "check_audit_key",
    "check_cells",
    "check_model_identity",
    "d2_table",
    "differences",
    "e2_curves",
    "e7_table",
    "empty_output_sensitivity",
    "export_eval_audit",
    "flores_differences",
    "flores_items",
    "flores_rescore",
    "join_rows",
    "q2",
    "q2_verdict",
    "q3",
    "q3_verdict",
    "read_audit_labels",
    "side_by_side",
    "tokens_seen",
]
