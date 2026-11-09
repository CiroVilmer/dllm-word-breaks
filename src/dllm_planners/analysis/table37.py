"""Table 37 (the paper's only decision label) and the checkpoint-0 power recompute, from items rows
(`analysis/items.py`, `results/<exp>/items.csv`). Spec: `specs/comparison_experiment/worker/
prompt-final.md` "Decision and statistics" and "Power recompute"; spec-final §2.8 and Q3a.2;
preregistration §4. Research note: vault/10-research/investigations/2026-11-08-launch-readiness.md
(plan 2026-11-08-launch-readiness, Task 6). [hypothesis: not reviewed by a human.]

- Contrast (spec-final Q3a.2): Fast-dLLM v2, broken words per 100 words (`broken_words@2`
  `bw_broken / bw_words`), (BW_es(k_high) - BW_es(k_low)) - (BW_en(k_high) - BW_en(k_low)),
  built with `QUESTIONS["Q3a.2"].build`. "Pooled" = 100 x sum broken / sum words over the UNION
  of the items of MGSM, FLORES+ and IFEval per cell, recomputed on every resample (Ciro,
  2026-11-08, decision 5); the per-benchmark contrasts are printed beside it, descriptive.
  [hypothesis: the pooled rate weighs each benchmark by its scored words, so long-output
  benchmarks dominate it; measurable on the pilot from the per-benchmark rows.]
- Cells: one setting per k, the plain top-k cell of the model (`rate_kind` topk, co-reveal
  grouping; grouping arms at the same k are left out). Zero or several such settings raise
  (e.g. batch 16 and batch 8 cells both present).
- Bootstrap: paired over items (the `pair` id, so es and en of an item are drawn together),
  stratified by benchmark (every resample keeps each benchmark's draw count), 10,000
  resamples, seed 0 (`contrasts.bootstrap_contrast(strata=...)`).
- Label (pooled row only; prompt-final: "the only label in the whole deliverable"): `decide`
  with precedence "no-first", margin 1: "no" if the 90% CI is strictly inside (-1, +1), else
  "yes" if the 95% CI is above 0, "reverse" if below 0, else "inconclusive".
  `effect_below_delta` marks "No (effect below delta)". Per-benchmark rows carry no label.
- Validation status per language (`validation_status`): "validated" iff table 36 gives
  precision >= 0.80 and Cohen's kappa >= 0.60 in that language; "failed validation" when
  labels exist and a bar is missed; "unvalidated" without labels. `exploratory` is True when
  either language failed (prompt-final: "the label is exploratory"). Recall is never read.
- Zipf tau: the rows' `bw_tau` must equal `tau` (1.5 primary, 2.0 sensitivity); rows of the
  other tau are rebuilt from the stored broken_words@2 rows with `items.rows_at_tau`, never
  rescored.
- Power recompute (`power_recompute`): on the pilot rows (split "pilot"), the same stratified
  bootstrap twice: at the pilot sizes (`se_pilot_pooled`) and with `draw_sizes` = the main n
  per benchmark (MGSM 200, FLORES+ 962, IFEval 491), which gives the SE at the main n
  (`se_full`) including the shift of word weights between benchmarks. For a single stratum this
  is preregistration §4 rule 1, SE_boot x sqrt(n_pilot / n_main) [measured on synthetic rows:
  within 3%, tests/unit/test_table37.py; a hypothesis for real pilot rows]. SDE = (z_{1-alpha/
  (2m)} + z_0.80) x se_full (spec-final §2.8) at m = 1 and m = 5 (the Q3a.2 family), and the
  "No" reach (z_0.95 + z_0.90) x se_full. Printed beside the margin of 1; it stops nothing.
"""

from __future__ import annotations

import csv
import io
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from dllm_planners.analysis import contrasts as C
from dllm_planners.analysis.items import contrast_rows_pooled

MARGIN = 1.0  # broken words per 100 words
STRATA = ("mgsm", "flores", "ifeval")
MAIN_DRAW_SIZES: dict[str, int] = {"mgsm": 200, "flores": 962, "ifeval": 491}
HOLM_M = 5  # Q3a.2 family (model x benchmark), spec-final Q3a.2
PRECISION_BAR = 0.80
KAPPA_BAR = 0.60
LANGS = ("es", "en")
QUESTION = C.QUESTIONS["Q3a.2"]

TABLE_COLUMNS = (
    "scope",
    "model",
    "setting_low",
    "setting_high",
    "tau",
    "estimate",
    "ci90_low",
    "ci90_high",
    "ci95_low",
    "ci95_high",
    "se",
    "n_pairs",
    "n_dropped_null",
    "n_dropped_unpaired",
    "label",
    "effect_below_delta",
    "reason",
    "exploratory",
    "validation_es",
    "validation_en",
    "n_resamples",
    "seed",
    "margin",
)
SDE_COLUMNS = (
    "contrast",
    "model",
    "setting_low",
    "setting_high",
    "tau",
    "estimate_pilot",
    "se_pilot_pooled",
    "se_full",
    "sde_m1",
    "sde_m5",
    "holm_m",
    "no_reach",
    "margin",
    "n_pilot",
    "n_full",
    "n_pilot_by_stratum",
    "n_full_by_stratum",
    "n_dropped_null",
    "n_resamples",
    "seed",
)

Status = Literal["unvalidated", "validated", "failed validation"]


def validation_status(precision: float | None, kappa: float | None) -> Status:
    """prompt-final "Validation status of the metric": "validated" iff precision >= 0.80 and
    kappa >= 0.60 (both bars inclusive); "failed validation" when both exist and either is
    below its bar; "unvalidated" when either is missing (no human labels yet)."""
    if precision is None or kappa is None:
        return "unvalidated"
    if precision >= PRECISION_BAR and kappa >= KAPPA_BAR:
        return "validated"
    return "failed validation"


def _setting(rows: Sequence[Mapping[str, Any]], model: str, k: int) -> str:
    found = {
        r["setting"]
        for r in rows
        if r["model"] == model
        and r["rate_kind"] == "topk"
        and r["k"] == k
        and r["grouping_rule"] in (None, "co-reveal")
    }
    if len(found) != 1:
        raise ValueError(
            f"{model} k={k}: need exactly one plain top-k (co-reveal) setting, found "
            f"{sorted(found) or 'none'}"
        )
    return found.pop()


def _select(
    rows: Iterable[Mapping[str, Any]], *, model: str, k_low: int, k_high: int, tau: float
) -> tuple[list[Mapping[str, Any]], str, str]:
    rows = list(rows)
    low, high = _setting(rows, model, k_low), _setting(rows, model, k_high)
    picked = [
        r
        for r in rows
        if r["model"] == model and r["setting"] in (low, high) and r["lang"] in LANGS
    ]
    taus = {r["bw_tau"] for r in picked if r["bw_words"] is not None}
    if taus - {float(tau)}:
        raise ValueError(
            f"rows carry broken words at Zipf tau {sorted(taus)}, not {tau}: rebuild them with "
            "items.rows_at_tau (scripts/table37.py --tau does)"
        )
    return picked, low, high


def _weights(model: str, low: str, high: str) -> dict:
    return QUESTION.build(
        k_es=(model, high, "es"),
        k1_es=(model, low, "es"),
        k_en=(model, high, "en"),
        k1_en=(model, low, "en"),
    )


def _bootstrap(rows, *, model, low, high, n_resamples, seed, draw_sizes=None):
    out, strata, dropped = contrast_rows_pooled(rows, "broken_per_100")
    if not out:
        return None, strata, dropped
    result = C.bootstrap_contrast(
        out,
        _weights(model, low, high),
        C.broken_words_per_100(),
        n_resamples=n_resamples,
        seed=seed,
        strata=strata,
        draw_sizes=draw_sizes,
    )
    return result, strata, dropped


def table37(
    rows: Iterable[Mapping[str, Any]],
    *,
    model: str,
    k_low: int,
    k_high: int,
    tau: float,
    n_resamples: int = C.N_RESAMPLES,
    seed: int = C.BOOT_SEED,
    validation: Mapping[str, Mapping[str, float | None]] | None = None,
) -> list[dict[str, Any]]:
    """Rows `pooled`, `mgsm`, `flores`, `ifeval` (module doc). A benchmark without rows gives a
    row with n_pairs 0 and null numbers. `validation`: {lang: {"precision": p, "kappa": k}}
    from table 36; a language absent is "unvalidated". Pilot rows (split "pilot") raise: the 50
    pilot items per benchmark stay out of the main analysis (prompt-final "Data")."""
    picked, low, high = _select(rows, model=model, k_low=k_low, k_high=k_high, tau=tau)
    if any(r["split"] == "pilot" for r in picked):
        raise ValueError(
            "table 37 is computed on main rows; pilot rows (split 'pilot') are refused"
        )
    status = {
        lang: validation_status(
            (validation or {}).get(lang, {}).get("precision"),
            (validation or {}).get(lang, {}).get("kappa"),
        )
        for lang in LANGS
    }
    exploratory = "failed validation" in status.values()
    out = []
    for scope in ("pooled", *STRATA):
        part = picked if scope == "pooled" else [r for r in picked if r["benchmark"] == scope]
        res, _, dropped = _bootstrap(
            part, model=model, low=low, high=high, n_resamples=n_resamples, seed=seed
        )
        row: dict[str, Any] = dict.fromkeys(TABLE_COLUMNS)
        row.update(
            scope=scope,
            model=model,
            setting_low=low,
            setting_high=high,
            tau=float(tau),
            n_pairs=0,
            n_dropped_null=dropped,
            n_dropped_unpaired=0,
            exploratory=exploratory,
            validation_es=status["es"],
            validation_en=status["en"],
            n_resamples=n_resamples,
            seed=seed,
            margin=MARGIN,
        )
        if res is not None:
            row.update(
                estimate=res.estimate,
                ci90_low=res.eq_low,
                ci90_high=res.eq_high,
                ci95_low=res.ci_low,
                ci95_high=res.ci_high,
                se=res.se,
                n_pairs=res.n_units,
                n_dropped_unpaired=len(set().union(*res.dropped.values())),
            )
            if scope == "pooled":
                dec = C.decide(res, QUESTION.yes_when, delta=MARGIN, precedence="no-first")
                row.update(
                    label=dec.label.value,
                    effect_below_delta=dec.effect_below_delta,
                    reason=dec.reason,
                )
        out.append(row)
    return out


def power_recompute(
    pilot_rows: Iterable[Mapping[str, Any]],
    *,
    model: str,
    k_low: int,
    k_high: int,
    tau: float,
    draw_sizes: Mapping[str, int] = MAIN_DRAW_SIZES,
    n_resamples: int = C.N_RESAMPLES,
    seed: int = C.BOOT_SEED,
    holm_m: int = HOLM_M,
) -> dict[str, Any]:
    """SDE of the pooled table 37 contrast at the main n from the pilot's stratified bootstrap
    SE (module doc). The strata present must be exactly `draw_sizes`' (a stratum without a draw
    size would silently keep its pilot n), and every selected row must be a pilot row."""
    picked, low, high = _select(pilot_rows, model=model, k_low=k_low, k_high=k_high, tau=tau)
    splits = {r["split"] for r in picked}
    if splits != {"pilot"}:
        raise ValueError(f"power recompute needs pilot rows only (split 'pilot'), got {splits}")
    kw = {"model": model, "low": low, "high": high, "n_resamples": n_resamples, "seed": seed}
    pilot, strata, dropped = _bootstrap(picked, **kw)
    present = set(strata.values())
    if pilot is None or present != set(draw_sizes):
        raise ValueError(
            f"pilot strata {sorted(present)} differ from the draw_sizes strata {sorted(draw_sizes)}"
        )
    full, _, _ = _bootstrap(picked, draw_sizes=dict(draw_sizes), **kw)
    if pilot.se is None or full.se is None:
        raise ValueError("undefined bootstrap SE (too few defined replicates)")
    m1 = C.sde_from_se(full.se, n_tests=1)
    mh = C.sde_from_se(full.se, n_tests=holm_m)
    return {
        "contrast": "Q3a.2 pooled, es minus en, k_high minus k_low",
        "model": model,
        "setting_low": low,
        "setting_high": high,
        "tau": float(tau),
        "estimate_pilot": pilot.estimate,
        "se_pilot_pooled": pilot.se,
        "se_full": full.se,
        "sde_m1": m1.sde,
        "sde_m5": mh.sde,
        "holm_m": holm_m,
        "no_reach": m1.no_reach,
        "margin": MARGIN,
        "n_pilot": pilot.n_units,
        "n_full": sum(full.strata_sizes.values()),
        "n_pilot_by_stratum": json.dumps(pilot.strata_items, sort_keys=True),
        "n_full_by_stratum": json.dumps(full.strata_sizes, sort_keys=True),
        "n_dropped_null": dropped,
        "n_resamples": n_resamples,
        "seed": seed,
    }


# --- output ------------------------------------------------------------------------------------


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Path:
    """UTF-8 CSV, null -> empty, written through a temp file and a rename."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_cell(row[c]) for c in columns])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(buf.getvalue(), encoding="utf-8", newline="")
    os.replace(tmp, path)
    return path


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}"


def _ci(lo: float | None, hi: float | None) -> str:
    return "n/a" if lo is None or hi is None else f"[{lo:+.2f}, {hi:+.2f}]"


def label_text(row: Mapping[str, Any]) -> str:
    """The printed label: "No (effect below delta)" for that variant, "(exploratory)" after any
    label when a language failed validation; empty for descriptive rows."""
    if row["label"] is None:
        return ""
    text = row["label"].capitalize()
    if row["effect_below_delta"]:
        text += " (effect below delta)"
    if row["reason"]:
        text += f" ({row['reason']})"
    if row["exploratory"]:
        text += " (exploratory)"
    return text


def markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    first = rows[0]
    lines = [
        f"Table 37: {first['model']} {first['setting_high']} vs {first['setting_low']}, rise in "
        "broken words per 100 words, Spanish minus English (Q3a.2).",
        "",
        "| Scope | Estimate | 90% CI | 95% CI | Pairs | Label | Validation |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['scope']} | {_num(r['estimate'])} | {_ci(r['ci90_low'], r['ci90_high'])} | "
            f"{_ci(r['ci95_low'], r['ci95_high'])} | {r['n_pairs']} | {label_text(r)} | "
            f"es: {r['validation_es']}, en: {r['validation_en']} |"
        )
    dropped = ", ".join(f"{r['scope']} {r['n_dropped_null']}" for r in rows)
    lines += [
        "",
        f"Zipf tau {first['tau']}; paired bootstrap stratified by benchmark, "
        f"{first['n_resamples']} resamples, seed {first['seed']}; margin {first['margin']:g} "
        "broken word per 100 words. Only the pooled row is labelled (No first, then Yes, "
        "Reverse, Inconclusive); the per-benchmark rows are descriptive. Rows dropped for null "
        f"broken words: {dropped}.",
    ]
    return "\n".join(lines) + "\n"


def sde_lines(power: Mapping[str, Any]) -> list[str]:
    """The printed lines; the first is "SDE m=1: x.xx vs margin 1" (prompt-final)."""
    return [
        f"SDE m=1: {power['sde_m1']:.2f} vs margin {power['margin']:g}",
        f"SDE m={power['holm_m']} (Holm, Q3a.2 family): {power['sde_m5']:.2f}",
        f"No reach (z0.95 + z0.90) x SE: {power['no_reach']:.2f}",
        f"SE pilot {power['se_pilot_pooled']:.4f} -> SE at main n {power['se_full']:.4f} "
        f"(pilot {power['n_pilot_by_stratum']}, main {power['n_full_by_stratum']})",
    ]


__all__ = [
    "MAIN_DRAW_SIZES",
    "MARGIN",
    "SDE_COLUMNS",
    "TABLE_COLUMNS",
    "label_text",
    "markdown",
    "power_recompute",
    "sde_lines",
    "table37",
    "validation_status",
    "write_csv",
]
