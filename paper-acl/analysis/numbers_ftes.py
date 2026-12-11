"""Numbers of section 7 (RQ4): the Spanish LoRA fine-tune of Nemotron-Labs-Diffusion-3B (ft-es).

M0 = base model, M1 = adapter trained with the standard diffusion loss, M2 = adapter trained with
the PARD-aligned loss. Every key starts with `ft.`.

Sources (paths relative to the data root, the main checkout):
- checkpoint 1 (MGSM-es, MGSM-en, data-size curve E7, confidence-scale control D2): the report of
  record `results/ft-es/checkpoint-1/tables/report-20261205T183436Z/*.csv` (written by
  `scripts/ft_report.py`, paired bootstrap over items, 10,000 resamples, seed 0);
- checkpoint 2 (FLORES+ en->es): `results/ft-es/checkpoint-2/tables/report-20261205T213740Z/*.csv`;
- wall clock: `results/ft-es/speed/phase2-b32/` and `phase2-b1/` (`scripts/speed_report.py`);
- training facts: `results/ft-es/training/runs/<arm>/manifest.json`, the data manifests in
  `results/ft-es/data/data/`, and the training note `vault/30-experiments/2026-12-04-ft-es-training.md`;
- AR-mode gate (test X1): `results/ft-es/checkpoint-1/adapter_acceptance.json` and RESULT.md.

Tokens per forward (checked against items.csv in `register`): the mean over items of the per-item
ratio `tpf_content` = n_content / nfe_to_last_content (content tokens over the forwards up to the
last content token; `analysis/ft_es.py` docstring, metric `tpf`). It is NOT the ratio of sums
sum(n_content) / sum(nfe_to_last_content), which gives 2.22 / 2.63 / 2.90 on MGSM-es and is
registered apart as `ft.tpf.pooled.*` and `ft.dtpf.pooled.*` (exploratory: no published file).

Added after review round 1 (SYNTHESIS Part B rows 25-33 and 43): the registered checks and their
verdict flags (`ft.dtpf.m2-m1.*`, `ft.q.*`), the unique training tokens (`ft.data.tokens*`, from
`datasets/ft-es/train-v1.jsonl`, checked against the training log), epochs at each curve point,
word-break differences (`ft.dwb.*`), the M0 repeat (`ft.m0repro.*`), FLORES+ under the first-line
cut (`ft.chrf.first.*`), validation loss and divergence flags (`ft.val.*`), wall-clock details
(`ft.clock.mem.*`, `ft.clock.merged.identical.*`) and the cost of checkpoint 2 (`ft.cost.cp2`).

Where a published CSV holds a number it is a `cell`; only what no CSV holds is computed here
from `results/ft-es-c1-*/items.csv` (curve marginal CIs, relative NFE change, word breaks with the
non_word + splice definition, the gate totals). No number here has been reviewed by a human.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paperlib import (  # noqa: E402
    Registry,
    RegistryError,
    load_items,
    paired_bootstrap,
    sha256_file,
)

# --------------------------------------------------------------------------- constants

BASE = "nemotron-labs-diffusion-3b"
MODEL_KEYS = {"m0": BASE, "m1": f"{BASE}-ft-m1", "m2": f"{BASE}-ft-m2"}
REPORT_LABEL = {"m0": "M0", "m1": "M1", "m2": "M2"}
CORE_SETTING = "ptau0.9-b32"
EXP_MGSM = {"es": "ft-es-c1-mgsm-es", "en": "ft-es-c1-mgsm-en"}

C1 = "results/ft-es/checkpoint-1/tables/report-20261205T183436Z"
C2 = "results/ft-es/checkpoint-2/tables/report-20261205T213740Z"
C1_RESULT = "results/ft-es/checkpoint-1/RESULT.md"
GATE_JSON = "results/ft-es/checkpoint-1/adapter_acceptance.json"
E7_SHARE = "reports/experiment_3_ft_es/checkpoint_1/data/e7_share.csv"
TRAIN_MANIFEST = "results/ft-es/training/runs/{arm}/manifest.json"
PROMPTS_COUNTS = "results/ft-es/data/data/prompts-v1.counts.json"
FILTER_MANIFEST = "results/ft-es/data/data/filter-v1.manifest.json"
TRAIN_NOTE = "vault/30-experiments/2026-12-04-ft-es-training.md"
SPEED = "results/ft-es/speed/phase2-{b}"
Q2_CSV = f"{C1}/q2.csv"
Q3_CSV = f"{C1}/mgsm-en_q3.csv"
PREREG = "specs/ft_es_experiment/preregistration.md"
TRAIN_SET = "datasets/ft-es/train-v1.jsonl"
VAL_SET = "datasets/ft-es/val-v1.jsonl"
TRAIN_SHA = "results/ft-es/data/data/train-v1.jsonl.sha256"
TRAIN_LOG = "results/ft-es/training/runs/{arm}/log.jsonl"
TRAIN_OUT = "results/ft-es/training/logs/train-{arm}-out.txt"
CHAIN_LOG = "results/ft-es/training/logs/s2s3-chain.txt"
C2_COST = "results/ft-es/checkpoint-2/COST.md"
C2_RUNLOG = "results/ft-es/checkpoint-2/RUNLOG.md"
NEMO_A = "nemo-a-mgsm"
Q2_WITHIN = "more_tpf_quality_within_margin"  # verdict names of analysis/ft_es.py
Q3_NONE = "no_detectable_forgetting"

N_RESAMPLES = 10_000
SEED = 0
CURVE_PCTS = (25, 50, 75, 100)

# speed_report config ids (results/ft-es/speed/phase2-*/speed.csv); reference = M0 peft-fp32 all/keep
CFG = {
    "m0": f"{BASE},lora_impl=peft-fp32,decode_rows=all,finished_rows=keep",
    "unmerged": f"{BASE}-ft-m2,lora_impl=peft-fp32,decode_rows=all,finished_rows=keep",
    "merged": f"{BASE}-ft-m2,lora_impl=merged-bf16,decode_rows=all,finished_rows=keep",
    "fused": f"{BASE}-ft-m2,lora_impl=fused-bf16,decode_rows=all,finished_rows=keep",
    "m0active": f"{BASE},lora_impl=peft-fp32,decode_rows=active,finished_rows=keep",
}
LABEL = {
    "unmerged": "M2 peft-fp32 all/keep",
    "merged": "M2 merged-bf16 all/keep",
}

# --------------------------------------------------------------------------- per-item functions


def _f(text: Any) -> float | None:
    if text is None or str(text).strip() == "":
        return None
    return float(text)


def tpf_item(row: Mapping[str, Any]) -> float | None:
    """Tokens per forward of one answer: n_content / nfe_to_last_content (None on an empty
    output, which the report drops). Equals the items.csv column `tpf_content`."""
    n, fw = _f(row.get("n_content")), _f(row.get("nfe_to_last_content"))
    if n is None or fw is None or n <= 0 or fw <= 0:
        return None
    return n / fw


def mean_tpf(rows: Sequence[Mapping[str, Any]]) -> float:
    """Mean over items of the per-item tokens per forward (the report's `tpf`)."""
    vals = [v for v in (tpf_item(r) for r in rows) if v is not None]
    if not vals:
        raise RegistryError("mean_tpf: no non-empty output")
    return float(np.mean(vals))


def accuracy(rows: Sequence[Mapping[str, Any]]) -> float:
    """MGSM accuracy in percent from `mgsm_final_correct` (the `final_answer` extractor)."""
    return 100.0 * float(np.mean([float(r["mgsm_final_correct"]) for r in rows]))


def word_breaks_per_100(rows: Sequence[Mapping[str, Any]]) -> float:
    """Pooled word breaks per 100 words: 100 * sum(bw_non_word + bw_splice) / sum(bw_words)."""
    num = sum(float(r["bw_non_word"] or 0) + float(r["bw_splice"] or 0) for r in rows)
    den = sum(float(r["bw_words"] or 0) for r in rows)
    if den <= 0:
        raise RegistryError("word_breaks_per_100: no scored words")
    return 100.0 * num / den


def gain_share(d_part: float, d_full: float) -> float:
    """Share of the final gain reached by a partial-data checkpoint: d_part / d_full."""
    if d_full == 0:
        raise RegistryError("gain_share: final gain is zero")
    return d_part / d_full


def aligned(
    a: Sequence[Mapping[str, Any]],
    b: Sequence[Mapping[str, Any]],
    value: Callable[[Mapping[str, Any]], float | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Values of two cells paired by `item_id`; items where either value is missing are dropped."""
    va = {r["item_id"]: value(r) for r in a}
    vb = {r["item_id"]: value(r) for r in b}
    ids = sorted(i for i in va.keys() & vb.keys() if va[i] is not None and vb[i] is not None)
    return np.array([va[i] for i in ids], dtype=float), np.array([vb[i] for i in ids], dtype=float)


def mean_ci(
    x: np.ndarray, *, n_resamples: int = N_RESAMPLES, seed: int = SEED
) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap CI over items."""
    x = np.asarray(x, dtype=float)
    return paired_bootstrap(
        lambda idx: float(x[idx].mean()), len(x), n_resamples=n_resamples, seed=seed
    )


def paired_diff_ci(
    a: np.ndarray, b: np.ndarray, *, n_resamples: int = N_RESAMPLES, seed: int = SEED
) -> tuple[float, float, float]:
    """mean(a) - mean(b) over paired items, with a paired percentile bootstrap CI."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise RegistryError("paired_diff_ci: unpaired vectors")
    return paired_bootstrap(
        lambda idx: float(a[idx].mean() - b[idx].mean()), len(a), n_resamples=n_resamples, seed=seed
    )


def relative_change_ci(
    a: np.ndarray, b: np.ndarray, *, n_resamples: int = N_RESAMPLES, seed: int = SEED
) -> tuple[float, float, float]:
    """100 * (mean(a) / mean(b) - 1) over paired items, with a paired percentile bootstrap CI."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)

    def stat(idx: np.ndarray) -> float:
        return float(100.0 * (a[idx].mean() / b[idx].mean() - 1.0))

    return paired_bootstrap(stat, len(a), n_resamples=n_resamples, seed=seed)


def gate_totals(record: Mapping[str, Any], test: str = "x1") -> tuple[int, int]:
    """(identical, total) outputs of one acceptance test, summed over adapters and batch sizes."""
    block = record["tests"][test]
    ident = total = 0
    for key in record["adapter_keys"]:
        for bs in ("b1", "b32"):
            ident += int(block[key][bs]["n_identical"])
            total += int(block[key][bs]["n"])
    return ident, total


def verdict_flag(verdict: str, yes: str) -> int:
    """1 when the CSV verdict is the one that rules the loss out (`yes`), else 0."""
    return int(verdict.strip() == yes)


def token_split(lines: Iterable[str]) -> tuple[int, int, int, dict[str, int]]:
    """(examples, prompt tokens, answer tokens, tokens per example id) of a train-v1-style JSONL:
    prompt tokens = len(prompt_ids) (chat template included), answer = len(target_ids)."""
    by_id: dict[str, int] = {}
    prompt = answer = 0
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        if r["id"] in by_id:
            raise RegistryError(f"token_split: duplicate example id {r['id']}")
        p, a = len(r["prompt_ids"]), len(r["target_ids"])
        by_id[r["id"]] = p + a
        prompt += p
        answer += a
    return len(by_id), prompt, answer, by_id


def log_token_mismatches(
    log_rows: Iterable[Mapping[str, Any]], tok_by_id: Mapping[str, int]
) -> int:
    """Training steps whose logged `tokens` differ from the sum over the dataset tokens of the
    step's `example_ids` (0 when the log and the dataset agree exactly)."""
    bad = 0
    for r in log_rows:
        if r.get("kind") != "train":
            continue
        if int(r["tokens"]) != sum(tok_by_id[i] for i in r["example_ids"]):
            bad += 1
    return bad


def epochs_at(step: float, batch: float, n_train: float) -> float:
    """Passes over the training set after `step` updates of `batch` sequences each."""
    if n_train <= 0:
        raise RegistryError("epochs_at: empty training set")
    return step * batch / n_train


def val_points(log_text: str) -> dict[int, Mapping[str, Any]]:
    """Validation records (`kind == val`) of a training log.jsonl, by step."""
    out: dict[int, Mapping[str, Any]] = {}
    for line in log_text.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("kind") == "val":
            out[int(r["step"])] = r
    return out


def chain_hours(text: str, arm: str) -> float:
    """Wall-clock hours from `train <arm> start` to `train <arm> exit=` in the chain log."""
    start = re.search(rf"^\[(\S+)\] train {arm} start", text, re.M)
    end = re.search(rf"^\[(\S+)\] train {arm} exit=", text, re.M)
    if not start or not end:
        raise RegistryError(f"chain_hours: no start/exit line for {arm}")

    def t(s: str) -> datetime:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))

    return (t(end.group(1)) - t(start.group(1))).total_seconds() / 3600.0


def tpf_pair(row: Mapping[str, Any]) -> tuple[float, float] | None:
    """(n_content, nfe_to_last_content) of one answer: numerator and denominator of the per-item
    `tpf_content`; None on an empty output (the report drops it, so do the pooled sums)."""
    n, fw = _f(row.get("n_content")), _f(row.get("nfe_to_last_content"))
    if n is None or fw is None or n <= 0 or fw <= 0:
        return None
    return n, fw


def wb_pair(row: Mapping[str, Any]) -> tuple[float, float]:
    """(non-words + splices, words) of one answer: the paper's word-break definition."""
    return (
        float(row["bw_non_word"] or 0) + float(row["bw_splice"] or 0),
        float(row["bw_words"] or 0),
    )


def pooled_ratio(
    rows: Sequence[Mapping[str, Any]],
    pair: Callable[[Mapping[str, Any]], tuple[float, float] | None],
    scale: float = 1.0,
) -> float:
    """Ratio of sums scale * sum(numerators) / sum(denominators) over the rows `pair` keeps."""
    kept = [p for p in (pair(r) for r in rows) if p is not None]
    den = sum(d for _, d in kept)
    if not kept or den <= 0:
        raise RegistryError("pooled_ratio: no scored rows or a zero denominator")
    return scale * sum(n for n, _ in kept) / den


def paired_ratio_diff_ci(
    a: Sequence[Mapping[str, Any]],
    b: Sequence[Mapping[str, Any]],
    pair: Callable[[Mapping[str, Any]], tuple[float, float] | None],
    *,
    scale: float = 1.0,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float, float, int]:
    """scale * (ratio of sums of a - ratio of sums of b) over items paired by `item_id` (items
    where `pair` is None on either side are dropped), with a paired percentile bootstrap CI.
    Returns (estimate, lo, hi, n paired items)."""

    def table(rows: Sequence[Mapping[str, Any]]) -> dict[str, tuple[float, float]]:
        return {r["item_id"]: p for r in rows if (p := pair(r)) is not None}

    ta, tb = table(a), table(b)
    ids = sorted(ta.keys() & tb.keys())
    if not ids:
        raise RegistryError("paired_ratio_diff_ci: no paired item")
    na, da = np.array([ta[i][0] for i in ids]), np.array([ta[i][1] for i in ids])
    nb, db = np.array([tb[i][0] for i in ids]), np.array([tb[i][1] for i in ids])

    def stat(idx: np.ndarray) -> float:
        return float(scale * (na[idx].sum() / da[idx].sum() - nb[idx].sum() / db[idx].sum()))

    est, lo, hi = paired_bootstrap(stat, len(ids), n_resamples=n_resamples, seed=seed)
    return est, lo, hi, len(ids)


def compare_runs(
    a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]]
) -> dict[str, float]:
    """Two runs of the same items: how many answers differ in final-answer correctness (`flips`,
    split into correct only in a / only in b), accuracy of each (%), and the items whose
    `n_content` and `nfe_total` are both equal."""
    da, db = {r["item_id"]: r for r in a}, {r["item_id"]: r for r in b}
    if da.keys() != db.keys():
        raise RegistryError("compare_runs: the two runs cover different items")
    flips = a_only = b_only = same = 0
    for i, ra in da.items():
        rb = db[i]
        ca, cb = float(ra["mgsm_final_correct"]), float(rb["mgsm_final_correct"])
        flips += ca != cb
        a_only += ca > cb
        b_only += cb > ca
        same += ra["n_content"] == rb["n_content"] and ra["nfe_total"] == rb["nfe_total"]
    return {
        "n": len(da),
        "flips": flips,
        "a_only": a_only,
        "b_only": b_only,
        "same": same,
        "acc_a": accuracy(a),
        "acc_b": accuracy(b),
    }


# --------------------------------------------------------------------------- registry helpers


def _cell_ci(
    reg: Registry,
    key: str,
    rel: str,
    where: Mapping[str, Any],
    cols: tuple[str, str, str],
    fmt: str,
    *,
    scale: float = 1.0,
    note: str = "",
    status: str = "measured",
) -> None:
    """Register key (value), key.lo, key.hi and key.ci from three columns of one row."""
    reg.cell(key, rel, where, cols[0], fmt, scale=scale, note=note, status=status)
    reg.cell(f"{key}.lo", rel, where, cols[1], fmt, scale=scale, note=note, status=status)
    reg.cell(f"{key}.hi", rel, where, cols[2], fmt, scale=scale, note=note, status=status)
    reg.interval(f"{key}.ci", f"{key}.lo", f"{key}.hi")


def _diff_ci(
    reg: Registry,
    key: str,
    rel: str,
    where: Mapping[str, Any],
    cols: tuple[str, str, str],
    fmt: str,
    *,
    scale: float = 1.0,
    note: str = "",
    status: str = "measured",
) -> None:
    """Register key.est, key.lo, key.hi and key.ci from three columns of one row."""
    reg.cell(f"{key}.est", rel, where, cols[0], fmt, scale=scale, note=note, status=status)
    reg.cell(f"{key}.lo", rel, where, cols[1], fmt, scale=scale, note=note, status=status)
    reg.cell(f"{key}.hi", rel, where, cols[2], fmt, scale=scale, note=note, status=status)
    reg.interval(f"{key}.ci", f"{key}.lo", f"{key}.hi")


def _side(m: str) -> tuple[str, str, str]:
    lab = REPORT_LABEL[m]
    return (lab, f"{lab}_ci_lo", f"{lab}_ci_hi")


DIFF = ("difference", "ci_lo", "ci_hi")
TPF_NOTE = (
    "Tokens per forward = mean over items of tpf_content = n_content / nfe_to_last_content "
    "(analysis/ft_es.py, metric tpf), PARD tau 0.9, B = 32, n = 200; not the ratio of sums."
)
ACC_NOTE = (
    "MGSM accuracy (%) = mean mgsm_final_correct (final_answer extractor, unvalidated); n = 200."
)
NFE_NOTE = "Forwards per answer = mean nfe_total (prefill included), the Nemotron tables' NFE."


def _cells(rows: Sequence[Mapping[str, str]]) -> dict[tuple[str, str], list[Mapping[str, str]]]:
    out: dict[tuple[str, str], list[Mapping[str, str]]] = {}
    for r in rows:
        out.setdefault((r["model"], r["setting"]), []).append(r)
    return out


def _check_close(what: str, mine: float, ref: float, tol: float = 1e-9) -> None:
    if not abs(mine - ref) <= tol:
        raise RegistryError(f"{what}: recomputed {mine!r} from items.csv, published {ref!r}")


# --------------------------------------------------------------------------- register


def register(reg: Registry) -> None:
    items = {lang: load_items(reg.root, [exp]) for lang, exp in EXP_MGSM.items()}
    cells = {lang: _cells(rows) for lang, rows in items.items()}

    _register_mgsm(reg, cells)
    _register_control(reg)
    _register_curve(reg, cells["es"])
    _register_training(reg)
    _register_gate(reg)
    _register_flores(reg)
    _register_clock(reg)
    _register_word_breaks(reg, cells["es"])
    _register_checks(reg)
    _register_data_size(reg)
    _register_word_break_diffs(reg, cells["es"])
    _register_pooled_tpf(reg, cells)
    _register_m0_repro(reg, cells["es"])
    _register_flores_first_line(reg)
    _register_validation_loss(reg)
    _register_clock_details(reg)
    _register_cost(reg)
    _register_sweep(reg, cells["es"])


def _register_mgsm(reg: Registry, cells: Mapping[str, Mapping[tuple[str, str], list]]) -> None:
    for lang in ("es", "en"):
        side = f"{C1}/mgsm-{lang}_side_by_side.csv"
        diff = f"{C1}/mgsm-{lang}_differences.csv"
        files = [f"results/{EXP_MGSM[lang]}/items.csv"]
        base_rows = cells[lang][(MODEL_KEYS["m0"], CORE_SETTING)]
        for m in ("m0", "m1", "m2"):
            rows = cells[lang][(MODEL_KEYS[m], CORE_SETTING)]
            # definition check: the published cells must be reproducible from items.csv
            row = next(r for r in reg.csv(side) if r["metric"] == "tpf")
            _check_close(f"tpf {m} {lang}", mean_tpf(rows), float(row[REPORT_LABEL[m]]))
            row = next(r for r in reg.csv(side) if r["metric"] == "accuracy")
            _check_close(f"accuracy {m} {lang}", accuracy(rows), 100 * float(row[REPORT_LABEL[m]]))
            row = next(r for r in reg.csv(side) if r["metric"] == "nfe")
            _check_close(
                f"nfe {m} {lang}",
                float(np.mean([float(r["nfe_total"]) for r in rows])),
                float(row[REPORT_LABEL[m]]),
            )

            _cell_ci(
                reg, f"ft.tpf.{m}.{lang}", side, {"metric": "tpf"}, _side(m), ".2f", note=TPF_NOTE
            )
            _cell_ci(
                reg,
                f"ft.acc.{m}.{lang}",
                side,
                {"metric": "accuracy"},
                _side(m),
                ".1f",
                scale=100,
                note=ACC_NOTE,
            )
            _cell_ci(
                reg, f"ft.nfe.{m}.{lang}", side, {"metric": "nfe"}, _side(m), ".1f", note=NFE_NOTE
            )
            if m == "m0":
                continue
            comp = f"{REPORT_LABEL[m]} - M0"
            _diff_ci(
                reg,
                f"ft.dtpf.{m}.{lang}",
                diff,
                {"comparison": comp, "metric": "tpf"},
                DIFF,
                "+.2f",
                note=f"{comp}, paired bootstrap over items (10,000 resamples, seed 0). " + TPF_NOTE,
            )
            _diff_ci(
                reg,
                f"ft.dacc.{m}.{lang}",
                diff,
                {"comparison": comp, "metric": "accuracy"},
                DIFF,
                "+.1f",
                scale=100,
                note=f"{comp}, percentage points, paired bootstrap. " + ACC_NOTE,
            )
            _diff_ci(
                reg,
                f"ft.dnfe.{m}.{lang}",
                diff,
                {"comparison": comp, "metric": "nfe"},
                DIFF,
                "+.1f",
                note=f"{comp}, paired bootstrap. " + NFE_NOTE,
            )
            # relative change of forwards per answer: no published CSV holds it
            a, b = aligned(rows, base_rows, lambda r: float(r["nfe_total"]))
            est, lo, hi = relative_change_ci(a, b)
            src = f"100*(mean nfe_total {m} / mean nfe_total m0 - 1), {files[0]}"
            note = (
                f"Relative change (%) of forwards per answer, {comp}; paired bootstrap over item_id, "
                f"{N_RESAMPLES} resamples, seed {SEED} (paperlib.paired_bootstrap). " + NFE_NOTE
            )
            _check_close(
                f"nfe rel {m} {lang}",
                est,
                100 * (reg.value(f"ft.nfe.{m}.{lang}") / reg.value(f"ft.nfe.m0.{lang}") - 1),
                1e-9,
            )
            reg.computed(
                f"ft.dnfe.rel.{m}.{lang}.est", est, "+.1f", source=src, files=files, note=note
            )
            reg.computed(
                f"ft.dnfe.rel.{m}.{lang}.lo", lo, "+.1f", source=src, files=files, note=note
            )
            reg.computed(
                f"ft.dnfe.rel.{m}.{lang}.hi", hi, "+.1f", source=src, files=files, note=note
            )
            reg.interval(
                f"ft.dnfe.rel.{m}.{lang}.ci",
                f"ft.dnfe.rel.{m}.{lang}.lo",
                f"ft.dnfe.rel.{m}.{lang}.hi",
            )
        reg.cell(
            f"ft.n.mgsm.{lang}",
            side,
            {"metric": "tpf"},
            "M0_n",
            "int",
            note="Items per model in the MGSM cell (paired over all of them).",
        )


def _register_control(reg: Registry) -> None:
    """Confidence-scale control D2: M1 decoded with conf_scale 1.15 and 1.3 (MGSM-es)."""
    d2 = f"{C1}/mgsm-es_d2.csv"
    for tag, cell in (("m1cs115", "M1@cs1.15"), ("m1cs13", "M1@cs1.3")):
        note = (
            f"D2 control: M1 decoded with PARD tau 0.9 and confidence scale {cell.split('cs')[1]} "
            f"(setting ptau0.9-b32-cs{cell.split('cs')[1]}), MGSM-es, n = 200."
        )
        where = {"cell": cell}
        _cell_ci(
            reg,
            f"ft.tpf.{tag}.es",
            d2,
            where,
            ("tpf", "tpf_ci_lo", "tpf_ci_hi"),
            ".2f",
            note=note + " " + TPF_NOTE,
        )
        _cell_ci(
            reg,
            f"ft.acc.{tag}.es",
            d2,
            where,
            ("accuracy", "accuracy_ci_lo", "accuracy_ci_hi"),
            ".1f",
            scale=100,
            note=note + " " + ACC_NOTE,
        )
        _diff_ci(
            reg,
            f"ft.dacc.{tag}-m2.es",
            d2,
            where,
            ("accuracy_minus_M2", "accuracy_minus_M2_ci_lo", "accuracy_minus_M2_ci_hi"),
            "+.1f",
            scale=100,
            note=note + " Difference against M2 (not M0), percentage points, paired bootstrap.",
        )
        _diff_ci(
            reg,
            f"ft.dtpf.{tag}-m2.es",
            d2,
            where,
            ("tpf_minus_M2", "tpf_minus_M2_ci_lo", "tpf_minus_M2_ci_hi"),
            "+.2f",
            note=note + " Difference against M2 (not M0), paired bootstrap.",
        )


def _register_curve(reg: Registry, cells_es: Mapping[tuple[str, str], list]) -> None:
    """Data-size curve E7: checkpoints at 25/50/75/100 % of the 676 updates (MGSM-es)."""
    e7 = f"{C1}/mgsm-es_e7.csv"
    side = f"{C1}/mgsm-es_side_by_side.csv"
    files = ["results/ft-es-c1-mgsm-es/items.csv"]
    for pct in CURVE_PCTS:
        tok = {
            arm: next(
                r
                for r in reg.csv(e7)
                if r["arm"] == arm and r["pct"] == str(pct) and r["metric"] == "tpf"
            )
            for arm in ("M1", "M2")
        }
        if (
            tok["M1"]["tokens_seen"] != tok["M2"]["tokens_seen"]
            or tok["M1"]["step"] != tok["M2"]["step"]
        ):
            raise RegistryError(f"E7 p{pct}: M1 and M2 rows disagree on tokens_seen or step")
        where_tok = {"arm": "M2", "pct": str(pct), "metric": "tpf"}
        tnote = (
            f"Training tokens seen (millions) at the p{pct} checkpoint, read by ft_report from the "
            f"training log (same value for M1 and M2)."
        )
        reg.cell(
            f"ft.curve.p{pct}.tokens", e7, where_tok, "tokens_seen", ".1f", scale=1e-6, note=tnote
        )
        reg.cell(
            f"ft.curve.p{pct}.steps",
            e7,
            where_tok,
            "step",
            "int",
            note=f"Optimizer updates at the p{pct} checkpoint (horizon 676).",
        )
        for m in ("m1", "m2"):
            arm = REPORT_LABEL[m]
            where = {"arm": arm, "pct": str(pct), "metric": "tpf"}
            wacc = {"arm": arm, "pct": str(pct), "metric": "accuracy"}
            key = f"ft.curve.{m}.p{pct}"
            note = f"{arm} checkpoint at {pct} % of the training updates, MGSM-es, PARD tau 0.9, B = 32. "
            if pct == 100:
                # the final adapter: marginal CI published in the side-by-side table
                reg.cell(f"{key}.tpf", e7, where, "value_a", ".2f", note=note + TPF_NOTE)
                reg.cell(
                    f"{key}.tpf.lo",
                    side,
                    {"metric": "tpf"},
                    f"{arm}_ci_lo",
                    ".2f",
                    note=note + TPF_NOTE,
                )
                reg.cell(
                    f"{key}.tpf.hi",
                    side,
                    {"metric": "tpf"},
                    f"{arm}_ci_hi",
                    ".2f",
                    note=note + TPF_NOTE,
                )
            else:
                rows = cells_es[(f"{MODEL_KEYS[m]}-p{pct}", CORE_SETTING)]
                vals = np.array([v for v in (tpf_item(r) for r in rows) if v is not None])
                est, lo, hi = mean_ci(vals)
                src = f"mean tpf_content of {MODEL_KEYS[m]}-p{pct} {CORE_SETTING}, {files[0]}"
                cnote = (
                    note
                    + TPF_NOTE
                    + (
                        f" Marginal CI computed here: percentile bootstrap over items, "
                        f"{N_RESAMPLES} resamples, seed {SEED} (no published marginal CI)."
                    )
                )
                reg.computed(
                    f"{key}.tpf",
                    est,
                    ".2f",
                    source=src,
                    files=files,
                    note=cnote,
                    published={"path": e7, "where": where, "column": "value_a"},
                )
                reg.computed(f"{key}.tpf.lo", lo, ".2f", source=src, files=files, note=cnote)
                reg.computed(f"{key}.tpf.hi", hi, ".2f", source=src, files=files, note=cnote)
            reg.interval(f"{key}.tpf.ci", f"{key}.tpf.lo", f"{key}.tpf.hi")
            _diff_ci(
                reg,
                f"{key}.dtpf",
                e7,
                where,
                DIFF,
                "+.2f",
                note=note + "Gain over M0, paired bootstrap over items. " + TPF_NOTE,
            )
            reg.cell(f"{key}.acc", e7, wacc, "value_a", ".1f", scale=100, note=note + ACC_NOTE)
            _diff_ci(
                reg,
                f"{key}.dacc",
                e7,
                wacc,
                DIFF,
                "+.1f",
                scale=100,
                note=note + "Accuracy minus M0, percentage points, paired bootstrap. " + ACC_NOTE,
            )
            if pct != 100:
                full = next(
                    r
                    for r in reg.csv(e7)
                    if r["arm"] == arm and r["pct"] == "100" and r["metric"] == "tpf"
                )
                share = gain_share(reg.value(f"{key}.dtpf.est"), float(full["difference"]))
                reg.computed(
                    f"{key}.share",
                    100 * share,
                    ".0f",
                    source=f"{key}.dtpf.est / ({e7} [arm={arm}, pct=100, metric=tpf] difference)",
                    files=[e7],
                    published={
                        "path": E7_SHARE,
                        "where": {"arm": arm, "pct": str(pct)},
                        "column": "share",
                        "scale": 100,
                    },
                    note=note
                    + "Share (%) of the final tokens-per-forward gain over M0 reached at this checkpoint.",
                )


def _register_training(reg: Registry) -> None:
    m2 = TRAIN_MANIFEST.format(arm="m2")
    m1_text = reg.path(TRAIN_MANIFEST.format(arm="m1")).read_text(encoding="utf-8")
    both = "Stated by the M2 training manifest; the M1 manifest states the same (checked here)."

    def lit(
        key: str, value: float, fmt: str, rel: str, pattern: str, note: str, same_m1: bool = False
    ) -> None:
        if same_m1:
            if not re.search(pattern, m1_text):
                raise RegistryError(f"{key}: pattern {pattern!r} not in the M1 manifest")
            note = f"{note} {both}"
        reg.literal(key, value, fmt, rel=rel, pattern=pattern, note=note)

    lit("ft.train.rank", 32, "int", m2, r'"lora_r": 32,', "LoRA rank.", True)
    lit("ft.train.alpha", 64, "int", m2, r'"lora_alpha": 64,', "LoRA alpha.", True)
    lit(
        "ft.train.modules",
        7,
        "int",
        m2,
        r'"targets": \[\s*"q_proj",\s*"k_proj",\s*"v_proj",\s*"o_proj",\s*"gate_proj",\s*"up_proj",\s*"down_proj"\s*\]',
        "Number of LoRA target module types: q, k, v, o, gate, up, down projections of the encoder layers.",
        True,
    )
    lit(
        "ft.train.params",
        49414144,
        "int",
        m2,
        r'"n_trainable": 49414144',
        "Trainable (LoRA) parameters.",
        True,
    )
    lit(
        "ft.train.params.m",
        49.414144,
        ".1f",
        m2,
        r'"n_trainable": 49414144',
        "Trainable (LoRA) parameters, millions.",
        True,
    )
    lit("ft.train.steps", 676, "int", m2, r'"horizon": 676', "Optimizer updates (horizon).", True)
    lit(
        "ft.train.lr",
        5e-5,
        ".0e",
        m2,
        r'"lr": 5e-05',
        "Peak learning rate (AdamW, cosine schedule).",
        True,
    )
    lit("ft.train.warmup", 21, "int", m2, r'"warmup_steps": 21', "Warmup updates.", True)
    lit(
        "ft.train.batch",
        32,
        "int",
        m2,
        r'"effective_batch": 32',
        "Sequences per optimizer update.",
        True,
    )
    lit("ft.train.epochs", 3, "int", m2, r'"epochs": 3,', "Epochs over the training set.", True)
    lit(
        "ft.train.maxlen",
        1024,
        "int",
        m2,
        r'"max_len": 1024,',
        "Maximum sequence length (tokens).",
        True,
    )
    lit(
        "ft.train.examples",
        7206,
        "int",
        m2,
        r'"n_train": 7206',
        "Training examples (train-v1).",
        True,
    )
    lit("ft.train.val", 397, "int", m2, r'"n_val": 397', "Validation examples (val-v1).", True)
    lit(
        "ft.train.lora.layers",
        182,
        "int",
        GATE_JSON,
        r'"n_lora_layers": 182',
        "LoRA-wrapped linear layers per adapter, as loaded by the acceptance gate.",
    )
    lit(
        "ft.data.prompts",
        11587,
        "int",
        PROMPTS_COUNTS,
        r'"n_items": 11587',
        "Spanish prompts (gsm8k-es and bactrian-x) answered greedily by the model's own AR mode.",
    )
    lit(
        "ft.data.kept",
        7603,
        "int",
        FILTER_MANIFEST,
        r'"n_kept": 7603',
        "Teacher answers kept by the filter (train + val).",
    )
    lit(
        "ft.data.rejected",
        3984,
        "int",
        FILTER_MANIFEST,
        r'"n_rejected": 3984',
        "Teacher answers rejected by the filter.",
    )
    # training tokens (real, unpadded), as ft_report reads them from the training log
    e7 = f"{C1}/mgsm-es_e7.csv"
    reg.cell(
        "ft.train.tokens",
        e7,
        {"arm": "M2", "pct": "100", "metric": "tpf"},
        "tokens_seen",
        ".1f",
        scale=1e-6,
        note="Training tokens seen over the 676 updates (millions, unpadded); same for M1 and M2.",
    )
    reg.cell(
        "ft.train.tokens.exact",
        e7,
        {"arm": "M2", "pct": "100", "metric": "tpf"},
        "tokens_seen",
        "int",
        note="Training tokens seen over the 676 updates (unpadded); same for M1 and M2.",
    )
    # L4-hours (training note, section 6 "Costo"; Spanish decimal commas in the file)
    cost = r"12,8 L4-h\*\*: generación 4,25, M1 4,17, M2 4,21"
    for key, val in (
        ("ft.cost.l4h.vm", 12.8),
        ("ft.cost.l4h.gen", 4.25),
        ("ft.cost.l4h.m1", 4.17),
        ("ft.cost.l4h.m2", 4.21),
    ):
        fmt = ".1f" if key.endswith("vm") else ".2f"
        lit(
            key,
            val,
            fmt,
            TRAIN_NOTE,
            cost,
            "L4-hours of the data-generation + training VM session (training note, section 6, 'Costo').",
        )


def _register_gate(reg: Registry) -> None:
    pat = r"identical to M0 \(b1 16/16, b32 32/32\), with 0 LoRA calls in AR"
    note = "Test X1: AR mode with the adapter loaded vs M0, greedy, MGSM-es prompts; same for both adapters."
    reg.literal(
        "ft.gate.ar.b1.identical", 16, "int", rel=C1_RESULT, pattern=pat, note=note + " B = 1."
    )
    reg.literal("ft.gate.ar.b1.n", 16, "int", rel=C1_RESULT, pattern=pat, note=note + " B = 1.")
    reg.literal(
        "ft.gate.ar.b32.identical", 32, "int", rel=C1_RESULT, pattern=pat, note=note + " B = 32."
    )
    reg.literal("ft.gate.ar.b32.n", 32, "int", rel=C1_RESULT, pattern=pat, note=note + " B = 32.")
    reg.literal(
        "ft.gate.ar.loracalls",
        0,
        "int",
        rel=C1_RESULT,
        pattern=pat,
        note=note + " LoRA calls in AR mode.",
    )
    reg.literal(
        "ft.gate.tests",
        5,
        "int",
        rel=C1_RESULT,
        pattern=r"`5 passed in 2370\.98s",
        note="Acceptance gate tests passed (X1, X2, X4, reload, changes).",
    )
    record = json.loads(reg.path(GATE_JSON).read_text(encoding="utf-8"))
    if not record.get("all_passed") or record["tests"]["x1"].get("status") != "passed":
        raise RegistryError("adapter acceptance record: X1 not passed")
    ident, total = gate_totals(record)
    src = f"tests.x1.<adapter>.<b1|b32>.n_identical / n summed over both adapters ({GATE_JSON})"
    tnote = note + " Summed over M1 and M2 and over B = 1 (16 prompts) and B = 32 (32 prompts)."
    reg.computed("ft.gate.ar.identical", ident, "int", source=src, files=[GATE_JSON], note=tnote)
    reg.computed("ft.gate.ar.n", total, "int", source=src, files=[GATE_JSON], note=tnote)


def _register_flores(reg: Registry) -> None:
    rescore = f"{C2}/flores-es_flores_rescore.csv"
    fdiff = f"{C2}/flores-es_flores_differences.csv"
    side = f"{C2}/flores-es_side_by_side.csv"
    diff = f"{C2}/flores-es_differences.csv"
    cnote = (
        "FLORES+ en->es, corpus chrF++ (sacrebleu) on the extracted translation span "
        "(scoring/flores_extract.py: label lines and preambles skipped), NOT the official first-line "
        "cut (that one is ft.chrf.first.* and ft.dchrf.first.*), PARD tau 0.9, B = 32, 256 new "
        "tokens, n = 962."
    )
    for m in ("m0", "m1", "m2"):
        lab = REPORT_LABEL[m]
        _cell_ci(
            reg,
            f"ft.chrf.{m}",
            rescore,
            {"cell": lab, "lang": "es"},
            ("chrf_extracted", "chrf_extracted_ci_lo", "chrf_extracted_ci_hi"),
            ".2f",
            note=cnote,
        )
        _cell_ci(
            reg,
            f"ft.tpf.flores.{m}",
            side,
            {"metric": "tpf"},
            _side(m),
            ".2f",
            note="FLORES+ en->es, n = 962. " + TPF_NOTE.replace(", n = 200", ""),
        )
        if m == "m0":
            continue
        comp = f"{lab} - M0"
        _diff_ci(
            reg,
            f"ft.dchrf.{m}",
            fdiff,
            {"lang": "es", "comparison": comp, "metric": "chrf_extracted"},
            DIFF,
            "+.2f",
            note=f"{comp}, paired bootstrap over sentences. " + cnote,
        )
        _diff_ci(
            reg,
            f"ft.dtpf.flores.{m}",
            diff,
            {"comparison": comp, "metric": "tpf"},
            DIFF,
            "+.2f",
            note=f"{comp}, FLORES+ en->es, paired bootstrap.",
        )
    reg.cell(
        "ft.n.flores", side, {"metric": "tpf"}, "M0_n", "int", note="FLORES+ sentences per model."
    )


def _register_clock(reg: Registry) -> None:
    for b in ("b32", "b1"):
        speed = f"{SPEED.format(b=b)}/speed.csv"
        quality = f"{SPEED.format(b=b)}/quality.csv"
        summary = f"{SPEED.format(b=b)}/summary.md"
        bs = b[1:]
        n_cfg, n_items, n_batches = ("10", "200", "7") if b == "b32" else ("4", "50", "50")
        pat = rf"{n_cfg} configs, 2 pass\(es\), {n_items} items in {n_batches} frozen batches \(batch size {bs}\)"
        base = (
            f"End-to-end wall clock on one L4, MGSM-es, PARD tau 0.9, B = {bs}, finished rows kept, "
            f"{n_items} items in {n_batches} frozen batches, 2 timed passes; reference config '{CFG['m0']}'. "
        )
        reg.literal(f"ft.clock.{b}.passes", 2, "int", rel=summary, pattern=pat, note=base)
        reg.literal(
            f"ft.clock.{b}.batches", int(n_batches), "int", rel=summary, pattern=pat, note=base
        )
        reg.cell(f"ft.clock.{b}.n", speed, {"config_id": CFG["m0"]}, "n_samples", "int", note=base)
        for variant in ("m0", "unmerged", "merged"):
            note = base + f"Config '{CFG[variant]}'."
            w = {"config_id": CFG[variant]}
            if variant != "m0":
                reg.cell(
                    f"ft.clock.{variant}.{b}",
                    speed,
                    w,
                    "ratio_to_reference_mean",
                    ".2f",
                    note=note + " Time ratio to M0, mean of the two passes; no CI published.",
                )
                reg.cell(
                    f"ft.clock.{variant}.{b}.p1",
                    speed,
                    w,
                    "ratio_to_reference_p1",
                    ".2f",
                    note=note + " Time ratio to M0, pass 1.",
                )
                reg.cell(
                    f"ft.clock.{variant}.{b}.p2",
                    speed,
                    w,
                    "ratio_to_reference_p2",
                    ".2f",
                    note=note + " Time ratio to M0, pass 2.",
                )
            reg.cell(
                f"ft.clock.sps.{variant}.{b}",
                speed,
                w,
                "s_per_sample_mean",
                ".2f",
                note=note + " Seconds per sample, mean of the two passes.",
            )
            _cell_ci(
                reg,
                f"ft.clock.acc.{variant}.{b}",
                quality,
                {"pass": "1", "config_id": CFG[variant], "metric": "accuracy"},
                ("value", "ci_lo", "ci_hi"),
                ".1f",
                scale=100,
                note=note + " Pass 1. " + ACC_NOTE,
            )
            _cell_ci(
                reg,
                f"ft.clock.tpf.{variant}.{b}",
                quality,
                {"pass": "1", "config_id": CFG[variant], "metric": "tpf_all_items"},
                ("value", "ci_lo", "ci_hi"),
                ".2f",
                note=note
                + " Pass 1. Tokens per forward here = mean over items of n_content / nfe_total "
                "(the timing job stores no per-step trace), NOT the tpf_content definition of ft.tpf.*.",
            )


def _register_word_breaks(reg: Registry, cells_es: Mapping[tuple[str, str], list]) -> None:
    files = ["results/ft-es-c1-mgsm-es/items.csv"]
    side = f"{C1}/mgsm-es_side_by_side.csv"
    for m in ("m0", "m1", "m2"):
        rows = cells_es[(MODEL_KEYS[m], CORE_SETTING)]
        val = word_breaks_per_100(rows)
        reg.computed(
            f"ft.wb.{m}.es",
            val,
            ".2f",
            source=f"100*sum(bw_non_word+bw_splice)/sum(bw_words), {MODEL_KEYS[m]} {CORE_SETTING}, {files[0]}",
            files=files,
            status="exploratory",
            note=(
                "Word breaks per 100 words (broken_words@2, tau 1.5, unvalidated), non_word + splice as in "
                "the Nemotron tables. The ft_report column broken_per_100 (ft.wb.all.*) uses bw_broken, "
                "which also counts duplicate/truncation/foreign breaks, so it is higher."
            ),
        )
        _cell_ci(
            reg,
            f"ft.wb.all.{m}.es",
            side,
            {"metric": "broken_per_100"},
            _side(m),
            ".2f",
            status="exploratory",
            note="ft_report broken_per_100 = 100*sum(bw_broken)/sum(bw_words) (all break kinds), unvalidated.",
        )


# --------------------------------------------------------------------------- review additions


def _csv_row(reg: Registry, rel: str, where: Mapping[str, Any]) -> Mapping[str, str]:
    rows = [r for r in reg.csv(rel) if all(str(r.get(k, "")) == str(v) for k, v in where.items())]
    if len(rows) != 1:
        raise RegistryError(f"{rel}: {len(rows)} rows match {dict(where)} (need exactly 1)")
    return rows[0]


def _register_checks(reg: Registry) -> None:
    """B25: the registered checks of the protocol (Q2 M2 vs M1, delta, the verdicts)."""
    where = {"comparison": "M2 - M1"}
    q2note = (
        "M2 - M1 on MGSM-es, PARD tau 0.9, B = 32, n = 200, paired bootstrap over items "
        "(10,000 resamples, seed 0); q2.csv of the report of record. "
    )
    _diff_ci(
        reg,
        "ft.dtpf.m2-m1.es",
        Q2_CSV,
        where,
        ("tpf_difference", "tpf_ci_lo", "tpf_ci_hi"),
        "+.2f",
        note=q2note + TPF_NOTE,
    )
    _diff_ci(
        reg,
        "ft.dacc.m2-m1.es",
        Q2_CSV,
        where,
        ("acc_difference", "acc_ci_lo", "acc_ci_hi"),
        "+.1f",
        scale=100,
        note=q2note + "Percentage points. " + ACC_NOTE,
    )
    q2 = _csv_row(reg, Q2_CSV, where)
    reg.literal(
        "ft.q.delta",
        5,
        ".0f",
        rel=PREREG,
        pattern=r"\*\*δ = 5 pp\*\*",
        note="Tolerance delta of the registered rule, percentage points (0.05 as a proportion in "
        "the tool; q2.csv and mgsm-en_q3.csv column `delta`, checked here).",
    )
    for rel, row in ((Q2_CSV, q2), (Q3_CSV, _csv_row(reg, Q3_CSV, {"comparison": "M2 - M0"}))):
        if abs(float(row["delta"]) - 0.05) > 1e-12:
            raise RegistryError(f"{rel}: delta {row['delta']} is not 0.05")
    verdict = q2["verdict"]
    reg.computed(
        "ft.q2.ruledout",
        verdict_flag(verdict, Q2_WITHIN),
        "int",
        source=f"{Q2_CSV} [comparison=M2 - M1] verdict = {verdict!r}; 1 iff {Q2_WITHIN!r}",
        files=[Q2_CSV],
        note=(
            f"Verdict string: {verdict}. 1 = quality loss ruled out by the Q2 rule (tokens per "
            "forward higher and the lower bound of the paired accuracy CI >= -delta), 0 = not "
            "ruled out. The lower bound is -5.5 pp, below -5 pp."
        ),
    )
    for m in ("m2", "m1"):
        comp = f"{REPORT_LABEL[m]} - M0"
        row = _csv_row(reg, Q3_CSV, {"comparison": comp})
        verdict = row["verdict"]
        reg.computed(
            f"ft.q3.{m}.ruledout",
            verdict_flag(verdict, Q3_NONE),
            "int",
            source=f"{Q3_CSV} [comparison={comp}] verdict = {verdict!r}; 1 iff {Q3_NONE!r}",
            files=[Q3_CSV],
            note=(
                f"Verdict string: {verdict}. English forgetting on MGSM-en, n = 200: 1 = no "
                "detectable forgetting (lower bound of the paired CI of arm - M0 accuracy >= "
                f"-delta; lower bound {100 * float(row['lower_bound']):+.1f} pp), 0 = forgetting "
                "not ruled out."
            ),
        )


def _register_data_size(reg: Registry) -> None:
    """B26: unique training tokens (one pass over the 7,206 training examples), epochs at the
    checkpoints of the curve."""
    train = reg.path(TRAIN_SET)
    val = reg.path(VAL_SET)
    reg.path(TRAIN_SHA)
    pub_sha = reg.path(TRAIN_SHA).read_text(encoding="utf-8").split()[0]
    if sha256_file(train) != pub_sha:
        raise RegistryError(f"{TRAIN_SET}: sha256 differs from {TRAIN_SHA}")
    with open(train, encoding="utf-8") as fh:
        n, prompt, answer, by_id = token_split(fh)
    if n != reg.value("ft.train.examples"):
        raise RegistryError(f"{TRAIN_SET}: {n} examples, training manifest says n_train")
    # the training log counts real tokens per step: it must agree with the dataset exactly
    log_rel = TRAIN_LOG.format(arm="m2")
    rows = [json.loads(x) for x in reg.path(log_rel).read_text(encoding="utf-8").splitlines() if x]
    bad = log_token_mismatches(rows, by_id)
    if bad:
        raise RegistryError(f"{log_rel}: {bad} steps whose tokens differ from {TRAIN_SET}")
    logged = sum(int(r["tokens"]) for r in rows if r["kind"] == "train")
    if round(reg.value("ft.train.tokens.exact")) != logged:
        raise RegistryError("tokens seen in e7 differ from the sum over the m2 training log")
    # the filter manifest counts train + validation: train + val must equal it
    with open(val, encoding="utf-8") as fh:
        _, vprompt, vanswer, _ = token_split(fh)
    kept = json.loads(reg.path(FILTER_MANIFEST).read_text(encoding="utf-8"))["counts"]["by_source"]
    mp = sum(v["prompt_tokens"] for v in kept.values())
    ma = sum(v["target_tokens"] for v in kept.values())
    if (prompt + vprompt, answer + vanswer) != (mp, ma):
        raise RegistryError("train + val tokens differ from the filter manifest totals")

    files = [TRAIN_SET, TRAIN_SHA, log_rel]
    src = f"sum of len(prompt_ids) + len(target_ids) over the {n} examples of {TRAIN_SET}"
    base = (
        f"Unique tokens of the training set (one pass over {n} examples; sha256 equals {TRAIN_SHA}); "
        "prompt = prompt_ids (chat template included), answer = target_ids (the model's own greedy "
        "AR answer, end token included). Checked: for all 676 updates the logged `tokens` equal the "
        "sum over the step's example ids (m2 log.jsonl). Not the 6.1 M of ft.train.tokens, which "
        "counts the tokens processed over the 3 epochs; and not the 2.16 M of the filter manifest "
        "(ft.data.tokens.manifest), which also holds the 397 validation examples. "
    )
    for key, val_tok, part in (
        ("ft.data.tokens", prompt + answer, "prompt + answer"),
        ("ft.data.tokens.prompt", prompt, "prompt"),
        ("ft.data.tokens.answer", answer, "answer (model-written)"),
    ):
        reg.computed(
            key,
            val_tok / 1e6,
            ".1f",
            source=f"{src} ({part}, millions)",
            files=files,
            note=base + f"Part: {part}, millions of tokens.",
        )
        reg.computed(
            f"{key}.exact",
            val_tok,
            "int",
            source=f"{src} ({part})",
            files=files,
            note=base + f"Part: {part}, exact count.",
        )
    reg.computed(
        "ft.data.tokens.manifest",
        (mp + ma) / 1e6,
        ".2f",
        source=f"sum of prompt_tokens + target_tokens over counts.by_source of {FILTER_MANIFEST}",
        files=[FILTER_MANIFEST, TRAIN_SET, VAL_SET],
        note=(
            "Tokens of the whole kept set (7,603 examples = 7,206 train + 397 validation), as the "
            "filter manifest counts them; checked equal to train + val of the two JSONL files. "
            "The training set alone is ft.data.tokens."
        ),
    )
    # epochs completed at each checkpoint of the curve
    e7 = f"{C1}/mgsm-es_e7.csv"
    m2 = json.loads(reg.path(TRAIN_MANIFEST.format(arm="m2")).read_text(encoding="utf-8"))
    for pct in CURVE_PCTS:
        ep = epochs_at(
            reg.value(f"ft.curve.p{pct}.steps"),
            reg.value("ft.train.batch"),
            reg.value("ft.train.examples"),
        )
        if pct == 100:
            _check_close("epochs p100", ep, m2["regime"]["sampler"]["passes_per_example"], 1e-9)
        reg.computed(
            f"ft.curve.p{pct}.epochs",
            ep,
            ".2f",
            source=(
                f"ft.curve.p{pct}.steps * ft.train.batch / ft.train.examples "
                f"(step from {e7}, batch and examples from the M2 manifest)"
            ),
            files=[e7, TRAIN_MANIFEST.format(arm="m2")],
            note=(
                f"Passes over the 7,206 training examples completed at the p{pct} checkpoint "
                f"(step {reg.value(f'ft.curve.p{pct}.steps'):.0f} of 676, 32 sequences per update); "
                "the p100 value equals the manifest's passes_per_example (checked)."
            ),
        )


def _register_word_break_diffs(reg: Registry, cells_es: Mapping[tuple[str, str], list]) -> None:
    """B27: adapter minus M0 in Spanish word breaks per 100 words, two definitions."""
    files = ["results/ft-es-c1-mgsm-es/items.csv"]
    diff = f"{C1}/mgsm-es_differences.csv"
    base_rows = cells_es[(MODEL_KEYS["m0"], CORE_SETTING)]
    for m in ("m1", "m2"):
        comp = f"{REPORT_LABEL[m]} - M0"
        rows = cells_es[(MODEL_KEYS[m], CORE_SETTING)]
        est, lo, hi, n = paired_ratio_diff_ci(rows, base_rows, wb_pair, scale=100.0)
        _check_close(f"dwb {m}", est, reg.value(f"ft.wb.{m}.es") - reg.value("ft.wb.m0.es"), 1e-9)
        src = (
            f"100*(sum(bw_non_word+bw_splice)/sum(bw_words) of {MODEL_KEYS[m]} - the same of "
            f"{MODEL_KEYS['m0']}), {CORE_SETTING}, {files[0]}"
        )
        note = (
            f"{comp}, Spanish word breaks per 100 words (non-words + splices over words, ratio of "
            f"sums, broken_words@2 tau 1.5, unvalidated); paired bootstrap over {n} items, "
            f"{N_RESAMPLES} resamples, seed {SEED} (paperlib.paired_bootstrap)."
        )
        for suffix, val in (("est", est), ("lo", lo), ("hi", hi)):
            reg.computed(
                f"ft.dwb.{m}.es.{suffix}",
                val,
                "+.2f",
                source=src,
                files=files,
                status="exploratory",
                note=note,
            )
        reg.interval(f"ft.dwb.{m}.es.ci", f"ft.dwb.{m}.es.lo", f"ft.dwb.{m}.es.hi")
        _diff_ci(
            reg,
            f"ft.dwb.all.{m}.es",
            diff,
            {"comparison": comp, "metric": "broken_per_100"},
            DIFF,
            "+.2f",
            status="exploratory",
            note=(
                f"{comp}, published ft_report broken_per_100 = 100*sum(bw_broken)/sum(bw_words) "
                "(all break kinds, duplicates and truncations included), paired bootstrap, unvalidated."
            ),
        )


def _register_pooled_tpf(
    reg: Registry, cells: Mapping[str, Mapping[tuple[str, str], list]]
) -> None:
    """B28: tokens per forward as a ratio of sums (sum n_content / sum nfe_to_last_content)."""
    note = (
        "Pooled tokens per forward = sum(n_content) / sum(nfe_to_last_content) over the non-empty "
        "answers of the cell (numerator and denominator of the per-item tpf_content), PARD tau 0.9, "
        "B = 32, n = 200. It is NOT the mean of per-item ratios of ft.tpf.*. "
    )
    for lang in ("es", "en"):
        files = [f"results/{EXP_MGSM[lang]}/items.csv"]
        base_rows = cells[lang][(MODEL_KEYS["m0"], CORE_SETTING)]
        for m in ("m0", "m1", "m2"):
            rows = cells[lang][(MODEL_KEYS[m], CORE_SETTING)]
            reg.computed(
                f"ft.tpf.pooled.{m}.{lang}",
                pooled_ratio(rows, tpf_pair),
                ".2f",
                source=f"sum n_content / sum nfe_to_last_content, {MODEL_KEYS[m]} {CORE_SETTING}, {files[0]}",
                files=files,
                status="exploratory",
                note=note,
            )
            if m == "m0":
                continue
            est, lo, hi, n = paired_ratio_diff_ci(rows, base_rows, tpf_pair)
            if n == len(rows) == len(base_rows):
                _check_close(
                    f"pooled dtpf {m} {lang}",
                    est,
                    reg.value(f"ft.tpf.pooled.{m}.{lang}") - reg.value(f"ft.tpf.pooled.m0.{lang}"),
                    1e-9,
                )
            src = f"pooled tpf of {m} minus pooled tpf of m0, paired by item_id, {files[0]}"
            dnote = (
                f"{REPORT_LABEL[m]} - M0, pooled definition; paired bootstrap over {n} items, "
                f"{N_RESAMPLES} resamples, seed {SEED}, each resample recomputes both ratios of "
                "sums. " + note
            )
            for suffix, val in (("est", est), ("lo", lo), ("hi", hi)):
                reg.computed(
                    f"ft.dtpf.pooled.{m}.{lang}.{suffix}",
                    val,
                    "+.2f",
                    source=src,
                    files=files,
                    status="exploratory",
                    note=dnote,
                )
            reg.interval(
                f"ft.dtpf.pooled.{m}.{lang}.ci",
                f"ft.dtpf.pooled.{m}.{lang}.lo",
                f"ft.dtpf.pooled.{m}.{lang}.hi",
            )


def _register_m0_repro(reg: Registry, cells_es: Mapping[tuple[str, str], list]) -> None:
    """B29: the same model and decoder run in the Nemotron experiment and in this one."""
    nemo = [
        r
        for r in load_items(reg.root, [NEMO_A])
        if r["model"] == BASE and r["setting"] == CORE_SETTING and r["lang"] == "es"
    ]
    ft = cells_es[(MODEL_KEYS["m0"], CORE_SETTING)]
    cmp_ = compare_runs(nemo, ft)
    files = [f"results/{NEMO_A}/items.csv", "results/ft-es-c1-mgsm-es/items.csv"]
    _check_close("m0 accuracy in the ft run", cmp_["acc_b"], reg.value("ft.acc.m0.es"), 1e-9)
    base = (
        f"M0 ({BASE}, PARD tau 0.9, B = 32, MGSM-es, same 200 items, seed 0, bf16) in {NEMO_A} "
        "(run first) against ft-es-c1-mgsm-es; the two runs differ in code revision "
        "(git_sha) and spec only. Paired by item_id. "
    )
    src = f"join by item_id of the M0 cells of {files[0]} and {files[1]}"
    for key, val, fmt, extra in (
        ("ft.m0repro.n", cmp_["n"], "int", "Items in the join."),
        (
            "ft.m0repro.flips",
            cmp_["flips"],
            "int",
            "Items whose final-answer correctness (mgsm_final_correct) differs between the runs.",
        ),
        (
            "ft.m0repro.flips.nemoonly",
            cmp_["a_only"],
            "int",
            f"Of the flips, items correct only in the {NEMO_A} run.",
        ),
        (
            "ft.m0repro.flips.ftonly",
            cmp_["b_only"],
            "int",
            "Of the flips, items correct only in the ft-es run.",
        ),
        (
            "ft.m0repro.acc.nemo",
            cmp_["acc_a"],
            ".1f",
            f"MGSM-es accuracy (%) of M0 in {NEMO_A} (mgsm_final_correct).",
        ),
        (
            "ft.m0repro.acc.ft",
            cmp_["acc_b"],
            ".1f",
            "MGSM-es accuracy (%) of M0 in ft-es-c1-mgsm-es (= ft.acc.m0.es).",
        ),
        (
            "ft.m0repro.same",
            cmp_["same"],
            "int",
            "Items with identical n_content and identical nfe_total in the two runs.",
        ),
    ):
        reg.computed(
            key, val, fmt, source=src, files=files, status="exploratory", note=base + extra
        )
    reg.computed(
        "ft.m0repro.dacc.es",
        cmp_["acc_b"] - cmp_["acc_a"],
        "+.1f",
        source=src + "; accuracy of the ft-es run minus the nemo-a run",
        files=files,
        status="exploratory",
        note=base + "Accuracy difference in percentage points, ft-es run minus Nemotron run.",
    )


def _register_flores_first_line(reg: Registry) -> None:
    """B30: FLORES+ under the official first-line cut (OD-74) next to the extracted translation."""
    side = f"{C2}/flores-es_side_by_side.csv"
    diff = f"{C2}/flores-es_differences.csv"
    rescore = f"{C2}/flores-es_flores_rescore.csv"
    cut = (
        "Official first-line cut (OD-74: strip leading whitespace, keep the first line), the cut "
        "used in the other experiments; corpus chrF++, PARD tau 0.9, 256 new tokens, n = 962. "
        "The existing ft.dchrf.* and ft.chrf.* use the extracted translation span instead. "
    )
    for m in ("m0", "m1", "m2"):
        lab = REPORT_LABEL[m]
        _cell_ci(reg, f"ft.chrf.first.{m}", side, {"metric": "chrf"}, _side(m), ".2f", note=cut)
        for key, col, what in (
            (
                "labelline",
                "n_after_label_line",
                "carry a label line or preamble before the translation",
            ),
            ("firstline", "n_first_line", "are the translation on the first line"),
            ("inlinelabel", "n_inline_label", "carry an inline label before the translation"),
        ):
            reg.cell(
                f"ft.flores.{key}.{m}",
                rescore,
                {"cell": lab, "lang": "es"},
                col,
                "int",
                note=(
                    f"Outputs of {lab} (of 962) that {what}, by the translation extractor "
                    "(scoring/flores_extract.py: after_label_line / first_line / inline_label); "
                    "unvalidated by a human."
                ),
            )
        if m == "m0":
            continue
        comp = f"{lab} - M0"
        _diff_ci(
            reg,
            f"ft.dchrf.first.{m}",
            diff,
            {"comparison": comp, "metric": "chrf"},
            DIFF,
            "+.2f",
            note=f"{comp}, paired bootstrap over sentences. " + cut,
        )


def _register_validation_loss(reg: Registry) -> None:
    """B32: held-out fixed-mask loss at the start and end of each adapter's training."""
    pts = {}
    for arm in ("m1", "m2"):
        rel, out = TRAIN_LOG.format(arm=arm), TRAIN_OUT.format(arm=arm)
        v = val_points(reg.path(rel).read_text(encoding="utf-8"))
        last = max(v)
        summary = json.loads(reg.path(out).read_text(encoding="utf-8").strip().splitlines()[-1])
        if (v[0]["val_fixed"], v[last]["val_fixed"]) != (
            summary["val_fixed_start"],
            summary["val_fixed_end"],
        ):
            raise RegistryError(f"{arm}: log.jsonl and {out} disagree on the validation loss")
        pts[arm] = (v[0], v[last], rel, out)
    if pts["m1"][0]["val_fixed"] != pts["m2"][0]["val_fixed"]:
        raise RegistryError("M1 and M2 start from different validation losses")
    what = (
        "Held-out loss on the fixed-mask validation set (the standard masked-diffusion loss on 256 "
        "validation examples, 27,383 supervised positions, masks fixed once), as the training log "
        "states it (log.jsonl records of kind val). "
    )
    start_rel = pts["m1"][2]
    reg.computed(
        "ft.val.start",
        pts["m1"][0]["val_fixed"],
        ".4f",
        source=f"{start_rel} [kind=val, step=0] val_fixed (identical in the M2 log)",
        files=[start_rel, pts["m2"][2]],
        note=what + "Step 0 (before any update); the same for both adapters (checked).",
    )
    for arm in ("m1", "m2"):
        end, rel, out = pts[arm][1], pts[arm][2], pts[arm][3]
        reg.computed(
            f"ft.val.end.{arm}",
            end["val_fixed"],
            ".4f",
            source=f"{rel} [kind=val, step={end['step']}] val_fixed",
            files=[rel, out],
            note=what + f"{arm.upper()} after step {end['step']} (end of training); equals {out}.",
        )
        reg.literal(
            f"ft.train.diverged.{arm}",
            1,
            "int",
            rel=out,
            pattern=r'"diverged": true',
            note=(
                f"The training summary of {arm.upper()} states diverged = true: the trainer's rule "
                "is `not (final fixed-support validation loss <= the step-0 one)` "
                "(training/trainer.py); here the final loss is above the initial one. It is a "
                "flag of that rule, not of non-finite values (nonfinite = false)."
            ),
        )
    m2 = pts["m2"]
    for tag, rec in (("start", m2[0]), ("end", m2[1])):
        reg.computed(
            f"ft.loss.native.m2.{tag}",
            rec["m2_native"],
            ".3f",
            source=f"{m2[2]} [kind=val, step={rec['step']}] m2_native",
            files=[m2[2]],
            note=(
                "M2's own (PARD-aligned) loss on the same 256 validation examples, the quantity "
                "the M2 adapter optimises; log.jsonl field m2_native, " + tag + " of training."
            ),
        )


def _register_clock_details(reg: Registry) -> None:
    """B33: batch size, peak memory, merged-versus-unmerged identity, fused and active-rows ratios."""
    for b in ("b32", "b1"):
        rel = SPEED.format(b=b)
        speed, pairs, summary = f"{rel}/speed.csv", f"{rel}/pairs.csv", f"{rel}/summary.md"
        bs = int(b[1:])
        key = "ft.clock.batch" if b == "b32" else f"ft.clock.batch.{b}"
        reg.literal(
            key,
            bs,
            "int",
            rel=summary,
            pattern=rf"\(batch size {bs}\)",
            note=f"Batch size of the {b} wall-clock run (frozen batches; MGSM-es, PARD tau 0.9).",
        )
        base = f"Wall clock {b} (MGSM-es, PARD tau 0.9, one L4). "
        for variant in ("m0", "unmerged", "merged"):
            reg.cell(
                f"ft.clock.mem.{variant}.{b}",
                speed,
                {"config_id": CFG[variant]},
                "peak_mem_gib_p1",
                ".1f",
                note=base
                + f"Peak GPU memory (GiB), pass 1, config '{CFG[variant]}' (pass 2 differs by under 0.01 GiB).",
            )
        reg.cell(
            f"ft.clock.fused.{b}",
            speed,
            {"config_id": CFG["fused"]},
            "ratio_to_reference_mean",
            ".2f",
            note=base + f"Time ratio to M0, mean of two passes, config '{CFG['fused']}'.",
        )
        if b == "b32":
            reg.cell(
                f"ft.clock.m0active.{b}",
                speed,
                {"config_id": CFG["m0active"]},
                "ratio_to_reference_mean",
                ".2f",
                note=base
                + f"M0 with only the active rows decoded: time ratio to M0 all rows, config '{CFG['m0active']}'.",
            )
        where = {
            "rule": "variant",
            "label_a": LABEL["merged"],
            "label_b": LABEL["unmerged"],
        }
        p1 = _csv_row(reg, pairs, {**where, "pass": "1"})
        p2 = _csv_row(reg, pairs, {**where, "pass": "2"})
        if any(p1[c] != p2[c] for c in ("identical_outputs", "n_paired", "n_differ")):
            raise RegistryError(f"{pairs}: merged vs unmerged identity differs between passes")
        inote = (
            base + "Merged (merged-bf16) against unmerged (peft-fp32) M2, same items and decoder: "
            "outputs identical token by token (pass 1; pass 2 gives the same counts, checked). "
            "Merging the adapter changes the outputs. "
        )
        w1 = {**where, "pass": "1"}
        reg.cell(
            f"ft.clock.merged.identical.{b}", pairs, w1, "identical_outputs", "int", note=inote
        )
        reg.cell(f"ft.clock.merged.identical.{b}.n", pairs, w1, "n_paired", "int", note=inote)
        reg.cell(
            f"ft.clock.merged.identical.{b}.share",
            pairs,
            w1,
            "identical_outputs_share",
            ".1f",
            scale=100,
            note=inote + "Share in percent.",
        )
        reg.cell(f"ft.clock.merged.diffitems.{b}", pairs, w1, "n_differ", "int", note=inote)


def _register_cost(reg: Registry) -> None:
    """B43: GPU hours of the second checkpoint; training hours cross-checked with the logs."""
    reg.literal(
        "ft.cost.cp2",
        1.74,
        ".2f",
        rel=C2_COST,
        pattern=r"\*\*1\.74 L4-hours were counted when this file was written\.\*\*",
        note=(
            "L4-hours counted for checkpoint 2 (FLORES+ en->es) when COST.md was written, the "
            "union of the launch and job intervals. The launch went on to LAUNCH END 21:43:13Z "
            f"({C2_RUNLOG}) from a 19:57:00Z start, 1.77 h in all; COST.md expects about 1.9."
        ),
    )
    chain = reg.path(CHAIN_LOG).read_text(encoding="utf-8")
    for arm, note_val in (("m1", 4.17), ("m2", 4.21)):
        log_rel = TRAIN_LOG.format(arm=arm)
        hours = chain_hours(chain, arm)
        if abs(hours - note_val) > 0.005:
            raise RegistryError(f"{arm}: chain log gives {hours:.3f} h, the vault note {note_val}")
        reg.computed(
            f"ft.cost.l4h.{arm}.chain",
            hours,
            ".2f",
            source=f"{CHAIN_LOG}: time from 'train {arm} start' to 'train {arm} exit='",
            files=[CHAIN_LOG],
            note=(
                f"Wall-clock L4-hours of the {arm.upper()} training job (model load, 676 updates, "
                f"validation and checkpoints). Equals the vault note's {note_val} used by "
                f"ft.cost.l4h.{arm}, so no correction was needed."
            ),
        )
        last = [
            json.loads(x)
            for x in reg.path(log_rel).read_text(encoding="utf-8").splitlines()
            if x and '"kind": "train"' in x
        ][-1]
        reg.computed(
            f"ft.cost.l4h.{arm}.loop",
            last["elapsed_s"] / 3600.0,
            ".2f",
            source=f"{log_rel}: elapsed_s of the last train record / 3600",
            files=[log_rel],
            note=(
                f"Training-loop hours of {arm.upper()} (676 updates only, as the trainer clocks "
                "them), smaller than the job's wall clock by the model load, validations and checkpoints."
            ),
        )


# --------------------------------------------------------------------------- threshold sweep (H3)

# ft-es checkpoint 3 (E2, gap run H3): PARD tau sweep on MGSM-es. The report of record joins the
# tau = 0.9 cells of checkpoint 1 (a replicate on the new VM was 200/200 token-identical) with
# the new cells of `ft-es-c3-tau`. Registered question Q6 (`specs/ft_es_experiment/preregistration.md`):
# the score against tokens-per-forward curves and the interpolated comparison at equal tokens per
# forward. The paired differences across thresholds are not in the report: computed here.
C3 = "results/ft-es/checkpoint-3/tables/report-20261210T001403Z"
EXP_TAU = "ft-es-c3-tau"
SWEEP_TAUS = {
    "m0": ("0.95", "0.9", "0.8", "0.7", "0.6", "0.55"),
    "m1": ("0.95", "0.9", "0.8", "0.7"),
    "m2": ("0.95", "0.9", "0.8", "0.7"),
}
SWEEP_PAIRED = ("0.7", "0.6")  # M0 thresholds compared item by item with M2 at tau 0.9


def tau_tag(tau: str) -> str:
    """Key fragment of a threshold: '0.7' -> 't07', '0.95' -> 't095', '0.55' -> 't055'."""
    return "t" + tau.replace(".", "")


def _register_sweep(reg: Registry, cells_es: Mapping[tuple[str, str], list]) -> None:
    points = f"{C3}/mgsm-es_e2_points.csv"
    overlap = f"{C3}/mgsm-es_e2_overlap.csv"
    tau_rows = _cells(load_items(reg.root, [EXP_TAU]))
    files = {"0.9": f"results/{EXP_MGSM['es']}/items.csv"}

    def rows_of(m: str, tau: str) -> list[Mapping[str, str]]:
        if tau == "0.9":
            return cells_es[(MODEL_KEYS[m], CORE_SETTING)]
        return tau_rows[(MODEL_KEYS[m], f"ptau{tau}-b32")]

    for m, taus in SWEEP_TAUS.items():
        for tau in taus:
            where = {"model": REPORT_LABEL[m], "tau": tau}
            row = _csv_row(reg, points, where)
            rows = rows_of(m, tau)
            _check_close(f"sweep tpf {m} {tau}", mean_tpf(rows), float(row["tpf"]))
            _check_close(f"sweep acc {m} {tau}", accuracy(rows), 100 * float(row["accuracy"]))
            key = f"ft.sweep.{m}.{tau_tag(tau)}"
            reg.cell(f"{key}.tau", points, where, "tau", f".{len(tau) - 2}f", note="PARD threshold")
            _cell_ci(
                reg,
                f"{key}.tpf",
                points,
                where,
                ("tpf", "tpf_ci_lo", "tpf_ci_hi"),
                ".2f",
                note="PARD tau sweep, checkpoint 3 report of record. "
                + TPF_NOTE.replace("PARD tau 0.9, ", f"PARD tau {tau}, "),
            )
            _cell_ci(
                reg,
                f"{key}.acc",
                points,
                where,
                ("accuracy", "accuracy_ci_lo", "accuracy_ci_hi"),
                ".1f",
                scale=100,
                note="PARD tau sweep, checkpoint 3 report of record. " + ACC_NOTE,
            )
            # Word breaks, the paper's definition (non-words + splices per 100 words), checked
            # against the two published per-100-word columns of the bench summary.
            exp = EXP_MGSM["es"] if tau == "0.9" else EXP_TAU
            summary = f"results/{exp}/summary_broken_words_v2.csv"
            srow = _csv_row(
                reg,
                summary,
                {"model": MODEL_KEYS[m], "setting": f"ptau{tau}-b32", "tau": "1.5"},
            )
            wb = word_breaks_per_100(rows)
            _check_close(
                f"sweep wb {m} {tau}",
                wb,
                float(srow["non_word_per_100_words"]) + float(srow["splice_per_100_words"]),
                1e-4,
            )
            reg.computed(
                f"{key}.wb",
                wb,
                ".2f",
                source=(
                    f"100*sum(bw_non_word+bw_splice)/sum(bw_words), {MODEL_KEYS[m]} "
                    f"ptau{tau}-b32, results/{exp}/items.csv; equals non_word_per_100_words + "
                    f"splice_per_100_words of {summary} (tau 1.5)"
                ),
                files=[f"results/{exp}/items.csv", summary],
                status="exploratory",
                note="Word breaks per 100 words (broken_words@2, tau 1.5, unvalidated).",
            )

    # Registered Q6 reading: accuracy of each model interpolated at M2's tau 0.9 tokens per pass.
    m2_tpf = _csv_row(reg, points, {"model": "M2", "tau": "0.9"})["tpf"]
    where = {"tpf": m2_tpf}
    reg.cell("ft.sweep.eq.tpf", overlap, where, "tpf", ".2f", note="M2 at tau 0.9")
    for col, key in (("M0", "m0"), ("M1", "m1"), ("M2", "m2")):
        reg.cell(
            f"ft.sweep.eq.{key}",
            overlap,
            where,
            col,
            ".1f",
            scale=100,
            note="Accuracy linearly interpolated at M2's tau 0.9 tokens per pass (Q6), no interval.",
        )
    for col, key in (("M2 - M0", "m2-m0"), ("M2 - M1", "m2-m1")):
        reg.cell(
            f"ft.sweep.eq.{key}",
            overlap,
            where,
            col,
            "+.1f",
            scale=100,
            note="Difference of interpolated accuracies (Q6), percentage points, no interval.",
        )

    # Paired across thresholds: M2 at tau 0.9 against M0 at a lower tau (exploratory).
    m2_rows = rows_of("m2", "0.9")
    for tau in SWEEP_PAIRED:
        m0_rows = rows_of("m0", tau)
        tag = f"m2-m0{tau_tag(tau)}"
        src_files = [files["0.9"], f"results/{EXP_TAU}/items.csv"]
        common = (
            f"M2 (tau 0.9, {files['0.9']}) minus M0 (tau {tau}, results/{EXP_TAU}/items.csv), "
            f"paired by item_id, {N_RESAMPLES} resamples, seed {SEED}"
        )
        a, b = aligned(m2_rows, m0_rows, lambda r: 100.0 * float(r["mgsm_final_correct"]))
        acc = paired_diff_ci(a, b)
        a, b = aligned(m2_rows, m0_rows, tpf_item)
        tpf = paired_diff_ci(a, b)
        wb = paired_ratio_diff_ci(m0_rows, m2_rows, wb_pair, scale=100.0)[:3]
        for name, vals, fmt, what in (
            (f"ft.sweep.dacc.{tag}", acc, "+.1f", "accuracy, percentage points"),
            (f"ft.sweep.dtpf.{tag}", tpf, "+.2f", "tokens per pass (mean of item ratios)"),
            (
                f"ft.sweep.dwb.m0{tau_tag(tau)}-m2",
                wb,
                "+.2f",
                "word breaks per 100 words, M0 minus M2 (ratio of sums, unvalidated)",
            ),
        ):
            for suffix, val in zip(("est", "lo", "hi"), vals, strict=True):
                reg.computed(
                    f"{name}.{suffix}",
                    val,
                    fmt,
                    source=f"{what}: {common}",
                    files=src_files,
                    status="exploratory",
                )
            reg.interval(f"{name}.ci", f"{name}.lo", f"{name}.hi")

    # Paired at equal threshold: M2 minus M0 at each swept tau, and M2 at a lower tau minus M2 at
    # tau 0.9 (exploratory). The tau 0.9 pair is ft.dacc.m2.es / ft.dtpf.m2.es (checkpoint 1).
    acc_of = lambda r: 100.0 * float(r["mgsm_final_correct"])  # noqa: E731
    pairs = [
        (
            f"ft.sweep.eqtau.{tau_tag(t)}",
            rows_of("m2", t),
            rows_of("m0", t),
            f"M2 minus M0 at tau {t}",
        )
        for t in ("0.95", "0.8", "0.7")
    ]
    pairs += [
        (
            f"ft.sweep.m2.{tau_tag(t)}-t09",
            rows_of("m2", t),
            m2_rows,
            f"M2 at tau {t} minus M2 at tau 0.9",
        )
        for t in ("0.8", "0.7")
    ]
    for base, a_rows, b_rows, what in pairs:
        common = f"{what}, paired by item_id, {N_RESAMPLES} resamples, seed {SEED}"
        for metric, value, fmt in (("dacc", acc_of, "+.1f"), ("dtpf", tpf_item, "+.2f")):
            a, b = aligned(a_rows, b_rows, value)
            vals = paired_diff_ci(a, b)
            for suffix, val in zip(("est", "lo", "hi"), vals, strict=True):
                reg.computed(
                    f"{base}.{metric}.{suffix}",
                    val,
                    fmt,
                    source=f"{'accuracy, points' if metric == 'dacc' else 'tokens per pass'}: {common}",
                    files=[files["0.9"], f"results/{EXP_TAU}/items.csv"],
                    status="exploratory",
                )
            reg.interval(f"{base}.{metric}.ci", f"{base}.{metric}.lo", f"{base}.{metric}.hi")


# --------------------------------------------------------------------------- key listing


def keys_markdown(reg: Registry, prefix: str = "ft.") -> str:
    lines = ["| key | display | kind | source |", "|---|---|---|---|"]
    for key in sorted(k for k in reg.entries if k.startswith(prefix)):
        e = reg.entries[key]
        src = e.source.replace("|", "\\|")
        lines.append(f"| `{key}` | {e.display} | {e.kind} | {src} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Register the ft-es numbers and list them.")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument(
        "--keys-md", type=Path, default=None, help="write the key table (markdown) here"
    )
    args = ap.parse_args(argv)
    reg = Registry(args.data_root)
    register(reg)
    kinds: dict[str, int] = {}
    for e in reg.entries.values():
        kinds[e.kind] = kinds.get(e.kind, 0) + 1
    print(f"ft entries: {len(reg.entries)} {kinds}")
    if args.keys_md:
        args.keys_md.parent.mkdir(parents=True, exist_ok=True)
        args.keys_md.write_text(keys_markdown(reg), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
