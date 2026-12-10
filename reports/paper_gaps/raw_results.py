# ruff: noqa: E501
"""Raw results of the paper-gap section 2: word breaks per 100 words and MGSM accuracy per cell, with no
subtraction. Run from the repository root (it imports the project package, no GPU, no weights):

    uv run python reports/paper_gaps/raw_results.py

Word breaks: `analysis/gap_h4.py` itself, per cell. Each (model, setting, language) cell is prepared with
table 37's `_prepare` (the broken_words@2 rows, word_break = non_word + splice, duplicates excluded, the
same response-language rule) and its rate and paired-bootstrap CI come from `gap_h4.cell_rate` (10,000
resamples, seed 0). The validation step checks that the same route reproduces the H4 cells.csv values.

Accuracy: `mgsm_final_correct` of the items file where the column exists; otherwise the repo's own
`items.mgsm_final_columns` (the function that writes that column) applied to each sample's
`output_text` of the run, with the item's gold answer. Those cells are cp1, cp3, cp4 and the Qwen AR run.

Realized parallelism: mean `tpf_content` over the cell's items (the items file's column).

Writes reports/paper_gaps/data/raw_results.csv. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dllm_planners.analysis import gap_h4 as H  # noqa: E402
from dllm_planners.analysis import table37 as T  # noqa: E402
from dllm_planners.analysis.items import mgsm_final_columns, read_items_csv  # noqa: E402

OUT = HERE / "data" / "raw_results.csv"
ANALYSIS_RUNS = ROOT.parent / "dllm-planners-analysis" / "runs"
NEMO = "nemotron-labs-diffusion-3b"
NEMO_AR = "nemotron-labs-diffusion-3b-ar"
V2 = "fast-dllm-v2-7b"
QWEN = "qwen2.5-7b-instruct-ar"
NEMO5 = ("es", "en", "de", "fr", "ru")
ES_EN = ("es", "en")
DE_FR_RU = ("de", "fr", "ru")

A = "results/nemo-a-mgsm/items.csv"
B = "results/nemo-b-mgsm11/items.csv"
H4N = "results/gap-h4-nemo-mgsm5/items.csv"
H4V = "results/gap-h4-v2-mgsm5/items.csv"
CP1 = "results/cp1-main-mgsm/items.csv"
CP3D = "results/cp3-dllm-mgsm/items.csv"
CP4D = "results/cp4-dllm-mgsm/items.csv"
CP3A = "results/cp3-ar-mgsm/items.csv"
C3 = "results/ft-es-c3-tau/items.csv"
C1 = "results/ft-es-c1-mgsm-es/items.csv"

# (block, row label, source items file, model, setting, languages)
SPECS = [
    ("nemotron", "AR (ar-b32)", A, NEMO_AR, "ar-b32", ES_EN),
    ("nemotron", "AR (ar-b32)", B, NEMO_AR, "ar-b32", DE_FR_RU),
    ("nemotron", "L2R τ 1.0 (ptau1.0-b32)", A, NEMO, "ptau1.0-b32", ES_EN),
    ("nemotron", "top-k k = 1 (k1-b32)", H4N, NEMO, "k1-b32", NEMO5),
    ("nemotron", "top-k k = 2 (k2-b32)", A, NEMO, "k2-b32", ES_EN),
    ("nemotron", "PARD τ 0.9 (ptau0.9-b32)", A, NEMO, "ptau0.9-b32", ES_EN),
    ("nemotron", "PARD τ 0.9 (ptau0.9-b32)", B, NEMO, "ptau0.9-b32", DE_FR_RU),
    ("nemotron", "top-k k = 4 (k4-b32)", H4N, NEMO, "k4-b32", NEMO5),
    ("fast", "L2R τ 1.0 (ptau1.0-b16)", CP4D, V2, "ptau1.0-b16", ES_EN),
    ("fast", "top-k k = 1 (k1-b16)", H4V, V2, "k1-b16", NEMO5),
    ("fast", "top-k k = 2 (k2-b16)", CP1, V2, "k2-b16", ES_EN),
    ("fast", "threshold τ 0.9 (tau0.9-b16)", CP1, V2, "tau0.9-b16", ES_EN),
    ("fast", "PARD τ 0.9 (ptau0.9-b16)", CP3D, V2, "ptau0.9-b16", ES_EN),
    ("fast", "top-k k = 4 (k4-b16)", H4V, V2, "k4-b16", NEMO5),
    ("fast", "top-k k = 8 (k8-b16)", CP1, V2, "k8-b16", ES_EN),
    ("reference", "Qwen2.5-7B-Instruct AR (ar-gen-b16)", CP3A, QWEN, "ar-gen-b16", ES_EN),
    ("note", "top-k k = 1 (k1-b16), cp1-main-mgsm", CP1, V2, "k1-b16", ES_EN),
    ("m0sweep", "M0 PARD τ 0.95", C3, NEMO, "ptau0.95-b32", ("es",)),
    ("m0sweep", "M0 PARD τ 0.9", C1, NEMO, "ptau0.9-b32", ("es",)),
    ("m0sweep", "M0 PARD τ 0.8", C3, NEMO, "ptau0.8-b32", ("es",)),
    ("m0sweep", "M0 PARD τ 0.7", C3, NEMO, "ptau0.7-b32", ("es",)),
    ("m0sweep", "M0 PARD τ 0.6", C3, NEMO, "ptau0.6-b32", ("es",)),
    ("m0sweep", "M0 PARD τ 0.55", C3, NEMO, "ptau0.55-b32", ("es",)),
]

_items: dict[str, list[dict]] = {}


def items(src: str) -> list[dict]:
    if src not in _items:
        _items[src] = read_items_csv(ROOT / src)
    return _items[src]


def run_dir(run_id: str) -> Path | None:
    for base in (ROOT / "runs", ANALYSIS_RUNS):
        if (base / run_id).is_dir():
            return base / run_id
    return None


def recomputed_accuracy(cell: list[dict]) -> list[float | None]:
    """mgsm_final_correct from each sample's output_text (the items builder's own function)."""
    out: list[float | None] = []
    for r in cell:
        d = run_dir(r["run_id"])
        if d is None:
            raise SystemExit(f"no run folder for {r['run_id']} (needed for accuracy)")
        result = json.loads(
            (d / "samples" / r["item_id"] / "result.json").read_text(encoding="utf-8")
        )
        out.append(
            mgsm_final_columns("mgsm", result["output_text"], r["gold_answer"])[
                "mgsm_final_correct"
            ]
        )
    return out


def validate_recompute(src: str, model: str, setting: str, lang: str) -> str:
    """Route check: recompute `mgsm_final_correct` on a cell that has the column and compare."""
    cell = [
        r
        for r in items(src)
        if r["model"] == model and r["setting"] == setting and r["lang"] == lang
    ]
    if run_dir(cell[0]["run_id"]) is None:
        return "no local run folder to validate against"
    have = [r["mgsm_final_correct"] for r in cell]
    got = recomputed_accuracy(cell)
    bad = sum(1 for a, b in zip(have, got, strict=True) if a != b)
    return f"recomputed {len(cell)} items, {bad} differ from the items column"


def cell_result(src: str, model: str, setting: str, lang: str) -> dict:
    cell = [
        r
        for r in items(src)
        if r["model"] == model and r["setting"] == setting and r["lang"] == lang
    ]
    if not cell:
        raise SystemExit(f"{src}: no rows for {model} {setting} {lang}")
    if {r["bw_tau"] for r in cell} != {1.5} or {r["bw_scorer"] for r in cell} != {"broken_words@2"}:
        raise SystemExit(f"{src}: {model} {setting} {lang}: unexpected bw_tau or bw_scorer")
    prepped, _ = T._prepare(cell, "word_break")
    prep = H.Prepared(
        rows=prepped,
        model=model,
        low=setting,
        high=setting,
        langs=(lang,),
        pairs=(),
        dropped_pairs=(),
    )
    res = H.cell_rate(prep, setting, lang)
    scored = [r for r in cell if r["bw_words"] is not None and r["bw_words"] > 0]
    words = sum(r["bw_words"] for r in cell if r["bw_words"] is not None)
    broken = sum(T.word_break_count(r) or 0 for r in cell if r["bw_words"] is not None)
    tpf = sum(r["tpf_content"] for r in cell) / len(cell)
    if all(r["mgsm_final_correct"] is not None for r in cell):
        acc_vals = [r["mgsm_final_correct"] for r in cell]
        acc_src = "items column mgsm_final_correct"
    else:
        acc_vals = recomputed_accuracy(cell)
        acc_src = "recomputed: items.mgsm_final_columns on the run outputs"
    acc = [v for v in acc_vals if v is not None]
    return {
        "n_items": len(cell),
        "n_scored": len(scored),
        "words": words,
        "broken": broken,
        "wb_per_100": res.estimate,
        "wb_ci_low": res.ci_low,
        "wb_ci_high": res.ci_high,
        "tpf_mean": tpf,
        "acc_n": len(acc),
        "acc_mean": sum(acc) / len(acc),
        "acc_source": acc_src,
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows_out: list[dict] = []
    for block, label, src, model, setting, langs in SPECS:
        for lang in langs:
            res = cell_result(src, model, setting, lang)
            rows_out.append(
                {
                    "block": block,
                    "row": label,
                    "model": model,
                    "setting": setting,
                    "source": src,
                    "lang": lang,
                    **res,
                }
            )
    # the realized parallelism of a row (mean over its languages, whatever the source file) orders the table
    order: dict[tuple, list[float]] = {}
    for r in rows_out:
        if r["block"] in ("nemotron", "fast", "reference", "note"):
            order.setdefault((r["block"], r["row"]), []).append(r["tpf_mean"])
    for r in rows_out:
        key = (r["block"], r["row"])
        r["row_tpf_order"] = round(sum(order[key]) / len(order[key]), 6) if key in order else ""
    fields = list(rows_out[0].keys())
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows_out:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows_out)} cells")
    print("validation (accuracy route):", validate_recompute(H4V, V2, "k1-b16", "es"))
    print("validation (accuracy route):", validate_recompute(H4N, NEMO, "k4-b32", "es"))


if __name__ == "__main__":
    main()
