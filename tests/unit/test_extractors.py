"""Answer extractors and the extractor-evaluation CLI (design 2026-11-27 §6, E1)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from dllm_planners.scoring.extractors import (
    final_answer,
    lenient_answer,
    wilson_ci,
)

ROOT = Path(__file__).resolve().parents[2]


def test_bold_number_final_vs_last_number():
    text = "So, Kylar needs to pay **$64** for 16 glasses."
    assert final_answer(text) == 64
    assert lenient_answer(text) == 16


def test_boxed_both():
    text = "\\(\\boxed{12}\\)."
    assert final_answer(text) == 12
    assert lenient_answer(text) == 12


def test_equals_rule_ignores_trailing_chat():
    assert final_answer("80 - 60 = 20\n\n¡Que tengas un gran día!") == 20


def test_first_number_in_last_numeric_sentence():
    text = "John is 45 miles from home at the end of those 4 hours."
    assert final_answer(text) == 45


def test_stop_token_stripped():
    assert lenient_answer("the answer is 7<|im_end|> and 99") == 7
    assert final_answer("so **8**<|endoftext|>junk 5") == 8


def test_no_number_and_thousands():
    assert final_answer("no digits here") is None
    assert lenient_answer("") is None
    assert lenient_answer("total 1,250 dollars") == 1250


def test_wilson():
    lo, hi = wilson_ci(0, 60)
    assert lo == 0.0 and 0.0 < hi < 0.1
    lo, hi = wilson_ci(30, 60)
    assert lo < 0.5 < hi


def _script():
    spec = importlib.util.spec_from_file_location(
        "extractor_eval", ROOT / "scripts/extractor_eval.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_run(root: Path, run_id: str, outputs: dict[str, str]) -> Path:
    run = root / run_id
    (run / "samples").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"run_id": run_id}), encoding="utf-8")
    for item, text in outputs.items():
        d = run / "samples" / item
        d.mkdir()
        (d / "result.json").write_text(
            json.dumps({"sample_id": item, "output_text": text}), encoding="utf-8"
        )
    return run


def test_export_and_score_roundtrip(tmp_path):
    mod = _script()
    outs_a = {f"mgsm-es-{i}": f"pasos... **{i + 10}** vale {i}." for i in range(4)}
    outs_b = {f"mgsm-en-{i}": f"so **{i + 5}** for {i + 100} items." for i in range(4)}
    run_a = _make_run(tmp_path / "runs", "cellA", outs_a)
    run_b = _make_run(tmp_path / "runs", "cellB", outs_b)
    items = tmp_path / "items.csv"
    with items.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["run_id", "item_id", "lang", "gold_answer", "quality_primary", "extracted_answer"]
        )
        for i in range(4):
            w.writerow(["cellA", f"mgsm-es-{i}", "es", i + 10, 0, i])
            w.writerow(["cellB", f"mgsm-en-{i}", "en", i + 5, 0, i + 100])
    out = tmp_path / "out"
    rc = mod.main(
        [
            "export",
            "--cells",
            str(run_a),
            str(run_b),
            "--items",
            str(items),
            "--n-per-cell",
            "3",
            "--seed",
            "0",
            "--out-dir",
            str(out),
        ]
    )
    assert rc == 0
    sheet = list(csv.DictReader((out / "sheet.csv").open(encoding="utf-8")))
    key = list(csv.DictReader((out / "key.csv").open(encoding="utf-8")))
    assert len(sheet) == len(key) == 6
    assert set(sheet[0]) == {"row_id", "lang", "output_tail", "human_answer"}
    assert "cellA" not in (out / "sheet.csv").read_text(encoding="utf-8")
    assert all(len(r["output_tail"]) <= 400 for r in sheet)
    # fill human answers with the gold
    gold = {k["row_id"]: k["gold_answer"] for k in key}
    for r in sheet:
        r["human_answer"] = gold[r["row_id"]]
    with (out / "sheet.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0]))
        w.writeheader()
        w.writerows(sheet)
    report = tmp_path / "report.csv"
    rc = mod.main(
        [
            "score",
            "--sheet",
            str(out / "sheet.csv"),
            "--key",
            str(out / "key.csv"),
            "--out",
            str(report),
        ]
    )
    assert rc == 0
    rows = list(csv.DictReader(report.open(encoding="utf-8")))
    by = {(r["cell"], r["lang"], r["extractor"]): r for r in rows}
    assert float(by[("cellA", "es", "official")]["error_rate"]) == 1.0
    assert float(by[("cellA", "es", "final")]["error_rate"]) == 0.0
    assert float(by[("cellB", "en", "final")]["error_rate"]) == 0.0
    assert float(by[("cellB", "en", "lenient")]["error_rate"]) == 1.0


def test_export_requires_items_match(tmp_path):
    mod = _script()
    run = _make_run(tmp_path / "runs", "cellA", {"mgsm-es-0": "1"})
    items = tmp_path / "items.csv"
    items.write_text(
        "run_id,item_id,lang,gold_answer,quality_primary,extracted_answer\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        mod.main(
            ["export", "--cells", str(run), "--items", str(items), "--out-dir", str(tmp_path / "o")]
        )
