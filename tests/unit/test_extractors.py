"""Answer extractors and the extractor-evaluation CLI (design 2026-11-27 §6, E1)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest

from dllm_planners.scoring.extractors import (
    _boxed,
    final_answer,
    lenient_answer,
    strip_stop,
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


def test_parse_float_currency_and_invalid():
    mod = _script()
    assert mod._parse_float("$18") == 18
    assert mod._parse_float("$1,250.00") == 1250
    assert mod._parse_float("-$3") == -3
    assert mod._parse_float("$18.") == 18
    assert mod._parse_float("600.") == 600
    assert mod._parse_float("$57,500.") == 57500
    assert mod._parse_float("$29.00.") == 29
    assert mod._parse_float("38.33$.") == 38.33
    assert mod._parse_float("5..") == 5
    assert mod._parse_float(".") is None
    assert mod._parse_float("[invalid]") is None
    assert mod._parse_float("") is None
    assert mod._parse_float("none") is None


def _write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def test_score_dollar_official_and_none_sentinel(tmp_path):
    mod = _script()
    sheet = tmp_path / "sheet.csv"
    key = tmp_path / "key.csv"
    _write_rows(
        sheet,
        [
            ["row_id", "lang", "output_tail", "human_answer"],
            ["r0", "en", "x", "18"],
            ["r1", "en", "x", "none"],
            ["r2", "en", "x", "none"],
            ["r3", "en", "x", ""],
        ],
    )
    head = [
        "row_id",
        "cell",
        "item_id",
        "lang",
        "gold_answer",
        "quality_primary",
        "official_answer",
        "output_text",
    ]
    _write_rows(
        key,
        [
            head,
            ["r0", "c", "a", "en", "18", "1", "$18", "so **$18** total"],
            ["r1", "c", "b", "en", "5", "0", "[invalid]", "no digits here"],
            ["r2", "c", "d", "en", "5", "0", "7", "it is 7"],
            ["r3", "c", "e", "en", "5", "0", "7", "it is 7"],
        ],
    )
    out = tmp_path / "r.csv"
    assert mod.main(["score", "--sheet", str(sheet), "--key", str(key), "--out", str(out)]) == 0
    by = {r["extractor"]: r for r in csv.DictReader(out.open(encoding="utf-8"))}
    # r3 is blank (skipped), so n = 3; only r2 (an answer where there is none) is an error
    assert by["official"]["n"] == "3"
    assert by["official"]["errors"] == "1"
    assert by["final"]["errors"] == "1"
    assert by["lenient"]["errors"] == "1"


def test_spanish_inverted_marks_do_not_split_sentences():
    # `¡`/`¿` open a sentence: the old split cut after them, orphaning the number
    assert final_answer("Gasta 3 + 4 = 7 dólares. ¿Cuántos quedan? ¡Quedan 12!") == 12
    assert final_answer("Tiene 5 manzanas. ¡Qué bien!") == 5
    assert final_answer("Primero 2 + 3 = 5.\n¿Y el total? Es ¡20 en total!") == 20


def test_list_markers_do_not_make_a_step_number_the_last_sentence():
    text = "1. Buy 4 pens 2. Buy 5 notebooks 3. Total: 18"
    assert final_answer(text) == 18
    assert final_answer("1. First step\n2. Second step\n3. Total: 18") == 18
    # marker alone on its line, then the item
    assert final_answer("Steps:\n1.\nAdd 3 and 4\n2.\nThe total is 7") == 7


def test_trailing_list_marker_is_not_the_answer():
    text = "1. Add 3 and 4 to get 7. 2. Then double it to get 14. 3."
    # a dangling final marker has no item: it must not hide the last real sentence
    assert final_answer(text) == 14


def test_smoke_style_boxed_ending():
    text = "Step 1. Cost 3 x 4 = 12.\nStep 2. Add 6.\n\n$$ \\boxed{18} $$"
    assert _boxed(text) == 18  # the boxed rule fires, not the sentence fallback
    assert final_answer(text) == 18
    text = "**Respuesta:** hay 7 en total.\n\n$$ \\boxed{18} $$<|im_end|>"
    assert _boxed(strip_stop(text)) == 18
    assert final_answer(text) == 18


def test_sentence_number_followed_by_period_is_kept():
    # not a list: no previous marker, the number ends the sentence
    assert final_answer("He pays 3. Then he pays 5. Then rests") == 5
    assert final_answer("The total is 18.") == 18


def test_a_real_sentence_ending_in_the_next_list_number_keeps_its_answer():
    assert final_answer("1. 3 + 4 = 7.\n2. 7 - 4 = 3.") == 3
    assert final_answer("1. Add 3 and 4.\n2. Subtract 4.\nSo the answer is 3.") == 3
    # the inline list cases still drop their markers
    assert final_answer("1. Buy 4 pens 2. Buy 5 notebooks 3. Total: 18") == 18


def test_a_lone_number_line_is_an_answer_when_no_list_precedes_it():
    assert final_answer("The answer is:\n18.") == 18
    assert final_answer("En total tiene:\n12.") == 12
    assert final_answer("Total:\n2.") == 2
