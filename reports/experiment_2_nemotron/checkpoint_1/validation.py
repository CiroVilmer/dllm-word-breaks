# ruff: noqa: E501
"""Accuracy of the FLORES+ translation extractor (flores_extract.py) and of the official first-line
cut, on the labelled validation sheet written by flores_rescore.py.

Inputs: data/validation/flores_sheet.csv (stratified random sample, seed 0: 14 es + 4 en items per
Nemotron cell, 3 es + 2 en per reference cell) and data/validation/flores_labels.csv (one label per
row; labelled by a reviewing agent that did not write the extractor, from the source sentence, the
output and the extracted text; not human labels). Checks that every sheet row has exactly one label
and that the sheet's `extracted` column equals the current extractor's output.

Correct extractor: OK, OK_CUT or EMPTY_OK. Correct official cut: OK or OK_CUT.
Writes data/validation/flores_validation.csv (groups: all, Nemotron es, Nemotron en, references).
Run from the repository root: uv run python reports/experiment_2_nemotron/checkpoint_1/validation.py
Not reviewed by a human.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from flores_extract import extract  # noqa: E402

V = HERE / "data" / "validation"
OK_EX = {"OK", "OK_CUT", "EMPTY_OK"}
OK_OFF = {"OK", "OK_CUT"}
LABELS_EX = OK_EX | {"LABEL_KEPT", "WRONG_LINE", "PARTIAL", "EXTRA", "EMPTY_MISSED"}
LABELS_OFF = OK_OFF | {"LABEL", "OTHER"}
GROUPS = [
    ("all", "Toda la muestra", lambda r: True),
    ("nemo-es", "Nemotron, en→es", lambda r: r["cell"].startswith("nemo") and r["lang"] == "es"),
    ("nemo-en", "Nemotron, es→en", lambda r: r["cell"].startswith("nemo") and r["lang"] == "en"),
    ("refs", "Referencias (Fast-dLLM v2, Qwen)", lambda r: not r["cell"].startswith("nemo")),
]


def main() -> None:
    with open(V / "flores_sheet.csv", encoding="utf-8", newline="") as fh:
        sheet = {r["row"]: r for r in csv.DictReader(fh)}
    with open(V / "flores_labels.csv", encoding="utf-8", newline="") as fh:
        labels = list(csv.DictReader(fh))
    by_row = {r["row"]: r for r in labels}
    if len(by_row) != len(labels) or set(by_row) != set(sheet):
        raise SystemExit("labels do not cover every sheet row exactly once")
    for row, r in sheet.items():
        lab = by_row[row]
        if lab["extracted_label"] not in LABELS_EX or lab["official_label"] not in LABELS_OFF:
            raise SystemExit(
                f"row {row}: unknown label {lab['extracted_label']!r} / {lab['official_label']!r}"
            )
        if extract(r["output"], source=r["source"]).text != r["extracted"]:
            raise SystemExit(
                f"row {row}: the sheet was written by another extractor version; rerun flores_rescore.py"
            )
    out = []
    for key, name, pick in GROUPS:
        rows = [(sheet[k], by_row[k]) for k in sheet if pick(sheet[k])]
        n = len(rows)
        ok = sum(lab["extracted_label"] in OK_EX for _, lab in rows)
        off = sum(lab["official_label"] in OK_OFF for _, lab in rows)
        out.append(
            {
                "group": key,
                "group_label": name,
                "n": n,
                "ok": ok,
                "ok_pct": f"{100 * ok / n:.1f}",
                "ok_cut": sum(lab["extracted_label"] == "OK_CUT" for _, lab in rows),
                "wrong": n - ok,
                "official_ok": off,
                "official_ok_pct": f"{100 * off / n:.1f}",
            }
        )
    with open(V / "flores_validation.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
