"""Keeps, from the re-built experiment 1 items.csv files, only the reference cells of the Nemotron
design (section 3: Fast-dLLM v2 L2R and PARD from cp4-dllm, k=2 and k=4 from cp1-main, Qwen2.5-7B AR
from cp3-ar), so scripts/nemotron_report.py does not plot k=1, k=8 or threshold cells.

Input: <ref-results>/<exp>/items.csv, written by `bench.py score --metric broken_words@2` and
`bench.py rows ... --results-dir <ref-results>` (README.md).
Output: <ref-results>/selected/<exp>/items.csv, same columns, rows of the kept settings only.
Run from the repository root:
    uv run python reports/experiment_2_nemotron/checkpoint_1/select_refs.py
        [--ref-results .cache/nemo-cp1-ref]
Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KEEP = {
    "cp4-dllm-mgsm": {"ptau1.0-b16", "ptau0.9-b16"},
    "cp4-dllm-flores": {"ptau1.0-b16", "ptau0.9-b16"},
    "cp1-main-mgsm": {"k2-b16", "k4-b16"},
    "cp1-main-flores": {"k2-b16", "k4-b16"},
    "cp3-ar-mgsm": {"ar-gen-b16"},
    "cp3-ar-flores": {"ar-gen-b16"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-results", type=Path, default=ROOT / ".cache" / "nemo-cp1-ref")
    a = ap.parse_args()
    for exp, settings in KEEP.items():
        src = a.ref_results / exp / "items.csv"
        with open(src, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames
            kept = [r for r in reader if r["setting"] in settings]
        found = {r["setting"] for r in kept}
        if found != settings:
            raise SystemExit(f"{src}: expected settings {sorted(settings)}, found {sorted(found)}")
        dst = a.ref_results / "selected" / exp / "items.csv"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(kept)
        print(f"{dst.relative_to(ROOT)}: {len(kept)} rows ({', '.join(sorted(settings))})")


if __name__ == "__main__":
    main()
