"""Lead CPU check (2026-11-28): re-score the smoke's MGSM outputs with the extractors of
`scoring/extractors.py` (Task 9) and count outputs that end in LaTeX display math (`$$`).

The bench scorer (lm-eval flexible-extract, the experiment 1 scorer) takes the last match of a
regex that also matches "$$"; Nemotron often ends with `$$ \\boxed{N} $$`, so that scorer
under-counts. This script shows how much. The extractors themselves are not validated yet (the
human labelling of `runs/extractor-eval/2026-11-27/` is pending).

Usage: uv run python results/nemotron/smoke-lead-checks/rescore_mgsm_extractors.py \
           results/nemotron/smoke > results/nemotron/smoke-lead-checks/rescore_mgsm.txt
"""

from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path

from dllm_planners.data.io import read_dataset
from dllm_planners.scoring.extractors import final_answer, lenient_answer, same_number, strip_stop

DATASETS = ("datasets/mgsm-cot-0shot-v1-main.jsonl", "datasets/mgsm11-cot-0shot-v1-main.jsonl")


def number(value: object) -> float | None:
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def main() -> None:
    smoke = Path(sys.argv[1])
    gold = {it.id: it.answer for f in DATASETS for it in read_dataset(Path(f))[0]}
    for section in ("quality", "saturation"):
        counts: dict[tuple[str, str], list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
        with gzip.open(smoke / f"raw/{section}.jsonl.gz", "rt", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if not row.get("item_id", "").startswith("mgsm") or "text" not in row:
                    continue
                text = strip_stop(row["text"])
                want = number(gold.get(row["item_id"]))
                c = counts[(row["run"], row["lang"])]
                c[0] += 1
                c[1] += same_number(lenient_answer(text), want)
                c[2] += same_number(final_answer(text), want)
                c[3] += "$$" in text[-80:]
        print(f"## {section}")
        print("run | lang | n | lenient | final_answer | ends with $$")
        for (run, lang), (n, lenient, final, dollars) in sorted(counts.items()):
            print(f"{run} | {lang} | {n} | {lenient / n:.2f} | {final / n:.2f} | {dollars / n:.2f}")
    quality = json.loads((smoke / "sections/quality.json").read_text(encoding="utf-8"))
    print("## bench scorer (flexible-extract), from sections/quality.json")
    for cell in quality["cells"]:
        b1, batched = cell.get("score_b1"), cell.get("score_batched")
        print(f"{cell.get('decoder')} | {cell.get('lang')} | B=1 {b1} | batched {batched}")


if __name__ == "__main__":
    main()
