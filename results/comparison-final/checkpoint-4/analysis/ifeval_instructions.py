# ruff: noqa: E501
"""IFEval / IFEval_es by instruction type for Qwen2.5-7B AR and Fast-dLLM v2 (k = 1, L2R, PARD),
2026-11-22. Descriptive, not preregistered.

Re-scores the stored outputs with lm-eval 0.4.13 through the replay model
(`scoring.lm_eval_replay.score_results`, the same path as `bench.py score`) to get one strict and
one loose verdict per instruction. Check: the prompt-level strict score recomputed here must equal
`quality_primary` of each cell's items.csv on every item.

Instruction ids are normalised so that English and Spanish line up: the `es:` prefix is dropped and
`change_case:english_capital|spanish_capital` -> `change_case:capital` (lowercase likewise).

Writes results/comparison-final/checkpoint-4/analysis/ifeval/instructions.csv (per cell x language x
instruction id: n, followed strict, followed loose) and kinds.csv (the same per instruction kind).

Run: uv run python results/comparison-final/checkpoint-4/analysis/ifeval_instructions.py [--cp1-runs DIR]
Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from dllm_planners.scoring.lm_eval_replay import (
    ifeval_instructions,
    instruction_kind,
    score_results,
)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/comparison-final/checkpoint-4/analysis/ifeval"
CELLS = {
    "qwen": (
        "main",
        "cp3-ar-ifeval-qwen2.5-7b-instruct-ar-ar-gen-b16-s0",
        "cp3-ar-ifeval",
        "ar-gen-b16",
    ),
    "k1": ("cp1", "cp1-main-ifeval-fast-dllm-v2-7b-k1-b16-s0", "cp1-main-ifeval", "k1-b16"),
    "l2r": (
        "main",
        "cp4-dllm-ifeval-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp4-dllm-ifeval",
        "ptau1.0-b16",
    ),
    "pard": (
        "main",
        "cp3-dllm-ifeval-fast-dllm-v2-7b-ptau0.9-b16-s0",
        "cp3-dllm-ifeval",
        "ptau0.9-b16",
    ),
}


def norm_id(iid: str) -> str:
    iid = iid.removeprefix("es:")
    return re.sub(r"change_case:(english|spanish)_(capital|lowercase)", r"change_case:\2", iid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cp1-runs", type=Path, default=ROOT.parent / "dllm-planners-analysis" / "runs"
    )
    args = ap.parse_args()
    roots = {"main": ROOT / "runs", "cp1": args.cp1_runs}
    items = [
        json.loads(line) for line in open(ROOT / "datasets/ifeval-v1-main.jsonl", encoding="utf-8")
    ]
    by_task: dict[str, dict] = {}
    for it in items:
        rev = re.search(r"@([0-9a-f]{40})", it["source"]).group(1)
        t = by_task.setdefault(it["task"], {"rev": rev, "ids": {}})
        t["ids"][it["doc_id"]] = it["id"]
    rows, kinds = [], []
    for cell, (root, run, exp, setting) in CELLS.items():
        run_dir = roots[root] / run
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        with open(ROOT / "results" / exp / "items.csv", encoding="utf-8", newline="") as fh:
            committed = {
                r["item_id"]: float(r["quality_primary"])
                for r in csv.DictReader(fh)
                if r["setting"] == setting
            }
        tally = Counter()
        for task, t in by_task.items():
            wanted = set(t["ids"].values())
            samples = []
            for sid in sorted(wanted):
                with open(run_dir / "samples" / sid / "result.json", encoding="utf-8") as fh:
                    samples.append((json.load(fh), manifest))

            def key(task_name, doc_id, _doc, ids=t["ids"]):
                return ids.get(doc_id, f"_unused:{task_name}:{doc_id}")

            for row in score_results(task, samples, key=key, revision=t["rev"]):
                inst = ifeval_instructions(row)
                prompt = float(all(s for _, s, _ in inst))
                if abs(prompt - committed[row.item_id]) > 1e-9:
                    raise SystemExit(
                        f"{cell} {row.item_id}: prompt strict {prompt} != items.csv {committed[row.item_id]}"
                    )
                lang = "es" if task.endswith("_es") else "en"
                for iid, strict, loose in inst:
                    k = norm_id(iid)
                    tally[(lang, k, "n")] += 1
                    tally[(lang, k, "strict")] += int(strict)
                    tally[(lang, k, "loose")] += int(loose)
        for lang in ["es", "en"]:
            ids = sorted({k for (lg, k, _) in tally if lg == lang})
            per_kind = Counter()
            for k in ids:
                n, s, lo = (
                    tally[(lang, k, "n")],
                    tally[(lang, k, "strict")],
                    tally[(lang, k, "loose")],
                )
                rows.append(
                    {
                        "cell": cell,
                        "lang": lang,
                        "instruction": k,
                        "kind": instruction_kind(k),
                        "n": n,
                        "strict": s,
                        "loose": lo,
                        "strict_rate": f"{s / n:.4f}",
                    }
                )
                per_kind[(instruction_kind(k), "n")] += n
                per_kind[(instruction_kind(k), "strict")] += s
            for kind in sorted({kd for (kd, _) in per_kind}):
                n, s = per_kind[(kind, "n")], per_kind[(kind, "strict")]
                kinds.append(
                    {
                        "cell": cell,
                        "lang": lang,
                        "kind": kind,
                        "n": n,
                        "strict": s,
                        "strict_rate": f"{s / n:.4f}",
                    }
                )
        print(f"{cell}: prompt-level strict matches items.csv on all {len(committed)} items")
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in [("instructions.csv", rows), ("kinds.csv", kinds)]:
        with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(data)
    print("wrote instructions.csv and kinds.csv")


if __name__ == "__main__":
    main()
