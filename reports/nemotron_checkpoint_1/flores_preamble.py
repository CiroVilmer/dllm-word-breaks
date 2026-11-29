# ruff: noqa: E501
"""Nemotron checkpoint 1: FLORES+ outputs whose scored text is a preamble, and FLORES+ re-scored with
the translation line (exploratory sensitivity, not preregistered; the official scores stay the record).

The official FLORES+ cut (OD-74, `scoring.flores.flores_text`) keeps the text before the stop token,
strips leading whitespace and cuts at the first newline. Nemotron-Labs-Diffusion-3B often opens its
en->es answers with a label line ("**Spanish sentence:**", "La oración en español sería:") and puts
the translation on the next line, so the official cut scores the label. Rule (adapted from
results/comparison-final/checkpoint-4/analysis/flores_rescore.py, whose test missed the trailing "**"):
- preamble: the first line of the output (before the stop, leading whitespace stripped), with the
  markdown marks `*`, `_`, `#` and surrounding whitespace removed, ends with ":" and a later non-empty
  line exists;
- translation line: then the first later non-empty line, with markdown marks (`**`, `*`, `>`) and
  surrounding quotes removed; otherwise the official text.
A heuristic checked by eye on a few items, not validated. It is applied in the same way to the five
Nemotron cells and to the experiment 1 reference cells (Qwen2.5-7B AR, Fast-dLLM v2 L2R, PARD, k = 2, k = 4).

Check: the official chrF++ stats recomputed here must equal `chrf_stats` of each cell's items.csv.

Writes reports/nemotron_checkpoint_1/data/:
- flores_preamble.csv: per cell x language, n, n_preamble, share, n_truncated (hit the token cap),
  corpus chrF++ official and translation line, each with a 95% percentile bootstrap interval over
  items (10,000 resamples, seed 0);
- flores_contrasts.csv: Nemotron paired differences (the FLORES+ rows of T6: AR -> L2R, PARD, k=2, k=4;
  L2R -> PARD, k=2, k=4) under both cuts, paired percentile bootstrap over items (10,000, seed 0);
- flores_preamble_firstlines.csv: the most frequent preamble lines per cell and language.

Run from the repository root (CPU; reads the local run dirs and items.csv files, gitignored):
    uv run python reports/nemotron_checkpoint_1/flores_preamble.py [--cp1-runs DIR] [--ref-results DIR]
Research note: vault/10-research/investigations/2026-11-28-nemotron-checkpoint1-report.md.
Descriptive, not preregistered. Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from dllm_planners.analysis.contrasts import chrf_f_score
from dllm_planners.metrics.words import cut_at_stop
from dllm_planners.scoring.flores import flores_text, score_hypotheses

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "data"
N_RES, SEED = 10_000, 0
NEMO = "nemo-a-flores-nemotron-labs-diffusion-3b"
# cell key -> (runs root key, run id, experiment, setting, label)
CELLS = {
    "nemo-ar": ("main", f"{NEMO}-ar-ar-b32-s0", "nemo-a-flores", "ar-b32", "Nemotron AR"),
    "nemo-l2r": ("main", f"{NEMO}-ptau1.0-b32-s0", "nemo-a-flores", "ptau1.0-b32", "Nemotron L2R"),
    "nemo-pard": (
        "main",
        f"{NEMO}-ptau0.9-b32-s0",
        "nemo-a-flores",
        "ptau0.9-b32",
        "Nemotron PARD",
    ),
    "nemo-k2": ("main", f"{NEMO}-k2-b32-s0", "nemo-a-flores", "k2-b32", "Nemotron k=2"),
    "nemo-k4": ("main", f"{NEMO}-k4-b32-s0", "nemo-a-flores", "k4-b32", "Nemotron k=4"),
    "qwen-ar": (
        "main",
        "cp3-ar-flores-qwen2.5-7b-instruct-ar-ar-gen-b16-s0",
        "cp3-ar-flores",
        "ar-gen-b16",
        "Qwen2.5-7B AR",
    ),
    "fd-l2r": (
        "main",
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp4-dllm-flores",
        "ptau1.0-b16",
        "Fast-dLLM v2 L2R",
    ),
    "fd-pard": (
        "main",
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau0.9-b16-s0",
        "cp4-dllm-flores",
        "ptau0.9-b16",
        "Fast-dLLM v2 PARD",
    ),
    "fd-k2": (
        "cp1",
        "cp1-main-flores-fast-dllm-v2-7b-k2-b16-s0",
        "cp1-main-flores",
        "k2-b16",
        "Fast-dLLM v2 k=2",
    ),
    "fd-k4": (
        "cp1",
        "cp1-main-flores-fast-dllm-v2-7b-k4-b16-s0",
        "cp1-main-flores",
        "k4-b16",
        "Fast-dLLM v2 k=4",
    ),
}
CONTRASTS = [  # (family, decoder cell, anchor cell): decoder minus anchor, as T6
    ("AR -> diffusion, same weights (Nemotron)", "nemo-l2r", "nemo-ar"),
    ("AR -> diffusion, same weights (Nemotron)", "nemo-pard", "nemo-ar"),
    ("AR -> diffusion, same weights (Nemotron)", "nemo-k2", "nemo-ar"),
    ("AR -> diffusion, same weights (Nemotron)", "nemo-k4", "nemo-ar"),
    ("L2R -> diffusion decoder, same weights (Nemotron)", "nemo-pard", "nemo-l2r"),
    ("L2R -> diffusion decoder, same weights (Nemotron)", "nemo-k2", "nemo-l2r"),
    ("L2R -> diffusion decoder, same weights (Nemotron)", "nemo-k4", "nemo-l2r"),
]
MARKS = re.compile(r"^[\s*_#]+|[\s*_#]+$")
EDGE = re.compile(r"^[\s*>_\"“”«»']+|[\s*_\"“”«»']+$")


def first_and_rest(result: dict, manifest: dict) -> tuple[str, list[str]]:
    _, text = cut_at_stop(result, set(manifest["model"]["stop_ids"]))
    lines = text.lstrip().split("\n")
    return lines[0], lines[1:]


def is_preamble(first: str, rest: list[str]) -> bool:
    return MARKS.sub("", first).endswith(":") and any(line.strip() for line in rest)


def translation_line(first: str, rest: list[str], official: str) -> str:
    if not is_preamble(first, rest):
        return official
    for line in rest:
        if line.strip():
            return EDGE.sub("", line)
    return official


def corpus(stats: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return chrf_f_score(weights @ stats)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cp1-runs", type=Path, default=ROOT.parent / "dllm-planners-analysis" / "runs"
    )
    ap.add_argument("--ref-results", type=Path, default=ROOT / ".cache" / "nemo-cp1-ref")
    args = ap.parse_args()
    roots = {"main": ROOT / "runs", "cp1": args.cp1_runs}
    refs, pair_of, lang_of = {}, {}, {}
    with open(ROOT / "datasets/gated/flores-plus-devtest-v1-main.jsonl", encoding="utf-8") as fh:
        for line in fh:
            it = json.loads(line)
            refs[it["id"]], pair_of[it["id"]], lang_of[it["id"]] = (
                it["reference"],
                it["pair"],
                it["lang"],
            )

    stats: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    summary, firstlines = [], []
    for cell, (root, run, exp, setting, label) in CELLS.items():
        run_dir = roots[root] / run
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        items_csv = ROOT / "results" / exp / "items.csv"
        if exp != "nemo-a-flores" and (args.ref_results / exp / "items.csv").exists():
            items_csv = args.ref_results / exp / "items.csv"
        with open(items_csv, encoding="utf-8", newline="") as fh:
            rows = {r["item_id"]: r for r in csv.DictReader(fh) if r["setting"] == setting}
        hyp_off, hyp_new, pre, first_of = {}, {}, {}, {}
        for d in sorted((run_dir / "samples").iterdir()):
            result = json.loads((d / "result.json").read_text(encoding="utf-8"))
            sid = result["sample_id"]
            hyp_off[sid] = flores_text(result, manifest).hypothesis
            first, rest = first_and_rest(result, manifest)
            pre[sid] = is_preamble(first, rest)
            first_of[sid] = first.strip()
            hyp_new[sid] = translation_line(first, rest, hyp_off[sid])
        off = {
            r.item_id: np.array(r.chrf_stats, dtype=np.float64)
            for r in score_hypotheses(hyp_off, refs).rows
        }
        new = {
            r.item_id: np.array(r.chrf_stats, dtype=np.float64)
            for r in score_hypotheses(hyp_new, refs).rows
        }
        bad = [i for i, r in rows.items() if tuple(json.loads(r["chrf_stats"])) != tuple(off[i])]
        if bad or set(rows) != set(off):
            raise SystemExit(f"{cell}: official stats differ from {items_csv} on {len(bad)} items")
        stats[cell] = {"official": off, "translation_line": new}
        for lang in ("es", "en"):
            ids = sorted(i for i in off if lang_of[i] == lang)
            rng = np.random.default_rng(SEED)
            w = np.zeros((N_RES, len(ids)))
            draws = rng.integers(0, len(ids), size=(N_RES, len(ids)))
            for b in range(N_RES):
                np.add.at(w[b], draws[b], 1.0)
            row = {
                "cell": cell,
                "label": label,
                "lang": lang,
                "n": len(ids),
                "n_preamble": sum(pre[i] for i in ids),
                "share_preamble": f"{sum(pre[i] for i in ids) / len(ids):.4f}",
                "n_changed": sum(hyp_new[i] != hyp_off[i] for i in ids),
                "n_truncated": sum(
                    rows[i]["truncated"] in ("True", "true", "1", "1.0") for i in ids
                ),
            }
            for cut in ("official", "translation_line"):
                m = np.stack([stats[cell][cut][i] for i in ids])
                lo, hi = np.percentile(corpus(m, w), [2.5, 97.5])
                row[f"chrf_{cut}"] = f"{float(corpus(m, np.ones((1, len(ids))))[0]):.4f}"
                row[f"chrf_{cut}_lo"], row[f"chrf_{cut}_hi"] = f"{lo:.4f}", f"{hi:.4f}"
            summary.append(row)
            for text, c in Counter(first_of[i] for i in ids if pre[i]).most_common(5):
                firstlines.append({"cell": cell, "lang": lang, "count": c, "first_line": text})
        print(f"{cell}: official stats match {items_csv.relative_to(ROOT)} ({len(off)} items)")

    contrast_rows = []
    for family, dec, anchor in CONTRASTS:
        for lang in ("es", "en"):
            ids = sorted(i for i in stats[anchor]["official"] if lang_of[i] == lang)
            rng = np.random.default_rng(SEED)
            w = np.zeros((N_RES, len(ids)))
            draws = rng.integers(0, len(ids), size=(N_RES, len(ids)))
            for b in range(N_RES):
                np.add.at(w[b], draws[b], 1.0)
            one = np.ones((1, len(ids)))
            for cut in ("official", "translation_line"):
                a = np.stack([stats[dec][cut][i] for i in ids])
                b0 = np.stack([stats[anchor][cut][i] for i in ids])
                diff = corpus(a, w) - corpus(b0, w)
                lo, hi = np.percentile(diff, [2.5, 97.5])
                contrast_rows.append(
                    {
                        "cut": cut,
                        "comparison": family,
                        "decoder": CELLS[dec][4],
                        "anchor": CELLS[anchor][4],
                        "lang": lang,
                        "value": f"{float(corpus(a, one)[0] - corpus(b0, one)[0]):.4f}",
                        "ci_lo": f"{lo:.4f}",
                        "ci_hi": f"{hi:.4f}",
                        "n": len(ids),
                    }
                )

    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("flores_preamble.csv", summary),
        ("flores_contrasts.csv", contrast_rows),
        ("flores_preamble_firstlines.csv", firstlines),
    ):
        with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
            wr.writeheader()
            wr.writerows(data)
        print(f"wrote {(OUT / name).relative_to(ROOT)} ({len(data)} rows)")


if __name__ == "__main__":
    main()
