# ruff: noqa: E501
"""FLORES+ re-scored with the translation line instead of the first line (sensitivity, not the
official score), checkpoints 1, 3 and 4, 2026-11-22. Descriptive, not preregistered.

Official cut (`scoring.flores.flores_text`): text before the stop token, leading whitespace stripped,
cut at the first newline. Translation-line rule: if that first line ends with ":" and a later
non-empty line exists, score the first non-empty later line instead; otherwise the official text.
Check: the official stats recomputed here must equal `chrf_stats` of each cell's items.csv.

Cells: co-reveal k = 1, 2, 4, 8 and threshold tau 0.9 (cp1; run dirs from --cp1-runs, default the
sibling dllm-planners-analysis checkout), Qwen2.5-7B AR (cp3), L2R and PARD (cp4). References:
datasets/gated/flores-plus-devtest-v1-main.jsonl (build_benchmarks.py build flores-plus-devtest).

Writes results/comparison-final/checkpoint-4/analysis/flores/rescored.csv (corpus chrF++ per cell and
language, both cuts, and how many items the rule changed) and rescored_contrasts.csv (paired percentile
bootstrap over pairs, es and en drawn together, 2000 resamples, seed 0).

Run: uv run python results/comparison-final/checkpoint-4/analysis/flores_rescore.py [--cp1-runs DIR]
Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dllm_planners.analysis.contrasts import chrf_f_score
from dllm_planners.metrics.words import cut_at_stop
from dllm_planners.scoring.flores import score_flores, score_hypotheses

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/comparison-final/checkpoint-4/analysis/flores"
CELLS = {
    "k1": ("cp1", "cp1-main-flores-fast-dllm-v2-7b-k1-b16-s0", "cp1-main-flores", "k1-b16"),
    "k2": ("cp1", "cp1-main-flores-fast-dllm-v2-7b-k2-b16-s0", "cp1-main-flores", "k2-b16"),
    "k4": ("cp1", "cp1-main-flores-fast-dllm-v2-7b-k4-b16-s0", "cp1-main-flores", "k4-b16"),
    "k8": ("cp1", "cp1-main-flores-fast-dllm-v2-7b-k8-b16-s0", "cp1-main-flores", "k8-b16"),
    "tau": (
        "cp1",
        "cp1-main-flores-fast-dllm-v2-7b-tau0.9-b16-s0",
        "cp1-main-flores",
        "tau0.9-b16",
    ),
    "qwen": (
        "main",
        "cp3-ar-flores-qwen2.5-7b-instruct-ar-ar-gen-b16-s0",
        "cp3-ar-flores",
        "ar-gen-b16",
    ),
    "l2r": (
        "main",
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp4-dllm-flores",
        "ptau1.0-b16",
    ),
    "pard": (
        "main",
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau0.9-b16-s0",
        "cp4-dllm-flores",
        "ptau0.9-b16",
    ),
}
B, SEED = 2000, 0


def translation_line(result: dict, manifest: dict, official: str) -> str:
    _, text = cut_at_stop(result, set(manifest["model"]["stop_ids"]))
    lines = text.lstrip().split("\n")
    if lines[0].rstrip().endswith(":"):
        for line in lines[1:]:
            if line.strip():
                return line.strip()
    return official


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cp1-runs", type=Path, default=ROOT.parent / "dllm-planners-analysis" / "runs"
    )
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
    stats = {}  # cell -> cut -> {item: stats}
    summary = []
    for cell, (root, run, exp, setting) in CELLS.items():
        run_dir = roots[root] / run
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        samples = []
        for d in sorted((run_dir / "samples").iterdir()):
            with open(d / "result.json", encoding="utf-8") as fh:
                samples.append((json.load(fh), manifest))
        official = score_flores(samples, refs)
        off = {r.item_id: r.chrf_stats for r in official.rows}
        with open(ROOT / "results" / exp / "items.csv", encoding="utf-8", newline="") as fh:
            committed = {
                r["item_id"]: tuple(json.loads(r["chrf_stats"]))
                for r in csv.DictReader(fh)
                if r["setting"] == setting
            }
        bad = [i for i in committed if committed[i] != tuple(off[i])]
        if bad or set(committed) != set(off):
            raise SystemExit(
                f"{cell}: recomputed official stats differ from items.csv on {len(bad)} items"
            )
        hyp_off = {}
        hyp_new = {}
        from dllm_planners.scoring.flores import flores_text

        for result, man in samples:
            sid = result["sample_id"]
            hyp_off[sid] = flores_text(result, man).hypothesis
            hyp_new[sid] = translation_line(result, man, hyp_off[sid])
        new = {r.item_id: r.chrf_stats for r in score_hypotheses(hyp_new, refs).rows}
        stats[cell] = {"official": off, "translation_line": new}
        for lang in ["es", "en"]:
            ids = [i for i in off if lang_of[i] == lang]
            changed = sum(hyp_new[i] != hyp_off[i] for i in ids)
            row = {"cell": cell, "lang": lang, "n": len(ids), "n_changed": changed}
            for cut, s in stats[cell].items():
                row[f"chrf_{cut}"] = (
                    f"{float(chrf_f_score(np.array([np.sum([s[i] for i in ids], axis=0)]))[0]):.4f}"
                )
            summary.append(row)
        print(f"{cell}: official stats match items.csv ({len(off)} items)")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "rescored.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)

    pairs = sorted({pair_of[i] for i in stats["l2r"]["official"]})
    item = {(pair_of[i], lang_of[i]): i for i in stats["l2r"]["official"]}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(pairs), size=(B, len(pairs)))
    boot = np.zeros((B, len(pairs)))
    for b in range(B):
        np.add.at(boot[b], draws[b], 1.0)
    point = np.ones((1, len(pairs)))
    mats = {
        cut: {
            c: {
                lang: np.array([stats[c][cut][item[(p, lang)]] for p in pairs], dtype=np.float64)
                for lang in ["es", "en"]
            }
            for c in CELLS
        }
        for cut in ["official", "translation_line"]
    }

    def chrf(cut, c, lang, w):
        return chrf_f_score(w @ mats[cut][c][lang])

    def contrasts(cut):
        def gap(c, w):
            return chrf(cut, c, "en", w) - chrf(cut, c, "es", w)

        out = {
            "Q1 = L2R - PARD (es)": lambda w: (
                chrf(cut, "l2r", "es", w) - chrf(cut, "pard", "es", w)
            ),
            "Q2 = Q1_es - Q1_en": lambda w: (
                (chrf(cut, "l2r", "es", w) - chrf(cut, "pard", "es", w))
                - (chrf(cut, "l2r", "en", w) - chrf(cut, "pard", "en", w))
            ),
            "k1 - L2R (es)": lambda w: chrf(cut, "k1", "es", w) - chrf(cut, "l2r", "es", w),
            "k1 - L2R (en)": lambda w: chrf(cut, "k1", "en", w) - chrf(cut, "l2r", "en", w),
        }
        for c in ["k1", "k2", "k4", "k8", "tau", "l2r", "pard"]:
            out[f"G({c}) = gap({c}) - gap(qwen)"] = lambda w, c=c: gap(c, w) - gap("qwen", w)
        for c in ["k2", "k4", "k8", "tau"]:
            out[f"interaction {c} vs k1 = ({c}-k1)_es - ({c}-k1)_en"] = lambda w, c=c: (
                (chrf(cut, c, "es", w) - chrf(cut, "k1", "es", w))
                - (chrf(cut, c, "en", w) - chrf(cut, "k1", "en", w))
            )
        return out

    rows = []
    for cut in ["official", "translation_line"]:
        for name, f in contrasts(cut).items():
            lo, hi = np.percentile(f(boot), [2.5, 97.5])
            rows.append(
                {
                    "cut": cut,
                    "contrast": name,
                    "estimate": f"{float(f(point)[0]):.4f}",
                    "ci95_low": f"{lo:.4f}",
                    "ci95_high": f"{hi:.4f}",
                    "n_pairs": len(pairs),
                }
            )
    with open(OUT / "rescored_contrasts.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote rescored.csv and rescored_contrasts.csv")


if __name__ == "__main__":
    main()
