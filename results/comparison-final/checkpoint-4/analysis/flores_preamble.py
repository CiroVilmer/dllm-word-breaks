# ruff: noqa: E501
"""Checkpoint 4: FLORES+ outputs whose scored text is only a preamble, and the FLORES+ contrasts
without them (descriptive, not preregistered), 2026-11-21.

The FLORES+ scorer keeps the text up to the first newline (OD-74, `scoring.flores.flores_cut`). Some
outputs open with a line such as "Claro, aquí tienes la traducción al español de la frase en inglés:"
and put the translation on the next line, so the scored text is the preamble. Here a preamble is: the
scored (first) line ends with ":" and the output has more text after that newline (before the stop
token). A heuristic, checked by eye on a few items, not validated.

Reads (local, gitignored): the FLORES+ run dirs and items.csv of L2R and PARD (cp4), k = 1 and threshold
tau 0.9 (cp1; run dirs from --cp1-runs, default the sibling dllm-planners-analysis checkout) and
Qwen2.5-7B AR (cp3). Writes to results/comparison-final/checkpoint-4/analysis/flores/:
- preambles.csv: per cell x language, n, n_preamble, share;
- preamble_overlap.csv: per language, how many items carry a preamble in L2R, in PARD and in both;
- contrasts.csv: corpus chrF++ contrasts on all pairs and on the pairs with no preamble in any of the
  five cells and either language: Q1 = L2R - PARD (es), Q2 = Q1_es - Q1_en, k = 1 - L2R (es, en),
  G(L2R), G(PARD); paired percentile bootstrap over pairs (es and en drawn together), 2000 resamples,
  seed 0.

Run: uv run python results/comparison-final/checkpoint-4/analysis/flores_preamble.py [--cp1-runs DIR]
Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Descriptive, not preregistered. Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dllm_planners.analysis.contrasts import chrf_f_score
from dllm_planners.metrics.words import cut_at_stop

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/comparison-final/checkpoint-4/analysis/flores"
CELLS = {
    # cell: (runs root key, run dir, experiment, setting)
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
    "k1": ("cp1", "cp1-main-flores-fast-dllm-v2-7b-k1-b16-s0", "cp1-main-flores", "k1-b16"),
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
}
B, SEED = 2000, 0


def is_preamble(result: dict, stop_ids) -> bool:
    _, text = cut_at_stop(result, stop_ids)
    first, sep, rest = text.lstrip().partition("\n")
    return bool(sep) and first.rstrip().endswith(":") and bool(rest.strip())


def load(cell: str, roots: dict[str, Path]) -> dict[str, dict]:
    key, run, exp, setting = CELLS[cell]
    run_dir = roots[key] / run
    stop_ids = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["model"][
        "stop_ids"
    ]
    out = {}
    with open(ROOT / "results" / exp / "items.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["setting"] != setting:
                continue
            with open(run_dir / "samples" / r["item_id"] / "result.json", encoding="utf-8") as rf:
                res = json.load(rf)
            out[r["item_id"]] = {
                "pair": r["pair"],
                "lang": r["lang"],
                "stats": json.loads(r["chrf_stats"]),
                "pre": is_preamble(res, stop_ids),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cp1-runs", type=Path, default=ROOT.parent / "dllm-planners-analysis" / "runs"
    )
    args = ap.parse_args()
    roots = {"main": ROOT / "runs", "cp1": args.cp1_runs}
    data = {c: load(c, roots) for c in CELLS}
    OUT.mkdir(parents=True, exist_ok=True)

    pre_rows = []
    for c, d in data.items():
        for lang in ["es", "en"]:
            v = [x for x in d.values() if x["lang"] == lang]
            k = sum(x["pre"] for x in v)
            pre_rows.append(
                {
                    "cell": c,
                    "lang": lang,
                    "n": len(v),
                    "n_preamble": k,
                    "share": f"{k / len(v):.4f}",
                }
            )
    with open(OUT / "preambles.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pre_rows[0]))
        w.writeheader()
        w.writerows(pre_rows)

    # which items carry a preamble in L2R and in PARD (is it the planner or the model?)
    ov = []
    for lang in ["es", "en"]:
        sets = {
            c: {i for i, x in data[c].items() if x["lang"] == lang and x["pre"]}
            for c in ("l2r", "pard")
        }
        ov.append(
            {
                "lang": lang,
                "n_l2r": len(sets["l2r"]),
                "n_pard": len(sets["pard"]),
                "n_both": len(sets["l2r"] & sets["pard"]),
                "n_only_l2r": len(sets["l2r"] - sets["pard"]),
                "n_only_pard": len(sets["pard"] - sets["l2r"]),
            }
        )
    with open(OUT / "preamble_overlap.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ov[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(ov)

    pairs = sorted({x["pair"] for x in data["l2r"].values()})
    idx = {(x["pair"], x["lang"]): sid for sid, x in data["l2r"].items()}
    stats = {
        c: {
            lang: np.array([data[c][idx[(p, lang)]]["stats"] for p in pairs], dtype=np.float64)
            for lang in ["es", "en"]
        }
        for c in CELLS
    }
    dirty = np.array(
        [any(data[c][idx[(p, lang)]]["pre"] for c in CELLS for lang in ["es", "en"]) for p in pairs]
    )
    rng = np.random.default_rng(SEED)

    def chrf(c, lang, counts):
        return chrf_f_score(counts @ stats[c][lang])

    contrasts = {
        "Q1 = L2R - PARD (es)": lambda w: chrf("l2r", "es", w) - chrf("pard", "es", w),
        "Q2 = Q1_es - Q1_en": lambda w: (
            (chrf("l2r", "es", w) - chrf("pard", "es", w))
            - (chrf("l2r", "en", w) - chrf("pard", "en", w))
        ),
        "k = 1 - L2R (es)": lambda w: chrf("k1", "es", w) - chrf("l2r", "es", w),
        "k = 1 - L2R (en)": lambda w: chrf("k1", "en", w) - chrf("l2r", "en", w),
        "G(L2R)": lambda w: (
            (chrf("l2r", "en", w) - chrf("l2r", "es", w))
            - (chrf("qwen", "en", w) - chrf("qwen", "es", w))
        ),
        "G(PARD)": lambda w: (
            (chrf("pard", "en", w) - chrf("pard", "es", w))
            - (chrf("qwen", "en", w) - chrf("qwen", "es", w))
        ),
    }
    rows = []
    for subset, mask in [
        ("all pairs", np.ones(len(pairs), dtype=bool)),
        ("no preamble in any cell", ~dirty),
    ]:
        n = int(mask.sum())
        point = mask.astype(np.float64)[None, :]
        boot = np.zeros((B, len(pairs)))
        sel = np.flatnonzero(mask)
        draws = rng.integers(0, n, size=(B, n))
        for b in range(B):
            np.add.at(boot[b], sel[draws[b]], 1.0)
        for name, f in contrasts.items():
            est = float(f(point)[0])
            reps = f(boot)
            lo, hi = np.percentile(reps, [2.5, 97.5])
            rows.append(
                {
                    "subset": subset,
                    "n_pairs": n,
                    "contrast": name,
                    "estimate": f"{est:.4f}",
                    "ci95_low": f"{lo:.4f}",
                    "ci95_high": f"{hi:.4f}",
                }
            )
        for c in CELLS:
            for lang in ["es", "en"]:
                rows.append(
                    {
                        "subset": subset,
                        "n_pairs": n,
                        "contrast": f"chrF++ {c} {lang}",
                        "estimate": f"{float(chrf(c, lang, point)[0]):.4f}",
                        "ci95_low": "",
                        "ci95_high": "",
                    }
                )
    with open(OUT / "contrasts.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        f"wrote {OUT.relative_to(ROOT)}/preambles.csv and contrasts.csv; pairs {len(pairs)}, clean {int((~dirty).sum())}"
    )


if __name__ == "__main__":
    main()
