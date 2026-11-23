# ruff: noqa: E501
"""Checks behind the critical reading of checkpoint 4 (descriptive, not preregistered), 2026-11-22.

1. IFEval: the Spanish-specific gap G = (en - es)_cell - (en - es)_Qwen on all pairs and without the
   pairs whose prompt (in either language) carries `punctuation:no_comma` or `startend:end_checker`;
   paired percentile bootstrap over pairs (2000 resamples, seed 0). Instruction lists come from the
   lm-eval docs (google/IFEval and BSC-LT/IFEval_es at the frozen revisions, HF cache).
2. IFEval: outputs with a sign-off phrase ("Espero que esto te ayude", "¡Que tengas un gran día!",
   "I hope this helps", ...), by regex, per cell and language. Approximate.
3. MGSM: items Qwen gets right and the Fast-dLLM cell gets wrong (and the reverse), per language, and
   among the first ones how many outputs never contain the gold number (a reasoning error rather than an
   extraction problem).

Writes results/comparison-final/checkpoint-4/analysis/style/{ifeval_gap.csv,ifeval_scores.csv,signoffs.csv,mgsm_overlap.csv,mgsm_strict.csv,gaps.csv}.

Run: uv run python results/comparison-final/checkpoint-4/analysis/style_checks.py
Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Not reviewed by a human.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/comparison-final/checkpoint-4/analysis/style"
IFEVAL = {
    "qwen": (
        "cp3-ar-ifeval",
        "ar-gen-b16",
        "runs/cp3-ar-ifeval-qwen2.5-7b-instruct-ar-ar-gen-b16-s0",
    ),
    "l2r": (
        "cp4-dllm-ifeval",
        "ptau1.0-b16",
        "runs/cp4-dllm-ifeval-fast-dllm-v2-7b-ptau1.0-b16-s0",
    ),
    "pard": (
        "cp3-dllm-ifeval",
        "ptau0.9-b16",
        "runs/cp3-dllm-ifeval-fast-dllm-v2-7b-ptau0.9-b16-s0",
    ),
}
MGSM = {
    "qwen": ("cp3-ar-mgsm", "ar-gen-b16", "runs/cp3-ar-mgsm-qwen2.5-7b-instruct-ar-ar-gen-b16-s0"),
    "l2r": ("cp4-dllm-mgsm", "ptau1.0-b16", "runs/cp4-dllm-mgsm-fast-dllm-v2-7b-ptau1.0-b16-s0"),
    "pard": ("cp4-dllm-mgsm", "ptau0.9-b16", "runs/cp4-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0"),
}
STYLE = {"punctuation:no_comma", "startend:end_checker"}
SIGNOFF = {
    "es": re.compile(
        r"(espero que (esto|esta|te)|que tengas un (gran|buen) d[ií]a|no dudes en)", re.I
    ),
    "en": re.compile(
        r"(i hope (this|that)|hope this helps|have a (great|good|nice) day|feel free to)", re.I
    ),
}
B, SEED = 2000, 0


def scores(exp: str, setting: str) -> dict[str, float]:
    with open(ROOT / "results" / exp / "items.csv", encoding="utf-8", newline="") as fh:
        return {
            r["item_id"]: float(r["quality_primary"])
            for r in csv.DictReader(fh)
            if r["setting"] == setting
        }


def text(run: str, sid: str) -> str:
    with open(ROOT / run / "samples" / sid / "result.json", encoding="utf-8") as fh:
        return json.load(fh)["output_text"].split("<|im_end|>")[0].strip()


def write(name: str, rows: list[dict]) -> None:
    with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name} ({len(rows)} rows)")


def main() -> None:
    from datasets import load_dataset

    OUT.mkdir(parents=True, exist_ok=True)
    docs = {
        "en": load_dataset(
            "google/IFEval", split="train", revision="966cd89545d6b6acfd7638bc708b98261ca58e84"
        ),
        "es": load_dataset(
            "BSC-LT/IFEval_es", split="test", revision="9d595fc42ac6df86998633aaa79c2ab17dfb1851"
        ),
    }
    items = [
        json.loads(line) for line in open(ROOT / "datasets/ifeval-v1-main.jsonl", encoding="utf-8")
    ]
    inst = {
        it["id"]: {
            i.removeprefix("es:") for i in docs[it["lang"]][it["doc_id"]]["instruction_id_list"]
        }
        for it in items
    }
    pairs = sorted({it["pair"] for it in items})
    item = {(it["pair"], it["lang"]): it["id"] for it in items}
    styled = {p for p in pairs if (inst[item[(p, "es")]] | inst[item[(p, "en")]]) & STYLE}
    sc = {c: scores(exp, st) for c, (exp, st, _) in IFEVAL.items()}
    gap = {
        c: np.array([sc[c][item[(p, "en")]] - sc[c][item[(p, "es")]] for p in pairs])
        for c in IFEVAL
    }
    rng = np.random.default_rng(SEED)
    rows = []
    for subset, mask in [
        ("all pairs", np.ones(len(pairs), bool)),
        ("without no_comma / end_checker", np.array([p not in styled for p in pairs])),
    ]:
        idx = np.flatnonzero(mask)
        draws = rng.integers(0, len(idx), size=(B, len(idx)))
        for c in ["qwen", "l2r", "pard"]:
            g = gap[c][idx]
            row = {
                "subset": subset,
                "n_pairs": len(idx),
                "cell": c,
                "gap_en_minus_es_pp": f"{100 * g.mean():.2f}",
            }
            if c != "qwen":
                d = (gap[c] - gap["qwen"])[idx]
                lo, hi = np.percentile(100 * d[draws].mean(axis=1), [2.5, 97.5])
                row.update(
                    {
                        "G_pp": f"{100 * d.mean():.2f}",
                        "G_ci95_low": f"{lo:.2f}",
                        "G_ci95_high": f"{hi:.2f}",
                    }
                )
            else:
                row.update({"G_pp": "", "G_ci95_low": "", "G_ci95_high": ""})
            rows.append(row)
    write("ifeval_gap.csv", rows)

    # real per-language scores of each cell on both subsets (same pairs as ifeval_gap.csv)
    sc_rows = []
    for subset, keep in [
        ("all pairs", set(pairs)),
        ("without no_comma / end_checker", {p for p in pairs if p not in styled}),
    ]:
        for c in IFEVAL:
            for lang in ["es", "en"]:
                v = [sc[c][item[(p, lang)]] for p in pairs if p in keep]
                sc_rows.append(
                    {
                        "subset": subset,
                        "cell": c,
                        "lang": lang,
                        "n": len(v),
                        "score": f"{sum(v) / len(v):.4f}",
                    }
                )
    write("ifeval_scores.csv", sc_rows)

    so = []
    for c, (_, _, run) in IFEVAL.items():
        for lang in ["es", "en"]:
            ids = [it["id"] for it in items if it["lang"] == lang]
            k = sum(bool(SIGNOFF[lang].search(text(run, i))) for i in ids)
            so.append(
                {
                    "cell": c,
                    "lang": lang,
                    "n": len(ids),
                    "n_signoff": k,
                    "share": f"{k / len(ids):.4f}",
                }
            )
    write("signoffs.csv", so)

    num = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
    ov = []
    q = scores(*MGSM["qwen"][:2])
    for c in ["l2r", "pard"]:
        exp, st, run = MGSM[c]
        s = scores(exp, st)
        with open(ROOT / "results" / exp / "items.csv", encoding="utf-8", newline="") as fh:
            gold = {
                r["item_id"]: r["gold_answer"] for r in csv.DictReader(fh) if r["setting"] == st
            }
        for lang in ["es", "en"]:
            ids = [i for i in s if f"-{lang}-" in i]
            lost = [i for i in ids if q[i] == 1 and s[i] == 0]
            won = [i for i in ids if q[i] == 0 and s[i] == 1]
            absent = sum(
                not any(n.replace(",", "") == gold[i] for n in num.findall(text(run, i)))
                for i in lost
            )
            ov.append(
                {
                    "cell": c,
                    "lang": lang,
                    "n": len(ids),
                    "qwen_right_cell_wrong": len(lost),
                    "qwen_wrong_cell_right": len(won),
                    "lost_gold_absent": absent,
                }
            )
    write("mgsm_overlap.csv", ov)

    st = []
    for c, (exp, setting, _) in MGSM.items():
        with open(ROOT / "results" / exp / "items.csv", encoding="utf-8", newline="") as fh:
            rows_ = [r for r in csv.DictReader(fh) if r["setting"] == setting]
        for lang in ["es", "en"]:
            v = [r for r in rows_ if r["lang"] == lang]
            st.append(
                {
                    "cell": c,
                    "lang": lang,
                    "n": len(v),
                    "flexible_extract": f"{sum(float(r['quality_primary']) for r in v) / len(v):.4f}",
                    "strict_match": f"{sum(float(r['quality_secondary'] or 0) for r in v) / len(v):.4f}",
                }
            )
    write("mgsm_strict.csv", st)

    # en - es gap per cell with a paired bootstrap CI (MGSM and IFEval, all pairs)
    gp = []
    for bench, cells in [("mgsm", MGSM), ("ifeval", IFEVAL)]:
        for c, (exp, setting, _) in cells.items():
            with open(ROOT / "results" / exp / "items.csv", encoding="utf-8", newline="") as fh:
                by: dict[str, dict] = {}
                for r in csv.DictReader(fh):
                    if r["setting"] == setting:
                        by.setdefault(r["pair"], {})[r["lang"]] = float(r["quality_primary"])
            d = np.array([v["en"] - v["es"] for v in by.values()])
            reps = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
            lo, hi = np.percentile(100 * reps, [2.5, 97.5])
            gp.append(
                {
                    "benchmark": bench,
                    "cell": c,
                    "n_pairs": len(d),
                    "gap_pp": f"{100 * d.mean():.2f}",
                    "ci95_low": f"{lo:.2f}",
                    "ci95_high": f"{hi:.2f}",
                }
            )
    write("gaps.csv", gp)


if __name__ == "__main__":
    main()
