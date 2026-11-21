# ruff: noqa: E501
"""Checkpoint 4, exploratory companions of the mechanism analysis (preregistration §8), 2026-11-21.

Reads (all gitignored, local):
- results/comparison-final/checkpoint-4/analysis/mechanism/items.csv (first divergence per item, from
  mechanism.py);
- runs/<run>/samples/<sample_id>/result.json of the L2R and PARD cells (cp4; PARD IFEval from cp3);
- results/<exp>/metrics/broken_words@2/*.jsonl (per-word rows of broken_words@2, detector det2, Zipf 1.5).

Writes to results/comparison-final/checkpoint-4/analysis/mechanism/:
- examples.csv: the first three diverging items (by sample id) of a few benchmark x language x category
  combinations, with the text around the first divergence in both outputs. Illustrative, not chosen.
- coreveal_breaks.csv: per benchmark x language x cell, the word-break rate (non_word or splice, words
  not skipped) of: single-token words; multi-token words with two of their own pieces revealed in one
  forward (`co_revealed`, within-word) and the other multi-token words; and, over all words, those that
  share a forward with the previous word (`pair_co_revealed`, cross-word) and the rest. All items (no
  IFEval response-language exclusion), so the rates differ slightly from the report tables.
- first_div_word_broken.csv: for diverging items whose first divergence is a co-revealed word piece
  (co_word_internal, co_word_start), whether the word that holds that token is broken in the PARD output
  and in the L2R output.
(The FLORES+ preamble count lives in flores_preamble.py.)

Run: uv run python results/comparison-final/checkpoint-4/analysis/examples.py
Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Exploratory. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/comparison-final/checkpoint-4/analysis/mechanism"
RUNS = {
    "mgsm": (
        "cp4-dllm-mgsm-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp4-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0",
    ),
    "flores": (
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp4-dllm-flores-fast-dllm-v2-7b-ptau0.9-b16-s0",
    ),
    "ifeval": (
        "cp4-dllm-ifeval-fast-dllm-v2-7b-ptau1.0-b16-s0",
        "cp3-dllm-ifeval-fast-dllm-v2-7b-ptau0.9-b16-s0",
    ),
}
EXP = {
    "mgsm": ("cp4-dllm-mgsm", "cp4-dllm-mgsm"),
    "flores": ("cp4-dllm-flores", "cp4-dllm-flores"),
    "ifeval": ("cp4-dllm-ifeval", "cp3-dllm-ifeval"),
}
EXAMPLES = [
    ("flores", "es", "co_word_internal"),
    ("ifeval", "es", "co_word_internal"),
    ("flores", "en", "co_word_internal"),
    ("mgsm", "es", "co_punct_space"),
    ("mgsm", "es", "co_word_start"),
]
GROUPS = ["single", "multi_other", "multi_within_co", "cross_no", "cross_co"]


def result(run: str, sid: str) -> dict:
    with open(ROOT / "runs" / run / "samples" / sid / "result.json", encoding="utf-8") as fh:
        return json.load(fh)


def context(r: dict, d: int, before: int = 6, after: int = 3) -> tuple[str, str]:
    toks, text = r["tokens"], r["output_text"]
    if d >= len(toks):
        return text[-60:].replace("\n", "⏎"), ""
    a = toks[max(0, d - before)]["char_span"][0]
    b = toks[min(len(toks) - 1, d + after)]["char_span"][1]
    m0, m1 = toks[d]["char_span"]
    ctx = (text[a:m0] + "[[" + text[m0:m1] + "]]" + text[m1:b]).replace("\n", "⏎").strip()
    return ctx, text[m0:m1]


def word_rows(exp: str, setting: str) -> dict[str, list[dict]]:
    files = [
        f
        for f in glob.glob(str(ROOT / "results" / exp / "metrics" / "broken_words@2" / "*.jsonl"))
        if f"-{setting}-" in Path(f).name
    ]
    if len(files) != 1:
        raise FileNotFoundError(f"{exp} {setting}: {files}")
    by_sample: dict[str, list[dict]] = defaultdict(list)
    with open(files[0], encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] == "word":
                by_sample[r["sample_id"]].append(r)
    return by_sample


def is_broken(w: dict) -> bool:
    return bool(w.get("non_word")) or bool(w.get("splice"))


def counted(w: dict) -> bool:
    return not w.get("skip")


def word_at(words: list[dict], char_pos: int) -> dict | None:
    for w in words:
        if w["char_start"] <= char_pos < w["char_end"]:
            return w
    return None


def write(name: str, cols: list[str], rows: list[dict]) -> None:
    with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {name} ({len(rows)} rows)")


def main() -> None:
    with open(OUT / "items.csv", encoding="utf-8", newline="") as fh:
        items = list(csv.DictReader(fh))

    # examples
    ex = []
    for bench, lang, cat in EXAMPLES:
        sel = sorted(
            (
                r
                for r in items
                if r["benchmark"] == bench and r["lang"] == lang and r["category"] == cat
            ),
            key=lambda r: r["sample_id"],
        )[:3]
        for r in sel:
            d = int(r["d"])
            l2r, pard = RUNS[bench]
            lc, lt = context(result(l2r, r["sample_id"]), d)
            pc, pt = context(result(pard, r["sample_id"]), d)
            ex.append(
                {
                    "benchmark": bench,
                    "lang": lang,
                    "category": cat,
                    "sample_id": r["sample_id"],
                    "d": d,
                    "l2r_token": lt,
                    "pard_token": pt,
                    "l2r_context": lc,
                    "pard_context": pc,
                }
            )
    write(
        "examples.csv",
        [
            "benchmark",
            "lang",
            "category",
            "sample_id",
            "d",
            "l2r_token",
            "pard_token",
            "l2r_context",
            "pard_context",
        ],
        ex,
    )

    # co-revealed word pieces vs word breaks, and the word at the first divergence
    cb, fdb = [], []
    for bench in ["mgsm", "flores", "ifeval"]:
        cells = {
            "l2r": word_rows(EXP[bench][0], "ptau1.0"),
            "pard": word_rows(EXP[bench][1], "ptau0.9"),
        }
        for cell, by_sample in cells.items():
            c = Counter()
            for sid, words in by_sample.items():
                lang = "es" if "-es-" in sid else "en"
                for w in words:
                    if not counted(w):
                        continue
                    if not w.get("multi_token"):
                        grp = "single"
                    elif w.get("co_revealed"):
                        grp = "multi_within_co"  # two pieces of this word revealed in one forward
                    else:
                        grp = "multi_other"
                    c[(lang, grp, "n")] += 1
                    c[(lang, grp, "broken")] += int(is_broken(w))
                    xgrp = (
                        "cross_co" if w.get("pair_co_revealed") else "cross_no"
                    )  # shares a forward with the previous word
                    c[(lang, xgrp, "n")] += 1
                    c[(lang, xgrp, "broken")] += int(is_broken(w))
            for lang in ["es", "en"]:
                row = {"benchmark": bench, "lang": lang, "cell": cell}
                for grp in GROUPS:
                    n, k = c[(lang, grp, "n")], c[(lang, grp, "broken")]
                    row[f"n_{grp}"] = n
                    row[f"broken_{grp}"] = k
                    row[f"rate_{grp}"] = f"{100 * k / n:.3f}" if n else ""
                cb.append(row)
        l2r_run, pard_run = RUNS[bench]
        tally = Counter()
        for r in items:
            if r["benchmark"] != bench or r["category"] not in (
                "co_word_internal",
                "co_word_start",
            ):
                continue
            d, sid, lang = int(r["d"]), r["sample_id"], r["lang"]
            for cell, run in (("pard", pard_run), ("l2r", l2r_run)):
                res = result(run, sid)
                a, b = res["tokens"][d]["char_span"]
                piece = res["output_text"][a:b]
                pos = a + (len(piece) - len(piece.lstrip()))  # first non-space char of the token
                w = word_at(cells[cell].get(sid, []), pos)
                key = (
                    "no_word"
                    if w is None
                    else ("skipped" if not counted(w) else ("broken" if is_broken(w) else "ok"))
                )
                tally[(lang, r["category"], cell, key)] += 1
        for lang in ["es", "en"]:
            for cat in ["co_word_internal", "co_word_start"]:
                row = {"benchmark": bench, "lang": lang, "category": cat}
                for cell in ["pard", "l2r"]:
                    for key in ["broken", "ok", "skipped", "no_word"]:
                        row[f"{cell}_{key}"] = tally[(lang, cat, cell, key)]
                fdb.append(row)
    write(
        "coreveal_breaks.csv",
        ["benchmark", "lang", "cell"]
        + [f"{p}_{g}" for g in GROUPS for p in ["n", "broken", "rate"]],
        cb,
    )
    write(
        "first_div_word_broken.csv",
        ["benchmark", "lang", "category"]
        + [f"{c}_{k}" for c in ["pard", "l2r"] for k in ["broken", "ok", "skipped", "no_word"]],
        fdb,
    )


if __name__ == "__main__":
    main()
