# ruff: noqa: E501
"""Nemotron checkpoint 2 (experiment B): two descriptive tables from the items.csv files.

- data/mgsm_discordant.csv: per language, the MGSM items where AR and PARD t=0.9 are both correct,
  only one is, or neither (primary score `mgsm_final_correct`, final-answer extractor, unvalidated).
  The paired difference of T6 (PARD - AR) equals (only PARD - only AR) / n.
- data/lengths.csv: per language and decoder, the output length in content tokens (`n_content`:
  tokens before the first stop token; median and quartiles), the share of outputs that stopped at
  the token cap (`stopped_by` = length), the share with fewer than 30 content tokens, and the share
  with no final answer extracted (`mgsm_final_answer` empty).

Reads results/nemo-a-mgsm/items.csv (es, en; checkpoint 1) and results/nemo-b-mgsm11/items.csv
(bn, de, fr, ja, ru, sw, te, th, zh; checkpoint 2), both gitignored (`bench.py rows`).
Run from the repository root: uv run python reports/experiment_2_nemotron/checkpoint_2/extras.py
Research note: vault/10-research/investigations/2026-11-29-nemotron-checkpoint2-report.md.
Not reviewed by a human.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "data"
LANGS = [
    "en",
    "de",
    "es",
    "fr",
    "ja",
    "zh",
    "ru",
    "th",
    "bn",
    "sw",
    "te",
]  # B1 order: reference, then tier 2 -> 0
TIER = {
    "en": "ref.",
    "de": "2",
    "es": "2",
    "fr": "2",
    "ja": "2",
    "zh": "2",
    "ru": "1",
    "th": "1",
    "bn": "0",
    "sw": "0",
    "te": "0",
}
DEC = {"ar-b32": "AR", "ptau0.9-b32": "PARD t=0.9"}
SHORT = 30


def load() -> list[dict]:
    rows = []
    for path in ("results/nemo-a-mgsm/items.csv", "results/nemo-b-mgsm11/items.csv"):
        with open(ROOT / path, encoding="utf-8", newline="") as fh:
            rows += [r for r in csv.DictReader(fh) if r["setting"] in DEC]
    return rows


def write(name: str, data: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    print(f"wrote {(OUT / name).relative_to(ROOT)} ({len(data)} rows)")


def main() -> None:
    rows = load()
    ok = {(r["setting"], r["lang"], r["pair"]): float(r["mgsm_final_correct"]) == 1.0 for r in rows}
    disc = []
    for lang in LANGS:
        pairs = sorted(p for (s, lg, p) in ok if s == "ar-b32" and lg == lang)
        a = [ok[("ar-b32", lang, p)] for p in pairs]
        b = [ok[("ptau0.9-b32", lang, p)] for p in pairs]
        only_pard = sum(y and not x for x, y in zip(a, b, strict=True))
        only_ar = sum(x and not y for x, y in zip(a, b, strict=True))
        disc.append(
            {
                "lang": lang,
                "tier": TIER[lang],
                "n": len(pairs),
                "both_correct": sum(x and y for x, y in zip(a, b, strict=True)),
                "only_pard": only_pard,
                "only_ar": only_ar,
                "neither": sum(not x and not y for x, y in zip(a, b, strict=True)),
                "diff_pp": f"{100 * (only_pard - only_ar) / len(pairs):.1f}",
            }
        )
    write("mgsm_discordant.csv", disc)
    lengths = []
    for lang in LANGS:
        for setting, dec in DEC.items():
            sel = [r for r in rows if r["setting"] == setting and r["lang"] == lang]
            nc = sorted(int(r["n_content"]) for r in sel)
            q1, med, q3 = statistics.quantiles(nc, n=4)
            lengths.append(
                {
                    "lang": lang,
                    "tier": TIER[lang],
                    "decoder": dec,
                    "n": len(sel),
                    "n_content_q1": f"{q1:.0f}",
                    "n_content_median": f"{med:.0f}",
                    "n_content_q3": f"{q3:.0f}",
                    "pct_at_cap": f"{100 * sum(r['stopped_by'] == 'length' for r in sel) / len(sel):.1f}",
                    f"pct_under_{SHORT}_tokens": f"{100 * sum(int(r['n_content']) < SHORT for r in sel) / len(sel):.1f}",
                    "pct_no_answer": f"{100 * sum(not (r['mgsm_final_answer'] or '').strip() for r in sel) / len(sel):.1f}",
                    "pct_correct": f"{100 * sum(float(r['mgsm_final_correct']) == 1.0 for r in sel) / len(sel):.1f}",
                }
            )
    write("lengths.csv", lengths)


if __name__ == "__main__":
    main()
