# ruff: noqa: E501
"""Nemotron checkpoint 1: discordant MGSM items behind the paired differences of T6 (descriptive).

For each Nemotron MGSM pair of decoders in T6 (AR -> L2R, PARD, k=2, k=4; L2R -> PARD, k=2, k=4) and
each language, counts the items where both are correct, only the decoder, only the anchor, or neither,
on the primary score (`mgsm_final_correct`, final-answer extractor, unvalidated against human labels).
The paired difference of T6 equals (only decoder - only anchor) / n; these counts show how many items
move it. Reads results/nemo-a-mgsm/items.csv (gitignored, `bench.py rows`).

Writes reports/experiment_2_nemotron/checkpoint_1/data/mgsm_discordant.csv. Run from the repository root:
    uv run python reports/experiment_2_nemotron/checkpoint_1/extras.py
Research note: vault/10-research/investigations/2026-11-28-nemotron-checkpoint1-report.md.
Not reviewed by a human.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "data" / "mgsm_discordant.csv"
LABEL = {
    "ar-b32": "AR",
    "ptau1.0-b32": "L2R",
    "ptau0.9-b32": "PARD t=0.9",
    "k2-b32": "k=2",
    "k4-b32": "k=4",
}
PAIRS = [
    ("AR -> diffusion, same weights (Nemotron)", "ptau1.0-b32", "ar-b32"),
    ("AR -> diffusion, same weights (Nemotron)", "ptau0.9-b32", "ar-b32"),
    ("AR -> diffusion, same weights (Nemotron)", "k2-b32", "ar-b32"),
    ("AR -> diffusion, same weights (Nemotron)", "k4-b32", "ar-b32"),
    ("L2R -> diffusion decoder, same weights (Nemotron)", "ptau0.9-b32", "ptau1.0-b32"),
    ("L2R -> diffusion decoder, same weights (Nemotron)", "k2-b32", "ptau1.0-b32"),
    ("L2R -> diffusion decoder, same weights (Nemotron)", "k4-b32", "ptau1.0-b32"),
]


def main() -> None:
    with open(ROOT / "results/nemo-a-mgsm/items.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    ok = {(r["setting"], r["lang"], r["pair"]): float(r["mgsm_final_correct"]) == 1.0 for r in rows}
    out = []
    for family, dec, anchor in PAIRS:
        for lang in ("es", "en"):
            pairs = sorted(p for (s, lg, p) in ok if s == anchor and lg == lang)
            both = sum(ok[(dec, lang, p)] and ok[(anchor, lang, p)] for p in pairs)
            only_dec = sum(ok[(dec, lang, p)] and not ok[(anchor, lang, p)] for p in pairs)
            only_anchor = sum(ok[(anchor, lang, p)] and not ok[(dec, lang, p)] for p in pairs)
            out.append(
                {
                    "comparison": family,
                    "decoder": LABEL[dec],
                    "anchor": LABEL[anchor],
                    "lang": lang,
                    "n": len(pairs),
                    "both_correct": both,
                    "only_decoder": only_dec,
                    "only_anchor": only_anchor,
                    "neither": len(pairs) - both - only_dec - only_anchor,
                    "diff_pp": f"{100 * (only_dec - only_anchor) / len(pairs):.1f}",
                }
            )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(out)} rows)")


if __name__ == "__main__":
    main()
