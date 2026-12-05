# ruff: noqa: E501
"""MGSM score of Nemotron-Labs-Diffusion-3B (AR mode and PARD t=0.9, checkpoints 1-2) against how
much of each language is in the multilingual pretraining component we can measure, in tokens and in
English-equivalent words.

Which mixture: Nemotron-Labs-Diffusion (arXiv 2607.05722 §5) declares no per-language mixture. Its
continued pretraining uses "the pretraining dataset in [22]" (Nemotron Nano 2) and its SFT "the SFT
dataset of [24]" (Nemotron 3 Super), with no proportions; the model cards say nothing about data. So
the x axis is the general one: Nemotron-CC-v2 Translated-Diverse-QA, measured by
cc_v2_language_census.py (NLD-3B tokenizer). Super's multilingual SFT is released as
nvidia/Nemotron-SFT-Multilingual-v1 (files named super-v3_*, 6 languages, translated with
Qwen2.5-14B-Instruct as Super §3.1.1 says; prompt and final answer in the target language, reasoning
in English); its sample counts per language (card) go to the CSV and the PDF, not to the figures.

Words: tokens / (tokens per English-equivalent word), from fertility.py. Interval: the census token
interval and the fertility interval, combined assuming independence (normal approximation on the
log scale).

English is not in Translated-Diverse-QA (it is the language of the rest of the corpus), so it is a
reference line, not a point. bn, sw and te have no labeled documents in this release (x = 0).
The figures carry only points, intervals, language labels and the legend; the notes are in the PDF
(build_pdf.py).

Writes data/mgsm_vs_tokens.csv, figures/fig-mgsm-vs-tokens.png and figures/fig-mgsm-vs-words.png.
Run from the repository root, after fertility.py:
    uv run --with matplotlib python reports/experiment_2_nemotron/training_data/mgsm_vs_tokens.py
Descriptive and observational: no causal reading. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCORES = ROOT / "reports/experiment_2_nemotron/checkpoint_2/report-refs/T1_scores.csv"
LENGTHS = ROOT / "reports/experiment_2_nemotron/checkpoint_2/data/lengths.csv"
CENSUS = HERE / "data/census_by_language.csv"
FERTILITY = HERE / "data/fertility.csv"
OUT_CSV = HERE / "data/mgsm_vs_tokens.csv"
FIG_TOKENS = HERE / "figures/fig-mgsm-vs-tokens.png"
FIG_WORDS = HERE / "figures/fig-mgsm-vs-words.png"
LANGS = ["en", "de", "es", "fr", "ja", "zh", "ru", "th", "bn", "sw", "te"]
# Languages with no labeled documents in this release (not among its 16 language codes). Only these
# get x = 0; any other MGSM language missing from the census is an error, never a measured zero.
ABSENT = {"bn", "sw", "te"}
# nvidia/Nemotron-SFT-Multilingual-v1 @ 22c86505762a7c595abee309d720084351c9f4ba, card table
# "Dataset Quantification": samples per language (code + math + stem).
SFT_SAMPLES = {
    "de": 133322 + 128846 + 261205,
    "es": 131578 + 102866 + 262353,
    "fr": 136045 + 115916 + 264221,
    "it": 143122 + 130388 + 269240,
    "ja": 126393 + 101820 + 256624,
    "zh": 154653 + 88594 + 258069,
}
DEC = [("AR", "#eb6834", "modo AR"), ("PARD t=0.9", "#2a78d6", "PARD τ = 0,9")]
INK, MUTED, GRID = "#222222", "#555555", "#e4e4e4"


def rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build() -> list[dict]:
    score = {
        (r["decoder"], r["lang"]): r
        for r in rows(SCORES)
        if r["benchmark"] == "mgsm" and r["model"] == "Nemotron-3B"
    }
    tokens = {r["language"]: r for r in rows(CENSUS)}
    fert = {r["lang"]: r for r in rows(FERTILITY)}
    lengths = {(r["lang"], r["decoder"]): r for r in rows(LENGTHS)}
    present = [lg for lg in LANGS if lg not in ABSENT and lg != "en"]
    missing = [lg for lg in present if lg not in tokens or lg not in fert]
    if missing:
        raise SystemExit(
            f"census or fertility has no row for {missing}: rerun cc_v2_language_census.py and fertility.py"
        )
    out = []
    for lg in LANGS:
        row = {"lang": lg}
        if lg == "en":
            row.update(
                dict.fromkeys(
                    (
                        "tdqa_tokens_B",
                        "tdqa_tokens_B_lo",
                        "tdqa_tokens_B_hi",
                        "tdqa_documents",
                        "tokens_per_word",
                        "tdqa_words_B",
                        "tdqa_words_B_lo",
                        "tdqa_words_B_hi",
                    ),
                    "",
                )
            )
        elif lg in ABSENT:
            row.update(
                dict.fromkeys(
                    (
                        "tdqa_tokens_B",
                        "tdqa_tokens_B_lo",
                        "tdqa_tokens_B_hi",
                        "tdqa_documents",
                        "tdqa_words_B",
                        "tdqa_words_B_lo",
                        "tdqa_words_B_hi",
                    ),
                    "0",
                )
            )
            row["tokens_per_word"] = ""
        else:
            t, f = tokens[lg], fert[lg]
            tok, tok_lo, tok_hi = (
                float(t[k]) for k in ("tokens_nld3b_B", "tokens_nld3b_B_lo", "tokens_nld3b_B_hi")
            )
            tpw, tpw_lo, tpw_hi = (
                float(f[k])
                for k in (
                    "tokens_per_english_equiv_word",
                    "tokens_per_english_equiv_word_lo",
                    "tokens_per_english_equiv_word_hi",
                )
            )
            se = math.sqrt(
                ((math.log(tok_hi) - math.log(tok_lo)) / 3.92) ** 2
                + ((math.log(tpw_hi) - math.log(tpw_lo)) / 3.92) ** 2
            )
            words = tok / tpw
            row.update(
                {
                    "tdqa_tokens_B": f"{tok:.3f}",
                    "tdqa_tokens_B_lo": f"{tok_lo:.3f}",
                    "tdqa_tokens_B_hi": f"{tok_hi:.3f}",
                    "tdqa_documents": t["documents"],
                    "tokens_per_word": f"{tpw:.4f}",
                    "tdqa_words_B": f"{words:.3f}",
                    "tdqa_words_B_lo": f"{words * math.exp(-1.96 * se):.3f}",
                    "tdqa_words_B_hi": f"{words * math.exp(1.96 * se):.3f}",
                }
            )
        row["super_sft_multilingual_samples"] = SFT_SAMPLES.get(lg, "" if lg == "en" else 0)
        for dec, _, _ in DEC:
            s = score[(dec, lg)]
            key = "ar" if dec == "AR" else "pard"
            row[f"mgsm_{key}"], row[f"mgsm_{key}_lo"], row[f"mgsm_{key}_hi"] = (
                s["value"],
                s["ci_lo"],
                s["ci_hi"],
            )
            ln = lengths[(lg, dec)]
            row[f"{key}_pct_at_cap"], row[f"{key}_pct_no_answer"] = (
                ln["pct_at_cap"],
                ln["pct_no_answer"],
            )
        out.append(row)
    return out


def plot(data: list[dict], xkey: str, xlabel: str, xmax: float, path: Path, place: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    en = next(r for r in data if r["lang"] == "en")
    step = xmax / 60
    for j, (dec, color, label) in enumerate(DEC):
        key = "ar" if dec == "AR" else "pard"
        ax.axhline(float(en[f"mgsm_{key}"]), color=color, lw=0.8, ls=(0, (4, 3)), alpha=0.8)
        for r in data:
            if r["lang"] == "en":
                continue
            x = float(r[xkey]) + (j - 0.5) * step
            v, lo, hi = (float(r[f"mgsm_{key}{s}"]) for s in ("", "_lo", "_hi"))
            ax.errorbar(
                x,
                v,
                yerr=[[v - lo], [hi - v]],
                fmt="o",
                color=color,
                ms=5.5,
                lw=0.9,
                capsize=1.8,
                label=label if r["lang"] == "de" else None,
            )
    ax.text(xmax * 0.99, float(en["mgsm_ar"]) + 1.2, "en", ha="right", fontsize=7.6, color=MUTED)
    for r in data:
        if r["lang"] == "en":
            continue
        x = float(r[xkey])
        mid = (float(r["mgsm_ar"]) + float(r["mgsm_pard"])) / 2
        if r["lang"] in place:
            lx, ly, ha = place[r["lang"]]
            ax.annotate(
                r["lang"],
                xy=(x, mid),
                xytext=(lx, ly),
                ha=ha,
                va="center",
                fontsize=7.8,
                color=INK,
                arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.6},
            )
        else:
            ax.text(x + 1.4 * step, mid, r["lang"], fontsize=7.8, color=INK, va="center")
    ax.set_xlim(-0.05 * xmax, xmax)
    ax.set_ylim(0, 100)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("MGSM, exact match (pp)")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(0.18, 0.4), fontsize=7.8, frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)}")


def main() -> None:
    data = build()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    print(f"wrote {OUT_CSV.relative_to(ROOT)} ({len(data)} rows)")
    plot(
        data,
        "tdqa_tokens_B",
        "Tokens del idioma en Translated-Diverse-QA (miles de millones)",
        58,
        FIG_TOKENS,
        {
            "de": (36.6, 88.0, "right"),
            "fr": (36.6, 70.5, "right"),
            "zh": (40.6, 64.0, "center"),
            "ru": (32.2, 81.2, "right"),
        },
    )
    plot(
        data,
        "tdqa_words_B",
        "Palabras equivalentes en inglés en Translated-Diverse-QA (miles de millones)",
        31,
        FIG_WORDS,
        {
            "de": (22.6, 87.5, "center"),
            "fr": (25.8, 70.0, "center"),
            "zh": (20.6, 66.0, "center"),
            "ja": (23.3, 60.5, "center"),
            "ru": (16.6, 83.0, "right"),
            "th": (17.4, 69.0, "right"),
        },
    )


if __name__ == "__main__":
    main()
