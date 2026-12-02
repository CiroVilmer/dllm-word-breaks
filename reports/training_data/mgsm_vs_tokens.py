# ruff: noqa: E501
"""MGSM score of Nemotron-Labs-Diffusion-3B (AR mode and PARD t=0.9, checkpoints 1-2) against the
tokens of each language in the multilingual pretraining component we can measure.

Which mixture: Nemotron-Labs-Diffusion (arXiv 2607.05722 §5) declares no per-language mixture. Its
continued pretraining uses "the pretraining dataset in [22]" (Nemotron Nano 2) and its SFT "the SFT
dataset of [24]" (Nemotron 3 Super), with no proportions; the model cards say nothing about data. So
the x axis is the general one: tokens per language in Nemotron-CC-v2 Translated-Diverse-QA, measured
by cc_v2_language_census.py (NLD-3B tokenizer). Super's multilingual SFT is released as
nvidia/Nemotron-SFT-Multilingual-v1 (files named super-v3_*, 6 languages, translated with
Qwen2.5-14B-Instruct as Super §3.1.1 says; prompt and final answer in the target language, reasoning
in English). Its sample counts per language (from its card) are a second, binary-in-practice signal:
in that SFT or not. How much of either NLD sampled is not published.

English is not in Translated-Diverse-QA: it is the language of the rest of the corpus, so it is drawn
as a reference line, not as a point. bn, sw and te are in none of the declared sources (x = 0).

Writes data/mgsm_vs_tokens.csv and figures/fig-mgsm-vs-tokens.png. Run from the repository root:
    uv run --with matplotlib python reports/training_data/mgsm_vs_tokens.py
Descriptive and observational: no causal reading (the base model's per-language exposure, script,
tokenizer cost and benchmark translation all vary with the language). Not reviewed by a human.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCORES = ROOT / "reports/nemotron_checkpoint_2/report-refs/T1_scores.csv"
LENGTHS = ROOT / "reports/nemotron_checkpoint_2/data/lengths.csv"
CENSUS = HERE / "data/census_by_language.csv"
OUT_CSV = HERE / "data/mgsm_vs_tokens.csv"
OUT_FIG = HERE / "figures/fig-mgsm-vs-tokens.png"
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
    lengths = {(r["lang"], r["decoder"]): r for r in rows(LENGTHS)}
    missing = [lg for lg in LANGS if lg not in tokens and lg not in ABSENT and lg != "en"]
    if missing:
        raise SystemExit(f"census has no row for {missing}: rerun cc_v2_language_census.py")
    out = []
    for lg in LANGS:
        t = tokens.get(lg)
        row = {
            "lang": lg,
            "tdqa_tokens_B": t["tokens_nld3b_B"] if t else ("" if lg == "en" else "0"),
            "tdqa_tokens_B_lo": t["tokens_nld3b_B_lo"] if t else ("" if lg == "en" else "0"),
            "tdqa_tokens_B_hi": t["tokens_nld3b_B_hi"] if t else ("" if lg == "en" else "0"),
            "tdqa_documents": t["documents"] if t else ("" if lg == "en" else "0"),
            "super_sft_multilingual_samples": SFT_SAMPLES.get(lg, "" if lg == "en" else 0),
        }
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


def plot(data: list[dict]) -> None:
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
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    en = next(r for r in data if r["lang"] == "en")
    for j, (dec, color, label) in enumerate(DEC):
        key = "ar" if dec == "AR" else "pard"
        ax.axhline(float(en[f"mgsm_{key}"]), color=color, lw=0.8, ls=(0, (4, 3)), alpha=0.8)
        for r in data:
            if r["lang"] == "en":
                continue
            x = float(r["tdqa_tokens_B"]) + (j - 0.5) * 0.9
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
    ax.text(
        57.5,
        float(en["mgsm_ar"]) + 1.2,
        "inglés (referencia: el resto del corpus; no está en Translated-Diverse-QA)",
        ha="right",
        fontsize=7,
        color=MUTED,
    )
    # label positions (x, y, ha) for the crowded cluster; others go to the right of their points
    place = {
        "de": (36.6, 88.0, "right"),
        "fr": (36.6, 70.5, "right"),
        "zh": (40.6, 64.0, "center"),
        "ru": (32.2, 81.2, "right"),
    }
    for r in data:
        if r["lang"] == "en":
            continue
        x = float(r["tdqa_tokens_B"])
        top = max(float(r["mgsm_ar_hi"]), float(r["mgsm_pard_hi"]))
        mid = (float(r["mgsm_ar"]) + float(r["mgsm_pard"])) / 2
        tag = " (SFT)" if r["lang"] in SFT_SAMPLES else ""
        if r["lang"] in place:
            lx, ly, ha = place[r["lang"]]
            ax.annotate(
                f"{r['lang']}{tag}",
                xy=(x, mid),
                xytext=(lx, ly),
                ha=ha,
                va="center",
                fontsize=7.6,
                color=INK,
                arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.6},
            )
        else:
            ax.text(x + 1.3, mid, f"{r['lang']}{tag}", fontsize=7.6, color=INK, va="center")
        if r["lang"] == "te":
            ax.text(
                x + 4.2,
                top - 1.5,
                "telugu: 54-60 % sin respuesta extraída (salidas de ~20 tokens)",
                fontsize=6.8,
                color=MUTED,
                va="center",
            )
        if r["lang"] == "sw":
            ax.text(
                x + 4.2,
                top - 1.5,
                "suajili: 55-62 % de salidas en el tope de 512 tokens",
                fontsize=6.8,
                color=MUTED,
                va="center",
            )
    ax.text(
        0.135,
        0.25,
        "x = 0: ningún documento etiquetado bn, sw o te en esta publicación\n"
        "(no quiere decir que el modelo no haya visto esos idiomas)",
        transform=ax.transAxes,
        fontsize=7,
        color=MUTED,
    )
    ax.set_xlim(-2.5, 58)
    ax.set_ylim(0, 100)
    ax.set_xlabel(
        "Tokens del idioma en Nemotron-CC-v2 Translated-Diverse-QA (miles de millones, tokenizer de NLD-3B)"
    )
    ax.set_ylabel("MGSM, exact match con la respuesta final (pp)")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="center left", bbox_to_anchor=(0.12, 0.42), fontsize=7.6, frameon=False)
    ax.text(
        0.135,
        0.33,
        "(SFT): idioma del SFT multilingüe de Nemotron 3 Super",
        transform=ax.transAxes,
        fontsize=7,
        color=MUTED,
    )
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=200)
    plt.close(fig)
    print(f"wrote {OUT_FIG.relative_to(ROOT)}")


def main() -> None:
    data = build()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    print(f"wrote {OUT_CSV.relative_to(ROOT)} ({len(data)} rows)")
    plot(data)


if __name__ == "__main__":
    main()
