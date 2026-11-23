# ruff: noqa: E501
"""Figure of the checkpoint 4 critical reading: the real scores of Qwen2.5-7B AR, L2R and PARD per
benchmark and language, official and after the measurement corrections (FLORES+ translation line;
IFEval without the no_comma / end_checker prompts), from the analysis CSVs. Run from the repo root:

    uv run --with matplotlib python reports/checkpoint_4/figures.py

Writes reports/checkpoint_4/fig-puntajes.png. Not reviewed by a human.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CK4 = ROOT / "results/comparison-final/checkpoint-4"
OUT = Path(__file__).resolve().parent / "fig-puntajes.png"
MODELS = [("qwen", "Qwen2.5-7B AR"), ("l2r", "Fast-dLLM v2, L2R"), ("pard", "Fast-dLLM v2, PARD")]
LANGS = [("es", "español", "#b5452f"), ("en", "inglés", "#1f5a96")]


def rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    cells = {
        (r["benchmark"], r["cell"], r["lang"]): r
        for r in rows(CK4 / "plots/data/cells.csv")
        if r["cell"] in ("qwen", "l2r", "pard")
    }
    flo = {
        (r["cell"], r["lang"]): float(r["chrf_translation_line"])
        for r in rows(CK4 / "analysis/flores/rescored.csv")
    }
    ife = {
        (r["cell"], r["lang"]): 100 * float(r["score"])
        for r in rows(CK4 / "analysis/style/ifeval_scores.csv")
        if r["subset"] == "without no_comma / end_checker"
    }
    scale = {"mgsm": 100, "flores": 1, "ifeval": 100}
    corrected = {"flores": flo, "ifeval": ife}
    titles = {
        "mgsm": "MGSM (exact match, %)",
        "flores": "FLORES+ (chrF++ de corpus)",
        "ifeval": "IFEval (prompt-level strict, %)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharey=True)
    ylabels = []
    for ax, bench in zip(axes, ["mgsm", "flores", "ifeval"], strict=True):
        y = 0
        ticks = []
        for m, mname in MODELS:
            for lang, lname, color in LANGS:
                r = cells[(bench, m, lang)]
                s, lo, hi = (
                    scale[bench] * float(r[k])
                    for k in ("score", "score_ci95_low", "score_ci95_high")
                )
                ax.errorbar(
                    s,
                    y,
                    xerr=[[s - lo], [hi - s]],
                    fmt="o",
                    color=color,
                    ecolor=color,
                    capsize=2.5,
                    lw=1.4,
                    ms=5,
                )
                ax.text(hi + 0.6, y + 0.18, f"{s:.1f}".replace(".", ","), fontsize=7, color=color)
                if bench in corrected:
                    c = corrected[bench][(m, lang)]
                    ax.plot(c, y - 0.28, marker="D", mfc="white", mec=color, ms=5, lw=0)
                    ax.text(
                        c + 0.6,
                        y - 0.42,
                        f"{c:.1f}".replace(".", ","),
                        fontsize=7,
                        color=color,
                        style="italic",
                    )
                ticks.append(y)
                if bench == "mgsm":
                    ylabels.append(f"{mname} · {lname}")
                y += 1
            y += 0.6
        ax.set_yticks(ticks)
        ax.set_title(titles[bench], fontsize=9.5)
        ax.grid(axis="x", alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_yticklabels(ylabels, fontsize=8)
    axes[0].invert_yaxis()
    fig.text(
        0.01,
        0.01,
        "Círculo con IC95: puntaje oficial. Rombo vacío: corregido (FLORES+: línea de la traducción; IFEval: sin los prompts de «no uses comas» y «terminá con la frase»). Sin revisión humana.",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT, dpi=170)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
