# ruff: noqa: E501
"""Figure of the checkpoint 4 critical reading: the Spanish-specific gap G = (en - es)_X - (en - es)_Qwen
before and after the measurement corrections, from the analysis CSVs. Run from the repository root:

    uv run --with matplotlib python reports/checkpoint_4/figures.py

Writes reports/checkpoint_4/fig-brecha-extra.png. Not reviewed by a human.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "results/comparison-final/checkpoint-4/analysis"
OUT = Path(__file__).resolve().parent / "fig-brecha-extra.png"


def rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def one(p: Path, **w) -> dict:
    hits = [r for r in rows(p) if all(r[k] == v for k, v in w.items())]
    assert len(hits) == 1, (p, w, len(hits))
    return hits[0]


def main() -> None:
    dec = one(A / "tables/decomposition.csv", scope="mgsm")
    ia = one(A / "style/ifeval_gap.csv", subset="all pairs", cell="l2r")
    ic = one(A / "style/ifeval_gap.csv", subset="without no_comma / end_checker", cell="l2r")
    fc = {(r["cut"], r["contrast"]): r for r in rows(A / "flores/rescored_contrasts.csv")}

    def g(c, x):
        return (
            float(fc[(c, x)]["estimate"]),
            float(fc[(c, x)]["ci95_low"]),
            float(fc[(c, x)]["ci95_high"]),
        )

    acc = [
        (
            "MGSM, L2R (sin corrección necesaria)",
            (float(dec["g_l2r"]), float(dec["g_l2r_ci95_low"]), float(dec["g_l2r_ci95_high"])),
            "#b5452f",
        ),
        (
            "IFEval, L2R: oficial",
            (float(ia["G_pp"]), float(ia["G_ci95_low"]), float(ia["G_ci95_high"])),
            "#888888",
        ),
        (
            "IFEval, L2R: sin «no comas» ni «terminar con»",
            (float(ic["G_pp"]), float(ic["G_ci95_low"]), float(ic["G_ci95_high"])),
            "#b5452f",
        ),
    ]
    flo = [
        (
            "FLORES+, L2R: oficial (primera línea)",
            g("official", "G(l2r) = gap(l2r) - gap(qwen)"),
            "#888888",
        ),
        (
            "FLORES+, L2R: línea de la traducción",
            g("translation_line", "G(l2r) = gap(l2r) - gap(qwen)"),
            "#b5452f",
        ),
        (
            "FLORES+, k = 1: línea de la traducción",
            g("translation_line", "G(k1) = gap(k1) - gap(qwen)"),
            "#b5452f",
        ),
        (
            "FLORES+, co-reveal k = 4: línea de la traducción",
            g("translation_line", "G(k4) = gap(k4) - gap(qwen)"),
            "#1f5a96",
        ),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 5.4), gridspec_kw={"height_ratios": [3, 4]})
    for ax, data, unit in [(axes[0], acc, "pp de accuracy"), (axes[1], flo, "chrF++")]:
        for i, (_label, (est, lo, hi), color) in enumerate(reversed(data)):
            ax.errorbar(
                est,
                i,
                xerr=[[est - lo], [hi - est]],
                fmt="o",
                color=color,
                ecolor=color,
                capsize=3,
                lw=1.6,
            )
            ax.text(
                hi + 0.4,
                i,
                f"{est:+.1f} [{lo:+.1f}; {hi:+.1f}]".replace(".", ",").replace("-", "−"),
                va="center",
                fontsize=8,
            )
        ax.set_yticks(range(len(data)))
        ax.set_yticklabels([d[0] for d in reversed(data)], fontsize=8.5)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel(f"G ({unit}); positivo = el español pierde más que con Qwen", fontsize=8.5)
        ax.grid(axis="x", alpha=0.3)
        lo_x = min(d[1][1] for d in data)
        hi_x = max(d[1][2] for d in data)
        ax.set_xlim(min(-2, lo_x - 1), hi_x + (hi_x - lo_x) * 0.45 + 2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(
        "Brecha extra del español (G) antes y después de corregir la medición", fontsize=10.5
    )
    fig.text(
        0.01,
        0.005,
        "IC95 por bootstrap pareado. Gris: puntaje oficial. Rojo: corregido o sin corrección necesaria. Azul: un planner paralelo agresivo. Sin revisión humana.",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(OUT, dpi=170)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
