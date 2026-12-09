# ruff: noqa: E501
"""Extra figure of the Nemotron checkpoint 2 report (B1-B3 come from scripts/nemotron_report.py).
Run from the repository root, after extras.py:

    uv run --with matplotlib python reports/experiment_2_nemotron/checkpoint_2/figures.py

Writes reports/experiment_2_nemotron/checkpoint_2/figures/fig-largos.png: output length in content tokens per
language (median and quartiles), AR and PARD t=0.9, with the 512-token cap and the share of outputs
cut at it (data/lengths.csv). Palette checked with the dataviz validator (#eb6834 / #2a78d6).
Not reviewed by a human.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "figures"
DEC = [("AR", "#eb6834", "AR"), ("PARD t=0.9", "#2a78d6", "PARD τ = 0,9")]
INK, MUTED, GRID = "#222222", "#555555", "#e4e4e4"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def main() -> None:
    with open(HERE / "data" / "lengths.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    langs = list(dict.fromkeys(r["lang"] for r in rows))
    tier = {r["lang"]: r["tier"] for r in rows}
    by = {(r["lang"], r["decoder"]): r for r in rows}
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    for j, (dec, color, label) in enumerate(DEC):
        for i, lang in enumerate(langs):
            r = by[(lang, dec)]
            x = i + (j - 0.5) * 0.3
            med, q1, q3 = (
                float(r[k]) for k in ("n_content_median", "n_content_q1", "n_content_q3")
            )
            ax.plot([x, x], [q1, q3], color=color, lw=2.2, solid_capstyle="round")
            ax.plot(x, med, "o", color=color, ms=5.5, label=label if i == 0 else None)
            cap = float(r["pct_at_cap"])
            if cap >= 15:
                ax.text(
                    i,
                    552 - 20 * j,
                    f"{dec.split()[0]} {cap:.0f} %",
                    ha="center",
                    fontsize=6.4,
                    color=color,
                )
    ax.axhline(512, color="#777777", lw=0.7, ls="--")
    ax.text(
        -0.4,
        518,
        "tope: 512 tokens (encima, % de salidas cortadas)",
        ha="left",
        va="bottom",
        fontsize=7,
        color=MUTED,
    )
    ax.set_xticks(range(len(langs)))
    ax.set_xticklabels(
        [f"{lg}\n{'ref.' if tier[lg] == 'ref.' else 'nivel ' + tier[lg]}" for lg in langs],
        fontsize=7.6,
    )
    ax.set_ylabel("tokens de contenido por salida")
    ax.set_ylim(0, 575)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=7.6, frameon=False, ncol=2)
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "fig-largos.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print(f"wrote {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
