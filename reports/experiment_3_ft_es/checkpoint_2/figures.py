# ruff: noqa: E501
"""Figures of the ft-es checkpoint 2 report (E5, FLORES+ en→es, PARD τ 0.9, 256 tokens). Run from
the repository root:

    uv run --with matplotlib python reports/experiment_3_ft_es/checkpoint_2/figures.py

Reads the worker's report of record (results/ft-es/checkpoint-2/tables/report-20261205T213740Z/)
and writes figures/*.png:
- fig-chrf-tpf.png: chrF++ on the extracted translation against tokens per forward, M0, M1, M2,
  with marginal 95 % CIs (the primary reading);
- fig-corte.png: chrF++ on the official cut (first line) and on the extracted translation, per
  model, with the same CIs (why the official cut is not the primary reading).
Colors per model, the same as the checkpoint 1 report: M0 #257de0, M1 #f47230, M2 #00b894 (the
dataviz reference palette's first three slots). Each point also has a marker shape and a label.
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
REC = ROOT / "results/ft-es/checkpoint-2/tables/report-20261205T213740Z"
OUT = HERE / "figures"
COLOR = {"M0": "#257de0", "M1": "#f47230", "M2": "#00b894"}
MARK = {"M0": "o", "M1": "s", "M2": "^"}
INK, MUTED, GRID = "#222222", "#555555", "#e4e4e4"
MODELS = ("M0", "M1", "M2")
plt.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#888888",
        "axes.labelcolor": INK,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
    }
)


def rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def es_num(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def grid(ax, axis="y") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {(OUT / name).relative_to(ROOT)}")


def side_by_side() -> dict:
    return {r["metric"]: r for r in rows(REC / "flores-es_side_by_side.csv")}


def rescore() -> dict:
    return {r["cell"]: r for r in rows(REC / "flores-es_flores_rescore.csv")}


# ------------------------------------------------------------------ chrF++ against tokens per forward
def fig_chrf_tpf() -> None:
    sbs, rs = side_by_side(), rescore()
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    for m in MODELS:
        x = float(sbs["tpf"][m])
        xl, xh = float(sbs["tpf"][f"{m}_ci_lo"]), float(sbs["tpf"][f"{m}_ci_hi"])
        y = float(rs[m]["chrf_extracted"])
        yl, yh = float(rs[m]["chrf_extracted_ci_lo"]), float(rs[m]["chrf_extracted_ci_hi"])
        ax.errorbar(
            x,
            y,
            xerr=[[x - xl], [xh - x]],
            yerr=[[y - yl], [yh - y]],
            fmt=MARK[m],
            ms=8.5,
            color=COLOR[m],
            mec="white",
            mew=0.8,
            elinewidth=1.3,
            capsize=0,
            label=m,
            zorder=3,
        )
        ax.annotate(
            f"{m}: {es_num(y, 2)} · {es_num(x, 3)}",
            (x, y),
            xytext=(8, 6 if m != "M1" else -13),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color=INK,
        )
    ax.set_xlabel("tokens por forward (media por ítem)")
    ax.set_ylabel("chrF++ en la traducción extraída")
    ax.set_xlim(1.46, 1.74)
    ax.set_ylim(46.5, 50.5)
    grid(ax, "both")
    ax.set_title("FLORES+ en→es, n = 962 por modelo", loc="left")
    fig.text(
        0.0,
        -0.04,
        "Barras: IC 95 % marginal (bootstrap sobre los 962 ítems, 10.000 remuestreos, semilla 0).\nEtiquetas: chrF++ extraído · tokens por forward.",
        color=MUTED,
        fontsize=7.6,
    )
    fig.tight_layout()
    save(fig, "fig-chrf-tpf.png")


# ------------------------------------------------------------------ official cut against extracted
def fig_corte() -> None:
    sbs, rs = side_by_side(), rescore()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    panels = (
        (
            axes[0],
            "Corte oficial: primera línea (no usar)",
            lambda m: (
                float(sbs["chrf"][m]),
                float(sbs["chrf"][f"{m}_ci_lo"]),
                float(sbs["chrf"][f"{m}_ci_hi"]),
            ),
            (10, 18),
        ),
        (
            axes[1],
            "Traducción extraída (lectura principal)",
            lambda m: (
                float(rs[m]["chrf_extracted"]),
                float(rs[m]["chrf_extracted_ci_lo"]),
                float(rs[m]["chrf_extracted_ci_hi"]),
            ),
            (44, 52),
        ),
    )
    for ax, title, get, xlim in panels:
        for i, m in enumerate(MODELS):
            y = len(MODELS) - 1 - i
            v, lo, hi = get(m)
            ax.plot([lo, hi], [y, y], color=COLOR[m], lw=1.8, solid_capstyle="round", zorder=2)
            ax.plot(
                v,
                y,
                MARK[m],
                color=COLOR[m],
                ms=8,
                mec="white",
                mew=0.8,
                zorder=3,
            )
            ax.annotate(
                f"{m}  {es_num(v, 2)} [{es_num(lo, 2)}; {es_num(hi, 2)}]",
                (v, y),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=INK,
            )
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels(list(reversed(MODELS)), color=INK)
        ax.set_ylim(-0.6, len(MODELS) - 0.2)
        ax.set_xlim(*xlim)
        ax.set_title(title, loc="left", fontsize=8.8)
        ax.set_xlabel("chrF++")
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.text(
        0.0,
        -0.06,
        "Mismo eje de modelos en ambos paneles; escalas de x distintas. IC 95 % marginal, como en la figura anterior.",
        color=MUTED,
        fontsize=7.6,
    )
    fig.tight_layout()
    save(fig, "fig-corte.png")


def main() -> None:
    fig_chrf_tpf()
    fig_corte()


if __name__ == "__main__":
    main()
