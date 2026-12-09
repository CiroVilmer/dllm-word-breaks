# ruff: noqa: E501
"""Figures of the ft-es checkpoint 1 report. Run from the repository root, after derive.py:

    uv run --with matplotlib python reports/experiment_3_ft_es/checkpoint_1/figures.py

Reads the worker's report of record (results/ft-es/checkpoint-1/tables/report-20261205T183436Z/)
and this folder's data/*.csv; writes figures/*.png:
- fig-puntaje-tpf.png: accuracy against tokens per forward, M0, M1, M2, MGSM-es and MGSM-en (Q1, Q3);
- fig-dif-aciertos.png: paired accuracy differences with their 95 % CI and the margin -delta (Q2, Q3);
- fig-e7.png: tokens per forward and accuracy at 25/50/75/100 % of the training steps (Q4, E7);
- fig-costo-forward.png: seconds per batch forward (with the arithmetic estimate of the adapter's
  extra memory traffic, hatched) and the time ratio to M0 split into seconds per forward x batch
  forwards (timing).
Colors per model, the same in every figure: M0 #257de0, M1 #f47230, M2 #00b894 (the dataviz
reference palette's first three slots; validated all-pairs, light mode: CVD dE 12.6, normal-vision
dE 23.0; orange and aqua below 3:1 on white, so every point also has a marker shape and a direct
label, and every figure has a table in the PDF). Not reviewed by a human.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MultipleLocator, ScalarFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REC = ROOT / "results/ft-es/checkpoint-1/tables/report-20261205T183436Z"
DATA = HERE / "data"
OUT = HERE / "figures"
COLOR = {"M0": "#257de0", "M1": "#f47230", "M2": "#00b894"}
MARK = {"M0": "o", "M1": "s", "M2": "^"}
INK, MUTED, GRID, RUST = "#222222", "#555555", "#e4e4e4", "#b5452f"
DELTA_PP = 5.0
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
        "errorbar.capsize": 0,
    }
)


def rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def es_num(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def es_sign(x: float, d: int = 1) -> str:
    s = es_num(x, d)
    return s if s.startswith("−") or float(f"{x:.{d}f}") == 0 else "+" + s


class CommaFormatter(ScalarFormatter):
    """matplotlib's own tick labels (decimals follow the tick step), with a decimal comma."""

    def __init__(self):
        super().__init__(useOffset=False)

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def comma_axis(ax, dx: int | None = None, dy: int | None = None) -> None:
    """Decimal comma on the axes that carry numbers (dx/dy: any value marks the axis)."""
    if dx is not None:
        ax.xaxis.set_major_formatter(CommaFormatter())
    if dy is not None:
        ax.yaxis.set_major_formatter(CommaFormatter())


def grid(ax, axis="y") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {(OUT / name).relative_to(ROOT)}")


def sbs(lang: str) -> dict:
    return {r["metric"]: r for r in rows(REC / f"mgsm-{lang}_side_by_side.csv")}


# ------------------------------------------------------------------ Q1 / Q3
def fig_score_tpf() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), sharex=True, sharey=True)
    for ax, (lang, title) in zip(
        axes, (("es", "MGSM-es (Q1)"), ("en", "MGSM-en (Q3)")), strict=True
    ):
        s = sbs(lang)
        for m in ("M0", "M1", "M2"):
            x, xl, xh = (float(s["tpf"][k]) for k in (m, f"{m}_ci_lo", f"{m}_ci_hi"))
            y, yl, yh = (100 * float(s["accuracy"][k]) for k in (m, f"{m}_ci_lo", f"{m}_ci_hi"))
            ax.errorbar(
                x,
                y,
                xerr=[[x - xl], [xh - x]],
                yerr=[[y - yl], [yh - y]],
                fmt=MARK[m],
                ms=8,
                color=COLOR[m],
                mec="white",
                mew=0.8,
                elinewidth=1.4,
                label=m,
                zorder=3,
            )
            ax.annotate(
                m,
                (x, y),
                xytext=(7, 6),
                textcoords="offset points",
                color=INK,
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_title(title, loc="left")
        ax.set_xlabel("tokens por forward (media por ítem)")
        grid(ax, "both")
        comma_axis(ax, dx=1, dy=0)
    axes[0].set_ylabel("aciertos, final_answer (%)")
    axes[0].set_ylim(76, 96)
    axes[0].yaxis.set_major_locator(MultipleLocator(5))
    axes[0].set_xlim(2.1, 3.35)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.text(
        0.5,
        -0.04,
        "Barras: IC 95 % por bootstrap sobre los 200 ítems de cada modelo (horizontal: tokens por forward; vertical: aciertos).",
        ha="center",
        color=MUTED,
        fontsize=7.8,
    )
    save(fig, "fig-puntaje-tpf.png")


def fig_acc_differences() -> None:
    lines = []
    for lang in ("es", "en"):
        d = {
            r["comparison"]: r
            for r in rows(REC / f"mgsm-{lang}_differences.csv")
            if r["metric"] == "accuracy"
        }
        for comp in ("M1 - M0", "M2 - M0", "M2 - M1"):
            tag = ""
            if lang == "es" and comp == "M2 - M1":
                tag = "  (Q2)"
            if lang == "en" and comp in ("M1 - M0", "M2 - M0"):
                tag = "  (Q3)"
            lines.append((f"MGSM-{lang}: {comp.replace('-', '−')}{tag}", d[comp]))
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    for k, (_label, r) in enumerate(lines):
        y = len(lines) - 1 - k
        v, lo, hi = (100 * float(r[c]) for c in ("difference", "ci_lo", "ci_hi"))
        ax.plot([lo, hi], [y, y], color=INK, lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(v, y, "o", color=INK, ms=6.5, mec="white", mew=0.8, zorder=3)
        ax.text(
            9.3,
            y,
            f"{es_sign(v)} [{es_sign(lo)}; {es_sign(hi)}] · {r['a_only']} / {r['b_only']}",
            va="center",
            fontsize=8.6,
            color=INK,
        )
    ax.axvline(0, color="#999999", lw=0.8, zorder=1)
    ax.axvline(-DELTA_PP, color=RUST, lw=1.2, zorder=1)
    ax.text(
        -DELTA_PP - 0.2,
        len(lines) - 0.35,
        "−δ = −5 pp",
        color=RUST,
        ha="right",
        va="center",
        fontsize=8,
    )
    ax.axhline(2.5, color=GRID, lw=0.8)
    ax.set_yticks(range(len(lines)))
    ax.set_yticklabels([lab for lab, _r in reversed(lines)], color=INK, fontsize=9.2)
    ax.set_xlim(-9, 9)
    ax.set_ylim(-0.6, len(lines) - 0.2)
    ax.set_xlabel("diferencia pareada de aciertos (pp), IC 95 %")
    ax.text(
        9.3,
        len(lines) - 0.35,
        "dif. [IC 95 %] · solo el 1.º / solo el 2.º",
        fontsize=8,
        color=MUTED,
        va="center",
    )
    grid(ax, "x")
    comma_axis(ax, dx=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig-dif-aciertos.png")


# ------------------------------------------------------------------ E7
def fig_e7() -> None:
    e7 = rows(DATA / "e7_marginal.csv")
    m0 = next(r for r in e7 if r["cell"] == "M0")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), sharex=True)
    for ax, metric, scale, ylab, d in (
        (axes[0], "tpf", 1.0, "tokens por forward", 2),
        (axes[1], "accuracy", 100.0, "aciertos, final_answer (%)", 0),
    ):
        base = scale * float(m0[metric])
        lo0, hi0 = (scale * float(m0[f"{metric}_ci_{s}"]) for s in ("lo", "hi"))
        ax.axhspan(lo0, hi0, color="#eef3fb", zorder=0)
        ax.axhline(base, color=COLOR["M0"], lw=0.9, zorder=1)
        for k, arm in enumerate(("M1", "M2")):
            pts = [m0] + sorted((r for r in e7 if r["arm"] == arm), key=lambda r: int(r["pct"]))
            xs = [int(r["pct"]) + (k - 0.5) * 1.6 * (r is not m0) for r in pts]
            ys = [scale * float(r[metric]) for r in pts]
            lo = [y - scale * float(r[f"{metric}_ci_lo"]) for y, r in zip(ys, pts, strict=True)]
            hi = [scale * float(r[f"{metric}_ci_hi"]) - y for y, r in zip(ys, pts, strict=True)]
            ax.errorbar(
                xs[1:],
                ys[1:],
                yerr=[lo[1:], hi[1:]],
                fmt=MARK[arm] + "-",
                color=COLOR[arm],
                ms=7,
                mec="white",
                mew=0.8,
                elinewidth=1.2,
                label=arm,
                zorder=3,
            )
            ax.plot(xs[:2], ys[:2], color=COLOR[arm], lw=1.2, zorder=2)
            if metric != "tpf":
                continue
            ax.annotate(
                arm,
                (xs[-1], ys[-1]),
                xytext=(8, -3),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color=INK,
            )
        ax.plot(
            0,
            base,
            MARK["M0"],
            color=COLOR["M0"],
            ms=8,
            mec="white",
            mew=0.8,
            zorder=4,
            label="M0 (paso 0)",
        )
        ax.set_ylabel(ylab)
        grid(ax)
        comma_axis(ax, dy=d)
    toks = {int(r["pct"]): int(r["tokens_seen_log"]) for r in e7 if r["arm"] == "M1"}
    labels = ["0 %\nM0"] + [f"{p} %\n{es_num(toks[p] / 1e6, 2)} M" for p in (25, 50, 75, 100)]
    for ax in axes:
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(labels)
        ax.set_xlim(-6, 112)
        ax.set_xlabel("% de los 676 pasos; tokens de train vistos")
    axes[0].set_title("Tokens por forward, MGSM-es", loc="left")
    axes[1].set_title("Aciertos, MGSM-es", loc="left")
    axes[1].set_ylim(74, 95)
    axes[1].yaxis.set_major_locator(MultipleLocator(5))
    h, lab = axes[0].get_legend_handles_labels()
    order = [lab.index(x) for x in ("M0 (paso 0)", "M1", "M2")]
    fig.legend(
        [h[i] for i in order],
        [lab[i] for i in order],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.05),
    )
    fig.text(
        0.5,
        -0.08,
        "Barras: IC 95 % de cada checkpoint (bootstrap sobre 200 ítems). Franja azul: IC 95 % de M0. El paso 0 es M0 (el adapter empieza en cero).",
        ha="center",
        color=MUTED,
        fontsize=7.8,
    )
    fig.tight_layout()
    save(fig, "fig-e7.png")


# ------------------------------------------------------------------ timing: cost per forward
def fig_forward_cost() -> None:
    tm = {r["model"]: r for r in rows(DATA / "timing_models.csv")}
    td = {r["model"]: r for r in rows(DATA / "time_decomposition.csv")}
    lc = rows(DATA / "lora_cost_summary.csv")[0]
    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(8.2, 3.5), gridspec_kw={"width_ratios": [1, 1.55], "wspace": 0.32}
    )
    models = ("M0", "M1", "M2")
    vals = [float(tm[m]["s_per_fwd"]) for m in models]
    axa.bar(models, vals, color=[COLOR[m] for m in models], width=0.62, edgecolor="white")
    est = float(tm["M0"]["s_per_fwd"]) + float(lc["ms_estimate"]) / 1000
    axa.bar(
        [3],
        [est],
        width=0.62,
        color="white",
        edgecolor=MUTED,
        hatch="///",
        linewidth=1.0,
    )
    for i, v in enumerate([*vals, est]):
        axa.text(i, v, es_num(v, 3), ha="center", va="bottom", fontsize=8.3, color=INK)
    axa.set_xticks(range(4))
    axa.set_xticklabels(["M0", "M1", "M2", "M0 +\nestimación"])
    axa.set_title("Segundos por forward del batch", loc="left")
    axa.set_ylim(0, est * 1.2)
    grid(axa)
    comma_axis(axa, dy=1)
    groups = (
        ("ratio_s_per_fwd", "s por forward\ndel batch"),
        ("ratio_fwd_sum", "forwards\ndel batch"),
        ("ratio_time", "tiempo\n(producto)"),
        ("product_nfe", "tiempo si bajaran\ncomo el NFE\npor fila"),
    )
    w = 0.4
    for k, m in enumerate(("M1", "M2")):
        for g, (col, _lab) in enumerate(groups):
            v = float(td[m][col])
            hyp = col == "product_nfe"
            axb.bar(
                g + (k - 0.5) * w,
                v,
                width=w,
                color="white" if hyp else COLOR[m],
                edgecolor=COLOR[m] if hyp else "white",
                hatch="///" if hyp else None,
                linewidth=1.0,
                label=m if g == 0 else None,
            )
            axb.text(
                g + (k - 0.5) * w,
                v,
                es_num(v, 3),
                ha="center",
                va="bottom",
                fontsize=6.9,
                color=INK,
            )
    axb.axhline(1.0, color="#999999", lw=0.9)
    axb.set_xticks(range(len(groups)))
    axb.set_xticklabels([lab for _c, lab in groups], fontsize=7.8)
    axb.set_ylim(0.6, 1.5)
    axb.set_title("Relación con M0 (M0 = 1)", loc="left")
    axb.legend(loc="upper right", ncol=2)
    grid(axb)
    comma_axis(axb, dy=1)
    fig.text(
        0.5,
        -0.1,
        "Rayado: cuenta hipotética, no medida. Tiempo = (s por forward) × (forwards del batch), sumas de los 7 batches del timing.",
        ha="center",
        color=MUTED,
        fontsize=7.6,
    )
    save(fig, "fig-costo-forward.png")


def main() -> None:
    fig_score_tpf()
    fig_acc_differences()
    fig_e7()
    fig_forward_cost()


if __name__ == "__main__":
    main()
