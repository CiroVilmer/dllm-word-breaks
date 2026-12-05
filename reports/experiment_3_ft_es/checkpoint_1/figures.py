# ruff: noqa: E501
"""Figures of the ft-es checkpoint 1 report. Run from the repository root, after derive.py:

    uv run --with matplotlib python reports/experiment_3_ft_es/checkpoint_1/figures.py

Reads the worker's report of record (results/ft-es/checkpoint-1/tables/report-20261205T183436Z/)
and this folder's data/*.csv; writes figures/*.png:
- fig-puntaje-tpf.png: accuracy against tokens per forward, M0, M1, M2, MGSM-es and MGSM-en (Q1, Q3);
- fig-dif-aciertos.png: paired accuracy differences with their 95 % CI and the margin -delta (Q2, Q3);
- fig-e7.png: tokens per forward and accuracy at 25/50/75/100 % of the training steps (Q4, E7);
- fig-tiempo.png: seconds per sample and per batch forward, and seconds per batch (timing);
- fig-d2.png: M1 at confidence scales 1, 1.15 and 1.3 next to M2 (D2);
- fig-d1.png: PARD commit length and agreement with the AR mode (D1);
- fig-entrenamiento.png: validation every 100 updates and the per-epoch train loss (S3 context).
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


# ------------------------------------------------------------------ timing
def fig_timing() -> None:
    tm = {r["model"]: r for r in rows(DATA / "timing_models.csv")}
    tb = rows(DATA / "timing_batches.csv")
    fig = plt.figure(figsize=(8.2, 5.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.55, wspace=0.35)
    axa, axb, axc = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
    models = ("M0", "M1", "M2")
    for ax, col, title, d in (
        (axa, "s_per_sample", "Segundos por muestra (7 batches / 200)", 2),
        (axb, "s_per_fwd", "Segundos por forward del batch", 3),
    ):
        vals = [float(tm[m][col]) for m in models]
        ax.bar(
            models,
            vals,
            color=[COLOR[m] for m in models],
            width=0.6,
            edgecolor="white",
            linewidth=1.5,
        )
        for i, v in enumerate(vals):
            ax.text(i, v, es_num(v, d), ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, max(vals) * 1.22)
        grid(ax)
        comma_axis(ax, dy=2 if d == 3 else 1)
    axb.text(
        0.0,
        -0.30,
        "tiempo del job de timing / forwards del batch en la corrida del bench",
        transform=axb.transAxes,
        fontsize=7.2,
        color=MUTED,
    )
    w = 0.27
    for k, m in enumerate(models):
        xs, ys = [], []
        for r in tb:
            if r["model"] == m:
                xs.append(int(r["batch"]) + (k - 1) * w)
                ys.append(float(r["elapsed_s"]))
        axc.bar(xs, ys, width=w, color=COLOR[m], label=m, edgecolor="white", linewidth=1.2)
    n = {int(r["batch"]): int(r["n_samples"]) for r in tb if r["model"] == "M0"}
    axc.set_xticks(range(len(n)))
    axc.set_xticklabels([f"b{b}\n({n[b]} filas)" for b in sorted(n)])
    axc.set_ylabel("segundos")
    axc.set_title("Segundos por batch (una medición por batch, sin repeticiones)", loc="left")
    axc.legend(ncol=3, loc="upper right")
    grid(axc)
    comma_axis(axc, dy=0)
    save(fig, "fig-tiempo.png")


# ------------------------------------------------------------------ D2
def fig_d2() -> None:
    d2 = {r["cell"]: r for r in rows(REC / "mgsm-es_d2.csv")}
    s = sbs("es")
    pts = {
        "M0": (s["tpf"], s["accuracy"], "M0"),
    }
    fig, ax = plt.subplots(figsize=(6.0, 3.6))

    def get(cell):
        r = d2[cell]
        x, xl, xh = float(r["tpf"]), float(r["tpf_ci_lo"]), float(r["tpf_ci_hi"])
        y, yl, yh = (100 * float(r[k]) for k in ("accuracy", "accuracy_ci_lo", "accuracy_ci_hi"))
        return x, xl, xh, y, yl, yh

    x, xl, xh = (float(pts["M0"][0][k]) for k in ("M0", "M0_ci_lo", "M0_ci_hi"))
    y, yl, yh = (100 * float(pts["M0"][1][k]) for k in ("M0", "M0_ci_lo", "M0_ci_hi"))
    ax.errorbar(
        x,
        y,
        xerr=[[x - xl], [xh - x]],
        yerr=[[y - yl], [yh - y]],
        fmt="o",
        ms=8,
        color=COLOR["M0"],
        mec="white",
        mew=0.8,
        elinewidth=1.2,
        label="M0",
        zorder=3,
    )
    ax.annotate(
        "M0",
        (x, y),
        xytext=(7, 6),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
    )
    path = []
    for cell, lab, filled in (
        ("M1", "M1, s = 1", True),
        ("M1@cs1.15", "M1, s = 1,15", False),
        ("M1@cs1.3", "M1, s = 1,3", False),
    ):
        x, xl, xh, y, yl, yh = get(cell)
        path.append((x, y))
        ax.errorbar(
            x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - yl], [yh - y]], fmt="s", ms=8,
            color=COLOR["M1"], mfc=COLOR["M1"] if filled else "white", mec=COLOR["M1"], mew=1.4,
            elinewidth=1.2, label=lab, zorder=3,
        )  # fmt: skip
        off, ha = {
            "M1": ((6, 7), "left"),
            "M1@cs1.15": ((-7, -15), "right"),
            "M1@cs1.3": ((7, -15), "left"),
        }[cell]
        ax.annotate(
            lab, (x, y), xytext=off, textcoords="offset points", fontsize=8, color=INK, ha=ha
        )
    ax.plot(*zip(*path, strict=True), color=COLOR["M1"], lw=0.9, zorder=2)
    x, xl, xh, y, yl, yh = get("M2")
    ax.errorbar(
        x,
        y,
        xerr=[[x - xl], [xh - x]],
        yerr=[[y - yl], [yh - y]],
        fmt="^",
        ms=8.5,
        color=COLOR["M2"],
        mec="white",
        mew=0.8,
        elinewidth=1.2,
        label="M2",
        zorder=4,
    )
    ax.annotate(
        "M2",
        (x, y),
        xytext=(7, 6),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
    )
    ax.set_xlabel("tokens por forward (MGSM-es)")
    ax.set_ylabel("aciertos, final_answer (%)")
    ax.set_ylim(76, 92)
    ax.set_xlim(2.15, 3.3)
    grid(ax, "both")
    comma_axis(ax, dx=1, dy=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax.set_title("D2: M1 con la confianza afilada (softmax(s · logits)) junto a M2", loc="left")
    save(fig, "fig-d2.png")


# ------------------------------------------------------------------ D1
def fig_d1() -> None:
    d1 = rows(DATA / "d1_boot.csv")

    def val(metric, model):
        r = next(
            x
            for x in d1
            if x["metric"] == metric and x["model"] == model and x["row_kind"] == "model"
        )
        return float(r["value"]), float(r["ci_lo"]), float(r["ci_hi"])

    models = ("M0", "M1", "M2")
    fig, axes = plt.subplots(
        1, 3, figsize=(8.2, 3.0), gridspec_kw={"width_ratios": [0.8, 1.2, 1.2]}
    )
    ax = axes[0]
    for i, m in enumerate(models):
        v, lo, hi = val("commit_len", m)
        ax.bar(i, v, color=COLOR[m], width=0.62, edgecolor="white", linewidth=1.5)
        ax.errorbar(i, v, yerr=[[v - lo], [hi - v]], color=INK, elinewidth=1.1)
    ax.set_xticks(range(3))
    ax.set_xticklabels(models)
    ax.set_title("Largo medio de commit", loc="left")
    ax.set_ylabel("tokens por commit")
    grid(ax)
    comma_axis(ax, dy=1)
    w = 0.26
    for ax, (m1, m2), title, ylab, scale, d in (
        (
            axes[1],
            ("f1_ar_disagree", "later_ar_disagree"),
            "Commits en desacuerdo con el AR",
            "% de commits",
            100.0,
            0,
        ),
        (
            axes[2],
            ("f1_ar_prefix", "later_ar_prefix"),
            "Prefijo que coincide con el AR",
            "tokens",
            1.0,
            0,
        ),
    ):
        for k, m in enumerate(models):
            for g, metric in enumerate((m1, m2)):
                v, lo, hi = (scale * x for x in val(metric, m))
                x = g + (k - 1) * w
                ax.bar(
                    x,
                    v,
                    width=w,
                    color=COLOR[m],
                    edgecolor="white",
                    linewidth=1.2,
                    label=m if g == 0 else None,
                )
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=INK, elinewidth=1.0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["f = 1", "f > 1"])
        ax.set_xlabel("frontera del bloque")
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylab)
        grid(ax)
        comma_axis(ax, dy=d)
    axes[2].legend(loc="upper right", fontsize=8)
    fig.text(
        0.5,
        -0.06,
        "Barras de error: IC 95 % por bootstrap sobre los 200 ítems (pareado entre modelos), calculado por este reporte; la herramienta no da IC.",
        ha="center",
        color=MUTED,
        fontsize=7.6,
    )
    fig.tight_layout()
    save(fig, "fig-d1.png")


# ------------------------------------------------------------------ training
def fig_training() -> None:
    val = rows(DATA / "training_val.csv")
    ep = rows(DATA / "training_epochs.csv")
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.4))
    for ax, col, title, d in (
        (axes[0, 0], "val_fixed", "val_fixed (val)", 3),
        (axes[0, 1], "m2_native", "m2_native (val)", 2),
        (axes[0, 2], "active_len", "active_len (val)", 1),
    ):
        for arm in ("M1", "M2"):
            pts = sorted((int(r["step"]), float(r[col])) for r in val if r["arm"] == arm)
            ax.plot(
                *zip(*pts[1:], strict=True),
                MARK[arm] + "-",
                color=COLOR[arm],
                ms=5,
                mec="white",
                mew=0.6,
                label=arm,
            )
            ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]], color=COLOR[arm], lw=1.1)
        p0 = next(float(r[col]) for r in val if r["arm"] == "M1" and r["step"] == "0")
        ax.plot(
            0,
            p0,
            "o",
            color=COLOR["M0"],
            ms=6.5,
            mec="white",
            mew=0.6,
            label="paso 0 = M0",
            zorder=4,
        )
        if col == "val_fixed":  # the S1 rule: `diverged` when the final value is above step 0's
            ax.axhline(p0, color=COLOR["M0"], lw=0.8, zorder=1)
            ax.text(
                690,
                p0 + 0.0006,
                "nivel del paso 0",
                color=MUTED,
                fontsize=7,
                ha="right",
                va="bottom",
            )
        ax.set_title(title, loc="left", fontsize=8.6)
        ax.set_xlabel("actualización")
        grid(ax)
        comma_axis(ax, dy=d)
    for ax, col, arms, title in (
        (axes[1, 0], "l_rand", ("M1", "M2"), "l_rand (train)"),
        (axes[1, 1], "l_pard", ("M2",), "l_pard (train, solo M2)"),
    ):
        for k, arm in enumerate(arms):
            pts = [r for r in ep if r["arm"] == arm]
            xs = [int(r["epoch"]) + (k - (len(arms) - 1) / 2) * 0.08 for r in pts]
            ys = [float(r[col]) for r in pts]
            se = [float(r[f"{col}_se"]) for r in pts]
            ax.errorbar(
                xs,
                ys,
                yerr=se,
                fmt=MARK[arm] + "-",
                color=COLOR[arm],
                ms=6,
                mec="white",
                mew=0.6,
                elinewidth=1.1,
                label=arm,
            )
        ax.set_xticks([1, 2, 3])
        ax.set_xlabel("época (unas 225 actualizaciones)")
        ax.set_title(title, loc="left", fontsize=8.6)
        grid(ax)
        comma_axis(ax, dy=2)
    axes[1, 1].set_ylim(0.98, 1.14)
    axes[1, 2].axis("off")
    h, lab = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].legend(h, lab, loc="upper left", fontsize=8.5)
    axes[1, 2].text(
        0.0,
        0.45,
        "Barras de la fila de abajo: error estándar\nde la media por actualización.\nUna corrida por rama; el ruido entre\ncorridas no se midió.",
        fontsize=7.6,
        color=MUTED,
        va="top",
        transform=axes[1, 2].transAxes,
    )
    fig.tight_layout()
    save(fig, "fig-entrenamiento.png")


def main() -> None:
    fig_score_tpf()
    fig_acc_differences()
    fig_e7()
    fig_timing()
    fig_d2()
    fig_d1()
    fig_training()


if __name__ == "__main__":
    main()
