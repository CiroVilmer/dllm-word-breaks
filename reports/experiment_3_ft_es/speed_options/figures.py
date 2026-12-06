# ruff: noqa: E501
"""Figures of the ft-es speed report. Run from the repository root, after derive.py:

    uv run --with matplotlib python reports/experiment_3_ft_es/speed_options/figures.py

Reads data/*.csv (derive.py and the checkpoint 1 tables) and the phase 1 and phase 2 results; writes
figures/*.png (listed in README.md). Colours per alternative, the same in every figure: M0 #257de0,
PEFT fp32 (hoy) #00b894, PEFT bf16 #f2a600, fusionado en el lugar #ee7fac, pesos fusionados #6a4ce2
(the dataviz reference palette's slots 1, 3, 4, 5 and 7 in that order; validated light: CVD dE 11.8
protan worst adjacent, normal-vision dE 20.5; the yellow and the aqua are below 3:1 on white, so every
point also has a marker shape and a direct label, and every figure has its numbers in the PDF). Row
states and profiler categories use a grey-blue ramp, not alternative colours. Not reviewed by a human.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "data"
OUT = HERE / "figures"
RES = ROOT / "results/ft-es/speed"
N_ITEMS = 200
M0 = "M0"
ALT = ["PEFT fp32 (hoy)", "PEFT bf16", "fusionado en el lugar", "pesos fusionados"]
COLOR = {
    M0: "#257de0",
    "PEFT fp32 (hoy)": "#00b894",
    "PEFT bf16": "#f2a600",
    "fusionado en el lugar": "#ee7fac",
    "pesos fusionados": "#6a4ce2",
}
MARK = {
    M0: "o",
    "PEFT fp32 (hoy)": "^",
    "PEFT bf16": "D",
    "fusionado en el lugar": "s",
    "pesos fusionados": "P",
}
RAMP = ["#2c3e50", "#5d7a94", "#8fa3b8", "#c3cfdb", "#e9edf2"]
INK, MUTED, GRID = "#222222", "#555555", "#e4e4e4"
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


def es(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".").replace("-", "−")


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote figures/{name}")


def grid_y(ax) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- 1. checkpoint 1: why M2 was slower
def fig_cp1_costo() -> None:
    ft = rows(ROOT / "reports/experiment_3_ft_es/speed_options/data/forward_times.csv")
    get = {(r["model"], r["role"], int(r["batch_size"])): float(r["mean_ms"]) for r in ft}
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    groups = [
        ("decode, B = 8", "decode", 8),
        ("decode, B = 32", "decode", 32),
        ("commit, B = 32\n(adapter apagado)", "commit", 32),
    ]
    w = 0.36
    for i, (_lab, role, b) in enumerate(groups):
        for j, (model, name) in enumerate([("M0", "M0"), ("M2", "M2 (PEFT fp32, hoy)")]):
            v = get[(model, role, b)]
            x = i + (j - 0.5) * w
            ax.bar(
                x,
                v,
                w * 0.92,
                color=COLOR[M0] if model == "M0" else COLOR["PEFT fp32 (hoy)"],
                hatch="" if model == "M0" else "//",
                edgecolor="white",
                linewidth=0.6,
                label=name if i == 0 else None,
            )
            ax.text(x, v + 4, es(v, 1), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylabel("ms por forward (media)")
    grid_y(ax)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "fig-cp1-costo.png")


# ---------------------------------------------------------------- 2. row states per policy
def fig_filas() -> None:
    data = rows(DATA / "row_slots_policy.csv")
    order = [
        ("M0", "keep"),
        ("M0", "compactación"),
        ("M2", "keep"),
        ("M2", "drop"),
        ("M2", "compactación"),
    ]
    labels = {
        ("M0", "keep"): "M0, keep",
        ("M0", "compactación"): "M0, compactación",
        ("M2", "keep"): "M2, keep",
        ("M2", "drop"): "M2, drop",
        ("M2", "compactación"): "M2, compactación",
    }
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    names = [
        ("active", "activas (la fila tiene máscaras en su bloque)"),
        ("idle_in_block", "ociosas en el bloque"),
        ("finished", "terminadas (siguen en el batch)"),
    ]
    for i, key in enumerate(order):
        r = next(x for x in data if (x["model"], x["policy"]) == key)
        left = 0.0
        for k, (col, _) in enumerate(names):
            v = float(r[col])
            if v <= 0:
                continue
            ax.barh(
                i,
                v,
                left=left,
                height=0.62,
                color=RAMP[[0, 2, 4][k]],
                edgecolor="white",
                linewidth=1.0,
                label=names[k][1] if i == 0 else None,
            )
            if v > 0.08:
                ax.text(
                    left + v / 2,
                    i,
                    es(100 * v, 0) + " %",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if k == 0 else INK,
                )
            left += v
        ax.text(
            1.02,
            i,
            f"{es(float(r['rows_per_forward_vs_keep']), 2)} × keep",
            va="center",
            fontsize=8,
            color=INK,
        )
    ax.set_yticks(range(len(order)), [labels[k] for k in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(
        "parte de los lugares fila × forward de decode (trazas del checkpoint 1); a la derecha, filas que entran al forward"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=2, fontsize=7.5)
    save(fig, "fig-filas.png")


# ---------------------------------------------------------------- 3. ms per forward vs B
def fig_forward_b() -> None:
    # B = 32 has no slice row (the whole batch is the full forward): "full" is the same forward
    data = [
        r
        for r in rows(DATA / "fwd_timing.csv")
        if int(r["ctx"]) == 200 and r["policy"] == ("full" if int(r["B"]) == 32 else "slice")
    ]
    Bs = [1, 2, 4, 8, 16, 32]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
    for v in [M0] + ALT:
        rr = {int(r["B"]): r for r in data if r["variant"] == v}
        ys = [float(rr[b]["mean_ms"]) for b in Bs]
        a1.plot(
            range(len(Bs)),
            ys,
            color=COLOR[v],
            marker=MARK[v],
            markersize=5,
            linestyle="--" if v == "PEFT bf16" else "-",
            label=v,
        )
        if v != M0:
            ex = [float(rr[b]["extra_vs_m0_ms"]) for b in Bs]
            a2.plot(
                range(len(Bs)),
                ex,
                color=COLOR[v],
                marker=MARK[v],
                markersize=5,
                linestyle="--" if v == "PEFT bf16" else "-",
                label=v,
            )
            a2.annotate(
                es(ex[-1], 0),
                (len(Bs) - 1, ex[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=7.5,
                va="center",
                color=INK,
            )
    a1.set_title("A. ms por forward de decode (caché 200)")
    a2.set_title("B. ms extra sobre M0, mismo B")
    for ax in (a1, a2):
        ax.set_xticks(range(len(Bs)), [str(b) for b in Bs])
        ax.set_xlabel("filas en el forward (B)")
        grid_y(ax)
    a1.set_ylabel("ms")
    a2.set_ylabel("ms extra")
    a2.axhline(0, color="#888888", linewidth=0.8)
    a1.legend(loc="upper left", fontsize=7)
    save(fig, "fig-forward-b.png")


# ---------------------------------------------------------------- 4. profiler breakdown
def fig_perfil() -> None:
    data = rows(DATA / "fwd_profile.csv")
    cats = ["GEMM", "atención", "elementwise", "copias y casts", "otros"]
    order = ["none", "peft-fp32", "peft-bf16", "fused-bf16", "merged-bf16"]
    names = {
        "none": "M0",
        "peft-fp32": "PEFT fp32 (hoy)",
        "peft-bf16": "PEFT bf16",
        "fused-bf16": "fusionado en el lugar",
        "merged-bf16": "pesos fusionados",
    }
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for i, impl in enumerate(order):
        left = 0.0
        for k, cat in enumerate(cats):
            r = next(x for x in data if x["impl"] == impl and x["category"] == cat)
            v = float(r["self_cuda_ms"])
            ax.barh(
                i,
                v,
                left=left,
                height=0.62,
                color=RAMP[k],
                edgecolor="white",
                linewidth=1.0,
                label=cat if i == 0 else None,
            )
            if v > 14:
                ax.text(
                    left + v / 2,
                    i,
                    es(v, 0),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if k < 2 else INK,
                )
            left += v
        ax.text(left + 3, i, f"{es(left, 0)} ms", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(order)), [names[o] for o in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 330)
    ax.set_xlabel(
        "tiempo CUDA propio de las filas aten, ms (un forward de decode, B = 32, caché 200)"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.3), ncol=5, fontsize=7.2)
    save(fig, "fig-perfil.png")


# ---------------------------------------------------------------- 5. end to end, two regimes
def fig_extremo() -> None:
    sp = rows(DATA / "phase2_speed.csv")
    pr = rows(DATA / "headline.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.9, 3.4), gridspec_kw={"width_ratios": [1.45, 1]})
    pols = ["keep", "drop", "compactación"]
    series = [
        (M0, "M0"),
        ("PEFT fp32 (hoy)", "PEFT fp32 (hoy)"),
        ("fusionado en el lugar", "fusionado en el lugar"),
        ("pesos fusionados", "pesos fusionados"),
        ("PEFT bf16", "PEFT bf16"),
    ]
    w = 0.16
    for j, (v, _) in enumerate(series):
        for i, pol in enumerate(pols):
            if v == "PEFT bf16":
                h = next(
                    (
                        r
                        for r in pr
                        if r["alternative"] == v and r["B"] == "32" and r["policy"] == pol
                    ),
                    None,
                )
                if h is None:
                    continue
                val = float(h["ratio_same"]) * float(
                    next(
                        r
                        for r in sp
                        if r["B"] == "32" and r["variant"] == M0 and r["policy"] == pol
                    )["s_per_sample_mean"]
                )
                a1.bar(
                    i + (j - 2) * w,
                    val,
                    w * 0.9,
                    color="white",
                    edgecolor=COLOR[v],
                    hatch="///",
                    linewidth=1.0,
                )
                continue
            r = next(
                (x for x in sp if x["B"] == "32" and x["variant"] == v and x["policy"] == pol), None
            )
            if r is None:
                a1.text(i + (j - 2) * w, 0.05, "×", ha="center", fontsize=7, color=MUTED)
                continue
            val = float(r["s_per_sample_mean"])
            a1.bar(i + (j - 2) * w, val, w * 0.9, color=COLOR[v])
            a1.text(
                i + (j - 2) * w,
                val + 0.03,
                es(val, 2),
                ha="center",
                va="bottom",
                fontsize=6.6,
                color=INK,
                rotation=90,
            )
    a1.set_xticks(range(len(pols)), ["keep", "drop", "compactación"])
    a1.set_ylabel("s por muestra (media de 2 pasadas)")
    a1.set_title("A. B = 32, 200 ítems")
    a1.set_ylim(0, 3.4)
    grid_y(a1)
    b1 = [
        ("M0", M0),
        ("PEFT fp32 (hoy)", "PEFT fp32 (hoy)"),
        ("fusionado en el lugar", "fusionado en el lugar"),
        ("pesos fusionados", "pesos fusionados"),
    ]
    for j, (v, _) in enumerate(b1):
        r = next(x for x in sp if x["B"] == "1" and x["variant"] == v and x["policy"] == "keep")
        val = float(r["s_per_sample_mean"])
        a2.bar(j, val, 0.6, color=COLOR[v])
        a2.text(j, val + 0.08, es(val, 2), ha="center", va="bottom", fontsize=7.5, color=INK)
    a2.set_xticks(range(len(b1)), ["M0", "fp32", "en el\nlugar", "pesos\nfusion."], fontsize=7.6)
    a2.set_title("B. B = 1, 50 ítems")
    a2.set_ylim(0, 7.6)
    grid_y(a2)
    handles = [
        Line2D([0], [0], marker=MARK[v], color=COLOR[v], linestyle="", markersize=6, label=v)
        for v in [M0] + ALT[:1] + ALT[2:]
    ]
    handles.insert(
        2,
        Line2D(
            [0],
            [0],
            marker=MARK["PEFT bf16"],
            markerfacecolor="white",
            markeredgecolor=COLOR["PEFT bf16"],
            linestyle="",
            markersize=6,
            label="PEFT bf16 (proyección, hipótesis)",
        ),
    )
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7.4
    )
    save(fig, "fig-extremo.png")


# ---------------------------------------------------------------- 6. headline dot plot
def fig_relacion() -> None:
    h = rows(DATA / "headline.csv")
    regs = [
        (32, "keep", "B = 32, keep (protocolo de hoy)"),
        (32, "drop", "B = 32, drop"),
        (32, "compactación", "B = 32, compactación"),
        (1, "keep", "B = 1"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    offs = {
        "PEFT fp32 (hoy)": 0.30,
        "PEFT bf16": 0.10,
        "fusionado en el lugar": -0.10,
        "pesos fusionados": -0.30,
    }
    for i, (B, pol, _lab) in enumerate(regs):
        y0 = len(regs) - 1 - i
        for v in ALT:
            r = next(
                (x for x in h if x["alternative"] == v and int(x["B"]) == B and x["policy"] == pol),
                None,
            )
            if r is None:
                continue
            y = y0 + offs[v]
            if r["ratio_same"] == "":
                if v == "fusionado en el lugar":
                    ax.text(
                        1.5,
                        y0,
                        "fusionado y pesos: no medidos",
                        va="center",
                        fontsize=7,
                        color=MUTED,
                    )
                continue
            val = float(r["ratio_same"])
            if r["basis"].startswith("proy"):
                ax.scatter(
                    val,
                    y,
                    s=34,
                    marker=MARK[v],
                    facecolor="white",
                    edgecolor=COLOR[v],
                    linewidth=1.4,
                    zorder=3,
                )
            else:
                ax.scatter(val, y, s=36, marker=MARK[v], color=COLOR[v], zorder=3)
            ax.text(val + 0.018, y, es(val, 2), va="center", fontsize=7.2, color=INK)
    ax.axvline(1.0, color="#333333", linewidth=1.0)
    ax.text(1.0, len(regs) - 0.45, "M0 = 1", ha="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(regs)), [r[2] for r in reversed(regs)])
    ax.set_xlim(0.7, 1.6)
    ax.set_ylim(-0.6, len(regs) - 0.2)
    ax.set_xlabel("tiempo de M2 / tiempo de M0 con la misma política (menos = más rápido)")
    grid_y(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    hs = [
        Line2D([0], [0], marker=MARK[v], color=COLOR[v], linestyle="", markersize=6, label=v)
        for v in ALT[:1] + ALT[2:]
    ]
    hs.append(
        Line2D(
            [0],
            [0],
            marker=MARK["PEFT bf16"],
            markerfacecolor="white",
            markeredgecolor=COLOR["PEFT bf16"],
            linestyle="",
            markersize=6,
            label="PEFT bf16 (proyección, hipótesis)",
        )
    )
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.42, -0.22), ncol=2, fontsize=7.3)
    save(fig, "fig-relacion.png")


# ---------------------------------------------------------------- 7. step chart
def fig_escalon() -> None:
    sp = rows(DATA / "phase2_speed.csv")

    def get(v, pol, B=32):
        return float(
            next(x for x in sp if int(x["B"]) == B and x["variant"] == v and x["policy"] == pol)[
                "s_per_sample_mean"
            ]
        )

    steps = [
        ("M2 PEFT fp32\n(hoy), keep", get("PEFT fp32 (hoy)", "keep"), COLOR["PEFT fp32 (hoy)"]),
        ("+ pesos\nfusionados", get("pesos fusionados", "keep"), COLOR["pesos fusionados"]),
        ("+ compactación", get("pesos fusionados", "compactación"), COLOR["pesos fusionados"]),
    ]
    m0 = [
        ("M0, keep\n(hoy)", get(M0, "keep"), COLOR[M0]),
        ("M0 +\ncompactación", get(M0, "compactación"), COLOR[M0]),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    xs = [0, 1, 2, 3.4, 4.4]
    vals = [steps[0][1], steps[1][1], steps[2][1], m0[0][1], m0[1][1]]
    cols = [steps[0][2], steps[1][2], steps[2][2], m0[0][2], m0[1][2]]
    labs = [s[0] for s in steps] + [m[0] for m in m0]
    for x, v, c in zip(xs, vals, cols, strict=True):
        ax.bar(x, v, 0.7, color=c)
        ax.text(x, v + 0.06, es(v, 2), ha="center", va="bottom", fontsize=8, color=INK)
    for a, b in [(0, 1), (1, 2)]:
        ax.plot(
            [xs[a] + 0.35, xs[b] - 0.35],
            [vals[a], vals[a]],
            color="#555555",
            linewidth=0.8,
            linestyle=":",
        )
        ax.text(
            (xs[a] + xs[b]) / 2,
            vals[a] + 0.12,
            f"{es(vals[b] - vals[a], 2)} s",
            ha="center",
            fontsize=7.4,
            color=INK,
        )
    ax.axhline(vals[3], color=COLOR[M0], linewidth=0.8, linestyle="--")
    ax.set_xticks(xs, labs, fontsize=7.4)
    ax.set_ylabel("s por muestra, B = 32 (media de 2 pasadas)")
    ax.set_ylim(0, 3.1)
    grid_y(ax)
    save(fig, "fig-escalon.png")


# ---------------------------------------------------------------- 8. decomposition
def fig_descomposicion() -> None:
    d = rows(DATA / "phase2_decomposition.csv")
    cases = [
        ("PEFT fp32 (hoy)", "keep"),
        ("PEFT fp32 (hoy)", "drop"),
        ("PEFT fp32 (hoy)", "compactación"),
        ("fusionado en el lugar", "keep"),
        ("fusionado en el lugar", "compactación"),
        ("pesos fusionados", "keep"),
        ("pesos fusionados", "compactación"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for i, (v, pol) in enumerate(cases):
        y = len(cases) - 1 - i
        r = next(x for x in d if int(x["B"]) == 32 and x["variant"] == v and x["policy"] == pol)
        tot, fw, spf = (
            float(r["ratio_total_same"]),
            float(r["ratio_forwards_same"]),
            float(r["ratio_spf_same"]),
        )
        ax.scatter(
            fw, y + 0.16, s=26, marker="o", facecolor="#8fa3b8", edgecolor="#5d7a94", zorder=3
        )
        ax.scatter(spf, y - 0.16, s=30, marker="s", color=COLOR[v], zorder=3)
        ax.scatter(tot, y, s=44, marker="D", color="#111111", zorder=4)
        ax.text(max(tot, fw, spf) + 0.03, y, es(tot, 2), va="center", fontsize=7.2, color=INK)
    ax.axvline(1.0, color="#333333", linewidth=1.0)
    ax.set_yticks(range(len(cases)), [f"{v}, {p}" for v, p in reversed(cases)], fontsize=7.8)
    ax.set_xlim(0.7, 1.7)
    ax.set_ylim(-0.6, len(cases) - 0.4)
    ax.set_xlabel("razón con M0 de la misma política, B = 32")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    hs = [
        Line2D(
            [0], [0], marker="D", color="#111111", linestyle="", markersize=6, label="tiempo total"
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="#8fa3b8",
            markeredgecolor="#5d7a94",
            linestyle="",
            markersize=5,
            label="forwards del batch",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="#999999",
            linestyle="",
            markersize=6,
            label="segundos por forward (color de la alternativa)",
        ),
    ]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=7.2)
    ax.set_title(
        "El número junto al rombo es el tiempo total",
        fontsize=7.6,
        loc="left",
        color=MUTED,
        fontweight="normal",
    )
    save(fig, "fig-descomposicion.png")


# ---------------------------------------------------------------- 9. quality control
def fig_calidad() -> None:
    q = rows(ROOT / "results/ft-es/speed/phase2-b32/quality.csv")
    pick = [
        ("M0 peft-fp32 all/keep", M0, "M0, keep"),
        ("M2 peft-fp32 all/keep", "PEFT fp32 (hoy)", "M2 PEFT fp32, keep"),
        ("M2 fused-bf16 all/keep", "fusionado en el lugar", "M2 fusionado, keep"),
        ("M2 merged-bf16 all/keep", "pesos fusionados", "M2 pesos fusionados, keep"),
    ]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 2.8), gridspec_kw={"width_ratios": [1, 1]})
    for i, (lab_cfg, v, _lab) in enumerate(pick):
        y = len(pick) - 1 - i
        for ax, metric in ((a1, "accuracy"), (a2, "tpf_all_items")):
            r = next(
                x for x in q if x["pass"] == "1" and x["label"] == lab_cfg and x["metric"] == metric
            )
            val, lo, hi = float(r["value"]), float(r["ci_lo"]), float(r["ci_hi"])
            ax.plot([lo, hi], [y, y], color=COLOR[v], linewidth=1.6)
            ax.scatter(val, y, s=34, marker=MARK[v], color=COLOR[v], zorder=3)
            ax.text(
                hi + (0.01 if metric == "accuracy" else 0.05),
                y,
                es(val, 3 if metric == "accuracy" else 2),
                va="center",
                fontsize=7.2,
                color=INK,
            )
    for ax in (a1, a2):
        ax.set_yticks(range(len(pick)), [p[2] for p in reversed(pick)], fontsize=7.6)
        ax.set_ylim(-0.6, len(pick) - 0.4)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.yaxis.grid(False)
    a1.set_title("A. aciertos (IC 95 %, n = 200)")
    a2.set_title("B. tokens de contenido por forward")
    a1.set_xlim(0.70, 0.95)
    a2.set_xlim(2.0, 3.6)
    a2.set_yticklabels([])
    save(fig, "fig-calidad.png")


# ---------------------------------------------------------------- 10. projection vs measured
def fig_proyeccion() -> None:
    d = rows(DATA / "projection_vs_measured.csv")
    variants = ["PEFT fp32 (hoy)", "fusionado en el lugar", "pesos fusionados"]
    pols = ["keep", "drop", "compactación"]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    k = 0
    ylabels = []
    for v in variants:
        for pol in pols:
            rr = [x for x in d if x["variant"] == v and x["policy"] == pol]
            y = -k
            k += 1
            ylabels.append((y, f"{v}, {pol}"))
            if not rr:
                ax.text(1.42, y, "no medido", va="center", fontsize=7, color=MUTED)
                continue
            p, m = float(rr[0]["projected_ratio"]), float(rr[0]["measured_ratio"])
            ax.plot([p, m], [y, y], color="#bbbbbb", linewidth=1.2, zorder=1)
            ax.scatter(
                p,
                y,
                s=30,
                marker=MARK[v],
                facecolor="white",
                edgecolor=COLOR[v],
                linewidth=1.4,
                zorder=3,
            )
            ax.scatter(m, y, s=32, marker=MARK[v], color=COLOR[v], zorder=3)
    ax.axvline(1.0, color="#333333", linewidth=1.0)
    ax.set_yticks([y for y, _ in ylabels], [lab for _, lab in ylabels], fontsize=7.6)
    ax.set_xlim(0.8, 1.45)
    ax.set_xlabel("razón con M0 de la misma política, B = 32")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    hs = [
        Line2D(
            [0],
            [0],
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#333333",
            linestyle="",
            markersize=6,
            label="proyección de la fase 1 (hipótesis)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="#333333",
            linestyle="",
            markersize=6,
            label="medido en la fase 2",
        ),
    ]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=7.3)
    save(fig, "fig-proyeccion.png")


def main() -> None:
    fig_cp1_costo()
    fig_filas()
    fig_forward_b()
    fig_perfil()
    fig_extremo()
    fig_relacion()
    fig_escalon()
    fig_descomposicion()
    fig_calidad()
    fig_proyeccion()


if __name__ == "__main__":
    main()
