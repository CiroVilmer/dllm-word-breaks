# ruff: noqa: E501
"""Figures of the paper gap runs report (H3 tau sweep, H4 five languages). Run from the repository
root:

    uv run --with matplotlib python reports/paper_gaps/figures.py

Reads only the CSV files of the analysis tools (results/...) and writes reports/paper_gaps/figures/*.png:
- fig-tau-frontera.png: MGSM-es accuracy (final_answer) against tokens per forward for M0, M1 and M2 at
  PARD tau 0.95 / 0.9 / 0.8 / 0.7 (and 0.6 / 0.55 for M0), 95 % CI bars on both axes, the common range
  shaded (H3, descriptive);
- fig-h4-cl.png: C_L = Delta_L - Delta_en with its 95 % CI per language and model; lines at 0 and at the
  margin 1 (H4, preregistration section 3.3);
- fig-h4-delta-share.png: Delta_L (95 % CI) against the multi-token share of the k = 1 outputs, one panel
  per model (H4, section 3.4, descriptive);
- fig-h4-mezcla.png: word-mix decomposition, composition and within-group parts with CIs, under both
  references (H4, section 3.4, descriptive).
Colors: the ft-es checkpoints use M0 #257de0, M1 #f47230, M2 #00b894 (the checkpoint 1 and 2 reports).
For the two dLLMs of H4 the Nemotron color is the M0 blue (M0 is the same base model), Fast-dLLM v2 is
#d6336c. Each point also has a marker shape and a label. Not reviewed by a human.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "figures"
TAU_DIR = ROOT / "results/ft-es/checkpoint-3/tables/report-20261210T001403Z"
H4 = ROOT / "results/paper-gaps/h4"
NEMO, V2 = "nemotron-labs-diffusion-3b", "fast-dllm-v2-7b"
COLOR_FT = {"M0": "#257de0", "M1": "#f47230", "M2": "#00b894"}
MARK_FT = {"M0": "o", "M1": "s", "M2": "^"}
# offsets (points) of the tau labels that would otherwise overlap a neighbouring point
LABEL_OFF = {("M0", "0.8"): (-6, 7), ("M1", "0.7"): (-20, -10), ("M2", "0.8"): (6, 4)}
COLOR_H4 = {NEMO: "#257de0", V2: "#d6336c"}
MARK_H4 = {NEMO: "o", V2: "s"}
NAME_H4 = {NEMO: "Nemotron 3B", V2: "Fast-dLLM v2 7B"}
LANGS = ("es", "de", "fr", "ru")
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


def es_num(x: float, d: int = 1) -> str:
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "−")


def grid(ax, axis="y") -> None:
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {(OUT / name).relative_to(ROOT)}")


# ------------------------------------------------------------------ H3: tau sweep, accuracy vs tokens/forward
def fig_tau() -> None:
    pts = rows(TAU_DIR / "mgsm-es_e2_points.csv")
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    per = {m: [r for r in pts if r["model"] == m] for m in ("M0", "M1", "M2")}
    common_lo = max(min(float(r["tpf"]) for r in per[m]) for m in per)
    common_hi = min(max(float(r["tpf"]) for r in per[m]) for m in per)
    ax.axvspan(common_lo, common_hi, color="#eef3fb", zorder=0)
    ax.text(
        (common_lo + common_hi) / 2,
        0.7225,
        "rango común a los tres modelos",
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=MUTED,
    )
    for m in ("M0", "M1", "M2"):
        seq = sorted(per[m], key=lambda r: -float(r["tau"]))
        xs = [float(r["tpf"]) for r in seq]
        ys = [float(r["accuracy"]) for r in seq]
        ax.plot(xs, ys, color=COLOR_FT[m], lw=1.0, alpha=0.5, zorder=1)
        for r in seq:
            x, y = float(r["tpf"]), float(r["accuracy"])
            ax.errorbar(
                x,
                y,
                xerr=[[x - float(r["tpf_ci_lo"])], [float(r["tpf_ci_hi"]) - x]],
                yerr=[[y - float(r["accuracy_ci_lo"])], [float(r["accuracy_ci_hi"]) - y]],
                fmt=MARK_FT[m],
                ms=7.5,
                color=COLOR_FT[m],
                mec="white",
                mew=0.7,
                elinewidth=1.0,
                capsize=0,
                zorder=3,
                label=m if r is seq[0] else None,
            )
            tau = float(r["tau"])
            label = f"{tau:g}".replace(".", ",")
            ax.annotate(
                label,
                (x, y),
                xytext=LABEL_OFF.get((m, f"{tau:g}"), (5, 5) if m != "M1" else (5, -11)),
                textcoords="offset points",
                fontsize=7.4,
                color=COLOR_FT[m],
                fontweight="bold",
            )
    ax.set_xlabel("tokens por forward (media por ítem)")
    ax.set_ylabel("exactitud, final_answer")
    # limits from the outermost interval endpoints (no clipped CI), with a small padding
    ax.set_xlim(
        min(float(r["tpf_ci_lo"]) for r in pts) - 0.05,
        max(float(r["tpf_ci_hi"]) for r in pts) + 0.05,
    )
    ax.set_ylim(
        min(float(r["accuracy_ci_lo"]) for r in pts) - 0.01,
        max(float(r["accuracy_ci_hi"]) for r in pts) + 0.01,
    )
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: es_num(v, 2)))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: es_num(v, 1)))
    grid(ax, "both")
    ax.legend(loc="lower left", fontsize=8.2, ncol=3)
    ax.set_title("MGSM-es, n = 200 por celda · PARD con umbral τ", loc="left")
    fig.text(
        0.0,
        -0.04,
        "Barras: IC 95 % marginal en ambos ejes (bootstrap sobre los 200 ítems, 10.000 remuestreos, semilla 0).\n"
        "Etiquetas: τ de cada celda. M0 con τ 0,6 y 0,55 es una desviación declarada antes de la corrida.\n"
        "Sin validar: ninguna métrica de esta figura tiene revisión humana.",
        color=MUTED,
        fontsize=7.4,
    )
    fig.tight_layout()
    save(fig, "fig-tau-frontera.png")


# ------------------------------------------------------------------ H4: C_L forest
def fig_cl() -> None:
    data = {}
    for m in (NEMO, V2):
        for r in rows(H4 / m / "contrasts.csv"):
            data[(m, r["lang"])] = r
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    n = len(LANGS)
    offs = {NEMO: 0.14, V2: -0.14}
    for i, lang in enumerate(LANGS):
        y = n - 1 - i
        for m in (NEMO, V2):
            r = data[(m, lang)]
            x = float(r["estimate"])
            lo, hi = float(r["ci95_low"]), float(r["ci95_high"])
            yy = y + offs[m]
            ax.plot([lo, hi], [yy, yy], color=COLOR_H4[m], lw=2.0, solid_capstyle="round", zorder=2)
            ax.plot(x, yy, MARK_H4[m], color=COLOR_H4[m], ms=7.5, mec="white", mew=0.7, zorder=3)
            ax.annotate(
                es_num(x, 2),
                (x, yy),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7.6,
                color=INK,
            )
    ax.axvline(0, color="#777777", lw=0.9)
    ax.axvline(1, color="#777777", lw=0.9, ls="--")
    ax.text(1.2, n - 0.45, "margen 1", fontsize=7.6, color=MUTED, va="bottom")
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{lang}" for lang in reversed(LANGS)], color=INK)
    ax.set_xlabel("C_L = Δ_L − Δ_en, palabras rotas por 100 palabras (k = 4 frente a k = 1)")
    lo_all = min(float(r["ci95_low"]) for r in data.values())
    hi_all = max(float(r["ci95_high"]) for r in data.values())
    ax.set_xlim(min(-0.5, lo_all - 0.5), max(hi_all + 1.5, 1.5))
    ax.set_ylim(-0.6, n - 0.2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    handles = [
        plt.Line2D([], [], marker=MARK_H4[m], color=COLOR_H4[m], lw=2, ms=7, label=NAME_H4[m])
        for m in (NEMO, V2)
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8.2)
    ax.set_title(
        "Exceso de la subida frente a inglés, IC 95 % (paired bootstrap, n = 200)", loc="left"
    )
    fig.text(
        0.0,
        -0.07,
        "Métrica sin validar fuera de es y en. Líneas: 0 y el margen 1 de la preregistración (§3.3).\n"
        "Cada punto lleva su estimación; Holm sobre las cuatro lenguas de cada modelo. Medido, sin revisión humana.",
        color=MUTED,
        fontsize=7.4,
    )
    fig.tight_layout()
    save(fig, "fig-h4-cl.png")


# ------------------------------------------------------------------ H4: Delta_L against multi-token share
def fig_delta_share() -> None:
    # limits over every model and language, from the CI endpoints (no clipped bars)
    all_rises = [
        r
        for m in (NEMO, V2)
        for r in rows(H4 / m / "rises.csv")
        if r["quantity"] == "delta_word_break"
    ]
    min_lo = min(float(r["ci95_low"]) for r in all_rises)
    max_hi = max(float(r["ci95_high"]) for r in all_rises)
    max_share = max(
        float(r["multi_token_share"]) * 100 for m in (NEMO, V2) for r in rows(H4 / m / "cells.csv")
    )
    langs = ("en", "es", "de", "fr", "ru")
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6), sharey=True)
    for ax, m in zip(axes, (NEMO, V2), strict=True):
        cells = {(r["setting"], r["lang"]): r for r in rows(H4 / m / "cells.csv")}
        rises = {(r["lang"], r["quantity"]): r for r in rows(H4 / m / "rises.csv")}
        k1 = "k1-b32" if m == NEMO else "k1-b16"
        for lang in langs:
            share = float(cells[(k1, lang)]["multi_token_share"]) * 100
            r = rises[(lang, "delta_word_break")]
            d = float(r["estimate"])
            lo, hi = float(r["ci95_low"]), float(r["ci95_high"])
            ax.errorbar(
                share,
                d,
                yerr=[[d - lo], [hi - d]],
                fmt=MARK_H4[m],
                ms=7.5,
                color=COLOR_H4[m],
                mfc="white" if lang == "en" else COLOR_H4[m],
                mec=COLOR_H4[m],
                mew=1.2,
                elinewidth=1.1,
                capsize=2,
                zorder=3,
            )
            ax.annotate(
                lang,
                (share, d),
                xytext=(6, 4),
                textcoords="offset points",
                fontsize=8.2,
                color=INK,
                fontweight="bold",
            )
        ax.set_title(NAME_H4[m], loc="left", fontsize=9)
        ax.set_xlabel("parte de palabras multi-token en la salida k = 1 (%)")
        ax.set_xlim(0, max(65.0, 1.1 * max_share))
        ax.set_ylim(min(-1.0, min_lo - 1.0), max_hi + 1.5)
        grid(ax, "both")
    axes[0].set_ylabel("Δ_L: subida de palabras rotas\npor 100 palabras (k = 4 − k = 1)")
    fig.text(
        0.0,
        -0.05,
        "Barras: IC 95 % de Δ_L (bootstrap pareado sobre los 200 problemas). Círculo vacío: en, la referencia.\n"
        "Descriptivo (§3.4): cinco lenguas elegidas, sin p-valor. Métrica de palabras rotas sin validar.",
        color=MUTED,
        fontsize=7.4,
    )
    fig.tight_layout()
    save(fig, "fig-h4-delta-share.png")


# ------------------------------------------------------------------ H4: word-mix decomposition
def fig_mezcla() -> None:
    # not sharey: each panel gets its own row labels and its own share (sharey would reuse one set of labels)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 5.9))
    for ax, m in zip(axes, (NEMO, V2), strict=True):
        parts = rows(H4 / m / "word_mix_parts.csv")
        by = {}
        for r in parts:
            by[(r["lang"], r["reference"], r["part"])] = r
        ylabels = []
        y = 0
        for lang in LANGS:
            for ref_key, ref_label in (
                ("ref rates (en)", "tasas de en"),
                ("lang rates", f"tasas de {lang}"),
            ):
                comp = by[(lang, ref_key, "composition")]
                within = by[(lang, ref_key, "within")]
                share = by.get((lang, ref_key, "share (composition / C_L)"))
                share_txt = "—" if share is None else es_num(float(share["estimate"]), 2)
                for part, r, mk, col in (
                    ("composition", comp, "s", "#7a7a7a"),
                    ("within", within, "o", COLOR_H4[m]),
                ):
                    v = float(r["estimate"])
                    lo, hi = float(r["ci95_low"]), float(r["ci95_high"])
                    yy = -y + (0.2 if part == "composition" else -0.2)
                    ax.plot([lo, hi], [yy, yy], color=col, lw=1.8, solid_capstyle="round", zorder=2)
                    ax.plot(v, yy, mk, color=col, ms=6.5, mec="white", mew=0.6, zorder=3)
                    ax.annotate(
                        es_num(v, 2),
                        (v, yy),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        fontsize=6.4,
                        color=INK,
                    )
                ylabels.append(
                    (
                        -y,
                        f"{lang} · {ref_label}\nparte {share_txt}",
                    )
                )
                y += 1
            y += 0.45
        ax.set_yticks([p for p, _ in ylabels])
        ax.set_yticklabels([t for _, t in ylabels], fontsize=7.0, color=INK, linespacing=1.1)
        ax.axvline(0, color="#777777", lw=0.9)
        ax.set_title(NAME_H4[m], loc="left", fontsize=9)
        ax.set_xlabel("partes con signo (palabras rotas por 100)")
        mix = [r for r in parts if r["part"] != "share (composition / C_L)"]
        ax.set_xlim(
            min(0.0, min(float(r["ci95_low"]) for r in mix)) - 0.5,
            max(float(r["ci95_high"]) for r in mix) + 1.5,
        )
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
    handles = [
        plt.Line2D(
            [],
            [],
            marker="s",
            color="#7a7a7a",
            lw=1.8,
            ms=6,
            label="composición (más palabras multi-token)",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            color="#444444",
            lw=1.8,
            ms=6,
            label="dentro de grupo (a igual número de tokens)",
        ),
    ]
    axes[1].legend(handles=handles, loc="center right", fontsize=7.2)
    fig.text(
        0.0,
        -0.05,
        "IC 95 % pareado sobre los problemas. «parte» = composición / C_L. La participación depende fuertemente de la\n"
        "referencia (tasas del inglés frente a tasas de la lengua): no hay referencia preferida en la preregistración. Descriptivo, sin revisión humana.",
        color=MUTED,
        fontsize=7.2,
    )
    fig.tight_layout()
    save(fig, "fig-h4-mezcla.png")


# ------------------------------------------------------------------ raw results: word breaks against tokens/forward
RAW = ROOT / "reports/paper_gaps/data/raw_results.csv"
LANG_ORDER = ("es", "en", "de", "fr", "ru")
LANG_COLOR = {"es": "#d1495b", "en": "#2e86ab", "de": "#edae49", "fr": "#00a676", "ru": "#7b2cbf"}
# decoder family: marker shape; lines join only points of the same family (solid for top-k, dashed for
# the left-to-right prefix family and the M0 tau sweep); AR and threshold are standalone markers
FAMILY_MARK = {"topk": "o", "prefix": "s", "sweep": "s", "ar": "^", "thr": "D"}
FAMILY_NAME = {
    "topk": "top-k, co-reveal por confianza (línea continua)",
    "prefix": "prefijo izquierda-derecha: L2R, PARD (línea discontinua)",
    "sweep": "barrido τ de M0, prefijo (línea discontinua, marcador hueco)",
    "ar": "AR (sin línea)",
    "thr": "umbral τ 0,9, confianza, no prefijo (sin línea)",
}
SHORT = {
    "top-k k = 1 (k1-b32)": "k1",
    "top-k k = 2 (k2-b32)": "k2",
    "top-k k = 4 (k4-b32)": "k4",
    "top-k k = 1 (k1-b16)": "k1",
    "top-k k = 2 (k2-b16)": "k2",
    "top-k k = 4 (k4-b16)": "k4",
    "top-k k = 8 (k8-b16)": "k8",
    "L2R τ 1.0 (ptau1.0-b32)": "L2R",
    "PARD τ 0.9 (ptau0.9-b32)": "PARD",
    "L2R τ 1.0 (ptau1.0-b16)": "L2R",
    "PARD τ 0.9 (ptau0.9-b16)": "PARD",
    "AR (ar-b32)": "AR",
    "Qwen2.5-7B-Instruct AR (ar-gen-b16)": "Qwen AR",
    "threshold τ 0.9 (tau0.9-b16)": "umbral",
    "M0 PARD τ 0.95": "0,95",
    "M0 PARD τ 0.9": "0,9",
    "M0 PARD τ 0.8": "0,8",
    "M0 PARD τ 0.7": "0,7",
    "M0 PARD τ 0.6": "0,6",
    "M0 PARD τ 0.55": "0,55",
}
# label offset (points) per language, so the labels of the k1 / AR / L2R cluster near one token per forward
# do not sit on each other
LABEL_DY = {"es": 9, "en": -11, "de": 17, "fr": -3, "ru": 13}


def family_of(row: str) -> str:
    if row.startswith("top-k"):
        return "topk"
    if row.startswith(("L2R", "PARD")):
        return "prefix"
    if row.startswith("M0"):
        return "sweep"
    if row.startswith(("AR", "Qwen")):
        return "ar"
    if row.startswith("threshold"):
        return "thr"
    raise ValueError(row)


def fig_raw() -> None:
    data = [r for r in rows(RAW) if r["block"] in ("nemotron", "m0sweep", "fast", "reference")]
    panels = (
        ("Nemotron 3B", ("nemotron", "m0sweep")),
        ("Fast-dLLM v2 7B", ("fast", "reference")),
    )
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 8.6), sharey=True)
    for ax, (title, blocks) in zip(axes, panels, strict=True):
        for lang in LANG_ORDER:
            for fam in ("topk", "prefix", "sweep", "ar", "thr"):
                group = sorted(
                    (
                        r
                        for r in data
                        if r["block"] in blocks and r["lang"] == lang and family_of(r["row"]) == fam
                    ),
                    key=lambda r: float(r["tpf_mean"]),
                )
                if not group:
                    continue
                x = [float(r["tpf_mean"]) for r in group]
                y = [float(r["wb_per_100"]) for r in group]
                lo = [float(r["wb_ci_low"]) for r in group]
                hi = [float(r["wb_ci_high"]) for r in group]
                line = {"topk": "-", "prefix": "--", "sweep": "--"}.get(fam, "none")
                mfc = "white" if fam == "sweep" else LANG_COLOR[lang]
                ax.errorbar(
                    x,
                    y,
                    yerr=[
                        [v - a for v, a in zip(y, lo, strict=True)],
                        [b - v for v, b in zip(y, hi, strict=True)],
                    ],
                    fmt=FAMILY_MARK[fam],
                    ls=line,
                    lw=1.1,
                    ms=5.2,
                    color=LANG_COLOR[lang],
                    mfc=mfc,
                    mec=LANG_COLOR[lang],
                    mew=1.0,
                    elinewidth=0.8,
                    capsize=0,
                    zorder=3,
                )
                for r in group:
                    ax.annotate(
                        SHORT[r["row"]],
                        (float(r["tpf_mean"]), float(r["wb_per_100"])),
                        xytext=((-6) if float(r["tpf_mean"]) < 1.2 else 5, LABEL_DY[lang]),
                        ha="right" if float(r["tpf_mean"]) < 1.2 else "left",
                        textcoords="offset points",
                        fontsize=6.9,
                        color=LANG_COLOR[lang],
                    )
        ax.set_yscale("symlog", linthresh=0.1, linscale=0.6)
        ax.set_ylim(-0.02, max(30.0, 1.3 * max(float(r["wb_ci_high"]) for r in data)))
        ax.set_yticks([0, 0.1, 1, 10])
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: es_num(v, 1 if v else 0))
        )
        ax.set_title(title, loc="left", fontsize=9)
        ax.set_xlabel("tokens por forward realizados (media por ítem)")
        ax.set_ylabel("palabras rotas por 100 palabras (escala simétrica log)", fontsize=8)
        grid(ax, "both")
    for ax, (_title, blocks) in zip(axes, panels, strict=True):
        xs = [float(r["tpf_mean"]) for r in data if r["block"] in blocks]
        ax.set_xlim(min(xs) - 0.5, max(xs) + 0.4)
    fam_handles = [
        plt.Line2D(
            [],
            [],
            marker=FAMILY_MARK[f],
            color="#444444",
            ls={"topk": "-", "prefix": "--", "sweep": "--"}.get(f, "none"),
            mfc="white" if f == "sweep" else "#444444",
            lw=1.1,
            ms=5,
            label=FAMILY_NAME[f],
        )
        for f in ("topk", "prefix", "sweep", "ar", "thr")
    ]
    lang_handles = [
        plt.Line2D([], [], marker="o", color=LANG_COLOR[lg], lw=1.1, ms=5, label=lg)
        for lg in LANG_ORDER
    ]
    leg1 = fig.legend(
        handles=fam_handles, loc="upper center", ncol=1, fontsize=7.4, bbox_to_anchor=(0.5, -0.005)
    )
    fig.legend(
        handles=lang_handles,
        loc="upper center",
        ncol=5,
        fontsize=7.8,
        bbox_to_anchor=(0.5, -0.135),
    )
    fig.add_artist(leg1)
    fig.text(
        0.0,
        -0.245,
        "Barras: IC 95 % de cada celda (bootstrap sobre ítems, 10.000 remuestreos, semilla 0; gap_h4.cell_rate).\n"
        "Tokens por forward por debajo de 1 en k = 1: tpf_content cuenta cada forward hasta el último token de contenido,\n"
        "incluidos los forwards de prefill y de commit por bloque, así que un decodificador de un token por paso puede quedar\n"
        "por debajo de 1. Filas de corridas distintas: la composición de lote difiere entre filas. Métrica sin validar.",
        color=MUTED,
        fontsize=6.9,
    )
    save(fig, "fig-crudos-rotas-paralelismo.png")


def main() -> None:
    fig_tau()
    fig_cl()
    fig_delta_share()
    fig_mezcla()
    fig_raw()


if __name__ == "__main__":
    main()
