# ruff: noqa: E501
"""Extra figures of the Nemotron checkpoint 1 report (the design's A1-A3 come from
scripts/nemotron_report.py). Run from the repository root, after flores_rescore.py and the
nemotron_report.py run of README.md:

    uv run --with matplotlib python reports/experiment_2_nemotron/checkpoint_1/figures.py

Writes reports/experiment_2_nemotron/checkpoint_1/figures/:
- fig-puntajes.png: MGSM (T1) and FLORES+ on the extracted translation, both benchmarks side by side;
- fig-flores-preambulo.png: FLORES+ corpus chrF++ per cell, official cut vs extracted translation
  (exploratory), with the share of outputs that open with a label (data/flores_rescore.csv);
- fig-costo-tokens.png: T5, tokens of each MGSM question relative to English, per tokenizer;
- fig-cortes.png: T4, outputs cut at the token cap, per model and decoder (report-refs/T4).
Palettes checked with the dataviz validator (es/en #b5452f/#1f5a96; tokenizers #2a78d6/#eb6834).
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
DATA = HERE / "data"
REPORT = HERE / "report-refs"
OUT = HERE / "figures"
LANG = {
    "es": ("#b5452f", "español (en→es en FLORES+)"),
    "en": ("#1f5a96", "inglés (es→en en FLORES+)"),
}
INK, MUTED, GRID = "#222222", "#555555", "#e4e4e4"
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _grid(ax) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _label_share(r: dict) -> float:
    n = int(r["n"])
    return (
        100
        * (int(r["n_after_label_line"]) + int(r["n_inline_label"]) + int(r["n_no_translation"]))
        / n
    )


def fig_flores() -> Path:
    data = {(r["cell"], r["lang"]): r for r in rows(DATA / "flores_rescore.csv")}
    cells = list(dict.fromkeys(r["cell"] for r in rows(DATA / "flores_rescore.csv")))
    labels = {r["cell"]: r["label"] for r in rows(DATA / "flores_rescore.csv")}
    fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.4), sharex=True)
    w = 0.38
    for ax, lang in zip(axes, ("es", "en"), strict=True):
        color, title = LANG[lang]
        for i, c in enumerate(cells):
            r = data[(c, lang)]
            for off, cut, kw in (
                (
                    -w / 2,
                    "official",
                    {"facecolor": "white", "edgecolor": color, "hatch": "////", "linewidth": 0.9},
                ),
                (w / 2, "extracted", {"color": color}),
            ):
                v = float(r[f"chrf_{cut}"])
                lo, hi = float(r[f"chrf_{cut}_lo"]), float(r[f"chrf_{cut}_hi"])
                ax.bar(i + off, v, w * 0.92, **kw)
                ax.errorbar(
                    i + off, v, yerr=[[v - lo], [hi - v]], color=INK, linewidth=0.8, capsize=2
                )
            share = _label_share(r)
            top = max(float(r["chrf_official_hi"]), float(r["chrf_extracted_hi"]))
            ax.text(
                i, top + 2.5, f"{share:.0f} %", ha="center", va="bottom", fontsize=7.4, color=MUTED
            )
        ax.axvline(4.5, color="#999999", linewidth=0.7, linestyle=":")
        ax.set_ylabel("chrF++ de corpus")
        ax.set_ylim(0, 75)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        _grid(ax)
        ax.bar(
            0,
            0,
            0,
            facecolor="white",
            edgecolor=INK,
            hatch="////",
            label="corte oficial (primera línea)",
        )
        ax.bar(0, 0, 0, color=MUTED, label="traducción extraída (exploratorio)")
    axes[0].legend(loc="upper right", fontsize=7.6, frameon=False, ncol=2)
    axes[1].set_xticks(range(len(cells)))
    axes[1].set_xticklabels([labels[c].replace(" ", "\n", 1) for c in cells], fontsize=7.6)
    axes[0].text(
        0.01,
        0.98,
        "% sobre las barras: salidas que abren con una etiqueta",
        transform=axes[0].transAxes,
        fontsize=7.4,
        color=MUTED,
        va="top",
    )
    fig.tight_layout()
    p = OUT / "fig-flores-preambulo.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


TIERS = [
    ("en", "ref."),
    ("de", "nivel 2"),
    ("es", "nivel 2"),
    ("fr", "nivel 2"),
    ("ja", "nivel 2"),
    ("zh", "nivel 2"),
    ("ru", "nivel 1"),
    ("th", "nivel 1"),
    ("bn", "nivel 0"),
    ("sw", "nivel 0"),
    ("te", "nivel 0"),
]
TOK = [
    ("nemotron", "#2a78d6", "tokenizer de Nemotron-Labs-Diffusion-3B"),
    ("qwen2.5", "#eb6834", "tokenizer de Qwen2.5 (Fast-dLLM v2, Qwen2.5-7B)"),
]


def fig_token_cost() -> Path:
    tc = rows(ROOT / "results/nemotron/checkpoint-1/tables/token_cost/token_cost.csv")
    by = {(r["tokenizer_id"], r["lang"]): r for r in tc}
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    w = 0.38
    for j, (tok, color, label) in enumerate(TOK):
        xs, vs, errs = [], [], [[], []]
        for i, (lang, _) in enumerate(TIERS):
            r = by[(tok, lang)]
            v = float(r["mean_ratio"])
            xs.append(i + (j - 0.5) * w)
            vs.append(v)
            errs[0].append(v - float(r["ci_lo"]))
            errs[1].append(float(r["ci_hi"]) - v)
        ax.bar(xs, vs, w * 0.92, color=color, label=label)
        ax.errorbar(xs, vs, yerr=errs, fmt="none", ecolor=INK, linewidth=0.7, capsize=1.5)
        for x, v, hi in zip(xs, vs, errs[1], strict=True):
            if v > 1.9:
                ax.text(
                    x,
                    v + hi + 0.07,
                    f"{v:.1f}".replace(".", ","),
                    ha="center",
                    fontsize=7,
                    color=MUTED,
                )
    ax.axhline(1.0, color="#777777", linewidth=0.7, linestyle="--")
    ax.set_xticks(range(len(TIERS)))
    ax.set_xticklabels([f"{lang}\n{tier}" for lang, tier in TIERS], fontsize=7.6)
    ax.set_ylabel("tokens / tokens en inglés")
    _grid(ax)
    ax.legend(loc="upper left", fontsize=7.6, frameon=False)
    fig.tight_layout()
    p = OUT / "fig-costo-tokens.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


ORDER = [
    ("Nemotron-3B", "AR"),
    ("Nemotron-3B", "L2R"),
    ("Nemotron-3B", "PARD t=0.9"),
    ("Nemotron-3B", "k=2"),
    ("Nemotron-3B", "k=4"),
]


def fig_cuts() -> Path:
    t4 = rows(REPORT / "T4_length_cuts.csv")
    keys = list(dict.fromkeys((r["model"], r["decoder"]) for r in t4))
    nemo = [k for k in ORDER if k in keys]
    refs = [k for k in keys if k[0] != "Nemotron-3B"]
    cols = nemo + refs
    by = {(r["benchmark"], r["model"], r["decoder"], r["lang"]): r for r in t4}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0), sharey=True)
    w = 0.38
    for ax, (bench, title) in zip(
        axes,
        (("mgsm", "MGSM (tope 512 tokens)"), ("flores", "FLORES+ (tope 128 tokens)")),
        strict=True,
    ):
        present = [k for k in cols if (bench, *k, "es") in by]
        for j, lang in enumerate(("es", "en")):
            color, _ = LANG[lang]
            xs, vs, errs = [], [], [[], []]
            for i, k in enumerate(present):
                r = by[(bench, *k, lang)]
                v = float(r["value"])
                xs.append(i + (j - 0.5) * w)
                vs.append(v)
                errs[0].append(v - float(r["ci_lo"]))
                errs[1].append(float(r["ci_hi"]) - v)
            ax.bar(xs, vs, w * 0.92, color=color, label="español" if lang == "es" else "inglés")
            ax.errorbar(xs, vs, yerr=errs, fmt="none", ecolor=INK, linewidth=0.7, capsize=1.5)
        groups: dict[str, list[int]] = {}
        for i, (m, _) in enumerate(present):
            groups.setdefault(m, []).append(i)
        for gi, idx in enumerate(groups.values()):
            if gi:
                ax.axvline(idx[0] - 0.5, color="#999999", linewidth=0.7, linestyle=":")
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(
            [d.replace("PARD t=0.9", "PARD") for _, d in present], fontsize=6.8, rotation=90
        )
        names = {
            "Nemotron-3B": "Nemotron 3B",
            "Fast-dLLM v2": "Fast-dLLM v2 7B",
            "Qwen": "Qwen2.5-7B",
        }
        for m, idx in groups.items():
            ax.text(
                (idx[0] + idx[-1]) / 2,
                -0.30,
                names.get(m, m),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7.2,
                color=INK,
            )
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        _grid(ax)
    axes[0].set_ylabel("% de salidas cortadas")
    axes[0].legend(loc="upper left", fontsize=7.6, frameon=False)
    fig.tight_layout()
    p = OUT / "fig-cortes.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


FLORES_CELL = {
    ("Nemotron-3B", "AR"): "nemo-ar",
    ("Nemotron-3B", "L2R"): "nemo-l2r",
    ("Nemotron-3B", "PARD t=0.9"): "nemo-pard",
    ("Nemotron-3B", "k=2"): "nemo-k2",
    ("Nemotron-3B", "k=4"): "nemo-k4",
    ("Fast-dLLM v2", "L2R"): "fd-l2r",
    ("Fast-dLLM v2", "PARD t=0.9"): "fd-pard",
    ("Fast-dLLM v2", "k=2"): "fd-k2",
    ("Fast-dLLM v2", "k=4"): "fd-k4",
    ("Qwen", "AR"): "qwen-ar",
}


def fig_scores() -> Path:
    """Both benchmarks side by side: MGSM (final answer, T1 with references) and FLORES+ on the
    extracted translation (official cut as hollow markers)."""
    t1 = {
        (r["model"], r["decoder"], r["lang"]): r
        for r in rows(REPORT / "T1_scores.csv")
        if r["benchmark"] == "mgsm"
    }
    fl = {(r["cell"], r["lang"]): r for r in rows(DATA / "flores_rescore.csv")}
    cols = list(FLORES_CELL)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.1), sharex=True)
    names = {"Nemotron-3B": "Nemotron 3B", "Fast-dLLM v2": "Fast-dLLM v2 7B", "Qwen": "Qwen2.5-7B"}
    for ax, bench in zip(axes, ("mgsm", "flores"), strict=True):
        for j, lang in enumerate(("es", "en")):
            color, _ = LANG[lang]
            for i, k in enumerate(cols):
                x = i + (j - 0.5) * 0.3
                if bench == "mgsm":
                    r = t1[(*k, lang)]
                    v, lo, hi = float(r["value"]), float(r["ci_lo"]), float(r["ci_hi"])
                else:
                    r = fl[(FLORES_CELL[k], lang)]
                    v = float(r["chrf_extracted"])
                    lo, hi = float(r["chrf_extracted_lo"]), float(r["chrf_extracted_hi"])
                    ax.plot(
                        x, float(r["chrf_official"]), "o", mfc="white", mec=color, ms=5, mew=0.9
                    )
                ax.errorbar(
                    x, v, yerr=[[v - lo], [hi - v]], fmt="o", color=color, ms=5, lw=0.9, capsize=1.5
                )
        for b in (4.5, 8.5):
            ax.axvline(b, color="#999999", linewidth=0.7, linestyle=":")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(
            [d.replace("PARD t=0.9", "PARD") for _, d in cols], fontsize=6.8, rotation=90
        )
        for m, (a, b) in (("Nemotron-3B", (0, 4)), ("Fast-dLLM v2", (5, 8)), ("Qwen", (9, 9))):
            ax.text(
                (a + b) / 2,
                -0.26,
                names[m],
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7.0,
                color=INK,
            )
        _grid(ax)
    axes[0].set_title(
        "MGSM: exact match, respuesta final (pp)", loc="left", fontsize=9.2, color=INK
    )
    axes[1].set_title(
        "FLORES+: chrF++ de corpus, traducción extraída", loc="left", fontsize=9.2, color=INK
    )
    axes[0].plot([], [], "o", color=LANG["es"][0], label="español")
    axes[0].plot([], [], "o", color=LANG["en"][0], label="inglés")
    axes[1].plot([], [], "o", mfc="white", mec=MUTED, label="corte oficial (primera línea)")
    axes[1].set_ylim(0, 62)
    axes[0].legend(loc="lower left", fontsize=7.4, frameon=False)
    axes[1].legend(loc="lower right", fontsize=7.4, frameon=False)
    fig.tight_layout()
    p = OUT / "fig-puntajes.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig_scores, fig_flores, fig_token_cost, fig_cuts):
        print(f"wrote {f().relative_to(ROOT)}")


if __name__ == "__main__":
    main()
