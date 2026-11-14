# ruff: noqa: E501
"""Figures made for the compendium (CPU only, no model). Run from the repository root, in the project
environment, with matplotlib as an ephemeral dependency:

    uv run --with matplotlib python reports/experiment_1/figures.py [--cp1-root DIR] [--cp2-root DIR]

Inputs (gitignored): checkpoint 2 arms in <cp2-root>/results/cp2-arms-{mgsm,ifeval}/ and checkpoint 1 in
<cp1-root>/results/cp1-main-{mgsm,flores,ifeval}/ (items.csv and metrics/broken_words@2/*.jsonl).

1. Word breaks vs score (wb-vs-score-cp{1,2}.png): per cell (benchmark, setting, language), word breaks per
   100 words = 100 x sum(non_word + splice) / sum(words) with the IFEval response-language exclusion
   (table37.exclude_response_language, word_break_count), Zipf tau 1.5; the task score on all items
   (table37.quality_scores). CI95: percentile bootstrap over the cell's items, 10,000 resamples, seed 0.
2. Breakage by co-revealed pieces (breaks-by-bin-cp{1,2}.png), the replacement of plot 34: per setting or
   arm and language, multi-token words (per-word rows, tau 1.5, skipped words out, IFEval exclusion) split
   by the largest number of the word's pieces revealed in one forward (1, 2, 3+); each bin contributes
   100 x (word breaks in the bin) / (all multi-token words of the cell), so the stacked bar adds up to the
   cell's breaks per 100 multi-token words and each segment is weighted by its bin's size.

Writes figures/*.png and figures/data/*.csv (the plotted numbers, which check_numbers.py compares with the
committed aggregates). Not reviewed by a human.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

from dllm_planners.analysis import table37 as T  # noqa: E402
from dllm_planners.analysis.items import read_items_csv  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = (
    ROOT.parents[2] if ROOT.parent.name == "worktrees" else ROOT
)  # the checkout that holds the gitignored rows
OUT = HERE / "figures"
N_BOOT = 10_000
LINTHRESH = 0.05  # symlog x axis: linear on [0, 0.05], logarithmic above
ES, EN = "#c2410c", "#1d4ed8"
COLOR = {"es": ES, "en": EN}
SHADES = {"es": ("#fdd9c4", "#f08a4b", "#9a3412"), "en": ("#d6e2fb", "#6b93ea", "#1e3a8a")}
BN = {"mgsm": "MGSM", "flores": "FLORES+", "ifeval": "IFEval"}
PCT = {"mgsm": True, "flores": False, "ifeval": True}
YLAB = {
    "mgsm": "exact match (%)",
    "flores": "chrF++ de corpus (0–100)",
    "ifeval": "prompt-level strict (%)",
}
CP1_SETTINGS = (
    ("k1-b16", "k = 1"),
    ("k2-b16", "k = 2"),
    ("k4-b16", "k = 4"),
    ("k8-b16", "k = 8"),
    ("tau0.9-b16", "τ = 0,9"),
)
ARMS = (
    ("k2-b16", "co-reveal", "o"),
    ("k2-gopw-b16", "one-per-word", "s"),
    ("k2-grp-b16", "random-paced", "^"),
    ("k2-gnap-b16", "no-adjacent-pair", "D"),
    ("k2-gsb-b16", "shifted-boundary (placebo)", "v"),
)
COLS = [
    "figure",
    "benchmark",
    "setting",
    "label",
    "lang",
    "experiment",
    "n_items_wb",
    "words",
    "word_breaks",
    "wb_per_100",
    "wb_ci95_low",
    "wb_ci95_high",
    "n_items_score",
    "score",
    "score_ci95_low",
    "score_ci95_high",
    "score_metric",
]
BIN_COLS = [
    "figure",
    "setting",
    "label",
    "lang",
    "bin",
    "n_multi_words",
    "word_breaks",
    "share_of_words",
    "contribution_per_100_multi",
    "cell_multi_words",
    "cell_word_breaks",
]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
COMMON = (
    "NVIDIA L4, bf16, Fast-dLLM v2 7B, global batch 16 (finished rows keep), greedy. Word breaks = (non_word + splice), detector det2, Zipf τ 1.5, "
    "IFEval response-language exclusion (28 pairs). Unvalidated metric (no human labels); descriptive, not reviewed by a human. "
)


# --------------------------------------------------------------------------------------------- data
def boot_ratio(num, den):
    rng = np.random.default_rng(0)
    n = len(num)
    c = rng.multinomial(n, np.full(n, 1.0 / n), size=N_BOOT).astype(np.float64)
    lo, hi = np.percentile(100 * (c @ num) / (c @ den), [2.5, 97.5])
    return float(lo), float(hi)


def cell_points(rows, figure, labels):
    """One point per (setting, language) of one benchmark's items rows."""
    T._check_stamp(rows)
    kept, _ = T.exclude_response_language(rows)
    scores = {
        (s["setting"], s["lang"]): s for s in T.quality_scores(rows, n_resamples=N_BOOT, seed=0)
    }
    out = []
    for setting, label in labels:
        for lang in ("es", "en"):
            cell = [
                r
                for r in kept
                if r["setting"] == setting
                and r["lang"] == lang
                and r["bw_words"]
                and T.word_break_count(r) is not None
            ]
            num = np.array([T.word_break_count(r) for r in cell], float)
            den = np.array([r["bw_words"] for r in cell], float)
            lo, hi = boot_ratio(num, den)
            s = scores[(setting, lang)]
            out.append(
                {
                    "figure": figure,
                    "benchmark": cell[0]["benchmark"],
                    "setting": setting,
                    "label": label,
                    "lang": lang,
                    "experiment": cell[0]["experiment"],
                    "n_items_wb": len(cell),
                    "words": int(den.sum()),
                    "word_breaks": int(num.sum()),
                    "wb_per_100": 100 * num.sum() / den.sum(),
                    "wb_ci95_low": lo,
                    "wb_ci95_high": hi,
                    "n_items_score": s["n_items"],
                    "score": s["score"],
                    "score_ci95_low": s["ci95_low"],
                    "score_ci95_high": s["ci95_high"],
                    "score_metric": s["metric"],
                }
            )
    return out


def llada_points():
    """LLaDA k = 1 and 4 from the committed summaries and scores (no per-item rows, no CIs)."""
    sc = {
        (r["experiment"], r["setting"], r["lang"]): r
        for r in csv.DictReader(
            open(
                ROOT / "results/comparison-final/checkpoint-1/tables/main/scores.csv",
                encoding="utf-8",
            )
        )
    }
    out = []
    for b, sets in (
        ("mgsm", (("steps512", "LLaDA k = 1"), ("steps128", "LLaDA k = 4"))),
        ("flores", (("steps128", "LLaDA k = 1"), ("steps32", "LLaDA k = 4"))),
    ):
        summ = list(
            csv.DictReader(
                open(ROOT / f"results/cp1-llada-{b}/summary_broken_words_v2.csv", encoding="utf-8")
            )
        )
        for setting, label in sets:
            for lang in ("es", "en"):
                r = next(
                    x
                    for x in summ
                    if x["setting"] == setting and x["lang"] == lang and x["tau"] == "1.5"
                )
                wb, w = int(r["n_non_word"]) + int(r["n_splice"]), int(r["n_words"])
                s = sc[(f"cp1-llada-{b}", setting, lang)]
                out.append(
                    {
                        "figure": "cp1",
                        "benchmark": b,
                        "setting": setting,
                        "label": label,
                        "lang": lang,
                        "experiment": f"cp1-llada-{b}",
                        "n_items_wb": int(r["n_samples"]),
                        "words": w,
                        "word_breaks": wb,
                        "wb_per_100": 100 * wb / w,
                        "wb_ci95_low": "",
                        "wb_ci95_high": "",
                        "n_items_score": int(s["n_items"]),
                        "score": float(s["score"]),
                        "score_ci95_low": "",
                        "score_ci95_high": "",
                        "score_metric": s["metric"],
                    }
                )
    return out


def word_rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"kind": "word"' in line:
                yield json.loads(line)


def bins(figure, runs, items, labels):
    """runs: [(benchmark, setting, jsonl path)]; items: the benchmark's items rows (pair map, exclusion)."""
    excl, pair_of = set(), {}
    for b, rows in items.items():
        _, ex = T.exclude_response_language(rows)
        excl |= {e["pair"] for e in ex}
        pair_of.update({(b, r["item_id"]): r["pair"] for r in rows})
    agg = defaultdict(lambda: [0, 0])  # (setting, lang, bin) -> [words, breaks]
    for b, s, path in runs:
        for d in word_rows(path):
            assert d["setting"] == s and d["tau"] == 1.5, (path, d["setting"], d["tau"])
            if pair_of[(b, d["sample_id"])] in excl or d["skip"] is not None:
                continue
            if not d["multi_token"] or not d["reveal_fwds"]:
                continue
            m = max(Counter(d["reveal_fwds"]).values())
            key = (s, d["lang"], "1" if m == 1 else "2" if m == 2 else "3+")
            agg[key][0] += 1
            agg[key][1] += int(d["subtype"] in ("non_word", "splice"))
    out = []
    for s, label in labels:
        for lang in ("es", "en"):
            cell = {bn: agg.get((s, lang, bn), [0, 0]) for bn in ("1", "2", "3+")}
            tw = sum(v[0] for v in cell.values())
            tb = sum(v[1] for v in cell.values())
            for bn, (w, br) in cell.items():
                if w == 0:
                    continue
                out.append(
                    {
                        "figure": figure,
                        "setting": s,
                        "label": label,
                        "lang": lang,
                        "bin": bn,
                        "n_multi_words": w,
                        "word_breaks": br,
                        "share_of_words": w / tw,
                        "contribution_per_100_multi": 100 * br / tw,
                        "cell_multi_words": tw,
                        "cell_word_breaks": tb,
                    }
                )
    return out


def write(points, name, cols):
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with open(OUT / "data" / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for p in points:
            w.writerow(p)


# --------------------------------------------------------------------------------------------- plots
def footer(fig, text, width):
    import textwrap

    fig.text(
        0.01, 0.005, textwrap.fill(text, width), fontsize=7.4, color="#555", ha="left", va="bottom"
    )


def symlog_x(ax, xmax):
    ax.set_xscale("symlog", linthresh=LINTHRESH, linscale=0.4)
    ticks = [t for t in (0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20) if t <= xmax * 1.6]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.set_xlim(-0.005, xmax * 1.6)


def yscale(b, v):
    return 100 * v if PCT[b] else v


def errbar(ax, p, b, **kw):
    x, y = p["wb_per_100"], yscale(b, p["score"])
    xe = [[x - p["wb_ci95_low"]], [p["wb_ci95_high"] - x]]
    ye = [[y - yscale(b, p["score_ci95_low"])], [yscale(b, p["score_ci95_high"]) - y]]
    ax.errorbar(x, y, xerr=xe, yerr=ye, **kw)


def fig_cp1(points):
    fig, axs = plt.subplots(2, 2, figsize=(10, 10.6))
    panels = {"mgsm": axs[0][0], "flores": axs[0][1], "ifeval": axs[1][0]}
    for b, ax in panels.items():
        xmax = max(
            p["wb_ci95_high"] if p["wb_ci95_high"] != "" else p["wb_per_100"]
            for p in points
            if p["benchmark"] == b
        )
        for lang in ("es", "en"):
            pts = {
                p["setting"]: p
                for p in points
                if p["benchmark"] == b and p["lang"] == lang and not p["label"].startswith("LLaDA")
            }
            ks = [pts[s] for s, _ in CP1_SETTINGS[:4]]
            ax.plot(
                [p["wb_per_100"] for p in ks],
                [yscale(b, p["score"]) for p in ks],
                "-",
                color=COLOR[lang],
                lw=1.2,
                alpha=0.6,
            )
            for s, lab in CP1_SETTINGS:
                p = pts[s]
                tau = s.startswith("tau")
                errbar(
                    ax,
                    p,
                    b,
                    fmt="*" if tau else "o",
                    ms=14 if tau else 6,
                    color=COLOR[lang],
                    mec="black" if tau else COLOR[lang],
                    mew=0.6,
                    elinewidth=0.9,
                    capsize=2.5,
                )
                if not tau:
                    ax.annotate(
                        lab.replace("k = ", "k="),
                        (p["wb_per_100"], yscale(b, p["score"])),
                        xytext=(5, 4),
                        textcoords="offset points",
                        fontsize=9,
                        color=COLOR[lang],
                    )
            for p in points:
                if p["benchmark"] == b and p["lang"] == lang and p["label"].startswith("LLaDA"):
                    ax.plot(
                        p["wb_per_100"],
                        yscale(b, p["score"]),
                        "D" if p["label"].endswith("1") else "^",
                        ms=8,
                        mfc="white",
                        mec=COLOR[lang],
                        mew=1.4,
                    )
        symlog_x(ax, xmax)
        ax.set_title(BN[b], fontsize=13)
        ax.set_xlabel("word breaks per 100 words (eje simétrico-logarítmico)")
        ax.set_ylabel(YLAB[b])
        ax.grid(alpha=0.3)
    leg = axs[1][1]
    leg.axis("off")
    handles = [
        plt.Line2D([], [], color=ES, marker="o", lw=1.2, label="español, top-k k = 1, 2, 4, 8"),
        plt.Line2D([], [], color=EN, marker="o", lw=1.2, label="inglés, top-k k = 1, 2, 4, 8"),
        plt.Line2D(
            [], [], color="gray", marker="*", ms=14, mec="black", lw=0, label="threshold τ = 0,9"
        ),
        plt.Line2D(
            [],
            [],
            color="gray",
            marker="D",
            mfc="white",
            ms=8,
            lw=0,
            label="LLaDA-8B k = 1 (sin IC)",
        ),
        plt.Line2D(
            [],
            [],
            color="gray",
            marker="^",
            mfc="white",
            ms=8,
            lw=0,
            label="LLaDA-8B k = 4 (sin IC)",
        ),
    ]
    leg.legend(handles=handles, loc="center", fontsize=11, frameon=False)
    footer(
        fig,
        COMMON
        + "Fast-dLLM v2 top-k x co-reveal (k = 1, 2, 4, 8, connected in k order) and threshold τ = 0.9; main items (MGSM 200, FLORES+ 962, IFEval 491 pairs); "
        "runs on Ciro's VM at b5d9364 (MGSM k = 1: 6276f06). Scores on all items, MGSM and IFEval in %. CI95: percentile bootstrap over the cell's items, 10,000 resamples, seed 0 "
        "(word breaks as a ratio of sums). x axis symmetric-log: linear on [0, 0.05], log above, so zeros and CI bounds at 0 are drawn. LLaDA (25% of the items, batch 1): "
        "hand arithmetic on results/cp1-llada-*/summary_broken_words_v2.csv and checkpoint-1/tables/main/scores.csv, no per-item rows so no CI. "
        "Sources: results/cp1-main-{mgsm,flores,ifeval}/items.csv (not in git); points in reports/experiment_1/figures/data/wb_vs_score_cp1.csv.",
        150,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(OUT / "wb-vs-score-cp1.png", dpi=150)
    plt.close(fig)


def fig_cp2(points, refs):
    fig, axs = plt.subplots(2, 1, figsize=(10, 11))
    for ax, b in zip(axs, ("mgsm", "ifeval"), strict=True):
        xmax = max(p["wb_ci95_high"] for p in points + refs if p["benchmark"] == b)
        for lang in ("es", "en"):
            for slug, _, mk in ARMS:
                p = next(
                    p
                    for p in points
                    if p["benchmark"] == b and p["lang"] == lang and p["setting"] == slug
                )
                errbar(ax, p, b, fmt=mk, ms=8, color=COLOR[lang], elinewidth=0.9, capsize=2.5)
            for s, mk in (("k1-b16", "P"), ("tau0.9-b16", "*")):
                p = next(
                    p
                    for p in refs
                    if p["benchmark"] == b and p["lang"] == lang and p["setting"] == s
                )
                errbar(
                    ax,
                    p,
                    b,
                    fmt=mk,
                    ms=13,
                    mfc="white",
                    mec=COLOR[lang],
                    mew=1.5,
                    ecolor=COLOR[lang],
                    elinewidth=0.7,
                    capsize=2.5,
                )
        symlog_x(ax, xmax)
        ax.set_title(BN[b], fontsize=13)
        ax.set_xlabel("word breaks per 100 words (eje simétrico-logarítmico)")
        ax.set_ylabel(YLAB[b])
        ax.grid(alpha=0.3)
    handles = [
        plt.Line2D(
            [],
            [],
            color="gray",
            marker=mk,
            ms=8,
            lw=0,
            label=name + (" (checkpoint 1)" if slug == "k2-b16" else ""),
        )
        for slug, name, mk in ARMS
    ]
    handles += [
        plt.Line2D(
            [],
            [],
            color="gray",
            marker="P",
            mfc="white",
            ms=11,
            lw=0,
            label="referencia: k = 1 (checkpoint 1)",
        ),
        plt.Line2D(
            [],
            [],
            color="gray",
            marker="*",
            mfc="white",
            ms=13,
            lw=0,
            label="referencia: τ = 0,9 (checkpoint 1)",
        ),
        plt.Line2D([], [], color=ES, lw=5, label="español"),
        plt.Line2D([], [], color=EN, lw=5, label="inglés"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=10.5, frameon=False)
    footer(
        fig,
        COMMON
        + "Arms: top-k k = 2 x grouping (ADR-0014), MGSM 200 and IFEval 491 pairs, scores on all items in %. CI95: percentile bootstrap over the cell's items, 10,000 resamples, "
        "seed 0 (word breaks as a ratio of sums). x axis symmetric-log: linear on [0, 0.05], log above. The arms ran on Franco's VM at bebc986; co-reveal k = 2 and the k = 1 and τ = 0.9 "
        "references are checkpoint 1 cells from Ciro's VM at b5d9364 (token identity between the VMs not measured). Sources: results/cp2-arms-{mgsm,ifeval}/items.csv and "
        "results/cp1-main-{mgsm,ifeval}/items.csv (not in git); points in reports/experiment_1/figures/data/wb_vs_score_cp2.csv.",
        150,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.91))
    fig.savefig(OUT / "wb-vs-score-cp2.png", dpi=150)
    plt.close(fig)


def fig_bins(rows, labels, name, title, footer_text):
    fig, ax = plt.subplots(figsize=(11, 6.4))
    x, ticks, ticklabels = 0.0, [], []
    for s, label in labels:
        for lang in ("es", "en"):
            cell = [r for r in rows if r["setting"] == s and r["lang"] == lang]
            bottom = 0.0
            for r in sorted(cell, key=lambda r: r["bin"]):
                h = r["contribution_per_100_multi"]
                ax.bar(
                    x,
                    h,
                    0.8,
                    bottom=bottom,
                    color=SHADES[lang][("1", "2", "3+").index(r["bin"])],
                    edgecolor="white",
                    lw=0.6,
                )
                if h >= 2.2:
                    ax.text(
                        x,
                        bottom + h / 2,
                        f"{100 * r['share_of_words']:.0f} %",
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if r["bin"] != "1" else "#333",
                    )
                bottom += h
            n = cell[0]["cell_multi_words"]
            tot = f"{bottom:.1f}".replace(".", ",")
            nn = f"{n:,}".replace(",", ".")
            ax.text(x, bottom + 0.6, f"{tot}\nn = {nn}", ha="center", va="bottom", fontsize=7.2)
            ticks.append(x)
            ticklabels.append(lang)
            x += 0.9
        ax.text(
            x - 1.35,
            -0.075,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
        )
        x += 0.7
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticklabels, fontsize=9)
    ax.set_ylabel("word breaks per 100 multi-token words")
    ax.set_title(title, fontsize=12, loc="left")
    ymax = max(r["cell_word_breaks"] / r["cell_multi_words"] * 100 for r in rows)
    ax.set_ylim(0, ymax * 1.15)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SHADES["es"][i]) for i in range(3)] + [
        plt.Rectangle((0, 0), 1, 1, color=SHADES["en"][i]) for i in range(3)
    ]
    present = sorted({r["bin"] for r in rows})
    labs = {
        "1": "1 pieza por forward (sin co-revelado)",
        "2": "2 piezas en un forward",
        "3+": "3 o más piezas en un forward",
    }
    handles = [
        plt.Rectangle((0, 0), 1, 1, fc=SHADES["es"][i], ec=SHADES["en"][i], lw=3)
        for i, bn in enumerate(("1", "2", "3+"))
        if bn in present
    ]
    fig.legend(
        handles,
        [labs[bn] for bn in ("1", "2", "3+") if bn in present],
        loc="upper right",
        ncol=3,
        fontsize=9,
        frameon=False,
        title="grupo (naranja es / azul en)",
        title_fontsize=9,
    )
    ax.grid(axis="y", alpha=0.3)
    footer(fig, footer_text, 175)
    fig.tight_layout(rect=(0, 0.13, 1, 0.9))
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


BINS_NOTE = (
    "Each bar: multi-token words of the cell (per-word rows of broken_words@2, skipped words out, IFEval response-language exclusion); segment = word breaks of the words "
    "whose largest number of pieces revealed in one forward is 1, 2 or 3+, per 100 multi-token words of the whole cell, so the segments add up to the bar total (printed on top with "
    "n = multi-token words) and a bin's area is its share of the cell's breakage. Number inside a segment: % of the cell's multi-token words in that bin. Observational: words "
    "revealed together also differ in length, position and confidence. "
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cp1-root", type=Path, default=MAIN.parent / "dllm-planners-analysis")
    ap.add_argument("--cp2-root", type=Path, default=MAIN)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    items1 = {
        b: read_items_csv(a.cp1_root / f"results/cp1-main-{b}/items.csv")
        for b in ("mgsm", "flores", "ifeval")
    }
    items2 = {
        b: read_items_csv(a.cp2_root / f"results/cp2-arms-{b}/items.csv")
        for b in ("mgsm", "ifeval")
    }

    cp1 = [
        p for b in ("mgsm", "flores", "ifeval") for p in cell_points(items1[b], "cp1", CP1_SETTINGS)
    ] + llada_points()
    write(cp1, "wb_vs_score_cp1.csv", COLS)
    fig_cp1(cp1)
    cp2, refs = [], []
    for b in ("mgsm", "ifeval"):
        cp2 += cell_points(items2[b], "cp2", [(s, n) for s, n, _ in ARMS[1:]])
        cp2 += cell_points(items1[b], "cp2", [("k2-b16", "co-reveal")])
        refs += cell_points(items1[b], "cp2-ref", [("k1-b16", "k = 1"), ("tau0.9-b16", "τ = 0,9")])
    write(cp2 + refs, "wb_vs_score_cp2.csv", COLS)
    fig_cp2(cp2, refs)

    runs1 = [
        (
            b,
            s,
            a.cp1_root
            / f"results/cp1-main-{b}/metrics/broken_words@2/cp1-main-{b}-fast-dllm-v2-7b-{s}-s0.jsonl",
        )
        for b in ("mgsm", "flores", "ifeval")
        for s, _ in CP1_SETTINGS
    ]
    b1 = bins("cp1", runs1, items1, CP1_SETTINGS)
    write(b1, "breaks_by_bin_cp1.csv", BIN_COLS)
    fig_bins(
        b1,
        CP1_SETTINGS,
        "breaks-by-bin-cp1.png",
        "Fast-dLLM v2, top-k × co-reveal y τ = 0,9 (MGSM + FLORES+ + IFEval)",
        COMMON
        + BINS_NOTE
        + "Checkpoint 1 main items, runs on Ciro's VM at b5d9364. Sources: results/cp1-main-*/metrics/broken_words@2/*.jsonl (not in git); "
        "numbers in reports/experiment_1/figures/data/breaks_by_bin_cp1.csv (bin counts equal checkpoint-1/plots/data/mechanism.csv).",
    )
    runs2 = [
        (
            b,
            s,
            a.cp2_root
            / f"results/cp2-arms-{b}/metrics/broken_words@2/cp2-arms-{b}-fast-dllm-v2-7b-{s}-s0.jsonl",
        )
        for b in ("mgsm", "ifeval")
        for s, _, _ in ARMS[1:]
    ]
    runs2 += [
        (
            b,
            "k2-b16",
            a.cp1_root
            / f"results/cp1-main-{b}/metrics/broken_words@2/cp1-main-{b}-fast-dllm-v2-7b-k2-b16-s0.jsonl",
        )
        for b in ("mgsm", "ifeval")
    ]
    b2 = bins(
        "cp2",
        runs2,
        {"mgsm": items1["mgsm"] + items2["mgsm"], "ifeval": items1["ifeval"] + items2["ifeval"]},
        [(s, n) for s, n, _ in ARMS],
    )
    write(b2, "breaks_by_bin_cp2.csv", BIN_COLS)
    fig_bins(
        b2,
        [(s, n.replace(" (placebo)", "\n(placebo)")) for s, n, _ in ARMS],
        "breaks-by-bin-cp2.png",
        "Brazos a k = 2 (MGSM + IFEval)",
        COMMON
        + BINS_NOTE
        + "Arms on Franco's VM at bebc986; co-reveal k = 2 is checkpoint 1's cell (Ciro's VM, b5d9364). Sources: results/cp2-arms-*/ and "
        "results/cp1-main-*/metrics/broken_words@2/*.jsonl (not in git); numbers in reports/experiment_1/figures/data/breaks_by_bin_cp2.csv (bin counts equal checkpoint-2/plots/data/mechanism.csv).",
    )
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
