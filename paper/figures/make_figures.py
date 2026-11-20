# ruff: noqa: E501
"""Figures and tables of the ACL paper, rendered from committed CSVs only (no GPU, no raw rows).

    uv run --with matplotlib python paper/figures/make_figures.py

Reads:
- results/comparison-final/checkpoint-1/plots/data/word_breaks_per_cell.csv (pooled word breaks by k)
- results/comparison-final/checkpoint-3/plots/data/cells.csv (every cell: score, word breaks,
  forwards per generated token, with CI95)

Writes paper/figures/fig-teaser.pdf, paper/figures/fig-breaks-vs-k.pdf, paper/figures/fig-frontier.pdf and
paper/tables/grouping-arms.tex. Nothing is recomputed except pooling word breaks of MGSM + IFEval
as a ratio of sums (checked against the checkpoint 2 and 3 RESULT.md values; the script fails on a
mismatch). Research note: vault/10-research/investigations/2026-11-20-acl-paper-skeleton.md.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "comparison-final"
FIG = ROOT / "paper" / "figures"
TAB = ROOT / "paper" / "tables"

COL_W = 3.03  # ACL column width, inches
FULL_W = 6.3  # ACL text width, inches

# Language = color (reference palette slots 1-2) + line style (secondary encoding for print / CVD).
LANG = {
    "es": {"color": "#eb6834", "ls": "-", "name": "Spanish"},
    "en": {"color": "#2a78d6", "ls": "--", "name": "English"},
}
INK = "#2b2b2b"
MUTED = "#6b6b6b"
GRID = "#e4e4e4"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],  # STIX ships with matplotlib
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "errorbar.capsize": 0,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def f(x: str) -> float:
    return float(x)


# ---------------------------------------------------------------------------
# Figure 1 (teaser): Spanish vs English score for the AR anchor and three Fast-dLLM v2 planners.

TEASER = [
    ("Qwen2.5-7B (AR)", "", "Qwen2.5 (AR)"),
    ("co-reveal", "1", "dLLM, $k{=}1$"),
    ("threshold", "", "dLLM, threshold"),
    ("PARD", "", "dLLM, PARD"),
]
TEASER_MARK = {"es": "o", "en": "s"}


def fig_teaser() -> None:
    cells = read(RES / "checkpoint-3/plots/data/cells.csv")

    def pick(bench: str, fam: str, k: str, lang: str) -> dict[str, str]:
        rows = [
            r
            for r in cells
            if r["benchmark"] == bench and r["family"] == fam and r["k"] == k and r["lang"] == lang
        ]
        if not rows:
            raise SystemExit(f"teaser: no cell {bench} {fam} k={k!r} {lang}")
        return rows[0]

    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.55), sharey=True, gridspec_kw={"wspace": 0.12})
    ys = list(range(len(TEASER)))[::-1]
    for ax, (bench, title) in zip(
        axes, [("mgsm", "MGSM (exact match, %)"), ("ifeval", "IFEval (strict, %)")], strict=True
    ):
        for y, (fam, k, _lab) in zip(ys, TEASER, strict=True):
            es = 100 * f(pick(bench, fam, k, "es")["score"])
            en = 100 * f(pick(bench, fam, k, "en")["score"])
            ax.plot([es, en], [y, y], color=GRID, lw=2.2, solid_capstyle="round", zorder=1)
            for lang, v in (("es", es), ("en", en)):
                ax.plot(
                    v,
                    y,
                    marker=TEASER_MARK[lang],
                    ms=4.5,
                    color=LANG[lang]["color"],
                    mec="white",
                    mew=0.5,
                    ls="none",
                    zorder=3,
                )
            ax.annotate(
                f"{en - es:.1f}",
                (max(es, en), y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=6.5,
                color=MUTED,
            )
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(40, 92)
        ax.xaxis.set_major_locator(FixedLocator([50, 60, 70, 80, 90]))
    axes[0].set_yticks(ys, [lab for _f, _k, lab in TEASER])
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    handles = [
        Line2D(
            [],
            [],
            color=LANG[lang]["color"],
            marker=TEASER_MARK[lang],
            ls="none",
            ms=4.5,
            mec="white",
            mew=0.5,
            label=LANG[lang]["name"],
        )
        for lang in ("es", "en")
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 1.0),
        ncol=2,
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.0,
    )
    fig.savefig(FIG / "fig-teaser.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: word breaks per 100 words vs k (co-reveal), pooled over the three benchmarks.


def fig_breaks_vs_k() -> None:
    rows = read(RES / "checkpoint-1/plots/data/word_breaks_per_cell.csv")
    ks = [1, 2, 4, 8]
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    for lang, st in LANG.items():
        pts = {
            int(r["setting"][1]): r
            for r in rows
            if r["scope"] == "pooled"
            and r["lang"] == lang
            and r["setting"] in {f"k{k}-b16" for k in ks}
        }
        y = [f(pts[k]["word_break_per_100"]) for k in ks]
        lo = [y[i] - f(pts[k]["wb_ci95_low"]) for i, k in enumerate(ks)]
        hi = [f(pts[k]["wb_ci95_high"]) - y[i] for i, k in enumerate(ks)]
        # k = 1, 2, 4 solid; k = 8 hollow and joined by a dotted segment: most outputs are repetition loops there.
        ax.errorbar(
            ks[:3],
            y[:3],
            yerr=[lo[:3], hi[:3]],
            color=st["color"],
            ls=st["ls"],
            marker="o",
            label=st["name"],
            zorder=3,
        )
        ax.plot(ks[2:], y[2:], color=st["color"], ls=":", lw=1.0, zorder=2)
        ax.errorbar(
            [8],
            [y[3]],
            yerr=[[lo[3]], [hi[3]]],
            color=st["color"],
            marker="o",
            mfc="white",
            ls="none",
            zorder=3,
        )
        loop = f(pts[8]["loop_sample_rate"])
        if lang == "es":
            ax.annotate(
                f"{loop:.0%} of outputs\nare repetition loops",
                xy=(8, y[3]),
                xytext=(2.9, 4.6),
                fontsize=6.5,
                color=MUTED,
                ha="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6},
            )
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("$k$ (tokens revealed per forward, top-$k$ co-reveal)")
    ax.set_ylabel("word breaks / 100 words")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIG / "fig-breaks-vs-k.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: score vs forwards per generated token, one panel per benchmark.

FRONTIER = [
    # (family in cells.csv, legend label, marker, joined by a line)
    ("co-reveal", "top-$k$ co-reveal ($k$=1,2,4,8)", "o", True),
    ("one-per-word", "top-$k$ one-per-word ($k$=2,4,8)", "s", True),
    ("threshold", r"threshold $\tau$=0.9", "*", False),
    ("PARD", r"PARD $\tau$=0.9", "P", False),
    ("Qwen2.5-7B (AR)", "Qwen2.5-7B-Instruct (AR)", "X", False),
]
MS = {"o": 4, "s": 3.8, "*": 9, "P": 6.5, "X": 6.5}
BENCH = [
    ("mgsm", "MGSM", "exact match (%)", 100),
    ("ifeval", "IFEval", "prompt-level strict (%)", 100),
    ("flores", "FLORES+", "chrF++", 1),
]


def fig_frontier() -> None:
    cells = read(RES / "checkpoint-3/plots/data/cells.csv")
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.0), gridspec_kw={"wspace": 0.38})
    for ax, (bench, title, ylabel, scale) in zip(axes, BENCH, strict=True):
        for fam, _label, marker, joined in FRONTIER:
            for lang, st in LANG.items():
                pts = [
                    r
                    for r in cells
                    if r["benchmark"] == bench and r["family"] == fam and r["lang"] == lang
                ]
                if not pts:
                    continue
                pts.sort(key=lambda r: f(r["fwd_per_token"]))
                x = [f(r["fwd_per_token"]) for r in pts]
                y = [f(r["score"]) * scale for r in pts]
                err = [
                    [y[i] - f(r["score_ci95_low"]) * scale for i, r in enumerate(pts)],
                    [f(r["score_ci95_high"]) * scale - y[i] for i, r in enumerate(pts)],
                ]
                big = marker in "*PX"
                if joined:
                    ax.plot(x, y, color=st["color"], ls=st["ls"], zorder=2)
                ax.errorbar(
                    x,
                    y,
                    yerr=err,
                    color=st["color"],
                    ls="none",
                    marker=marker,
                    ms=MS[marker],
                    mec="white" if big else st["color"],
                    mew=0.5,
                    elinewidth=0.6,
                    zorder=4 if big else 3,
                )
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator([1 / 8, 1 / 4, 1 / 2, 1]))
        ax.xaxis.set_major_formatter(
            FuncFormatter(
                lambda v, _: {0.125: "1/8", 0.25: "1/4", 0.5: "1/2", 1.0: "1"}.get(
                    round(v, 3), f"{v:g}"
                )
            )
        )
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(0.11, 1.25)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    axes[1].set_xlabel("forwards per generated token (log scale; fewer = faster)")
    handles = [
        Line2D([], [], color=MUTED, marker=m, ls="-" if j else "none", ms=MS[m], label=lab)
        for _f, lab, m, j in FRONTIER
    ]
    handles += [
        Line2D([], [], color=st["color"], ls=st["ls"], label=st["name"]) for st in LANG.values()
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        frameon=False,
        columnspacing=1.2,
        handlelength=2.2,
    )
    fig.savefig(FIG / "fig-frontier.pdf", metadata={"CreationDate": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
# Table: grouping arms at k = 2 and 4 (Fast-dLLM v2 7B).

ARMS = [
    ("co-reveal", "co"),
    ("one-per-word", "opw"),
    ("random-paced", "rp"),
    ("no-adjacent-pair", "nap"),
    ("shifted-boundary", "sb"),
]
# Spanish word breaks per 100 words on MGSM + IFEval, as reported in the checkpoint RESULT.md headers
# (no IFEval exclusion). Integrity check only; the table itself uses the exclusion.
EXPECTED_ES = {
    ("co-reveal", 2): 9.07,
    ("one-per-word", 2): 4.70,
    ("random-paced", 2): 8.05,
    ("no-adjacent-pair", 2): 5.76,
    ("shifted-boundary", 2): 9.18,
    ("co-reveal", 4): 10.51,
    ("one-per-word", 4): 3.52,
    ("random-paced", 4): 7.98,
}


def pooled_breaks(
    cells: list[dict[str, str]], fam: str, k: int, lang: str, exclusion: bool = True
) -> float | None:
    """MGSM + IFEval word breaks per 100 words, ratio of sums. exclusion=True drops the 28 IFEval
    pairs whose response-language instruction differs (as tables 37 and 39); False matches the
    RESULT.md headlines."""
    rows = [
        r
        for r in cells
        if r["family"] == fam
        and r["k"] == str(k)
        and r["lang"] == lang
        and r["benchmark"] in {"mgsm", "ifeval"}
    ]
    if len(rows) != 2:
        return None
    sfx = "" if exclusion else "_noexcl"
    return (
        100 * sum(f(r["word_breaks" + sfx]) for r in rows) / sum(f(r["words" + sfx]) for r in rows)
    )


def score(cells: list[dict[str, str]], fam: str, k: int, lang: str, bench: str) -> float | None:
    rows = [
        r
        for r in cells
        if r["family"] == fam and r["k"] == str(k) and r["lang"] == lang and r["benchmark"] == bench
    ]
    return 100 * f(rows[0]["score"]) if rows else None


def gap(cells: list[dict[str, str]], fam: str, k: int) -> float | None:
    """MGSM English minus Spanish score, percentage points (point estimate, no CI)."""
    es, en = score(cells, fam, k, "es", "mgsm"), score(cells, fam, k, "en", "mgsm")
    return None if es is None or en is None else en - es


def table_arms() -> None:
    cells = read(RES / "checkpoint-3/plots/data/cells.csv")
    for (fam, k), want in EXPECTED_ES.items():
        got = pooled_breaks(cells, fam, k, "es", exclusion=False)
        if got is None or abs(got - want) > 0.006:
            raise SystemExit(
                f"pooled word breaks for {fam} k={k}: got {got}, RESULT.md says {want}"
            )

    def cell(v: float | None, fmt: str) -> str:
        return "--" if v is None else format(v, fmt)

    lines = [
        "% Generated by paper/figures/make_figures.py from results/comparison-final/checkpoint-3/plots/data/cells.csv. Do not edit.",
        "% Breaks: MGSM + IFEval pooled (ratio of sums), IFEval response-language exclusion (28 pairs), det2, Zipf 1.5.",
        "\\begin{tabular}{@{}lrrrrr@{}}",
        "\\toprule",
        " & \\multicolumn{2}{c}{Breaks/100} & \\multicolumn{2}{c}{Score es (\\%)} & Gap \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-6}",
        "Grouping & es & en & MGSM & IFEval & MGSM \\\\",
        "\\midrule",
    ]
    for k in (2, 4):
        lines.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{$k = {k}$}}}} \\\\")
        for fam, _ in ARMS:
            es = pooled_breaks(cells, fam, k, "es")
            if es is None:
                continue
            en = pooled_breaks(cells, fam, k, "en")
            lines.append(
                f"\\textsc{{{fam}}} & {cell(es, '.2f')} & {cell(en, '.2f')} & {cell(score(cells, fam, k, 'es', 'mgsm'), '.1f')} & {cell(score(cells, fam, k, 'es', 'ifeval'), '.1f')} & {cell(gap(cells, fam, k), '.1f')} \\\\"
            )
        if k == 2:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    (TAB / "grouping-arms.tex").write_text("\n".join(lines))


def main() -> None:
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)
    table_arms()
    fig_teaser()
    fig_breaks_vs_k()
    fig_frontier()
    print(
        "wrote",
        *(
            p.relative_to(ROOT)
            for p in [
                FIG / "fig-teaser.pdf",
                FIG / "fig-breaks-vs-k.pdf",
                FIG / "fig-frontier.pdf",
                TAB / "grouping-arms.tex",
            ]
        ),
    )


if __name__ == "__main__":
    main()
