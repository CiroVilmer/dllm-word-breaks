"""Figures of the paper, drawn from registry values only (vector PDF, ACL column widths).

Each figure writes figures/<name>.pdf and a sidecar <name>.json listing the registry keys it
drew, which check.py compares with the registry. Figure 1 also reads the token trace that
fig1_example.py extracted (generated/fig1_example.json).
Run through build.py: `uv run --no-project --with numpy --with matplotlib python analysis/build.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import figstyle as S
from figstyle import plt
from paperlib import GENERATED, Registry

LANG_NAMES = {
    "en": "English",
    "es": "Spanish",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "zh": "Chinese",
    "ja": "Japanese",
    "th": "Thai",
    "sw": "Swahili",
    "bn": "Bengali",
}
DAGGER = "†"
# Rows of Figure 3: key, tick label. The role of each rule is part of the label.
ARMS = [
    ("opw", "one-per-word\n(treatment)"),
    ("nap", "no-adjacent-pair\n(no word rule)"),
    ("rp", "random-paced\n(same token count)"),
    ("sb", "shifted-boundary\n(placebo)"),
]
# Same-machine contrasts of Figure 3: one-per-word minus each of three rules.
SAME = [
    ("armsb", "shifted-boundary"),
    ("armrp", "random-paced"),
    ("armnap", "no-adjacent-pair"),
]


def _panel_label(ax, text: str) -> None:
    ax.set_title(text, loc="left", fontsize=8, fontweight="bold", pad=4)


# ----------------------------------------------------------------------------- Figure 2


def fig_dose(reg: Registry) -> Path:
    """Word breaks (pooled) and MGSM accuracy against tokens committed per forward pass."""
    d = S.Drawn()
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL_W, 2.0))
    panels = [
        (axes[0], "pooled", "wb", "Word breaks per 100 words", "(a) Word breaks, three benchmarks"),
        (axes[1], "mgsm", "score", "MGSM accuracy (%)", "(b) MGSM, standard extractor"),
    ]
    for ax, scope, metric, ylabel, title in panels:
        for lang in ("es", "en"):
            st = S.LANG[lang]
            xs = [d(reg, f"tpf.{scope}.{k}.{lang}") for k in ("k1", "k2", "k4")]
            ys = [d(reg, f"{metric}.{scope}.{k}.{lang}") for k in ("k1", "k2", "k4")]
            ax.plot(xs, ys, color=st["color"], linestyle=st["linestyle"], zorder=2)
            for k, x, y in zip(("k1", "k2", "k4"), xs, ys, strict=True):
                stem = f"{metric}.{scope}.{k}.{lang}"
                if f"{stem}.lo" in reg.entries:
                    S.errbar(ax, x, y, d(reg, f"{stem}.lo"), d(reg, f"{stem}.hi"), lang)
                else:  # no published interval for this cell: the point alone
                    ax.plot(
                        [x],
                        [y],
                        marker="o",
                        linestyle="none",
                        color=st["color"],
                        markerfacecolor=st["markerfacecolor"],
                        zorder=3,
                    )
            # Threshold: one adaptive point, drawn as a diamond off the top-k line.
            stem = f"{metric}.{scope}.thr.{lang}"
            S.errbar(
                ax,
                d(reg, f"tpf.{scope}.thr.{lang}"),
                d(reg, stem),
                d(reg, f"{stem}.lo"),
                d(reg, f"{stem}.hi"),
                lang,
                marker="D",
                markersize=4.5,
            )
        ax.set_xlabel("Tokens committed per forward pass")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.7, 3.9)
        ax.set_xticks([1, 2, 3])
        _panel_label(ax, title)
    a, b = axes
    a.set_ylim(-1.4, 13)
    b.set_ylim(0, 100)
    # Direct labels (identity is never colour alone: line style and marker fill differ too).
    a.text(3.60, d(reg, "wb.pooled.k4.es") + 1.3, "Spanish", color=S.INK, ha="right", va="bottom")
    a.text(3.60, d(reg, "wb.pooled.k4.en") + 0.9, "English", color=S.INK, ha="right", va="bottom")
    b.text(3.60, d(reg, "score.mgsm.k4.en") + 7, "English", color=S.INK, ha="right", va="bottom")
    b.text(3.60, d(reg, "score.mgsm.k4.es") + 7, "Spanish", color=S.INK, ha="right", va="bottom")
    # k labels under the Spanish line of each panel.
    for ax, scope, metric, offsets in (
        (a, "pooled", "wb", {"k1": (-3, 7), "k2": (-3, 7), "k4": (-12, -14)}),
        (b, "mgsm", "score", {"k1": (0, -13), "k2": (0, -13), "k4": (0, -13)}),
    ):
        for k, xy in offsets.items():
            ax.annotate(
                f"$k={k[1:]}$",
                (d(reg, f"tpf.{scope}.{k}.es"), d(reg, f"{metric}.{scope}.{k}.es")),
                xytext=xy,
                textcoords="offset points",
                ha="right" if xy[0] < 0 else "center",
                fontsize=7,
                color=S.MUTED,
            )
    # Both Threshold diamonds are named in each panel.
    thr_offsets = {
        (a, "es"): ((5, -9), "left"),
        (a, "en"): ((0, -10), "center"),
        (b, "es"): ((-6, -10), "right"),
        (b, "en"): ((5, 6), "left"),
    }
    for (ax, lang), (xy, ha) in thr_offsets.items():
        scope, metric = ("pooled", "wb") if ax is a else ("mgsm", "score")
        ax.annotate(
            "Threshold",
            (d(reg, f"tpf.{scope}.thr.{lang}"), d(reg, f"{metric}.{scope}.thr.{lang}")),
            xytext=xy,
            textcoords="offset points",
            ha=ha,
            fontsize=7,
            color=S.MUTED,
        )
    handles = [
        plt.Line2D([], [], color=S.MUTED, marker="o", markerfacecolor=S.MUTED, linestyle="none"),
        plt.Line2D([], [], color=S.MUTED, marker="D", markerfacecolor=S.MUTED, linestyle="none"),
    ]
    a.legend(
        handles,
        ["Top-$k$", "Threshold"],
        loc="upper left",
        handletextpad=0.2,
        borderaxespad=0.2,
        labelspacing=0.25,
    )
    fig.tight_layout(w_pad=2.0)
    return S.save(fig, "fig2-dose", d)


# ----------------------------------------------------------------------------- Figure 3


def fig_arms(reg: Registry) -> Path:
    """Forest plot: each grouping rule minus plain top-k at k = 2 (other machine), and
    one-per-word minus each other rule (same machine), Spanish and English."""
    d = S.Drawn()
    fig, axes = plt.subplots(
        1, 2, figsize=(S.COL_W, 3.0), sharey=True, gridspec_kw={"wspace": 0.12}
    )
    off = {"es": 0.17, "en": -0.17}
    y_arm = {arm: 8.0 - i for i, (arm, _) in enumerate(ARMS)}  # 8, 7, 6, 5
    y_same = {pre: 2.6 - i for i, (pre, _) in enumerate(SAME)}  # 2.6, 1.6, 0.6
    specs = [
        (axes[0], "wb.pooled", "(a) Word breaks", "Difference per 100 words"),
        (axes[1], "score.mgsm", "(b) MGSM accuracy,\nstandard extractor", "Difference in points"),
    ]
    for ax, stem, title, xlab in specs:
        ax.axvline(0, color=S.INK, linewidth=0.6, zorder=1)
        ax.axhline(3.9, color=S.GRID, linewidth=0.8, linestyle=":", zorder=1)
        for arm, _ in ARMS:
            for lang in ("es", "en"):
                key = f"arm.{arm}.{stem}.{lang}"
                est, lo, hi = (d(reg, f"{key}.{s}") for s in ("est", "lo", "hi"))
                S.errbar(ax, est, y_arm[arm] + off[lang], lo, hi, lang, horizontal=True)
        for pre, _ in SAME:
            for lang in ("es", "en"):
                key = f"{pre}.opw.{stem}.{lang}"
                if f"{key}.est" not in reg.entries:
                    continue  # accuracy: the registry holds the same-machine contrast for one rule
                est, lo, hi = (d(reg, f"{key}.{s}") for s in ("est", "lo", "hi"))
                S.errbar(ax, est, y_same[pre] + off[lang], lo, hi, lang, horizontal=True)
        ax.set_title(title, fontsize=7.5, loc="left", pad=3)
        ax.set_xlabel(xlab)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.1, 9.9)
    a, b = axes

    def note(ax, x: float, y: float, text: str) -> None:
        ax.text(
            x,
            y,
            text,
            fontsize=6,
            color=S.MUTED,
            ha="right",
            va="top",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
            zorder=2,
        )

    # Reference rates of plain Top-k (other machine) and the role of each block.
    d(reg, "arm.opw.wb.pooled.es.b")
    d(reg, "arm.opw.wb.pooled.en.b")
    d(reg, "score.mgsm.k2.es")
    d(reg, "score.mgsm.k2.en")
    note(
        a,
        2.1,
        9.55,
        "minus plain Top-$k$, other machine\n"
        f"plain: es {reg.display('arm.opw.wb.pooled.es.b')}, "
        f"en {reg.display('arm.opw.wb.pooled.en.b')}",
    )
    note(a, 2.1, 3.7, "one-per-word minus rule,\nsame machine")
    note(
        b,
        15.5,
        9.55,
        f"minus plain Top-$k$: es {reg.display('score.mgsm.k2.es')}, "
        f"en {reg.display('score.mgsm.k2.en')}",
    )
    note(b, 15.5, 3.7, "one-per-word minus rule,\nsame machine: placebo only")
    ticks = [y_arm[arm] for arm, _ in ARMS] + [y_same[pre] for pre, _ in SAME]
    labels = [lab for _, lab in ARMS] + [lab for _, lab in SAME]
    a.set_yticks(ticks)
    a.set_yticklabels(labels)
    a.set_xlim(-6.8, 2.2)
    b.set_xlim(-12, 16)
    handles = [
        plt.Line2D(
            [], [], color=S.ES["color"], marker="o", markerfacecolor=S.ES["color"], linestyle="none"
        ),
        plt.Line2D(
            [], [], color=S.EN["color"], marker="o", markerfacecolor="white", linestyle="none"
        ),
    ]
    fig.legend(
        handles,
        ["Spanish", "English"],
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.62, -0.075),
        handletextpad=0.2,
        columnspacing=1.2,
    )
    return S.save(fig, "fig3-arms", d)


# ----------------------------------------------------------------------------- Figure 4


def fig_languages(reg: Registry) -> Path:
    """NLD-3B on MGSM in ten languages: PARD minus AR accuracy; tokens per pass against cost."""
    d = S.Drawn()
    langs = sorted(LANG_NAMES, key=lambda lang: reg.value(f"nld.cost.{lang}"))
    fig, axes = plt.subplots(
        1, 2, figsize=(S.FULL_W, 2.2), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )
    a, b = axes

    def style(lang: str) -> dict:
        if lang in S.LANG:
            st = S.LANG[lang]
            return {
                "color": st["color"],
                "markerfacecolor": st["markerfacecolor"],
                "markeredgecolor": st["color"],
            }
        # Swahili is the special case of Section 7: hollow grey. The other languages: filled grey.
        face = "white" if lang == "sw" else S.OTHER
        return {"color": S.OTHER, "markerfacecolor": face, "markeredgecolor": S.OTHER}

    def name(lang: str) -> str:
        return LANG_NAMES[lang] + (DAGGER if lang == "sw" else "")

    # (a) accuracy difference, one row per language, ordered by token cost; the AR accuracy is
    # part of the tick label so that a difference on a floor (Swahili) can be read as such.
    a.axvline(0, color=S.INK, linewidth=0.6, zorder=1)
    for i, lang in enumerate(reversed(langs)):
        est, lo, hi = (d(reg, f"nld.dacc.{lang}.{s}") for s in ("est", "lo", "hi"))
        a.errorbar(
            est,
            i,
            xerr=[[est - lo], [hi - est]],
            marker="o",
            linestyle="none",
            elinewidth=1.0,
            capsize=1.8,
            capthick=0.8,
            zorder=3,
            **style(lang),
        )
    a.set_yticks(range(len(langs)))
    a.set_yticklabels(
        [f"{name(lang)} (AR {reg.display(f'nld.acc.ar.{lang}')})" for lang in reversed(langs)]
    )
    for lang in langs:
        d(reg, f"nld.acc.ar.{lang}")  # the AR accuracies printed in the tick labels
    a.set_xlabel("PARD minus AR, MGSM accuracy (points)")
    a.set_xlim(-12, 12)
    a.set_ylim(-0.6, len(langs) + 0.35)
    a.grid(axis="y", visible=False)
    a.text(-0.4, len(langs) - 0.15, "← AR better", fontsize=6.5, color=S.MUTED, ha="right")
    a.text(0.4, len(langs) - 0.15, "PARD better →", fontsize=6.5, color=S.MUTED, ha="left")
    _panel_label(a, "(a) Accuracy against the AR mode")

    # (b) tokens per pass against token cost
    nudge = {
        "es": (6, 1),
        "fr": (-6, -3),
        "de": (6, 5),
        "ru": (-3, -11),
        "zh": (4, 6),
        "ja": (6, -4),
    }
    for lang in langs:
        x = d(reg, f"nld.cost.{lang}")
        y, lo, hi = (d(reg, f"nld.tpf.pard.{lang}{s}") for s in ("", ".lo", ".hi"))
        b.errorbar(
            x,
            y,
            yerr=[[y - lo], [hi - y]],
            marker="o",
            linestyle="none",
            elinewidth=1.0,
            capsize=1.8,
            capthick=0.8,
            zorder=3,
            **style(lang),
        )
        dx, dy = nudge.get(lang, (5, 3))
        b.annotate(
            name(lang),
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7,
            ha="left" if dx > 0 else "right",
            color=S.INK,
        )
    b.text(
        0.97,
        1.33,
        f"{DAGGER} {reg.display('nld.cut.pard.sw')}% of the PARD outputs\nreach the length cap",
        fontsize=6.5,
        color=S.MUTED,
        ha="left",
        va="bottom",
    )
    d(reg, "nld.cut.pard.sw")
    b.set_xlabel("Tokens of the MGSM question, relative to English")
    b.set_ylabel("Tokens committed per pass (PARD)")
    b.set_xlim(0.93, 2.25)
    b.set_ylim(1.3, 2.8)
    _panel_label(b, "(b) Tokens per pass")
    fig.tight_layout(w_pad=1.6)
    return S.save(fig, "fig4-languages", d)


# ----------------------------------------------------------------------------- Figure 1


def fig_example(reg: Registry) -> Path | None:
    """One Spanish word, token by token, under a confidence-ordered and a frontier planner.
    Each box is a token of the window; the number under it is the forward pass that committed it,
    counted from the first pass of the window (context tokens included). Shaded boxes are the
    pieces of the word. Reads generated/fig1_example.json (written by fig1_example.py from stored
    run traces); no registry value is drawn."""
    path = GENERATED / "fig1_example.json"
    if not path.exists():
        return None
    ex = json.loads(path.read_text(encoding="utf-8"))
    k = ex["confidence"]["planner"]["count"]["params"]["k"]
    rows = [
        (f"Top-$k$, $k={k}$: any masked position, by confidence", ex["confidence"]),
        ("L2R: one token per pass, leftmost position", ex["frontier"]),
    ]
    fs = 7.0  # token font size (pt); a DejaVu Sans Mono character is 0.602 em wide
    char_w = 0.602 * fs / 72
    gap = 0.02  # inches between boxes
    # One padding for both rows, set so that the longest row fills the column.
    chars = max(sum(len(_tok_text(t)) for t in side["tokens"]) for _, side in rows)
    ntok = max(len(side["tokens"]) for _, side in rows)
    pad = (S.COL_W - 0.02 - chars * char_w - gap * (ntok - 1)) / (2 * ntok)
    row_h, foot_h = 0.84, 0.22  # inches
    fig = plt.figure(figsize=(S.COL_W, 2 * row_h + foot_h))
    for r, (label, side) in enumerate(rows):
        ax = fig.add_axes(
            [0, 1 - (r + 1) * row_h / (2 * row_h + foot_h), 1, row_h / (2 * row_h + foot_h)]
        )
        ax.set_xlim(0, S.COL_W)
        ax.set_ylim(0, row_h)
        ax.set_axis_off()
        toks = side["tokens"]
        first = min(t["reveal_fwd"] for t in toks)
        texts = [_tok_text(t) for t in toks]
        widths = [len(s) * char_w + 2 * pad for s in texts]
        total = sum(widths) + gap * (len(toks) - 1)
        x = (S.COL_W - total) / 2
        x0 = x
        ax.text(x, row_h - 0.01, label, fontsize=7, fontweight="bold", va="top", ha="left")
        ax.text(
            S.COL_W - x0,
            row_h - 0.01,
            f"“{side['word']}”",
            fontsize=7,
            va="top",
            ha="right",
            color=S.INK,
        )
        y0, h = 0.25, 0.25
        in_word_x = []
        for t, text, w in zip(toks, texts, widths, strict=True):
            in_word = t["in_word"]
            if in_word:
                in_word_x.append((x, x + w))
            ax.add_patch(
                plt.Rectangle(
                    (x, y0),
                    w,
                    h,
                    facecolor="#d0d0d0" if in_word else "white",
                    edgecolor=S.INK if in_word else S.OTHER,
                    linewidth=1.0 if in_word else 0.6,
                )
            )
            ax.text(
                x + w / 2,
                y0 + h / 2,
                text,
                ha="center",
                va="center",
                fontsize=fs,
                color=S.INK if in_word else S.MUTED,
                family="DejaVu Sans Mono",
            )
            ax.text(
                x + w / 2,
                y0 - 0.025,
                f"{t['reveal_fwd'] - first + 1}",
                ha="center",
                va="top",
                fontsize=7,
                fontweight="bold" if in_word else "normal",
                color=S.INK if in_word else S.MUTED,
            )
            x += w + gap
        if r == 0:
            # The positions left for the word between the committed context tokens.
            left, right = in_word_x[0][0], in_word_x[-1][1]
            yb = y0 + h + 0.035
            ax.plot(
                [left, left, right, right],
                [yb, yb + 0.03, yb + 0.03, yb],
                color=S.INK,
                linewidth=0.7,
            )
            ax.text(
                (left + right) / 2,
                yb + 0.045,
                f"{len(in_word_x)} positions left for a word of three tokens",
                fontsize=6.3,
                color=S.INK,
                ha="center",
                va="bottom",
            )
    fig.text(
        0.5,
        0.0,
        "Number under a token: forward pass that committed it (1 = first pass of the window).\n"
        "Shaded: the pieces of the word.",
        fontsize=6.3,
        color=S.MUTED,
        ha="center",
        va="bottom",
        linespacing=1.15,
    )
    return S.save(fig, "fig1-example", {})


def _tok_text(tok: dict) -> str:
    return tok["text"].replace("\n", " ").strip() or "·"


def write_all(reg: Registry) -> list[Path]:
    S.setup()
    out = [fig_dose(reg), fig_arms(reg), fig_languages(reg)]
    ex = fig_example(reg)
    return out + ([ex] if ex else [])
