"""Shared style of the paper's figures.

One encoding for the two languages in every figure, readable without colour:
- Spanish: dark blue, solid line, filled marker.
- English: orange, dashed line, open marker.
The pair passes the dataviz validator on a white surface (validate_palette.js
"#1b4f9c,#d9730d" --mode light: CVD worst pair dE 28.3, normal vision dE 36.4, contrast >= 3:1);
the blue is darker than the orange, so the two also differ in a grayscale print.
Sizes follow the ACL template: column 7.7 cm, text width 16 cm.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
COL_W = 3.03  # inches, one ACL column (7.7 cm)
FULL_W = 6.30  # inches, ACL text width (16 cm)

ES = {
    "color": "#1b4f9c",
    "linestyle": "-",
    "marker": "o",
    "markerfacecolor": "#1b4f9c",
    "label": "Spanish",
}
EN = {
    "color": "#d9730d",
    "linestyle": (0, (4, 2)),
    "marker": "o",
    "markerfacecolor": "white",
    "label": "English",
}
LANG = {"es": ES, "en": EN}
INK = "#222222"
GRID = "#d9d9d9"
MUTED = "#6b6b6b"
OTHER = "#8a8a8a"  # languages other than Spanish and English: grey, never a language colour


def setup() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Times New Roman",
                "Times",
                "Nimbus Roman",
                "STIXGeneral",
                "DejaVu Serif",
            ],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.axisbelow": True,
            "lines.linewidth": 1.3,
            "lines.markersize": 4.5,
            "lines.markeredgewidth": 1.0,
            "legend.frameon": False,
            "pdf.fonttype": 42,  # embed TrueType fonts (ACL asks for embedded fonts)
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def errbar(ax, x, y, lo, hi, lang: str, *, horizontal: bool = False, **kw) -> None:
    """One point with its 95% interval in the language's encoding."""
    st = LANG[lang]
    style = dict(
        color=st["color"],
        marker=st["marker"],
        markerfacecolor=st["markerfacecolor"],
        markeredgecolor=st["color"],
        linestyle="none",
        elinewidth=1.0,
        capsize=1.8,
        capthick=0.8,
        zorder=3,
    )
    style.update(kw)
    if horizontal:
        ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], **style)
    else:
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], **style)


def save(fig, name: str, keys: Mapping[str, float]) -> Path:
    """Write figures/<name>.pdf and the sidecar <name>.json with the registry keys drawn."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / f"{name}.pdf"
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    (FIG_DIR / f"{name}.json").write_text(
        json.dumps(
            {"figure": name, "keys": {k: float(v) for k, v in sorted(keys.items())}}, indent=1
        )
        + "\n",
        encoding="utf-8",
    )
    return out


class Drawn(dict):
    """Collects the registry values a figure draws: `d(reg, key)` returns and records one."""

    def __call__(self, reg, key: str) -> float:
        value = reg.value(key)
        self[key] = value
        return value
