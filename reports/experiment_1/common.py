# ruff: noqa: E501
"""Shared state of the build: the story, headings, tables, figures, and the numbers each table prints
(kept in memory for check_numbers.py, which rebuilds the story and compares with the sources and the PDF)."""

from __future__ import annotations

from xml.sax.saxutils import escape

import registry
from ctx import Ctx
from pdfkit import TEXT_W, btable, bullets, figure, heading, para
from reportlab.platypus import CondPageBreak, KeepTogether, PageBreak, Paragraph

X = Ctx()
ST: list = []
PENDING: list = []
ITEMS: list[
    dict
] = []  # every figure, table and text block, with its sources and the numbers it prints
_MARK = [0]

CK0 = "results/comparison-final/checkpoint-0"
CK1 = "results/comparison-final/checkpoint-1"
CK2 = "results/comparison-final/checkpoint-2"
PROMPT = "specs/comparison_experiment/worker/prompt-final.md"
DET1 = "a6ddd6e"  # commit with the checkpoint 0 summaries scored by detector det1 (before the rescoring)

M = "<i>[medido]</i>"
H = "<i>[hipótesis]</i>"


def mono(s, size=8.2):
    return f"<font name='Mono' size='{size}'>{escape(s)}</font>"


def esc(s):
    return escape(str(s))


def short(path):
    return path.replace("results/comparison-final/", "").replace("specs/comparison_experiment/", "")


def src_line(sources):
    files = ", ".join(mono(short(s), 7.2) for s in sources)
    return f"<font color='#555555' size='7.8'>Fuente: {files}</font>"


def reset():
    import pdfkit

    X.__init__()
    ST.clear()
    PENDING.clear()
    ITEMS.clear()
    _MARK[0] = 0
    pdfkit._counters.update({"fig": 0, "tab": 0})
    pdfkit._hkey[0] = 0


def _take_numbers():
    """The numbers printed since the last call belong to the block being added now."""
    used = X.used[_MARK[0] :]
    _MARK[0] = len(X.used)
    return used


def add(*items):
    for it in items:
        if isinstance(it, list):
            if not it:
                continue
            if PENDING:
                h = PENDING.pop()
                first = it[0]
                if isinstance(first, CondPageBreak) and len(it) > 1:
                    ST.append(first)
                    ST.append(KeepTogether([h, it[1]]))
                    ST.extend(it[2:])
                    continue
                if isinstance(first, KeepTogether):
                    ST.append(KeepTogether([h, *first._content]))
                else:
                    ST.append(h)
                    ST.append(first)
                ST.extend(it[1:])
            else:
                ST.extend(it)
            continue
        if PENDING:
            h = PENDING.pop()
            if isinstance(it, Paragraph) and getattr(it, "_hd", False):
                ST.append(h)
            elif isinstance(it, KeepTogether):
                it = KeepTogether([h, *it._content])
            else:
                it = KeepTogether([h, it])
        if isinstance(it, Paragraph) and getattr(it, "_hd", False):
            PENDING.append(it)
        else:
            ST.append(it)


def sec(text, num, level=1):
    X.section = f"{num} {text}"
    if level == 1 and str(num) != "1":
        while PENDING:
            ST.append(PENDING.pop())
        ST.append(PageBreak())
    p = heading(text, level, num)
    p._hd = True
    add(p)


def P(text, style="body"):
    ITEMS.append({"kind": "text", "section": X.section, "numbers": _take_numbers()})
    add(para(text, style))


def B(items):
    ITEMS.append({"kind": "text", "section": X.section, "numbers": _take_numbers()})
    add(bullets(items))


def table(header, rows, widths, caption, sources, note="", **kw):
    """A table: caption above with its source files, an optional one- or two-line note below."""
    cov = {
        "kind": "table",
        "section": X.section,
        "paths": list(sources),
        "title": caption,
        "numbers": _take_numbers(),
    }
    ITEMS.append(cov)
    cap = f"{caption}<br/>{src_line(sources)}" if sources else caption
    add(btable(header, rows, widths, cap, note, cov, **kw))


def fig(path, caption, note="", sources=None, width=TEXT_W, max_h=None, page=False):
    """A figure. page=True: on a page of its own, as tall as the page allows."""
    sources = sources or [path]
    cov = {
        "kind": "png",
        "section": X.section,
        "paths": [path, *[s for s in sources if s != path]],
        "title": caption,
        "numbers": _take_numbers(),
    }
    ITEMS.append(cov)
    cap = f"{caption}<br/>{src_line(sources)}"
    if page:
        while PENDING:
            ST.append(PENDING.pop())
        ST.append(PageBreak())
        max_h = 20.5 * 28.35
    add(figure(registry.path_of(path), cap, note, cov, width=width, max_h=max_h))
    if page:
        ST.append(PageBreak())


def cnt(file, **where):
    """Number of data rows of a CSV file."""
    return X.num({"t": "csvcount", "file": file, "where": {k: str(v) for k, v in where.items()}}, 0)
