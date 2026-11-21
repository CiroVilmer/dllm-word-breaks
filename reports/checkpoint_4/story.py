# ruff: noqa: E501
"""The story accumulator: headings, paragraphs, boxes, tables and figures, each table and figure with
its source files under the caption."""

from __future__ import annotations

from xml.sax.saxutils import escape

from data import path
from pdfkit import TEXT_W, box, btable, bullets, figure, heading, para
from reportlab.platypus import KeepTogether, PageBreak, Spacer

ST: list = []
_pending: list = []
M = "<i>[medido]</i>"
H = "<i>[hipótesis]</i>"
F = "<i>[fuente: preregistración]</i>"


def mono(s, size=8.2):
    return f"<font name='Mono' size='{size}'>{escape(str(s))}</font>"


def src_line(sources):
    files = ", ".join(mono(s.replace("results/comparison-final/", ""), 7.0) for s in sources)
    return f"<font color='#555555' size='7.6'>Fuente: {files}</font>"


def _flush_heading():
    while _pending:
        ST.append(_pending.pop(0))


def sec(text, num, level=1, newpage=True):
    _flush_heading()
    if level == 1 and newpage and ST:
        ST.append(PageBreak())
    _pending.append(heading(text, level, num))


def _push(flowables):
    if _pending:
        first, *rest = flowables
        ST.append(KeepTogether([*_pending, first]))
        _pending.clear()
        ST.extend(rest)
    else:
        ST.extend(flowables)


def P(text, style="body"):
    _push([para(text, style)])


def B(items):
    _push(bullets(items))


def BOX(title, paragraphs):
    _push([box(title, paragraphs)])


def TAB(header, rows, widths, caption, sources, note="", **kw):
    cap = f"{caption}<br/>{src_line(sources)}" if sources else caption
    _push(btable(header, rows, widths, cap, note, {}, **kw))


def FIG(rel, caption, note="", sources=None, width=TEXT_W, max_h=None):
    sources = sources or [rel]
    cap = f"{caption}<br/>{src_line(sources)}"
    _push(figure(path(rel), cap, note, {}, width=width, max_h=max_h))


def SP(h=6):
    ST.append(Spacer(1, h))


def done():
    _flush_heading()
    return ST
