# ruff: noqa: E501
"""Layout helpers for the results compendium, taken from the 2026-11-10 draft report
(`dllm-planners-analysis/reports/2026-11-10-cp0-cp1-draft/pdfkit.py`): a LaTeX-article look in reportlab
(Palatino Linotype, numbered sections, booktabs tables, rust boxes, bold "Figura N:" captions, centered
page numbers, a table of contents). Changes: a running header for a compendium (not a draft), coverage
tracking (the page of every figure and table), long tables that split across pages with a repeated
header, and a "Qué muestra / métricas" note under every figure and table."""

from __future__ import annotations

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    Image,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("Pala", str(FONTS / "pala.ttf")))
pdfmetrics.registerFont(TTFont("Pala-Bold", str(FONTS / "palab.ttf")))
pdfmetrics.registerFont(TTFont("Pala-Italic", str(FONTS / "palai.ttf")))
pdfmetrics.registerFont(TTFont("Pala-BoldItalic", str(FONTS / "palabi.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "consola.ttf")))
pdfmetrics.registerFont(TTFont("Mono-Bold", str(FONTS / "consolab.ttf")))
registerFontFamily(
    "Pala", normal="Pala", bold="Pala-Bold", italic="Pala-Italic", boldItalic="Pala-BoldItalic"
)
registerFontFamily("Mono", normal="Mono", bold="Mono-Bold", italic="Mono", boldItalic="Mono-Bold")

RUST = colors.HexColor("#b5452f")
INK = colors.HexColor("#111111")
GREY = colors.HexColor("#666666")
RULE = colors.HexColor("#bbbbbb")
PAGE_W, PAGE_H = A4
MARGIN_X = 2.4 * cm
TEXT_W = PAGE_W - 2 * MARGIN_X
HEADER = "Compendio de resultados, sin análisis · sin revisión humana salvo las aprobaciones de checkpoint · métrica de palabras rotas sin validar"


def _ps(name, **kw):
    base = {"embeddedHyphenation": 0, "uriWasteReduce": 0.25}
    base.update(kw)
    return ParagraphStyle(name, **base)


S = {
    "body": _ps(
        "body",
        fontName="Pala",
        fontSize=10.2,
        leading=13.8,
        alignment=TA_JUSTIFY,
        firstLineIndent=14,
        spaceAfter=3.2,
    ),
    "body0": _ps(
        "body0", fontName="Pala", fontSize=10.2, leading=13.8, alignment=TA_JUSTIFY, spaceAfter=3.2
    ),
    "bullet": _ps(
        "bullet",
        fontName="Pala",
        fontSize=10.2,
        leading=13.5,
        alignment=TA_JUSTIFY,
        leftIndent=16,
        bulletIndent=5,
        spaceAfter=1.8,
    ),
    "h1": _ps(
        "h1",
        fontName="Pala-Bold",
        fontSize=14.2,
        leading=18,
        spaceBefore=15,
        spaceAfter=7,
        keepWithNext=1,
    ),
    "h2": _ps(
        "h2",
        fontName="Pala-Bold",
        fontSize=11.6,
        leading=15,
        spaceBefore=10,
        spaceAfter=4.5,
        keepWithNext=1,
    ),
    "h3": _ps(
        "h3",
        fontName="Pala-BoldItalic",
        fontSize=10.4,
        leading=13.5,
        spaceBefore=7,
        spaceAfter=3,
        keepWithNext=1,
    ),
    "h1nonum": _ps(
        "h1nonum",
        fontName="Pala-Bold",
        fontSize=14.2,
        leading=18,
        spaceBefore=15,
        spaceAfter=7,
        keepWithNext=1,
    ),
    "title": _ps(
        "title", fontName="Pala-Bold", fontSize=18, leading=23, alignment=TA_CENTER, spaceAfter=3
    ),
    "subtitle": _ps("subtitle", fontName="Pala", fontSize=11.5, leading=15, alignment=TA_CENTER),
    "center": _ps("center", fontName="Pala", fontSize=11, leading=15, alignment=TA_CENTER),
    "caption": _ps(
        "caption",
        fontName="Pala",
        fontSize=9.0,
        leading=11.6,
        alignment=TA_LEFT,
        spaceBefore=3,
        spaceAfter=4,
    ),
    "left": _ps(
        "left", fontName="Pala", fontSize=10.2, leading=13.8, alignment=TA_LEFT, spaceAfter=3.2
    ),
    "th": _ps("th", fontName="Pala-Bold", fontSize=8.2, leading=9.9, alignment=TA_LEFT),
    "td": _ps("td", fontName="Pala", fontSize=8.2, leading=9.9, alignment=TA_LEFT),
    "tdmono": _ps("tdmono", fontName="Mono", fontSize=7.2, leading=9.0, alignment=TA_LEFT),
    "note": _ps(
        "note",
        fontName="Pala",
        fontSize=8.7,
        leading=11.1,
        alignment=TA_JUSTIFY,
        spaceBefore=2,
        spaceAfter=9,
        leftIndent=0,
    ),
    "boxh": _ps("boxh", fontName="Pala-Bold", fontSize=9.6, leading=12, textColor=colors.white),
    "boxb": _ps(
        "boxb", fontName="Pala", fontSize=9.6, leading=12.6, alignment=TA_JUSTIFY, spaceAfter=2.5
    ),
    "toc1": _ps("toc1", fontName="Pala-Bold", fontSize=10, leading=12.5, spaceBefore=4.5),
    "toc2": _ps("toc2", fontName="Pala", fontSize=9.4, leading=11.4, leftIndent=18),
}


class Doc(BaseDocTemplate):
    def __init__(self, path, **kw):
        super().__init__(
            str(path),
            pagesize=A4,
            leftMargin=MARGIN_X,
            rightMargin=MARGIN_X,
            topMargin=2.2 * cm,
            bottomMargin=2.1 * cm,
            **kw,
        )
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="f",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates([PageTemplate(id="p", frames=[frame], onPage=self._decorate)])

    def _decorate(self, canv, doc):
        canv.saveState()
        canv.setFont("Pala", 10)
        canv.setFillColor(INK)
        canv.drawCentredString(PAGE_W / 2, 1.3 * cm, str(doc.page))
        canv.setFont("Pala-Bold", 7.4)
        canv.setFillColor(RUST)
        canv.drawCentredString(PAGE_W / 2, PAGE_H - 1.2 * cm, HEADER)
        canv.setStrokeColor(RUST)
        canv.setLineWidth(0.4)
        canv.line(MARGIN_X, PAGE_H - 1.36 * cm, PAGE_W - MARGIN_X, PAGE_H - 1.36 * cm)
        canv.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and hasattr(flowable, "_toc"):
            level, text, key = flowable._toc
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (level, text, self.page, key))
        cov = getattr(flowable, "_cov", None)
        if cov is not None:
            cov["page"] = self.page


def toc():
    t = TableOfContents()
    t.levelStyles = [S["toc1"], S["toc2"]]
    t.dotsMinLevel = 1
    return t


_hkey = [0]


def heading(text, level=1, num=None):
    style = {1: S["h1"], 2: S["h2"], 3: S["h3"]}[level]
    label = f"{num}&nbsp;&nbsp;&nbsp;{text}" if num else text
    p = Paragraph(label, style)
    if level <= 2:
        _hkey[0] += 1
        toc_text = f"{num}&nbsp;&nbsp;{text}" if num else text
        p._toc = (level - 1, toc_text, f"h{_hkey[0]}")
    return p


def para(text, style="body"):
    return Paragraph(text, _roomy(text, S[style]))


def bullets(items, style="bullet"):
    return [Paragraph(t, S[style], bulletText="•") for t in items]


def box(title, paragraphs, width=TEXT_W):
    body = [Paragraph(p, S["boxb"]) for p in paragraphs]
    t = Table([[Paragraph(title, S["boxh"])], [body]], colWidths=[width])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), RUST),
                ("BOX", (0, 0), (-1, -1), 0.8, RUST),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, 0), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 3.5),
                ("TOPPADDING", (0, 1), (-1, 1), 6),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 5),
            ]
        )
    )
    return KeepTogether([Spacer(1, 4), t, Spacer(1, 7)])


def _roomy(text, style):
    """Subscripts overlap the next line at the table leading: give those paragraphs more room."""
    if "<sub>" in str(text):
        return ParagraphStyle(style.name + "-sub", parent=style, leading=style.leading * 1.4)
    return style


_TAG = re.compile(r"<[^>]+>")


def _longest(text, font, size):
    """Width of the longest unbreakable token of a cell (tags stripped)."""
    plain = html.unescape(_TAG.sub(" ", str(text)))
    if "name='Mono'" in str(text):
        font = "Mono"
    return max((stringWidth(tok, font, size) for tok in plain.split()), default=0.0)


def _fit_widths(widths, header, rows, th, td, mono, mono_cols, pad=6.5):
    """Widen columns whose longest word (header or cell) does not fit, taking the room from columns
    with slack, so that no word is split across lines."""
    need = []
    for j in range(len(widths)):
        n = _longest(header[j], th.fontName, th.fontSize)
        for r in rows:
            st = mono if j in mono_cols else td
            n = max(n, _longest(r[j], st.fontName, st.fontSize))
        need.append(min(n + pad, TEXT_W * 0.6))
    out = [max(w, n) for w, n in zip(widths, need, strict=True)]
    excess = sum(out) - TEXT_W
    if excess > 0:
        slack = [max(0.0, o - n) for o, n in zip(out, need, strict=True)]
        total_slack = sum(slack)
        if total_slack >= excess:
            out = [o - excess * s / total_slack for o, s in zip(out, slack, strict=True)]
        else:
            out = [o * TEXT_W / sum(out) for o in out]
    return out


_counters = {"fig": 0, "tab": 0}


def next_num(kind):
    _counters[kind] += 1
    return _counters[kind]


def btable(
    header,
    rows,
    widths,
    caption,
    note,
    cov,
    mono_cols=(),
    align_right=(),
    font=None,
    group_rows=(),
    bold_rows=(),
):
    """A booktabs table. `caption` goes above ("Tabla N: ..."), `note` (the "Qué muestra / métricas"
    paragraph) below. `cov` is a dict that receives "num" and, at layout time, "page". `group_rows`:
    row indices (0-based in `rows`) that get a thin rule above them."""
    th, td = S["th"], S["td"]
    mono = S["tdmono"]
    if font:
        th = ParagraphStyle("thx", parent=th, fontSize=font, leading=font * 1.2)
        td = ParagraphStyle("tdx", parent=td, fontSize=font, leading=font * 1.2)
        mono = ParagraphStyle("monox", parent=mono, fontSize=font * 0.88, leading=font * 1.2)
    tdr = ParagraphStyle("tdr", parent=td, alignment=2)
    thr = ParagraphStyle("thr", parent=th, alignment=2)
    tdb = ParagraphStyle("tdb", parent=td, fontName="Pala-Bold")
    tdbr = ParagraphStyle("tdbr", parent=tdr, fontName="Pala-Bold")
    data = [[Paragraph(h, thr if j in align_right else th) for j, h in enumerate(header)]]
    for i, r in enumerate(rows):
        b = i in bold_rows
        data.append(
            [
                Paragraph(
                    str(c),
                    _roomy(
                        c,
                        mono
                        if j in mono_cols
                        else ((tdbr if b else tdr) if j in align_right else (tdb if b else td)),
                    ),
                )
                for j, c in enumerate(r)
            ]
        )
    total = sum(widths)
    widths = _fit_widths(
        [w * TEXT_W / total for w in widths], header, rows, th, td, mono, mono_cols
    )
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.45, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 2.6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2.6),
    ]
    for g in group_rows:
        if g > 0:
            style.append(("LINEABOVE", (0, g + 1), (-1, g + 1), 0.3, RULE))
    t.setStyle(TableStyle(style))
    n = next_num("tab")
    cov["num"] = n
    cap = Paragraph(f"<b>Cuadro {n}.</b> {caption}", _roomy(caption, S["caption"]))
    cap._cov = cov
    out = [cap, t]
    if note:
        out.append(Paragraph(note, _roomy(note, S["note"])))
    else:
        out.append(Spacer(1, 9))
    if len(rows) < 30:
        return [KeepTogether(out)]
    return [CondPageBreak(6 * cm), *out]


def figure(path, caption, note, cov, width=TEXT_W, max_h=None):
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w, h = im.size
    max_h = max_h or 15.5 * cm
    height = width * h / w
    if height > max_h:
        width, height = max_h * w / h, max_h
    img = Image(str(path), width=width, height=height)
    n = next_num("fig")
    cov["num"] = n
    cap = Paragraph(f"<b>Figura {n}.</b> {caption}", S["caption"])
    cap._cov = cov
    return [
        KeepTogether(
            [
                Spacer(1, 4),
                img,
                cap,
                Paragraph(note, S["note"]) if note else Spacer(1, 9),
            ]
        )
    ]
