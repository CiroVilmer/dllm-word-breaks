# ruff: noqa: E501
"""Builds the Spanish results report of the paper gap runs (H2, H3 and H4, five languages). Run from
the repository root after figures.py:

    uv run --no-project --with reportlab --with pillow python reports/paper_gaps/build_pdf.py

Every number printed in the PDF is read at build time through one of these registered helpers, which
check_numbers.py replays from the source files with its own reader and formatter:
- csv / csvrow: one cell of a named CSV, selected by column values or by row index;
- label: a text label of a CSV cell, mapped to Spanish (yes -> sí);
- lit: a literal that must occur in a named text file (RESULT.md, RUNLOG.md, the preregistrations,
  table 37, the setup log); the value is printed as written there;
- json / jcount: a scalar of a JSON file (dotted path), and how many entries of a JSON map with a
  prefix are identical (first_diff_token is None);
- count: rows of a CSV that match column values (items.csv);
- calc: a named formula over registered inputs (the formulas are written again in check_numbers.py);
- konst: the price assumption of this report.
Layout from reports/experiment_1/pdfkit.py (read-only import, as in the ft-es reports).
Labels: [medido] measured by us, [fuente: ...] read from a named file, [hipótesis], [exploratorio],
[no previsto]. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "reports" / "experiment_1"))

import pdfkit  # noqa: E402

pdfkit.HEADER = "Huecos del paper · resultados de las corridas (H2, H3, H4) · sin revisión humana"

from pdfkit import TEXT_W, box, bullets, figure, heading, para  # noqa: E402
from pdfkit import Doc as _PdfkitDoc  # noqa: E402
from pdfkit import btable as _btable  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Spacer  # noqa: E402

TABLES: list[dict] = []  # every table's cell strings, in document order (the checker reads them)


class Doc(_PdfkitDoc):
    """pdfkit's document with the page footer written as «Página N», so the checker can take the footer out by
    its text (one per page) and not by its position or by a number that happens to be last on the page."""

    def _decorate(self, canv, doc):
        canv.saveState()
        canv.setFont("Pala", 10)
        canv.setFillColor(pdfkit.INK)
        canv.drawCentredString(pdfkit.PAGE_W / 2, 1.3 * cm, f"Página {doc.page}")
        canv.setFont("Pala-Bold", 7.4)
        canv.setFillColor(pdfkit.RUST)
        canv.drawCentredString(pdfkit.PAGE_W / 2, pdfkit.PAGE_H - 1.2 * cm, pdfkit.HEADER)
        canv.setStrokeColor(pdfkit.RUST)
        canv.setLineWidth(0.4)
        canv.line(
            pdfkit.MARGIN_X,
            pdfkit.PAGE_H - 1.36 * cm,
            pdfkit.PAGE_W - pdfkit.MARGIN_X,
            pdfkit.PAGE_H - 1.36 * cm,
        )
        canv.restoreState()


def _plain(c) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", str(c).replace("<br/>", "\n")))


def btable(header, rows, widths, caption, note, cov, *args, **kwargs):
    """pdfkit.btable, recording the cells as they are printed."""
    out = _btable(header, rows, widths, caption, note, cov, *args, **kwargs)
    TABLES.append(
        {
            "num": cov["num"],
            "cells": [[_plain(h) for h in header]] + [[_plain(c) for c in r] for r in rows],
        }
    )
    return out


PDF = HERE / "huecos-paper-resultados.pdf"
FIGS = "reports/paper_gaps/figures"
RES = "results/paper-gaps/RESULT.md"
C3R = "results/ft-es/checkpoint-3/RESULT.md"
PRE = "specs/paper_gaps/preregistration.md"
PRE_FT = "specs/ft_es_experiment/preregistration.md"
LOG = "results/paper-gaps/RUNLOG.md"
DRV_OLD = "results/comparison-final/checkpoint-1/launch-env.txt"
T37 = "results/comparison-final/checkpoint-1/tables/table37.md"
TAU = "results/ft-es/checkpoint-3/tables/report-20261210T001403Z"
TPTS = f"{TAU}/mgsm-es_e2_points.csv"
TOVL = f"{TAU}/mgsm-es_e2_overlap.csv"
C3SUM = "results/ft-es-c3-tau/summary_broken_words_v2.csv"
C3IT = "results/ft-es-c3-tau/items.csv"
C1SUM = "results/ft-es-c1-mgsm-es/summary_broken_words_v2.csv"
C1IT = "results/ft-es-c1-mgsm-es/items.csv"
HN = "results/paper-gaps/h4/nemotron-labs-diffusion-3b"
HV = "results/paper-gaps/h4/fast-dllm-v2-7b"
RSBS = "results/paper-gaps/h4/replicates/rates_side_by_side.csv"
RJ_FK1 = "results/paper-gaps/h4/replicates/fast-dllm-v2-k1-b16.json"
RJ_FK4 = "results/paper-gaps/h4/replicates/fast-dllm-v2-k4-b16.json"
RJ_NK4 = "results/paper-gaps/h4/replicates/nemotron-k4-b32.json"
H2K2 = "results/paper-gaps/h2/replicate-k2.json"
H2P = "results/paper-gaps/h2/replicate-pard.json"
H3 = {m: f"results/paper-gaps/h3/replicate-{m.lower()}.json" for m in ("M0", "M1", "M2")}
IT_H2 = "results/gap-h2-mgsm/items.csv"
IT_H3 = "results/gap-h3-ftes-rep/items.csv"
IT_HN = "results/gap-h4-nemo-mgsm5/items.csv"
IT_HV = "results/gap-h4-v2-mgsm5/items.csv"
NEMO = "nemotron-labs-diffusion-3b"
MDL_C3 = {"M0": NEMO, "M1": f"{NEMO}-ft-m1", "M2": f"{NEMO}-ft-m2"}
NEMO_A = "results/nemo-a-mgsm/items.csv"
CP1_ITEMS = "results/cp1-main-mgsm/items.csv"
CP3_ITEMS = "results/cp3-dllm-mgsm/items.csv"
CP4_ITEMS = "results/cp4-dllm-mgsm/items.csv"
C3_ITEMS = "results/ft-es-c3-tau/items.csv"
C1_ITEMS = "results/ft-es-c1-mgsm-es/items.csv"
RATE = 0.85  # USD per L4-hour: an assumption of this report, not a measured price
M = "<i>[medido]</i>"
H = "<i>[hipótesis]</i>"
NP = "<i>[no previsto]</i>"
X = "<i>[exploratorio]</i>"
MODELS = ("M0", "M1", "M2")
LABEL = {"yes": "sí", "no": "no", "reverse": "invertido", "inconclusive": "no concluyente"}
TAU_CELL = {
    "0.95": "M0@tau0.95",
    "0.9": "M0",
    "0.8": "M0@tau0.8",
    "0.7": "M0@tau0.7",
    "0.6": "M0@tau0.6",
    "0.55": "M0@tau0.55",
}

# ---------------------------------------------------------------- registry
REG: list[dict] = []
_cache: dict[tuple, object] = {}


def _rows(rel: str) -> list[dict]:
    key = ("csv", rel)
    if key not in _cache:
        with open(ROOT / rel, encoding="utf-8", newline="") as fh:
            _cache[key] = list(csv.DictReader(fh))
    return _cache[key]  # type: ignore[return-value]


def _json(rel: str) -> dict:
    key = ("json", rel)
    if key not in _cache:
        _cache[key] = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    return _cache[key]  # type: ignore[return-value]


def _txt(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def pick(rel: str, sel: dict) -> dict:
    hit = [r for r in _rows(rel) if all(r[k] == v for k, v in sel.items())]
    if len(hit) != 1:
        raise SystemExit(f"{rel}: {len(hit)} rows match {sel}")
    return hit[0]


def es(x: float, d: int) -> str:
    """Spanish number: decimal comma, thousands dot, true minus sign, no negative zero."""
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s.replace("-", "−")


def fmt(x, kind: str) -> str:
    """kinds: f1..f4 (decimals), int, p1 (proportion x 100, 1 decimal), g (no trailing zeros),
    label (CSV text mapped to Spanish), str (verbatim); a trailing s adds a sign."""
    if kind == "str":
        return str(x)
    if kind == "label":
        return LABEL[str(x)]
    if kind == "g":
        return f"{float(x):g}".replace(".", ",").replace("-", "−")
    signed = kind.endswith("s")
    k = kind[:-1] if signed else kind
    if k == "int":
        v, d = float(round(float(x))), 0
    elif k == "p1":
        v, d = 100 * float(x), 1
    else:
        v, d = float(x), int(k[1:])
    s = es(v, d)
    if signed and not s.startswith("−") and round(v, d) != 0:
        s = "+" + s
    return s


def cell(rel: str, col: str, kind: str, **sel) -> str:
    """One CSV cell selected by column values, registered."""
    s = fmt(pick(rel, sel)[col], kind)
    REG.append({"type": "csv", "src": rel, "sel": sel, "col": col, "kind": kind, "text": s})
    return s


def cellrow(rel: str, col: str, kind: str, index: int) -> str:
    """One CSV cell selected by its 0-based data-row index, registered."""
    s = fmt(_rows(rel)[index][col], kind)
    REG.append({"type": "csvrow", "src": rel, "index": index, "col": col, "kind": kind, "text": s})
    return s


def label(rel: str, col: str, **sel) -> str:
    s = fmt(pick(rel, sel)[col], "label")
    REG.append({"type": "label", "src": rel, "sel": sel, "col": col, "text": s})
    return s


def ci(rel: str, cols: tuple[str, str, str], kind: str, sep: str, **sel) -> str:
    """Value and CI from one row, 'value<sep>[lo; hi]'."""
    v, lo, hi = (cell(rel, c, kind, **sel) for c in cols)
    return f"{v}{sep}[{lo}; {hi}]"


NUM_RE = r"[+\-−]?\d+(?:[.,]\d+)*"
STR_RE = r"[\w.]+"


def passage(rel: str, needle: str, slot: str, kind: str) -> tuple[str, str, str]:
    """The value that stands in the slot of `needle` in the file, extracted from the file: returns
    (raw value, prefix, suffix). `slot` is the first occurrence of its text in `needle`; the value
    is whatever the file holds there, never a copy of the caller's text."""
    if slot not in needle:
        raise SystemExit(f"{rel}: slot {slot!r} is not in the passage {needle!r}")
    i = needle.index(slot)
    prefix, suffix = needle[:i], needle[i + len(slot) :]
    rx = (
        re.escape(prefix)
        + "(?P<v>"
        + (STR_RE if kind == "str" else NUM_RE)
        + ")"
        + re.escape(suffix)
    )
    hits = {m.group("v") for m in re.finditer(rx, _txt(rel))}
    if not hits:
        raise SystemExit(f"{rel}: passage not found: {needle!r}")
    if len(hits) != 1:
        raise SystemExit(f"{rel}: passage {needle!r} holds several values {sorted(hits)}")
    return hits.pop(), prefix, suffix


def num_of(raw: str) -> float:
    return float(raw.replace("−", "-").replace("+", "").replace(",", ""))


def lit(rel: str, needle: str, slot: str, kind: str) -> str:
    """A literal of the text file: `needle` is the passage, `slot` the part of it that is the number.
    The printed value is the number the file holds in that slot."""
    raw, prefix, suffix = passage(rel, needle, slot, kind)
    s = raw if kind == "str" else fmt(num_of(raw), kind)
    REG.append(
        {"type": "lit", "src": rel, "prefix": prefix, "suffix": suffix, "kind": kind, "text": s}
    )
    return s


def ident(rel: str, token: str) -> str:
    """A decoder identifier (a setting name such as ptau0.9-b32), printed verbatim; it must occur in the
    source file. Identifiers are names, not measured values, so they are not parsed as numbers."""
    if token not in _txt(rel):
        raise SystemExit(f"{rel}: identifier not found: {token!r}")
    REG.append({"type": "ident", "src": rel, "token": token, "text": token})
    return token


def jval(rel: str, path: str, kind: str) -> str:
    v = _json(rel)
    for part in path.split("."):
        v = v[part]
    s = fmt(v, kind)
    REG.append({"type": "json", "src": rel, "path": path, "kind": kind, "text": s})
    return s


def jcount(rel: str, prefix: str, kind: str = "int") -> str:
    """Items whose key starts with `prefix` and whose first_diff_token is None (identical outputs)."""
    n = sum(
        1 for k, v in _json(rel)["first_diff_token"].items() if k.startswith(prefix) and v is None
    )
    s = fmt(n, kind)
    REG.append({"type": "jcount", "src": rel, "prefix": prefix, "kind": kind, "text": s})
    return s


def count(rel: str, kind: str = "int", **sel) -> str:
    """Rows of a CSV that match all column values."""
    n = sum(1 for r in _rows(rel) if all(r[k] == v for k, v in sel.items()))
    s = fmt(n, kind)
    REG.append({"type": "count", "src": rel, "sel": sel, "kind": kind, "text": s})
    return s


def konst(name: str, value: float, kind: str) -> str:
    s = fmt(value, kind)
    REG.append({"type": "konst", "name": name, "value": value, "kind": kind, "text": s})
    return s


def _ref(spec: tuple) -> float:
    """One input of a calc, read from its source (same rules as check_numbers)."""
    tag = spec[0]
    if tag == "csv":
        return float(pick(spec[1], spec[3])[spec[2]])
    if tag == "csvrow":
        return float(_rows(spec[1])[spec[3]][spec[2]])
    if tag == "lit":
        rx = re.escape(spec[2]) + "(?P<v>" + NUM_RE + ")" + re.escape(spec[3])
        hits = {m.group("v") for m in re.finditer(rx, _txt(spec[1]))}
        if len(hits) != 1:
            raise SystemExit(f"{spec[1]}: calc input passage gives {sorted(hits)}")
        return num_of(hits.pop())
    if tag == "konst":
        return float(spec[2])
    if tag == "count":
        return float(sum(1 for r in _rows(spec[1]) if all(r[k] == v for k, v in spec[2].items())))
    raise ValueError(tag)


FORMULAS = {
    "pct_change": lambda v: 100 * (v[1] / v[0] - 1),  # from a = v[0] to b = v[1], in percent
    "sum": lambda v: sum(v),  # word breaks = non_word + splice; total seconds; total samples
    "hours": lambda v: sum(v) / 3600,  # seconds to hours (3600 s per hour)
    "usd": lambda v: v[0] * v[1],  # hours x rate
}


def calc(name: str, inputs: list[tuple], kind: str) -> str:
    s = fmt(FORMULAS[name]([_ref(i) for i in inputs]), kind)
    REG.append(
        {"type": "calc", "name": name, "inputs": [list(i) for i in inputs], "kind": kind, "text": s}
    )
    return s


def csv_in(rel: str, col: str, **sel) -> tuple:
    return ("csv", rel, col, sel)


def lit_in(rel: str, needle: str, slot: str) -> tuple:
    _raw, prefix, suffix = passage(rel, needle, slot, "num")
    return ("lit", rel, prefix, suffix)


def count_in(rel: str, **sel) -> tuple:
    return ("count", rel, sel)


def konst_in(name: str, value: float) -> tuple:
    return ("konst", name, value)


def _idx(rel: str, cellname: str) -> int:
    for i, r in enumerate(_rows(rel)):
        if r["cell"] == cellname:
            return i
    raise SystemExit(f"{rel}: no cell {cellname}")


# ---------------------------------------------------------------- report
TITLE = "Huecos del paper: resultados de las corridas H2, H3 y H4"


# ---------------------------------------------------------------- section 2: raw results
RAW = "reports/paper_gaps/data/raw_results.csv"
LANGS5 = ("es", "en", "de", "fr", "ru")
PANEL = {"nemotron": "Nemotron-Labs-Diffusion-3B", "fast": "Fast-dLLM v2 7B"}


def _raw_block(block: str) -> list[str]:
    """Row labels of a block, ordered by their realized parallelism (mean tokens per forward over
    the row's languages); the sweep block keeps the file's order (τ 0.95 down to 0.55)."""
    rows = _rows(RAW)
    labels: list[str] = []
    for r in rows:
        if r["block"] == block and r["row"] not in labels:
            labels.append(r["row"])
    if block != "m0sweep":
        order = {r["row"]: float(r["row_tpf_order"]) for r in rows if r["block"] == block}
        labels.sort(key=lambda lb: order[lb])
    return labels


def _raw_has(block: str, row: str, lang: str) -> bool:
    return any(r["block"] == block and r["row"] == row and r["lang"] == lang for r in _rows(RAW))


def _raw_src(block: str, row: str, lang: str) -> str:
    return next(
        r for r in _rows(RAW) if r["block"] == block and r["row"] == row and r["lang"] == lang
    )["acc_source"]


def _raw_cells_wb(block: str, row: str) -> list[str]:
    out = []
    for lang in LANGS5:
        if not _raw_has(block, row, lang):
            out.append("—")
            continue
        sel = {"block": block, "row": row, "lang": lang}
        v = cell(RAW, "wb_per_100", "f2", **sel)
        lo = cell(RAW, "wb_ci_low", "f2", **sel)
        hi = cell(RAW, "wb_ci_high", "f2", **sel)
        tp = cell(RAW, "tpf_mean", "f2", **sel)
        out.append(f"{v}<br/>[{lo}; {hi}]<br/>tpf {tp}")
    return out


def _raw_cells_acc(block: str, row: str) -> list[str]:
    out = []
    for lang in LANGS5:
        if not _raw_has(block, row, lang):
            out.append("—")
            continue
        sel = {"block": block, "row": row, "lang": lang}
        v = cell(RAW, "acc_mean", "f3", **sel)
        out.append(v + ("†" if _raw_src(block, row, lang).startswith("recomputed") else ""))
    return out


def raw_section(cov: dict) -> list:
    """Section 2: per model and language, word breaks per 100 words with its 95 % CI and the realized
    tokens per forward, and MGSM accuracy, one table per model with the sweep block of M0 at the end.
    Values come from data/raw_results.csv (written by raw_results.py, from the items files)."""
    n_boot = lit(RES, "10,000 resamples, seed 0", "10,000", "int")
    tau = {
        "A10": ident(NEMO_A, "ptau1.0-b32"),
        "A09": ident(NEMO_A, "ptau0.9-b32"),
        "C4_10": ident(CP4_ITEMS, "ptau1.0-b16"),
        "C1_09": ident(CP1_ITEMS, "tau0.9-b16"),
        "C3_09": ident(CP3_ITEMS, "ptau0.9-b16"),
        "S095": ident(C3_ITEMS, "ptau0.95-b32"),
        "S08": ident(C3_ITEMS, "ptau0.8-b32"),
        "S07": ident(C3_ITEMS, "ptau0.7-b32"),
        "S06": ident(C3_ITEMS, "ptau0.6-b32"),
        "S055": ident(C3_ITEMS, "ptau0.55-b32"),
        "S09": ident(C1_ITEMS, "ptau0.9-b32"),
    }
    n_scored_ru = cell(RAW, "n_scored", "int", block="fast", row="top-k k = 1 (k1-b16)", lang="ru")
    n_items = lit(RES, "n = 200 problems per language", "200", "int")
    n_missing_ru = lit(RES, "36 of 200 answers have no scored word", "36", "int")
    k1_cp1_es = cell(
        RAW, "wb_per_100", "f2", block="note", row="top-k k = 1 (k1-b16), cp1-main-mgsm", lang="es"
    )
    k1_gap_es = cell(RAW, "wb_per_100", "f2", block="fast", row="top-k k = 1 (k1-b16)", lang="es")

    def rlabel(block: str, row: str) -> str:
        table = {
            ("nemotron", "AR (ar-b32)"): "AR, modo autorregresivo",
            ("nemotron", "L2R τ 1.0 (ptau1.0-b32)"): f"L2R ({tau['A10']})",
            ("nemotron", "top-k k = 1 (k1-b32)"): "top-k, k = 1",
            ("nemotron", "top-k k = 2 (k2-b32)"): "top-k, k = 2",
            ("nemotron", "PARD τ 0.9 (ptau0.9-b32)"): f"PARD ({tau['A09']})",
            ("nemotron", "top-k k = 4 (k4-b32)"): "top-k, k = 4",
            ("fast", "L2R τ 1.0 (ptau1.0-b16)"): f"L2R ({tau['C4_10']})",
            ("fast", "top-k k = 1 (k1-b16)"): "top-k, k = 1",
            ("fast", "top-k k = 2 (k2-b16)"): "top-k, k = 2",
            ("fast", "threshold τ 0.9 (tau0.9-b16)"): f"umbral ({tau['C1_09']})",
            ("fast", "PARD τ 0.9 (ptau0.9-b16)"): f"PARD ({tau['C3_09']})",
            ("fast", "top-k k = 4 (k4-b16)"): "top-k, k = 4",
            ("fast", "top-k k = 8 (k8-b16)"): "top-k, k = 8",
            (
                "reference",
                "Qwen2.5-7B-Instruct AR (ar-gen-b16)",
            ): "Qwen2.5-7B-Instruct, AR (referencia)",
            ("m0sweep", "M0 PARD τ 0.95"): f"M0 PARD ({tau['S095']})",
            ("m0sweep", "M0 PARD τ 0.9"): f"M0 PARD ({tau['S09']}), checkpoint 1",
            ("m0sweep", "M0 PARD τ 0.8"): f"M0 PARD ({tau['S08']})",
            ("m0sweep", "M0 PARD τ 0.7"): f"M0 PARD ({tau['S07']})",
            ("m0sweep", "M0 PARD τ 0.6"): f"M0 PARD ({tau['S06']})",
            ("m0sweep", "M0 PARD τ 0.55"): f"M0 PARD ({tau['S055']})",
        }
        return table[(block, row)]

    st: list = []
    st.append(heading("Resultados crudos (sin restas)", 1, "2"))
    st.append(
        para(
            "Valores de cada celda tal como salen de las corridas, sin restas ni diferencias. "
            "Palabras rotas = non_word + splice por 100 palabras (Zipf τ 1,5, duplicados fuera), con la misma "
            "definición y el mismo cálculo por celda que <i>analysis/gap_h4.py</i>: la función de la herramienta se "
            "reutiliza sobre cada <i>items.csv</i>, no se reimplementa. El IC 95 % es bootstrap sobre ítems "
            f"({n_boot} remuestreos, semilla 0). Tokens por forward realizados = media por ítem de <i>tpf_content</i>. "
            "Las filas están ordenadas por su paralelismo realizado (media de sus lenguas), no por el nombre del decodificador. "
            "Top-k con k = 1 aparece antes que AR y L2R porque sus tokens por forward realizados son menores que los de ellas. "
            f"{M} Los valores son de corridas distintas: ver las notas."
        )
    )
    for block_model in ("nemotron", "fast"):
        rows_main = _raw_block(block_model)
        ref = [row for row in _raw_block("reference")] if block_model == "fast" else []
        sweep = _raw_block("m0sweep") if block_model == "nemotron" else []
        wb_rows = []
        acc_rows = []
        group = []
        for row in rows_main:
            wb_rows.append([rlabel(block_model, row)] + _raw_cells_wb(block_model, row))
            acc_rows.append([rlabel(block_model, row)] + _raw_cells_acc(block_model, row))
        if ref:
            group.append(len(wb_rows))
            for row in ref:
                wb_rows.append([rlabel("reference", row)] + _raw_cells_wb("reference", row))
                acc_rows.append([rlabel("reference", row)] + _raw_cells_acc("reference", row))
        if sweep:
            group.append(len(wb_rows))
            for row in sweep:
                wb_rows.append([rlabel("m0sweep", row)] + _raw_cells_wb("m0sweep", row))
                acc_rows.append([rlabel("m0sweep", row)] + _raw_cells_acc("m0sweep", row))
        head = ["Decodificador", "es", "en", "de", "fr", "ru"]
        if block_model == "nemotron":
            src_note = (
                "Fuentes por fila: AR, L2R, k = 2 y PARD (es, en): <i>nemo-a-mgsm</i>; AR y PARD (de, fr, ru): <i>nemo-b-mgsm11</i>; "
                "k = 1 y k = 4 (cinco lenguas): <i>gap-h4-nemo-mgsm5</i>; barrido de M0: <i>ft-es-c3-tau</i> y, para τ 0,9, "
                "<i>ft-es-c1-mgsm-es</i>."
            )
        else:
            src_note = (
                "Fuentes por fila: L2R: <i>cp4-dllm-mgsm</i>; k = 1 y k = 4 (cinco lenguas): <i>gap-h4-v2-mgsm5</i>; "
                "k = 2, umbral, k = 8: <i>cp1-main-mgsm</i>; PARD: <i>cp3-dllm-mgsm</i>; referencia: <i>cp3-ar-mgsm</i>."
            )
        # word breaks table
        st += btable(
            head,
            wb_rows,
            [4.2, 2.5, 2.5, 2.5, 2.5, 2.5],
            f"{PANEL[block_model]}: palabras rotas por 100 palabras con IC 95 % y tokens por forward realizados, por lengua {M}.",
            "Cada celda: palabras rotas por 100 palabras, su IC 95 % y la media de tokens por forward del ítem. "
            "Métrica sin validar. "
            + src_note
            + " Las filas vienen de corridas distintas: la composición de lote difiere entre "
            "filas (las réplicas de H2 y H3 muestran tokens idénticos en el VM nuevo solo para sus celdas; en las demás filas "
            f"{H} sería lo mismo). n = {n_items} por celda, salvo Fast-dLLM v2 ru con k = 1: {n_scored_ru} muestras "
            f"con palabras puntuables ({n_missing_ru} respuestas sin palabras). Línea de separación: barrido de M0 (solo español).",
            cov,
            align_right=(1, 2, 3, 4, 5),
            group_rows=tuple(group),
            font=7.0,
        )
        # accuracy table, same shape, directly under
        st += btable(
            head,
            acc_rows,
            [4.2, 2.5, 2.5, 2.5, 2.5, 2.5],
            f"{PANEL[block_model]}: exactitud MGSM con <i>final_answer</i>, mismas filas y lenguas {M}.",
            "Exactitud = <i>mgsm_final_correct</i> (extractor <i>final_answer</i>, sin validar contra humanos). "
            "† = recalculada con <i>items.mgsm_final_columns</i> sobre el <i>output_text</i> de cada muestra del run, porque el "
            "<i>items.csv</i> de esa corrida no tiene la columna (cp1, cp3, cp4 y la referencia Qwen). Donde la columna existe, se lee tal cual; "
            "en las dos celdas con columna y run local que se recalcularon, el resultado coincide en todos los ítems. "
            "No se usa <i>flexible-extract</i> en ninguna celda de esta tabla. n = 200 por celda, salvo que se indique otra cosa en la tabla anterior.",
            cov,
            align_right=(1, 2, 3, 4, 5),
            group_rows=tuple(group),
            font=7.0,
        )
    st.append(
        para(
            f"{M} Nota sobre una celda repetida: Fast-dLLM v2 a k = 1 también existe en <i>cp1-main-mgsm</i> (otra corrida): "
            f"en español da {k1_cp1_es} palabras rotas por 100 palabras, frente a {k1_gap_es} en la fila de arriba. Entre ambas "
            "cambiaron la máquina, la composición de lote y la revisión de código. Que la composición de lote explique la diferencia "
            f"es una {H} (preregistración, réplica de lote de H4)."
        )
    )
    st += figure(
        ROOT / FIGS / "fig-crudos-rotas-paralelismo.png",
        f"Palabras rotas por 100 palabras (IC 95 %) frente a tokens por forward realizados, por lengua, un panel por modelo {M}.",
        "Cada punto es una celda, con su decodificador como etiqueta. La forma marca la familia de decodificador y el color la lengua. "
        "Las líneas unen solo puntos de la misma familia: top-k por confianza (continua); prefijo izquierda-derecha, L2R y PARD, y el barrido "
        "de τ de M0 (discontinuas, con el barrido hueco). AR y el umbral τ 0,9 van sin línea. Por qué los tokens por forward de k = 1 quedan "
        "por debajo de 1 está en el pie de la figura.",
        cov,
        width=TEXT_W * 0.96,
        max_h=20.0 * cm,
    )
    return st


def build_story() -> list:
    REG.clear()
    TABLES.clear()
    st: list = []
    cov: dict = {}

    # ----- shared literals and values
    p95 = lit(RES, "[95 % CI]", "95", "int")
    IC = f"IC {p95} %"
    n200 = lit(RES, "n = 200 problems per language", "200", "int")
    n_boot = lit(RES, "10,000 resamples, seed 0", "10,000", "int")
    zipf = lit(RES, "Zipf τ 1.5", "1.5", "g")
    block = lit(C3R, "block 32", "32", "int")
    batch3 = lit(C3R, "B = 32 padded", "32", "int")
    cap512 = lit(C3R, "cap 512", "512", "int")
    batch16 = lit(PRE, "batch 16, finished rows", "16", "int")
    batch32 = lit(PRE, "batched 32 padded", "32", "int")
    ifeval_tok = lit(PRE, "up to 1,280 tokens", "1,280", "int")
    margin = lit(PRE, "margin 1", "1", "int")
    per100 = lit(RES, "per 100 words", "100", "int")
    s_per_h = konst("s_per_hour", 3600.0, "int")

    def tau(v: str) -> str:
        return cell(TPTS, "tau", "g", cell=TAU_CELL[v])

    def tau_name(mdl: str, v: str) -> str:
        return mdl if v == "0.9" else f"{mdl}@tau{v}"

    # tau values used in the text
    t09, t095, t07, t06, t055 = tau("0.9"), tau("0.95"), tau("0.7"), tau("0.6"), tau("0.55")

    # the common range and the interpolated rows
    tok_lo = cellrow(TOVL, "tpf", "f3", 0)
    tok_hi = cellrow(TOVL, "tpf", "f3", 6)
    tok_row2 = cellrow(TOVL, "tpf", "f3", 1)
    tok_row4_1 = cellrow(TOVL, "tpf", "f1", 4)
    m1m0_lo = cellrow(TOVL, "M1 - M0", "f3s", 0)
    m1m0_hi = cellrow(TOVL, "M1 - M0", "f3s", 6)
    m2m0_lo = cellrow(TOVL, "M2 - M0", "f3s", 5)
    m2m0_hi = cellrow(TOVL, "M2 - M0", "f3s", 6)
    tok_row4 = cellrow(TOVL, "tpf", "f2", 4)
    lo_common = lit(C3R, "2.736 to 3.537 tokens per forward", "2.736", "f3")
    hi_common = lit(C3R, "2.736 to 3.537 tokens per forward", "3.537", "f3")

    # counterfactual and measured M0 at tau 0.6 and 0.55
    cf60 = lit(PRE, "| 0.6 | 3.45 (3.39-3.51) |", "3.45", "f2")
    cf55 = lit(PRE, "| 0.55 | 3.74 (3.66-3.81) |", "3.74", "f2")
    m60 = cell(TPTS, "tpf", "f2", cell="M0@tau0.6")
    m55 = cell(TPTS, "tpf", "f2", cell="M0@tau0.55")
    d60 = calc(
        "pct_change",
        [lit_in(PRE, "| 0.6 | 3.45 (3.39-3.51) |", "3.45"), csv_in(TPTS, "tpf", cell="M0@tau0.6")],
        "f1",
    )
    d55 = calc(
        "pct_change",
        [
            lit_in(PRE, "| 0.55 | 3.74 (3.66-3.81) |", "3.74"),
            csv_in(TPTS, "tpf", cell="M0@tau0.55"),
        ],
        "f1",
    )
    acc_m0_55 = cell(TPTS, "accuracy", "f3", cell="M0@tau0.55")
    tpf_m2_07 = cell(TPTS, "tpf", "f2", cell="M2@tau0.7")
    acc_m2_07 = cell(TPTS, "accuracy", "f3", cell="M2@tau0.7")

    # H2 / H3 replicate counts
    n_h2 = jval(H2K2, "n_items", "int")
    n_ident_k2 = jval(H2K2, "n_identical", "int")
    n_ident_p = jval(H2P, "n_identical", "int")
    n_h3 = {m: jval(H3[m], "n_items", "int") for m in MODELS}
    n_ident_h3 = {m: jval(H3[m], "n_identical", "int") for m in MODELS}

    # run log, setup and cost
    sec_ref = {
        "h2": ("END gap-h2-mgsm run exit=0 elapsed=2263s", "2263"),
        "h3": ("END gap-h3-ftes-rep run exit=0 elapsed=1654s", "1654"),
        "c3": ("END ft-es-c3-tau run exit=0 elapsed=5166s", "5166"),
        "hn": ("END gap-h4-nemo-mgsm5 run exit=0 elapsed=5134s", "5134"),
        "hv": ("END gap-h4-v2-mgsm5 run exit=0 elapsed=6668s", "6668"),
    }
    secs = {k: lit(LOG, nd, v, "int") for k, (nd, v) in sec_ref.items()}
    sec_total = calc("sum", [lit_in(LOG, *sec_ref[k]) for k in sec_ref], "int")
    l4_hours = calc("hours", [lit_in(LOG, *sec_ref[k]) for k in sec_ref], "f2")
    n_samples_total = calc(
        "sum",
        [count_in(IT_H2), count_in(IT_H3), count_in(IT_HN), count_in(IT_HV), count_in(C3IT)],
        "int",
    )
    vm_h = lit(RES, "(stopped): 6.29 h", "6.29", "f2")
    rate = konst("rate", RATE, "f2")
    usd = calc("usd", [lit_in(RES, "(stopped): 6.29 h", "6.29"), konst_in("rate", RATE)], "f1")
    drv_new = lit(LOG, "gpu: NVIDIA L4, 580.196.07, 23034 MiB", "580.196.07", "str")
    drv_old = lit(DRV_OLD, "gpu: NVIDIA L4, 580.178.04", "580.178.04", "str")
    torch_v = lit(RES, "torch 2.9.1+cu128", "2.9.1", "str")
    tf_v = lit(RES, "transformers 4.57.6", "4.57.6", "str")
    py_v = lit(RES, "Python 3.11.18", "3.11.18", "str")

    # H4 values
    rho_n_m = jval(f"{HN}/h4.json", "spearman.delta_vs_multi_token_share", "f2")
    rho_v_m = jval(f"{HV}/h4.json", "spearman.delta_vs_multi_token_share", "f2")
    rho_n_c = jval(f"{HN}/h4.json", "spearman.delta_vs_token_cost_ratio", "f2")
    rho_v_c = jval(f"{HV}/h4.json", "spearman.delta_vs_token_cost_ratio", "f2")
    n_ru_k1 = cell(f"{HV}/cells.csv", "n_samples", "int", setting="k1-b16", lang="ru")
    n_ru_missing = lit(RES, "36 of 200 answers have no scored word", "36", "int")
    n_ru_all = lit(RES, "36 of 200 answers have no scored word", "200", "int")
    t37 = lit(T37, "| mgsm | +6.26 |", "6.26", "f2s")
    pm05 = lit(PRE, "within ±0.5 per 100 words", "0.5", "f1")
    ar_floor = "en 0.01, fr 0.05, es 0.08, ru 0.40, de 0.48"
    fl_en = lit(PRE, ar_floor, "0.01", "f2")
    fl_fr = lit(PRE, ar_floor, "0.05", "f2")
    fl_es = lit(PRE, ar_floor, "0.08", "f2")
    fl_ru = lit(PRE, ar_floor, "0.40", "f2")
    fl_de = lit(PRE, ar_floor, "0.48", "f2")
    p5 = {
        "fr": (lit(PRE, "fr 1.2-1.8", "1.2", "f1"), lit(PRE, "fr 1.2-1.8", "1.8", "f1")),
        "es": (lit(PRE, "es 1.9-2.9", "1.9", "f1"), lit(PRE, "es 1.9-2.9", "2.9", "f1")),
        "de": (lit(PRE, "de 2.8-4.1", "2.8", "f1"), lit(PRE, "de 2.8-4.1", "4.1", "f1")),
        "ru": (lit(PRE, "ru 6.0-8.6", "6.0", "f1"), lit(PRE, "ru 6.0-8.6", "8.6", "f1")),
    }

    # the Holm labels of the C_L contrasts, per model and language: the sentences that describe them are built from
    # these, so a label other than «sí» is described as it is (the current data are all «sí»)
    h4_langs = ("es", "de", "fr", "ru")
    h4_rel = {"Nemotron 3B": HN, "Fast-dLLM v2 7B": HV}
    holm_raw = {
        m: {lg: pick(f"{rel}/contrasts.csv", {"lang": lg})["label"] for lg in h4_langs}
        for m, rel in h4_rel.items()
    }
    holm_words = {
        m: {lg: label(f"{rel}/contrasts.csv", "label", lang=lg) for lg in h4_langs}
        for m, rel in h4_rel.items()
    }
    all_yes = all(v == "yes" for m in holm_raw for v in holm_raw[m].values())

    def by_label_text(model: str) -> str:
        return ", ".join(f"{lg} «{holm_words[model][lg]}»" for lg in h4_langs)

    # ----- title and the review box
    st.append(para(TITLE, "title"))
    st.append(
        para(
            "Corridas del 2026-12-09 y 2026-12-10 en el VM <i>cv-l4</i> (L4) · sin revisión humana",
            "subtitle",
        )
    )
    st.append(Spacer(1, 8))
    st.append(
        box(
            "Sin revisión humana",
            [
                "Nadie revisó estos números, las figuras, las etiquetas ni el texto. Los números salen de los archivos de "
                "<i>results/paper-gaps/</i> y <i>results/ft-es/checkpoint-3/</i>, y cada uno se registra con su fuente. "
                "El texto lo redactó un agente (Claude Code). La métrica de palabras rotas (<i>broken_words@2</i>) no "
                "está validada: cada cifra de palabras rotas lleva esa advertencia.",
            ],
        )
    )

    # ----- 1 summary
    st.append(heading("Resumen", 1, "1"))
    st += bullets(
        [
            f"{M} Qué corrió: cinco specs de la preregistración, {n_samples_total} muestras y {l4_hours} horas L4 de decodificación "
            f"({sec_total} s), en un VM nuevo (<i>cv-l4</i>), porque la facturación de los proyectos anteriores se desactivó el 2026-12-09.",
            f"{M} H2, réplicas cruzadas entre VM: las cinco réplicas dan tokens idénticos a sus originales. En Fast-dLLM v2 son "
            f"{n_ident_k2} de {n_h2} ítems (k = 2) y {n_ident_p} de {n_h2} (PARD {t09}); en Nemotron (H3) son "
            f"{n_ident_h3['M0']}, {n_ident_h3['M1']} y {n_ident_h3['M2']} de {n_h3['M0']} para M0, M1 y M2 con τ {t09}.",
            f"{M} H3, curva de τ de ft-es (descriptiva; la interpolación no tiene intervalo): a igual número de tokens por forward "
            f"(de {tok_lo} a {tok_hi}, rango común), M1 − M0 va de {m1m0_lo} a {m1m0_hi} y M2 − M0 de {m2m0_lo} a {m2m0_hi} en "
            f"exactitud MGSM-es. M2 − M1 cambia de signo a partir de {tok_row4_1} tokens por forward.",
            (
                f"{M} H4, palabras rotas en cinco lenguas: en las cuatro lenguas distintas del inglés y en los dos modelos, la subida "
                f"de k = 1 a k = 4 excede la del inglés, con {IC} por encima de 0 y etiqueta «sí» tras Holm. La métrica está "
                "<b>sin validar</b> fuera de español e inglés."
                if all_yes
                else f"{M} H4, palabras rotas en cinco lenguas, con las etiquetas de Holm de cada modelo. Nemotron 3B: "
                f"{by_label_text('Nemotron 3B')}. Fast-dLLM v2 7B: {by_label_text('Fast-dLLM v2 7B')}. Solo donde la "
                f"etiqueta es «sí» la subida excede la del inglés, con {IC} por encima de 0. La métrica está "
                "<b>sin validar</b> fuera de español e inglés."
            ),
        ]
    )

    # ----- 2 raw results (no subtraction, no differences)
    st += raw_section(cov)

    # ----- 3 setup and cost
    st.append(heading("Setup y costo", 1, "3"))
    st.append(
        para(
            "El VM es <i>cv-l4</i>: proyecto <i>dllm-planners-baltasar</i> (acordado con Baltasar), us-central1-c, "
            "<i>g2-standard-8</i>, aprovisionamiento Standard, con una GPU NVIDIA L4. Se creó porque la facturación de los proyectos "
            "de <i>dllm-research-l4</i> y <i>fs-l4</i> se desactivó el 2026-12-09 "
            f"{M} [fuente: <i>gcloud billing</i>, citado en RESULT.md]. Driver {drv_new} "
            f"(imagen de 2026-12-08); las corridas de comparación anteriores usaron el driver {drv_old} "
            f"{M} [fuente: <i>launch-env.txt</i> de checkpoint 1 y 2]. Versiones: torch {torch_v}, transformers {tf_v}, "
            f"Python {py_v} [fuente: RESULT.md]. Código: commit f8818513, sin cambios locales al lanzar.",
        )
    )
    spec_rows = [
        [
            "gap-h2-mgsm",
            f"Fast-dLLM v2: co-reveal top-k k = 2 y PARD τ {t09} (lote {batch16})",
            lit(LOG, "cells 2, model loads 1, samples left 800", "2", "int"),
            count(IT_H2),
            secs["h2"],
            calc("hours", [lit_in(LOG, *sec_ref["h2"])], "f2"),
        ],
        [
            "gap-h3-ftes-rep",
            f"Nemotron M0, M1 y M2 con PARD τ {t09} (lote {batch32})",
            lit(LOG, "cells 3, model loads 3, samples left 600", "3", "int"),
            count(IT_H3),
            secs["h3"],
            calc("hours", [lit_in(LOG, *sec_ref["h3"])], "f2"),
        ],
        [
            "ft-es-c3-tau",
            f"Nemotron M0, M1 y M2 con PARD τ {t07} a {t095}; M0 con τ {t06} y {t055}",
            lit(LOG, "cells 11, model loads 3, samples left 2200", "11", "int"),
            count(C3IT),
            secs["c3"],
            calc("hours", [lit_in(LOG, *sec_ref["c3"])], "f2"),
        ],
        [
            "gap-h4-nemo-mgsm5",
            f"Nemotron k = 1 y k = 4, cinco lenguas (lote {batch32})",
            lit(LOG, "cells 2, model loads 1, samples left 2000", "2", "int"),
            count(IT_HN),
            secs["hn"],
            calc("hours", [lit_in(LOG, *sec_ref["hn"])], "f2"),
        ],
        [
            "gap-h4-v2-mgsm5",
            f"Fast-dLLM v2 k = 1 y k = 4, cinco lenguas (lote {batch16})",
            lit(LOG, "cells 2, model loads 1, samples left 2000", "2", "int"),
            count(IT_HV),
            secs["hv"],
            calc("hours", [lit_in(LOG, *sec_ref["hv"])], "f2"),
        ],
    ]
    spec_rows.append(["Total", "", "", n_samples_total, sec_total, l4_hours])
    st += btable(
        ["Spec", "Celdas", "Celdas (n)", "Muestras", "bench.py run, s", "L4-horas"],
        spec_rows,
        [2.6, 5.3, 1.6, 1.6, 2.0, 1.6],
        f"Specs del día: celdas, muestras, segundos de <i>bench.py run</i> y costo en L4-horas {M}.",
        f"Fuentes: <i>results/paper-gaps/RUNLOG.md</i> (líneas «END … run exit=0 elapsed=…» y «cells … samples left …») y el conteo "
        f"de filas de cada <i>items.csv</i>. Ninguna corrida falló (exit 0). Las L4-horas son segundos divididos entre {s_per_h}.",
        cov,
        align_right=(2, 3, 4, 5),
        font=7.6,
    )
    st.append(
        para(
            f"{M} Costo: {l4_hours} L4-horas de decodificación. El VM estuvo encendido {vm_h} horas "
            "[fuente: RESULT.md, medido con <i>gcloud</i>], que incluyen la instalación, los reportes y la copia de los resultados. "
            "El VM lo apagó alguien a mano después de la copia: el lanzador no lo apagó porque un proceso mantenía la GPU ocupada "
            "[fuente: RESULT.md y RUNLOG.md]. "
            f"A una tarifa supuesta de {rate} USD/h, serían {usd} USD {H} (tarifa de tercero; no es una factura).",
        )
    )

    # ----- 3 H2 and H3
    st.append(heading("H2 y H3: réplicas cruzadas entre VM", 1, "4"))
    st.append(
        para(
            "Cada réplica corre la misma celda (mismo <i>cell_id</i>) que una máquina anterior, en el VM nuevo y con el mismo lote. "
            "Si todos los ítems son idénticos, el VM nuevo calcula los mismos tokens que el original. El conteo por idioma sale de las "
            "claves de cada JSON (<i>batch_agreement.py --replicate</i>)."
        )
    )
    rep_rows = []
    for label_txt, orig, rel in (
        (
            "H2 · co-reveal top-k k = 2 (Fast-dLLM v2)",
            "checkpoint 1, <i>dllm-research-l4</i>",
            H2K2,
        ),
        (f"H2 · PARD τ {t09} (Fast-dLLM v2)", "checkpoint 4, <i>fs-l4</i>", H2P),
    ):
        rep_rows.append(
            [
                label_txt,
                orig,
                f"{jval(rel, 'n_identical', 'int')} de {jval(rel, 'n_items', 'int')}",
                f"{jcount(rel, 'mgsm-es-')} de {n200}",
                f"{jcount(rel, 'mgsm-en-')} de {n200}",
            ]
        )
    for m in MODELS:
        rel = H3[m]
        rep_rows.append(
            [
                f"H3 · {m} con τ {t09} (Nemotron)",
                "checkpoint 1, <i>fs-l4</i>",
                f"{jval(rel, 'n_identical', 'int')} de {jval(rel, 'n_items', 'int')}",
                f"{jcount(rel, 'mgsm-es-')} de {n200}",
                "—",
            ]
        )
    st += btable(
        ["Réplica en <i>cv-l4</i>", "Original", "Idénticos (total)", "Español", "Inglés"],
        rep_rows,
        [4.4, 4.0, 2.6, 2.4, 2.2],
        f"Réplicas cruzadas: ítems con tokens idénticos {M}.",
        "Fuentes: <i>results/paper-gaps/h2/replicate-k2.json</i>, <i>replicate-pard.json</i> y <i>results/paper-gaps/h3/replicate-m0/m1/m2.json</i>. "
        "Cada réplica usa el mismo <i>cell_id</i> que su original (preregistración, H2 y H3).",
        cov,
        align_right=(2, 3, 4),
        font=7.8,
    )
    st += bullets(
        [
            f"{M} Lectura de la preregistración (H2, fila «ambos idénticos»): el VM nuevo reprodujo token por token dos celdas, cada una "
            f"contra su propio original: el k = 2 de Fast-dLLM v2 contra <i>dllm-research-l4</i> (checkpoint 1) y el PARD τ {t09} de "
            "Fast-dLLM v2 contra <i>fs-l4</i> (checkpoint 4). Las dos máquinas anteriores no se compararon en ninguna celda común. "
            f"{H} Que coincidan entre sí (equivalencia de máquinas, independiente de la celda, con mismos kernels y pesos) es una "
            "hipótesis, lo mismo que para otros planners e IFEval.",
            f"{M} H3: las tres celdas de Nemotron coinciden con checkpoint 1 ítem por ítem. La regla de la preregistración (H3) dice que la "
            f"curva de τ {t09} de ft-es use las filas de checkpoint 1, que son los mismos tokens. La versión del adapter PEFT "
            "también reprodujo entre máquinas en estas tres celdas.",
            f"{M} Lo que esto no mide: el ruido por cambio de composición de lote, ni si IFEval (salidas de hasta {ifeval_tok} tokens) "
            "coincidiría también. Las diferencias de H4 mezclan máquina, lote y revisión de código.",
        ]
    )

    # ----- 4 ft-es checkpoint 3
    st.append(heading("ft-es checkpoint 3: curva de τ en MGSM-es", 1, "5"))
    st.append(
        para(
            f"{M} Diseño (E2 de la preregistración de ft-es): MGSM-es, {n200} problemas por celda, PARD con umbral τ "
            f"(<i>threshold-prefix</i> × co-reveal), bloques de {block}, lote B = {batch3}, tope de {cap512} tokens, greedy, semilla 0, "
            "adapters PEFT sin fusionar. Las celdas de M0 con "
            f"τ {t06} y {t055} son una desviación declarada antes de la corrida (preregistración de ft-es, sección 3). "
            f"Métricas: exactitud con <i>final_answer</i> (sin validar contra humanos) y tokens por forward. La celda de τ {t09} "
            "viene de checkpoint 1; es la misma secuencia de tokens (réplica idéntica de H3)."
        )
    )
    st += figure(
        ROOT / FIGS / "fig-tau-frontera.png",
        f"Exactitud (<i>final_answer</i>) frente a tokens por forward, M0, M1 y M2 con τ, {IC} en ambos ejes {M}.",
        "Lectura descriptiva: a la misma cantidad de tokens por forward, M1 y M2 quedan por encima de M0 en todo el rango común "
        "(sombreado). Las barras son IC marginales, sin corregir por comparaciones múltiples.",
        cov,
        width=TEXT_W * 0.9,
    )

    pt_rows = []
    for v in ("0.95", "0.9", "0.8", "0.7", "0.6", "0.55"):
        tlabel = tau(v) + (
            " (checkpoint 1)"
            if v == "0.9"
            else (" (M0, desviación)" if v in ("0.6", "0.55") else "")
        )
        row = [tlabel]
        for mdl in MODELS:
            name = tau_name(mdl, v)
            if mdl != "M0" and v in ("0.6", "0.55"):
                row += ["—", "—"]
                continue
            row.append(ci(TPTS, ("tpf", "tpf_ci_lo", "tpf_ci_hi"), "f3", "<br/>", cell=name))
            row.append(
                ci(TPTS, ("accuracy", "accuracy_ci_lo", "accuracy_ci_hi"), "f3", "<br/>", cell=name)
            )
        pt_rows.append(row)
    st += btable(
        [
            "τ",
            "M0 · tokens/forward",
            "M0 · exactitud",
            "M1 · tokens/forward",
            "M1 · exactitud",
            "M2 · tokens/forward",
            "M2 · exactitud",
        ],
        pt_rows,
        [2.8, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        f"Puntos lado a lado por τ, con {IC} marginal {M}.",
        "Fuente: <i>mgsm-es_e2_points.csv</i> del reporte de registro (<i>report-20261210T001403Z</i>). Exactitud = <i>final_answer</i>. "
        "M1 y M2 no tienen celdas a τ de 0,6 y 0,55 en esta corrida.",
        cov,
        align_right=(1, 2, 3, 4, 5, 6),
        font=7.6,
    )

    ov_rows = []
    for i in range(7):
        ov_rows.append(
            [
                cellrow(TOVL, "tpf", "f3", i),
                cellrow(TOVL, "M0", "f3", i),
                cellrow(TOVL, "M1", "f3", i),
                cellrow(TOVL, "M2", "f3", i),
                cellrow(TOVL, "M1 - M0", "f3s", i),
                cellrow(TOVL, "M2 - M0", "f3s", i),
                cellrow(TOVL, "M2 - M1", "f3s", i),
            ]
        )
    st += btable(
        ["Tokens/forward", "M0", "M1", "M2", "M1 − M0", "M2 − M0", "M2 − M1"],
        ov_rows,
        [2.2, 1.6, 1.6, 1.6, 1.8, 1.8, 1.8],
        f"Exactitud interpolada a igual tokens por forward, dentro del rango común ({lo_common} a {hi_common}) {M}.",
        "Fuente: <i>mgsm-es_e2_overlap.csv</i>. Interpolación lineal, <b>sin intervalo</b>: es descriptivo. Cada celda tiene un IC de "
        "unos ±5-6 puntos, mayor que casi todas las diferencias. Siete filas, como en el CSV; la de "
        f"{tok_row2} tokens es el punto de M1 a τ {t09} (el RESULT.md de ft-es la incluye desde su corrección).",
        cov,
        align_right=(0, 1, 2, 3, 4, 5, 6),
        font=7.6,
    )
    st.append(
        para(
            f"{M} Descriptivo: M1 − M0 y M2 − M0 son positivas en las siete filas. M2 − M1 es positiva al inicio del rango y negativa "
            f"a partir de {tok_row4} tokens por forward. Sin intervalo, esto no es una prueba."
        )
    )

    pc_rows = []
    cell_specs = [
        ("M0", "0.95", "ptau0.95-b32"),
        ("M0", "0.9", "ptau0.9-b32"),
        ("M0", "0.8", "ptau0.8-b32"),
        ("M0", "0.7", "ptau0.7-b32"),
        ("M0", "0.6", "ptau0.6-b32"),
        ("M0", "0.55", "ptau0.55-b32"),
        ("M1", "0.95", "ptau0.95-b32"),
        ("M1", "0.9", "ptau0.9-b32"),
        ("M1", "0.8", "ptau0.8-b32"),
        ("M1", "0.7", "ptau0.7-b32"),
        ("M2", "0.95", "ptau0.95-b32"),
        ("M2", "0.9", "ptau0.9-b32"),
        ("M2", "0.8", "ptau0.8-b32"),
        ("M2", "0.7", "ptau0.7-b32"),
    ]
    decode_row = {
        ("M0", "0.95"): "| M0 | 0.95 | 5 | 0 | 0.17 | 514 |",
        ("M0", "0.8"): "| M0 | 0.8 | 7 | 0 | 0.28 | 447 |",
        ("M0", "0.7"): "| M0 | 0.7 | 4 | 0 | 0.66 | 395 |",
        ("M0", "0.6"): "| M0 | 0.6 | 3 | 0 | 1.15 | 342 |",
        ("M0", "0.55"): "| M0 | 0.55 | 7 | 0 | 1.50 | 336 |",
        ("M1", "0.95"): "| M1 | 0.95 | 7 | 0 | 0.07 | 601 |",
        ("M1", "0.8"): "| M1 | 0.8 | 7 | 0 | 0.28 | 492 |",
        ("M1", "0.7"): "| M1 | 0.7 | 5 | 0 | 0.50 | 440 |",
        ("M2", "0.95"): "| M2 | 0.95 | 7 | 0 | 0.11 | 614 |",
        ("M2", "0.8"): "| M2 | 0.8 | 5 | 0 | 0.43 | 494 |",
        ("M2", "0.7"): "| M2 | 0.7 | 8 | 0 | 0.83 | 463 |",
    }
    for mdl, v, setting in cell_specs:
        is_c1 = v == "0.9"
        src_it = C1IT if is_c1 else C3IT
        src_sum = C1SUM if is_c1 else C3SUM
        name = MDL_C3[mdl]
        cap = count(src_it, model=name, setting=setting, truncated="true")
        empty = count(src_it, model=name, setting=setting, n_content="0")
        wb = calc(
            "sum",
            [
                csv_in(
                    src_sum,
                    "non_word_per_100_words",
                    model=name,
                    setting=setting,
                    tau="1.5",
                    lang="es",
                ),
                csv_in(
                    src_sum,
                    "splice_per_100_words",
                    model=name,
                    setting=setting,
                    tau="1.5",
                    lang="es",
                ),
            ],
            "f2",
        )
        if is_c1:
            sec = "—"
        else:
            drow = decode_row[(mdl, v)]
            sec = lit(C3R, drow, drow.split("|")[6].strip(), "int")
        tau_show = cell(TPTS, "tau", "g", cell=tau_name(mdl, v)) + (" (cp1)" if is_c1 else "")
        pc_rows.append([mdl, tau_show, cap, empty, wb, sec])
    st += btable(
        [
            "Modelo",
            "τ",
            f"Respuestas en el tope ({cap512})",
            "Respuestas vacías",
            f"Palabras rotas por {per100} (sin validar)",
            "Decodificación, s",
        ],
        pc_rows,
        [1.4, 2.6, 3.0, 2.4, 3.6, 2.6],
        f"Por celda: longitud, salidas vacías, palabras rotas y tiempo {M}.",
        "Conteos de <i>items.csv</i> (<i>truncated</i> y <i>n_content</i>); las celdas de τ 0,9 salen de <i>results/ft-es-c1-mgsm-es/items.csv</i>. "
        f"Palabras rotas = non_word + splice por {per100} palabras, Zipf τ {zipf}, de <i>summary_broken_words_v2.csv</i>; la métrica no está "
        "validada. Segundos de decodificación: de RESULT.md (mtime de la última muestra menos el del manifiesto, sin carga del modelo; "
        "adapter PEFT sin fusionar, así que no dicen nada sobre velocidad con pesos fusionados).",
        cov,
        align_right=(2, 3, 4, 5),
        font=7.4,
    )

    st += bullets(
        [
            f"{M} Desviación de M0 a τ {t06} y {t055}: la estimación contrafactual de la preregistración de H3 daba {cf60} y {cf55} tokens "
            f"por forward {H} (estimada sobre las trazas, con la salida fija). Medido: {m60} y {m55}, es decir {d60} % y {d55} % por debajo. "
            f"La extrapolación bajo τ {t07} no tiene validación, así que el dato medido es el único que el reporte usa.",
            f"{M} M0 a τ {t055} llega a {m55} tokens por forward con exactitud {acc_m0_55}; M2 a τ {t07} llega a {tpf_m2_07} con "
            f"{acc_m2_07}. Sin validación humana del extractor, esa es la única lectura de la curva que el reporte da.",
            f"{M} Lo que no hay: tiempo de decodificación con pesos fusionados (no es parte de E2). Los segundos de la tabla son con el "
            "adapter sin fusionar y no sirven para comparar velocidad.",
        ]
    )

    # ----- 5 H4
    st.append(heading("H4: palabras rotas en cinco lenguas", 1, "6"))
    st.append(
        para(
            f"{M} Diseño (preregistración, H4): MGSM en cinco lenguas (es, en, de, fr, ru), {n200} problemas por lengua y modelo, "
            "k = 1 y k = 4 de co-reveal top-k, greedy, semilla 0, 0-shot con razonamiento nativo. La métrica es palabras rotas = "
            f"non_word + splice por {per100} palabras (<i>broken_words@2</i>, Zipf τ {zipf}), <b>sin validar</b> fuera de es y en. El contraste "
            "es C_L = Δ_L − Δ_en: el exceso de la subida (k = 4 menos k = 1) de la lengua L sobre la de inglés, con bootstrap pareado "
            f"sobre problemas ({n_boot} remuestreos, semilla 0), margen {margin} y Holm sobre las cuatro lenguas de cada modelo."
        )
    )

    ca_rows = []
    for lang in ("es", "de", "fr", "ru"):
        ca_rows.append(
            [
                lang,
                ci(
                    f"{HN}/contrasts.csv",
                    ("estimate", "ci95_low", "ci95_high"),
                    "f2s",
                    "<br/>",
                    lang=lang,
                ),
                label(f"{HN}/contrasts.csv", "label", lang=lang),
                ci(
                    f"{HV}/contrasts.csv",
                    ("estimate", "ci95_low", "ci95_high"),
                    "f2s",
                    "<br/>",
                    lang=lang,
                ),
                label(f"{HV}/contrasts.csv", "label", lang=lang),
            ]
        )
    alpha = konst("alpha", 0.05, "f2")
    ci90 = lit(f"{HN}/h4.md", "(90% CI inside ±1)", "90", "int")
    p_holm_n = cell(f"{HN}/contrasts.csv", "p_holm", "f4", lang="es")
    p_holm_v = cell(f"{HV}/contrasts.csv", "p_holm", "f4", lang="es")
    st += btable(
        [
            "Lengua",
            "Nemotron 3B · C_L [IC 95 %]",
            "Etiqueta",
            "Fast-dLLM v2 7B · C_L [IC 95 %]",
            "Etiqueta",
        ],
        ca_rows,
        [1.4, 4.2, 2.0, 4.2, 2.0],
        f"C_L = Δ_L − Δ_en, en palabras rotas por {per100} palabras, con {IC} pareado {M}.",
        f"Fuente: <i>contrasts.csv</i> de cada modelo. Etiquetas con Holm (cuatro lenguas por modelo): «sí» = el IC {p95} % del "
        f"contraste está por encima de 0 y su p de Holm es menor que {alpha}; «invertido» = el IC {p95} % está por debajo de 0 "
        f"y su p de Holm es menor que {alpha}; «no» = el IC {ci90} % queda dentro de ±{margin} (equivalencia), y «no» tiene "
        "precedencia sobre «sí» y sobre «invertido», en ambos sentidos; «no concluyente» en los demás casos. "
        f"p de Holm = {p_holm_n} para es con Nemotron y {p_holm_v} con Fast-dLLM v2. Ningún remuestreo cruzó 0.",
        cov,
        font=7.8,
    )
    st += figure(
        ROOT / FIGS / "fig-h4-cl.png",
        f"C_L por lengua y modelo, {IC} pareado; líneas en 0 y en el margen {margin} {M}.",
        "Lectura de la preregistración (fila 1): el exceso no es específico del español. Es una lectura del contraste, no una "
        "comparación de lenguas.",
        cov,
        width=TEXT_W * 0.9,
    )

    cc_rows = []
    for lang in ("en", "es", "de", "fr", "ru"):
        row = [lang + (" (referencia)" if lang == "en" else "")]
        for rel, k1, k4 in ((HN, "k1-b32", "k4-b32"), (HV, "k1-b16", "k4-b16")):
            wb1 = cell(f"{rel}/cells.csv", "word_break_per_100", "f2", setting=k1, lang=lang)
            wb4 = cell(f"{rel}/cells.csv", "word_break_per_100", "f2", setting=k4, lang=lang)
            dlt = ci(
                f"{rel}/rises.csv",
                ("estimate", "ci95_low", "ci95_high"),
                "f2s",
                "<br/>",
                lang=lang,
                quantity="delta_word_break",
            )
            mm = cell(f"{rel}/cells.csv", "multi_token_share", "p1", setting=k1, lang=lang)
            a1 = cell(f"{rel}/cells.csv", "acc_final_answer", "f3", setting=k1, lang=lang)
            a4 = cell(f"{rel}/cells.csv", "acc_final_answer", "f3", setting=k4, lang=lang)
            row += [f"{wb1}<br/>{wb4}", dlt, mm, f"{a1}<br/>{a4}"]
        cc_rows.append(row)
    st += btable(
        [
            "Lengua",
            "Nemotron: palabras rotas, k = 1 / k = 4",
            "Δ_L [IC 95 %]",
            "Multi-token, k = 1 (%)",
            "Exactitud, k = 1 / k = 4",
            "Fast-dLLM v2: palabras rotas, k = 1 / k = 4",
            "Δ_L [IC 95 %]",
            "Multi-token, k = 1 (%)",
            "Exactitud, k = 1 / k = 4",
        ],
        cc_rows,
        [1.9, 2.1, 2.3, 1.6, 2.0, 2.1, 2.3, 1.6, 2.0],
        f"Palabras rotas por {per100} palabras, subida Δ_L, parte de palabras multi-token y exactitud por lengua y modelo {M}.",
        f"Fuente: <i>cells.csv</i> y <i>rises.csv</i> de cada modelo. Métrica sin validar. Fast-dLLM v2 a k = 1 en ru: n = {n_ru_k1} "
        f"muestras con palabras puntuables (de {n_ru_all}); {n_ru_missing} respuestas sin palabras puntuables, que según una lectura de "
        "un subagente están en inglés (no verificado con herramienta). Por eso el valor y la Δ de ru de Fast-dLLM v2 mezclan un cambio de "
        f"idioma de respuesta. Spearman entre Δ_L y la parte multi-token, sobre cinco lenguas (descriptivo): Nemotron {rho_n_m}, "
        f"Fast-dLLM v2 {rho_v_m}; frente a la razón de costo de tokens: {rho_n_c} y {rho_v_c}.",
        cov,
        align_right=(1, 2, 3, 4, 5, 6, 7, 8),
        font=7.0,
    )
    st += figure(
        ROOT / FIGS / "fig-h4-delta-share.png",
        f"Δ_L ({IC}) frente a la parte multi-token de las salidas de k = 1, un panel por modelo {M}.",
        "Lectura descriptiva (preregistración, H4): cinco lenguas elegidas, no una muestra; sin p-valor. Las lenguas con más palabras "
        "multi-token tienen más subida, en los dos modelos.",
        cov,
        width=TEXT_W * 0.8,
    )

    mx_rows = []
    for rel, mname in ((HN, "Nemotron 3B"), (HV, "Fast-dLLM v2 7B")):
        for lang in ("es", "de", "fr", "ru"):
            for ref_key, ref_txt in (
                ("ref rates (en)", "tasas del inglés"),
                ("lang rates", "tasas de la lengua"),
            ):
                comp = ci(
                    f"{rel}/word_mix_parts.csv",
                    ("estimate", "ci95_low", "ci95_high"),
                    "f2s",
                    "<br/>",
                    lang=lang,
                    reference=ref_key,
                    part="composition",
                )
                wth = ci(
                    f"{rel}/word_mix_parts.csv",
                    ("estimate", "ci95_low", "ci95_high"),
                    "f2s",
                    "<br/>",
                    lang=lang,
                    reference=ref_key,
                    part="within",
                )
                shr_present = any(
                    r["lang"] == lang
                    and r["reference"] == ref_key
                    and r["part"] == "share (composition / C_L)"
                    for r in _rows(f"{rel}/word_mix_parts.csv")
                )
                shr = (
                    cell(
                        f"{rel}/word_mix_parts.csv",
                        "estimate",
                        "f2",
                        lang=lang,
                        reference=ref_key,
                        part="share (composition / C_L)",
                    )
                    if shr_present
                    else "—"
                )
                mx_rows.append([mname, lang, ref_txt, comp, wth, shr])
    st += btable(
        [
            "Modelo",
            "Lengua",
            "Referencia de tasas",
            "Composición [IC 95 %]",
            "Dentro de grupo [IC 95 %]",
            "Parte (composición / C_L)",
        ],
        mx_rows,
        [2.4, 1.2, 3.2, 3.4, 3.4, 2.4],
        f"Descomposición de la mezcla de palabras para C_L, en palabras rotas por {per100} palabras con signo {M}.",
        "Fuente: <i>word_mix_parts.csv</i> de cada modelo. Composición: la lengua tiene más palabras multi-token. Dentro de grupo: la lengua "
        "parte más a igual número de tokens. La parte depende fuertemente de la referencia: con las tasas del inglés y con las de la "
        "propia lengua salen valores muy distintos. La preregistración no prefiere ninguna referencia, así que se reportan las dos. "
        "La parte se da solo para las lenguas con etiqueta «sí»; donde no existe, «—».",
        cov,
        align_right=(3, 4, 5),
        font=7.2,
    )
    st += figure(
        ROOT / FIGS / "fig-h4-mezcla.png",
        f"Composición y dentro de grupo con {IC}, por lengua, referencia y modelo {M}.",
        "Lectura: en todas las lenguas y modelos, la parte dentro de grupo es positiva con IC que excluye 0: la subida crece más que la "
        "del inglés aun después de la mezcla. La parte de la composición depende de la referencia.",
        cov,
        width=TEXT_W * 0.95,
    )
    st.append(
        para(
            f"{M} Con la tabla anterior: la parte de la composición cambia mucho con la referencia (tasas del inglés frente a tasas de la "
            "propia lengua). "
            f"{H} La razón probable es que el inglés tiene pocas palabras multi-token, así que sus tasas por grupo se apoyan en pocas palabras."
        )
    )

    p_rows = [
        [
            "P1 · C_es «sí» en Nemotron",
            f"sí: C_es = {cell(f'{HN}/contrasts.csv', 'estimate', 'f2s', lang='es')}",
        ],
        [
            "P2 · C_de y C_ru «sí»; C_fr menor que C_es",
            f"sí en de ({cell(f'{HN}/contrasts.csv', 'estimate', 'f2s', lang='de')}) y ru ({cell(f'{HN}/contrasts.csv', 'estimate', 'f2s', lang='ru')}); "
            f"C_fr = {cell(f'{HN}/contrasts.csv', 'estimate', 'f2s', lang='fr')} < C_es, también «sí»",
        ],
        [
            "P3 · Δ_ru es la mayor; ρ > 0",
            f"sí en los dos modelos: Δ_ru = {cell(f'{HN}/rises.csv', 'estimate', 'f2s', lang='ru', quantity='delta_word_break')} (Nemotron) y "
            f"{cell(f'{HV}/rises.csv', 'estimate', 'f2s', lang='ru', quantity='delta_word_break')} (Fast-dLLM v2); ρ = {rho_n_m} y {rho_v_m}",
        ],
        [
            f"P4 · réplica es/en de k = 4 no idéntica en todos los ítems; tasas a ±{pm05} por {per100} palabras",
            f"{jval(RJ_NK4, 'n_identical', 'int')} de {jval(RJ_NK4, 'n_items', 'int')} idénticos; diferencia de tasas "
            f"{cell(RSBS, 'diff_word_break_per_100', 'f2s', case='nemotron k4-b32', lang='es')} (es) y "
            f"{cell(RSBS, 'diff_word_break_per_100', 'f2s', case='nemotron k4-b32', lang='en')} (en): se cumple",
        ],
        [
            "P5 · pronóstico por rangos de la tasa k = 4 de Nemotron (fr, es, de, ru)",
            f"es = {cell(f'{HN}/cells.csv', 'word_break_per_100', 'f2', setting='k4-b32', lang='es')} dentro de su rango; "
            f"fr = {cell(f'{HN}/cells.csv', 'word_break_per_100', 'f2', setting='k4-b32', lang='fr')}, "
            f"de = {cell(f'{HN}/cells.csv', 'word_break_per_100', 'f2', setting='k4-b32', lang='de')} y "
            f"ru = {cell(f'{HN}/cells.csv', 'word_break_per_100', 'f2', setting='k4-b32', lang='ru')} por encima de su rango: "
            "se cumple en una de cuatro lenguas",
        ],
    ]
    st += btable(
        ["Predicción (escrita antes de la corrida)", "Resultado"],
        p_rows,
        [5.8, 9.2],
        f"Predicciones de Claude Code frente a los resultados {H} (preregistración, apartado de predicciones).",
        "Fuentes: <i>contrasts.csv</i>, <i>rises.csv</i>, <i>cells.csv</i>, <i>rates_side_by_side.csv</i> y la réplica JSON de k = 4. "
        "P5 es un pronóstico por rangos, no un contraste. Rangos de P5 (preregistración): "
        f"fr entre {p5['fr'][0]} y {p5['fr'][1]}, es entre {p5['es'][0]} y {p5['es'][1]}, de entre {p5['de'][0]} y {p5['de'][1]}, ru entre {p5['ru'][0]} y {p5['ru'][1]}.",
        cov,
        font=7.6,
    )

    rp_rows = []
    for case_label, case_key, rel_json in (
        ("Nemotron k = 4, lote 32", "nemotron k4-b32", RJ_NK4),
        ("Fast-dLLM v2 k = 1, lote 16", "fast-dllm-v2 k1-b16", RJ_FK1),
        ("Fast-dLLM v2 k = 4, lote 16", "fast-dllm-v2 k4-b16", RJ_FK4),
    ):
        ident = f"{jval(rel_json, 'n_identical', 'int')} de {jval(rel_json, 'n_items', 'int')}"
        rp_rows.append(
            [
                case_label,
                ident,
                f"{cell(RSBS, 'old_word_break_per_100', 'f2', case=case_key, lang='es')} / {cell(RSBS, 'new_word_break_per_100', 'f2', case=case_key, lang='es')}",
                cell(RSBS, "diff_word_break_per_100", "f2s", case=case_key, lang="es"),
                f"{cell(RSBS, 'old_word_break_per_100', 'f2', case=case_key, lang='en')} / {cell(RSBS, 'new_word_break_per_100', 'f2', case=case_key, lang='en')}",
                cell(RSBS, "diff_word_break_per_100", "f2s", case=case_key, lang="en"),
            ]
        )
    st += btable(
        [
            "Réplica (otra máquina, otro lote, otro commit)",
            "Idénticos",
            "es: antes / después",
            "Δ es",
            "en: antes / después",
            "Δ en",
        ],
        rp_rows,
        [4.4, 2.2, 3.0, 1.8, 3.0, 1.8],
        f"Réplicas de H4 con los ítems de es y en compartidos {M}.",
        "Fuentes: <i>results/paper-gaps/h4/replicates/*.json</i> y <i>rates_side_by_side.csv</i>. Estas réplicas cambian máquina, composición de "
        "lote y revisión de código a la vez (preregistración, H4). Se leen juntas con H2: no aíslan una sola causa.",
        cov,
        align_right=(1, 2, 3, 4, 5),
        font=7.6,
    )
    ac_rows = []
    for case_label, case_key, _rel in (
        ("Nemotron k = 4, lote 32", "nemotron k4-b32", RJ_NK4),
        ("Fast-dLLM v2 k = 1, lote 16", "fast-dllm-v2 k1-b16", RJ_FK1),
        ("Fast-dLLM v2 k = 4, lote 16", "fast-dllm-v2 k4-b16", RJ_FK4),
    ):
        ac_rows.append(
            [
                case_label,
                f"{cell(RSBS, 'old_final_answer', 'f3', case=case_key, lang='es')} / {cell(RSBS, 'new_final_answer', 'f3', case=case_key, lang='es')}",
                cell(RSBS, "diff_final_answer", "f3s", case=case_key, lang="es"),
                f"{cell(RSBS, 'old_final_answer', 'f3', case=case_key, lang='en')} / {cell(RSBS, 'new_final_answer', 'f3', case=case_key, lang='en')}",
                cell(RSBS, "diff_final_answer", "f3s", case=case_key, lang="en"),
            ]
        )
    st += btable(
        ["Réplica", "es: antes / después", "Δ es", "en: antes / después", "Δ en"],
        ac_rows,
        [4.4, 3.2, 1.8, 3.2, 1.8],
        f"Exactitud MGSM (<i>final_answer</i>) de las mismas réplicas {M}.",
        "Fuente: <i>rates_side_by_side.csv</i>. La exactitud antes de Fast-dLLM v2 (checkpoint 1) no está en su <i>items.csv</i>: se "
        "recalculó desde las salidas del run con <i>items.mgsm_final_columns</i>, la misma ruta de la tabla cruda de la sección 2. "
        "Sin validar contra humanos.",
        cov,
        align_right=(1, 2, 3, 4),
        font=7.6,
    )
    st.append(
        para(
            f"{M} En Fast-dLLM v2 a k = 4, la diferencia de es es {cell(RSBS, 'diff_word_break_per_100', 'f2s', case='fast-dllm-v2 k4-b16', lang='es')} "
            f"por {per100} palabras, y C_es sale {cell(f'{HV}/contrasts.csv', 'estimate', 'f2s', lang='es')} aquí frente a {t37} "
            "de la tabla de checkpoint 1 (table37; una corrida cada una, IC que se superponen)."
        )
    )

    st.append(
        para(
            "<b>Lectura preregistrada (fila 1, para los dos modelos).</b> "
            "<i>[fuente: preregistración]</i> Dice: el exceso de la subida no es específico del español; toda lengua probada con más palabras multi-token que el "
            + (
                "inglés lo muestra, en los dos modelos (etiqueta «sí» para de, fr y ru). "
                if all(holm_raw[m][lg] == "yes" for m in holm_raw for lg in ("de", "fr", "ru"))
                else "inglés lo muestra. Etiquetas de Holm: Nemotron 3B: "
                + by_label_text("Nemotron 3B")
                + "; Fast-dLLM v2 7B: "
                + by_label_text("Fast-dLLM v2 7B")
                + ". "
            )
            + "No dice: que la fertilidad cause el exceso (las "
            "lenguas difieren en más que fertilidad), ni que el detector tenga la misma sensibilidad en todas las lenguas. La afirmación "
            "causal (pedazos de una palabra revelados juntos) queda donde R3 la probó: español con Fast-dLLM v2."
        )
    )

    # ----- 6 not foreseen / limits
    st.append(heading("No previsto y limitaciones", 1, "7"))
    fd_acc = [
        cell(f"{HV}/cells.csv", "acc_final_answer", "f3", setting="k4-b16", lang=lg)
        for lg in ("es", "de", "fr", "ru")
    ]
    loop_de = cell(f"{HV}/cells.csv", "loop_sample_rate", "p1", setting="k4-b16", lang="de")
    flex_k1 = cell(f"{HN}/cells.csv", "acc_flexible_extract", "f3", setting="k1-b32", lang="en")
    flex_k4 = cell(f"{HN}/cells.csv", "acc_flexible_extract", "f3", setting="k4-b32", lang="en")
    fin_k1 = cell(f"{HN}/cells.csv", "acc_final_answer", "f3", setting="k1-b32", lang="en")
    fin_k4 = cell(f"{HN}/cells.csv", "acc_final_answer", "f3", setting="k4-b32", lang="en")
    fl = {
        lg: cell(f"{HN}/cells.csv", "word_break_per_100", "f2", setting="k1-b32", lang=lg)
        for lg in ("en", "es", "de", "ru")
    }
    st += bullets(
        [
            f"{NP} Fast-dLLM v2 a k = 1 en ru: {n_ru_missing} de {n_ru_all} respuestas sin palabras puntuables, en inglés según una lectura "
            "de un subagente, no verificada con herramienta. Por eso el valor y la Δ de ru mezclan un cambio de idioma de respuesta. Sin esos "
            "ítems, cualquier sensibilidad sería exploratoria.",
            f"{NP} Fast-dLLM v2 a k = 4: la exactitud con <i>final_answer</i> cae a {fd_acc[0]} (es), {fd_acc[1]} (de), {fd_acc[2]} (fr) y "
            f"{fd_acc[3]} (ru). En de, {loop_de} de las muestras están en bucle. Las palabras rotas de k = 4 se miden sobre texto "
            "degradado, donde los duplicados diluyen la tasa por palabra; la preregistración lo advierte (apartado de puntuaciones).",
            f"{NP} {H} Nemotron en inglés con <i>flexible-extract</i>: {flex_k1} (k = 1) y {flex_k4} (k = 4), frente a {fin_k1} y {fin_k4} con "
            "<i>final_answer</i>, en la corrida vieja y en la nueva. Lo más probable es un problema del extractor (H5, sin validar), no del modelo.",
            f"{M} Piso del detector a k = 1 en Nemotron (palabras rotas por {per100}): en {fl['en']}, es {fl['es']}, de {fl['de']} y ru {fl['ru']}. "
            f"El piso AR de la preregistración es en {fl_en}, fr {fl_fr}, es {fl_es}, ru {fl_ru} y de {fl_de}. Los de y ru de k = 1 "
            "están casi al doble de ese piso. La causa queda abierta: k = 1 revela un token por paso, así que no co-revela nada. "
            f"Una posibilidad, sin comprobar {H}, es que revele en orden de confianza y no de izquierda a derecha, de modo que una "
            "pieza posterior de una palabra se revele antes que una anterior.",
            "La métrica de palabras rotas no está validada: no hay etiquetas humanas fuera de español e inglés. H1 (validar las hojas "
            "existentes) sigue pendiente. Toda cifra de palabras rotas de este reporte lleva esa advertencia.",
            f"Una semilla, {n200} problemas por lengua, greedy: no hay variación entre semillas. H7 (variación entre corridas) sigue "
            "abierta: la lectura de H2 y de la réplica de lote no aísla una sola causa, y la decisión es de Ciro.",
            f"{H} En la réplica de lote de Fast-dLLM v2 a k = 4, la diferencia de es es de "
            f"{cell(RSBS, 'diff_word_break_per_100', 'f2s', case='fast-dllm-v2 k4-b16', lang='es')}: probablemente sale del lote, no de la "
            "máquina (H2 y H3 muestran tokens idénticos en las celdas probadas, con lote fijo; en las demás celdas es una hipótesis).",
            "H5 (extractor de respuestas) sigue abierto. El extractor de <i>final_answer</i> no tiene validación humana en este reporte.",
        ]
    )

    # ----- 7 sources and differences between sources
    st.append(heading("Fuentes y diferencias entre fuentes", 1, "8"))
    st += bullets(
        [
            f"Correcciones: las tres diferencias de fuentes de la primera versión (piso AR, la fila de {tok_row2} tokens de ft-es y "
            "la parada del VM) quedaron corregidas en los RESULT.md; este reporte ya las refleja.",
            f"Procedencia del driver {drv_old}: está en los <i>launch-env.txt</i> de comparación de checkpoint 1 a 4, de ft-es checkpoint 1 y 2 "
            "y de Nemotron checkpoint 1. Esos archivos registran la ruta de uv del usuario: <i>franco</i> (<i>/home/franco/.local/bin/uv</i>) "
            "en checkpoint 2 a 4, ft-es 1 y 2, y Nemotron 1; <i>cvilmer</i> en checkpoint 1. Ninguno registra el nombre de la VM. "
            "Que el usuario franco corresponde a <i>fs-l4</i>, la VM de Franco, se apoya en el RESULT.md de checkpoint 2 («Franco's GCP L4 VM») "
            "y en la preregistración de H2 a H4, que atribuye el dato a los <i>launch-env.txt</i>; esos archivos no contienen el nombre de la VM. "
            "Checkpoint 1 corresponde a <i>dllm-research-l4</i>, la VM de Ciro, según la preregistración.",
            "Archivos leídos: <i>results/paper-gaps/RESULT.md</i>, <i>RUNLOG.md</i>, <i>h2/</i>, <i>h3/</i>, <i>h4/</i> "
            "(CSV y JSON); <i>results/ft-es/checkpoint-3/RESULT.md</i> y su <i>tables/report-20261210T001403Z/</i>; <i>results/ft-es-c3-tau/</i>; "
            "<i>results/ft-es-c1-mgsm-es/</i>; los <i>items.csv</i> de cada spec; <i>results/comparison-final/checkpoint-1/tables/table37.md</i>; "
            "<i>specs/paper_gaps/preregistration.md</i>; <i>specs/ft_es_experiment/preregistration.md</i>; y "
            "<i>vault/30-experiments/2026-12-09-paper-gap-runs-plan.md</i>.",
        ]
    )
    return st


def main() -> None:
    story = build_story()
    doc = Doc(PDF, title=TITLE, author="dllm-planners (Claude Code, para Ciro)")
    doc.multiBuild(story)
    (HERE / "data" / "pdf_tables.json").write_text(
        json.dumps(TABLES, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(
        f"wrote {PDF.relative_to(ROOT)} ({PDF.stat().st_size // 1024} KB); {len(REG)} registered numbers"
    )


if __name__ == "__main__":
    main()
