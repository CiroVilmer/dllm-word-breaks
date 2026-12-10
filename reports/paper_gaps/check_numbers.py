# ruff: noqa: E501
"""Checks every number printed in huecos-paper-resultados.pdf against its source, with code that does not
share the builder's helpers. Run from the repository root:

    uv run --no-project --with reportlab --with pillow --with pypdf python reports/paper_gaps/check_numbers.py

What it does:
1. Rebuilds the PDF through build_pdf.main(). That also writes data/pdf_tables.json: every table's cells as
   printed, in document order.
2. Replays each registry entry from its source with its own reader and formatter:
   - csv / csvrow: the cell of the row selected by column values (exactly one row) or by index;
   - label: the CSV text mapped to Spanish (yes, no, reverse, inconclusive);
   - lit: the passage (prefix + number + suffix) must occur in the file, and the number is extracted from
     the file at that place (the builder's printed text is only compared, never used as the source);
   - ident: a decoder identifier must occur in its file;
   - json / jcount / count: the JSON path, identical-output counts, and row counts;
   - calc: the formula, re-typed here (pct_change, sum, hours, usd), over its replayed inputs;
   - konst: the constants of this report, written again here.
3. Checks the table cells in their rows: every table's rows must appear, in order and each row contiguous,
   in the text extracted from the PDF (after removing whitespace). A changed, moved or missing cell breaks it.
4. Checks the numbers in the PDF text with their sign: every registered number must appear with its sign,
   and every number with a sign (or with more than one digit) must be registered. Only unsigned single digits
   are exempt (section, design and cell numbers such as «k = 4»), as in the ft-es reports. The footer
   «Página N» is taken out by its text (one per page), and the labels «Cuadro N» / «Figura N» (which must
   run 1..k in order) are checked and removed.

Figure annotations are not read from the PNGs: they are drawn from the CSVs in figures.py (see README).
Exit code 0 when everything passes. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import build_pdf  # noqa: E402

PDF = build_pdf.PDF
TABLES_JSON = HERE / "data" / "pdf_tables.json"
KONST = {
    "rate": 0.85,
    "s_per_hour": 3600.0,
    "alpha": 0.05,
}  # the constants of this report, written again here
LABELS = {"yes": "sí", "no": "no", "reverse": "invertido", "inconclusive": "no concluyente"}
NUM_RX = r"[+\-−]?\d+(?:[.,]\d+)*"
STR_RX = r"[\w.]+"
SIGNED_TOKEN = re.compile(r"(?<![\w@/\-.])([+\-−]?\d+(?:[.,]\d+)*)(?![\w/\-])")
FULL_NUM = re.compile(r"[+\-−]?\d+(?:[.,]\d+)*")
fails: list[str] = []
checked = 0


def fail(msg: str) -> None:
    fails.append(msg)


def own_fmt(x, kind: str) -> str:
    """Own formatter, written separately from build_pdf.fmt."""
    if kind == "str":
        return str(x)
    if kind == "label":
        return LABELS[str(x)]
    if kind == "g":
        return format(float(x), "g").replace(".", ",").replace("-", "−")
    signed = kind.endswith("s")
    base = kind[:-1] if signed else kind
    if base == "int":
        v, d = float(round(float(x))), 0
    elif base == "p1":
        v, d = float(x) * 100, 1
    else:
        v, d = float(x), int(base[1:])
    body = format(abs(v), f",.{d}f").replace(",", "#").replace(".", ",").replace("#", ".")
    if round(v, d) == 0:
        return body
    if v < 0:
        return "−" + body
    return ("+" if signed else "") + body


def own_num(raw: str) -> float:
    return float(raw.replace("−", "-").replace("+", "").replace(",", ""))


def read_csv(rel: str) -> list[dict]:
    with open(ROOT / rel, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def only(rel: str, sel: dict) -> dict:
    hit = [r for r in read_csv(rel) if all(r[k] == v for k, v in sel.items())]
    if len(hit) != 1:
        raise ValueError(f"{rel}: {len(hit)} rows for {sel}")
    return hit[0]


def read_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def read_text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def passage_value(rel: str, prefix: str, suffix: str, kind: str) -> str:
    """The number (or string) that stands between prefix and suffix in the file. Exactly one value."""
    rx = (
        re.escape(prefix)
        + "(?P<v>"
        + (STR_RX if kind == "str" else NUM_RX)
        + ")"
        + re.escape(suffix)
    )
    hits = {m.group("v") for m in re.finditer(rx, read_text(rel))}
    if len(hits) != 1:
        raise ValueError(f"{rel}: passage {prefix!r}..{suffix!r} gives {sorted(hits)}")
    return hits.pop()


def replay_input(spec: list) -> float:
    tag = spec[0]
    if tag == "csv":
        _, rel, col, sel = spec
        return float(only(rel, sel)[col])
    if tag == "csvrow":
        _, rel, col, idx = spec
        return float(read_csv(rel)[idx][col])
    if tag == "lit":
        _, rel, prefix, suffix = spec
        return own_num(passage_value(rel, prefix, suffix, "num"))
    if tag == "konst":
        _, name, value = spec
        if abs(KONST[name] - float(value)) > 1e-12:
            fail(f"konst {name}: {value} != {KONST[name]}")
        return KONST[name]
    if tag == "count":
        _, rel, sel = spec
        return float(sum(1 for r in read_csv(rel) if all(r[k] == v for k, v in sel.items())))
    raise ValueError(tag)


FORMULAS = {
    "pct_change": lambda a, b: 100 * (b / a - 1),
    "sum": lambda *v: sum(v),
    "hours": lambda *v: sum(v) / 3600,
    "usd": lambda h, r: h * r,
}


def check_entry(e: dict) -> None:
    global checked
    t = e["type"]
    if t == "csv":
        want = own_fmt(only(e["src"], e["sel"])[e["col"]], e["kind"])
    elif t == "csvrow":
        want = own_fmt(read_csv(e["src"])[e["index"]][e["col"]], e["kind"])
    elif t == "label":
        want = own_fmt(only(e["src"], e["sel"])[e["col"]], "label")
    elif t == "lit":
        raw = passage_value(e["src"], e["prefix"], e["suffix"], e["kind"])
        want = raw if e["kind"] == "str" else own_fmt(own_num(raw), e["kind"])
    elif t == "ident":
        if e["token"] not in read_text(e["src"]):
            fail(f"ident: {e['src']} lacks {e['token']!r}")
        want = e["token"]
    elif t == "json":
        v = read_json(e["src"])
        for part in e["path"].split("."):
            v = v[part]
        want = own_fmt(v, e["kind"])
    elif t == "jcount":
        d = read_json(e["src"])["first_diff_token"]
        n = sum(1 for k, v in d.items() if k.startswith(e["prefix"]) and v is None)
        want = own_fmt(n, e["kind"])
    elif t == "count":
        n = sum(1 for r in read_csv(e["src"]) if all(r[k] == v for k, v in e["sel"].items()))
        want = own_fmt(n, e["kind"])
    elif t == "calc":
        vals = [replay_input(i) for i in e["inputs"]]
        if e["name"] not in FORMULAS:
            fail(f"unknown formula {e['name']}")
            return
        want = own_fmt(FORMULAS[e["name"]](*vals), e["kind"])
    elif t == "konst":
        if abs(KONST[e["name"]] - float(e["value"])) > 1e-12:
            fail(f"konst {e['name']}: {e['value']} != {KONST[e['name']]}")
        want = own_fmt(KONST[e["name"]], e["kind"])
    else:
        fail(f"unknown registry type {t}")
        return
    checked += 1
    if want != e["text"]:
        fail(
            f"{t}: printed {e['text']!r} but the source gives {want!r} ({e.get('src', e.get('name'))})"
        )


def pdf_pages() -> list[str]:
    """The text of each page without its footer. The footer is the text «Página N» (build_pdf.Doc), taken out
    by that text: exactly one per page, and only that one. Nothing is taken out by position or by value."""
    from pypdf import PdfReader

    pages = []
    for i, p in enumerate(PdfReader(str(PDF)).pages, start=1):
        text = (p.extract_text() or "").replace(" ", " ").replace(" ", " ")
        footer = f"Página {i}"
        if text.count(footer) != 1:
            fail(
                f"page {i}: the footer {footer!r} occurs {text.count(footer)} times, expected once"
            )
        pages.append(text.replace(footer, "", 1))
    return pages


def check_tables(text: str) -> None:
    """Each table's rows, in order and each row contiguous, in the text extracted from the PDF."""
    norm = "".join(text.split())
    pos = 0
    for t in json.loads(TABLES_JSON.read_text(encoding="utf-8")):
        for row in t["cells"]:
            key = "".join("".join(c.split()) for c in row)
            if not key:
                continue
            found = norm.find(key, pos)
            if found < 0:
                fail(
                    f"table {t['num']}: row not found in order in the PDF: {[c[:30] for c in row[:3]]}"
                )
                return
            pos = found + len(key)
        checked_tables.append(t["num"])


checked_tables: list[int] = []


def check_pdf(registered: set[str]) -> int:
    pages = pdf_pages()
    text = "\n".join(pages)
    for kind in ("Cuadro", "Figura"):
        found = [int(m.group(1)) for m in re.finditer(rf"{kind} (\d+)\.", text)]
        if found != list(range(1, len(found) + 1)):
            fail(f"{kind} numbers are not 1..{len(found)} in order: {found}")
        text = re.sub(rf"{kind} \d+\.", f"{kind}.", text)
    check_tables(text)
    tokens = [m.group(1) for m in SIGNED_TOKEN.finditer(text)]
    seen: dict[str, int] = {}
    for tok in tokens:
        seen[tok] = seen.get(tok, 0) + 1
    reg = {r for r in registered if FULL_NUM.fullmatch(r)}
    for r in sorted(reg):
        if r not in seen:
            fail(f"registered number not found in the PDF text (with its sign): {r!r}")
    for tok in sorted(seen):
        if tok in reg or (tok.isdigit() and len(tok) == 1):
            continue
        fail(f"number in the PDF text with no registry entry: {tok!r} (x{seen[tok]})")
    return len(pages)


RAW = "reports/paper_gaps/data/raw_results.csv"


def check_raw() -> None:
    """Section 2: every row of raw_results.csv recomputed from its items file (counts, word and break
    totals, the ratio of sums, the mean tokens per forward and, where the items carry the column,
    the mean accuracy). The paired-bootstrap CI is produced by gap_h4.cell_rate and is not replayed
    here; the check only requires the estimate to lie inside its CI."""
    global checked
    cache: dict[str, list[dict]] = {}
    for r in read_csv(RAW):
        if r["source"] not in cache:
            cache[r["source"]] = read_csv(r["source"])
        cell = [
            x
            for x in cache[r["source"]]
            if x["model"] == r["model"] and x["setting"] == r["setting"] and x["lang"] == r["lang"]
        ]
        tag = f"raw {r['block']} {r['row']} {r['lang']}"
        if len(cell) != int(r["n_items"]):
            fail(f"{tag}: {len(cell)} items, CSV says {r['n_items']}")
        scored = [x for x in cell if x["bw_words"] != ""]
        words = sum(float(x["bw_words"]) for x in scored)
        broken = sum(float(x["bw_non_word"]) + float(x["bw_splice"]) for x in scored)
        n_pos = sum(1 for x in scored if float(x["bw_words"]) > 0)
        if int(float(r["words"])) != int(words) or int(float(r["broken"])) != int(broken):
            fail(f"{tag}: words/broken {words}/{broken}, CSV {r['words']}/{r['broken']}")
        if n_pos != int(r["n_scored"]):
            fail(f"{tag}: scored {n_pos}, CSV {r['n_scored']}")
        est = 100 * broken / words
        if abs(est - float(r["wb_per_100"])) > 1e-6 * max(1.0, est):
            fail(f"{tag}: ratio {est!r} != CSV {r['wb_per_100']}")
        lo, hi = float(r["wb_ci_low"]), float(r["wb_ci_high"])
        if not (lo <= float(r["wb_per_100"]) <= hi):
            fail(f"{tag}: estimate outside its CI")
        tpf = sum(float(x["tpf_content"]) for x in cell) / len(cell)
        if abs(tpf - float(r["tpf_mean"])) > 1e-9:
            fail(f"{tag}: mean tpf {tpf!r} != CSV {r['tpf_mean']}")
        has_col = "mgsm_final_correct" in cell[0]
        if has_col and all(x["mgsm_final_correct"] != "" for x in cell):
            acc = sum(float(x["mgsm_final_correct"]) for x in cell) / len(cell)
            if abs(acc - float(r["acc_mean"])) > 1e-9:
                fail(f"{tag}: accuracy {acc!r} != CSV {r['acc_mean']}")
            if not r["acc_source"].startswith("items column"):
                fail(f"{tag}: accuracy comes from the column but the CSV says {r['acc_source']}")
        elif not r["acc_source"].startswith("recomputed"):
            fail(f"{tag}: no accuracy column, but the CSV does not say it was recomputed")
        checked += 1


def main() -> int:
    build_pdf.main()
    check_raw()
    reg = build_pdf.REG
    print(f"PDF written with {len(reg)} registered numbers")
    for e in reg:
        check_entry(e)
    registered = {e["text"] for e in reg if e["type"] != "ident"}
    n_pages = check_pdf(registered)
    if fails:
        print(f"FAIL: {len(fails)} problem(s)")
        for f in fails:
            print(" -", f)
        return 1
    print(
        f"OK: {checked} checks passed (registry replayed from the sources, {len(checked_tables)} tables checked row by row, "
        f"signed numbers scanned in the text of {n_pages} pages)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
