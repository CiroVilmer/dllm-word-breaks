# ruff: noqa: E501
"""Checks every number printed in huecos-paper-resultados.pdf against its source, with code that does not
share the builder's helpers. Run from the repository root:

    uv run --no-project --with reportlab --with pillow --with pypdf python reports/paper_gaps/check_numbers.py

What it does:
1. Rebuilds the PDF through build_pdf.main() and takes the registry of printed numbers (REG).
2. Replays each registry entry from its source with its own reader and formatter:
   - csv / csvrow: the cell of the row selected by column values (exactly one row) or by index;
   - label: the CSV text mapped to Spanish (yes -> sí);
   - lit: the needle must occur in the text file, and the value must print as written;
   - json: the dotted path of the JSON file;
   - jcount: entries of the JSON map with the prefix whose first_diff_token is None;
   - count: rows of the CSV that match the column values;
   - calc: the formula, re-typed here (pct_change, sum, hours, usd), over its replayed inputs;
   - konst: the price assumption, against the value written here.
3. Extracts the PDF text, drops the page footers (the page number that closes each page) and the
   structural labels «Cuadro N» / «Figura N» (which must run 1..k in order), and checks that:
   - every registered number appears in the text, and
   - every other number in the text is a single digit (section, design and cell numbers such as
     «k = 4»), as in the ft-es reports.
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
KONST = {"rate": 0.85, "s_per_hour": 3600.0}  # the constants of this report, written again here
LABELS = {"yes": "sí", "no": "no"}
NUM = re.compile(r"[+−]?\d+(?:[.,]\d+)*")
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


def replay_input(spec: list) -> float:
    tag = spec[0]
    if tag == "csv":
        _, rel, col, sel = spec
        return float(only(rel, sel)[col])
    if tag == "csvrow":
        _, rel, col, idx = spec
        return float(read_csv(rel)[idx][col])
    if tag == "lit":
        _, rel, needle, value = spec
        if needle not in read_text(rel):
            fail(f"calc input: {rel} lacks {needle!r}")
        return float(value)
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
        if e["needle"] not in read_text(e["src"]):
            fail(f"lit: {e['src']} lacks {e['needle']!r}")
        want = e["value"] if e["kind"] == "str" else own_fmt(float(e["value"]), e["kind"])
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
        if e["name"] == "pct_change":
            v = FORMULAS["pct_change"](vals[0], vals[1])
        elif e["name"] == "sum":
            v = FORMULAS["sum"](*vals)
        elif e["name"] == "hours":
            v = FORMULAS["hours"](*vals)
        elif e["name"] == "usd":
            v = FORMULAS["usd"](vals[0], vals[1])
        else:
            fail(f"unknown formula {e['name']}")
            return
        want = own_fmt(v, e["kind"])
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
    from pypdf import PdfReader

    reader = PdfReader(str(PDF))
    pages = []
    for i, p in enumerate(reader.pages, start=1):
        text = (p.extract_text() or "").replace(" ", " ").replace("\xa0", " ")
        # drop the page footer: the page number as the last token of the page
        stripped = text.rstrip()
        tail = re.search(r"(\d+)\s*$", stripped)
        if tail and tail.group(1) == str(i):
            text = stripped[: tail.start()]
        pages.append(text)
    return pages


def check_pdf(registered: set[str]) -> int:
    pages = pdf_pages()
    text = "\n".join(pages)
    # structural labels: Cuadro N and Figura N must run 1..k in order
    for kind in ("Cuadro", "Figura"):
        found = [int(m.group(1)) for m in re.finditer(rf"{kind} (\d+)\.", text)]
        if found != list(range(1, len(found) + 1)):
            fail(f"{kind} numbers are not 1..{len(found)} in order: {found}")
        text = re.sub(rf"{kind} \d+\.", f"{kind}.", text)
    # keep only tokens not glued to letters, slashes, dashes or dots (paths, dates, identifiers)
    toks = []
    for m in re.finditer(r"(?<![\w@/\-.])[+−]?\d+(?:[.,]\d+)*(?![\w/\-])", text):
        toks.append(m.group(0))
    seen: dict[str, int] = {}
    for t in toks:
        key = t.lstrip("+−")
        seen[key] = seen.get(key, 0) + 1
    reg_keys = {r.lstrip("+−") for r in registered if NUM.fullmatch(r)}
    for r in sorted(reg_keys):
        if r not in seen:
            fail(f"registered number not found in the PDF text: {r!r}")
    for key in sorted(seen):
        if key in reg_keys or (len(key) == 1 and key.isdigit()):
            continue
        fail(f"number in the PDF text with no registry entry: {key!r} (x{seen[key]})")
    return len(pages)


def main() -> int:
    build_pdf.main()
    reg = build_pdf.REG
    print(f"PDF written with {len(reg)} registered numbers")
    for e in reg:
        check_entry(e)
    registered = {e["text"] for e in reg}
    n_pages = check_pdf(registered)
    if fails:
        print(f"FAIL: {len(fails)} problem(s)")
        for f in fails:
            print(" -", f)
        return 1
    print(
        f"OK: {checked} checks passed (registry replayed from the sources; PDF of {n_pages} pages text scanned, "
        "every number registered or a single digit)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
