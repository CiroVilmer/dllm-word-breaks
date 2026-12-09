# ruff: noqa: E501
"""Checks every number printed in ft-es-checkpoint-2.pdf against its source, with code that does not
share the builder's helpers. Run from the repository root:

    uv run --no-project --with reportlab --with pillow --with pypdf python reports/experiment_3_ft_es/checkpoint_2/check_numbers.py

What it does:
1. Rebuilds the PDF through build_pdf.main() and takes the registry of printed numbers (REG).
2. Replays each registry entry from its source with its own reader and formatter:
   - csv: the cell of the named row (exactly one row must match);
   - calc: the formula, re-typed here (pct_change, usd, time_per_answer), over its inputs;
   - lit: the needle must occur in the text file and the value must print as written;
   - konst: the price assumption, against the value written here;
   - items: every row of items.csv must hold the value;
   - raw: the phrase must occur in the output_text of the named sample.
3. Recomputes the side-by-side means and rates (tokens per forward, NFE per answer, content tokens,
   cap hits, broken words per 100) from items.csv, and compares them with the tool's side-by-side CSV.
4. Extracts the PDF text and checks that every registered number appears in it, and that every
   other number in the text is a small integer (section, table or figure number).
Exit code 0 when everything passes. Not reviewed by a human.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import build_pdf  # noqa: E402

PDF = build_pdf.PDF
RATES = {"rate_lo": 0.74, "rate_hi": 0.85}  # the price assumptions of the request
SMALL = {str(i) for i in range(10)}  # section, table and figure numbers
fails: list[str] = []
checked = 0


def fail(msg: str) -> None:
    fails.append(msg)


def ok_fmt(x: float, kind: str) -> str:
    """Own Spanish formatter, written separately from build_pdf.fmt."""
    signed = kind.endswith("s")
    base = kind.rstrip("s")
    if base == "int":
        v, d = round(x), 0
    elif base == "p1":
        v, d = x * 100, 1
    else:
        v, d = x, int(base[1:])
    if d == 0:
        txt = f"{abs(round(v)):,}".replace(",", ".")
    else:
        txt = f"{abs(v):,.{d}f}"
        txt = txt.replace(",", "#").replace(".", ",").replace("#", ".")
    if round(v, d) == 0:
        return txt
    sign = "−" if v < 0 else ("+" if signed else "")
    return sign + txt


def read_csv(rel: str) -> list[dict]:
    with open(ROOT / rel, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def one(rel: str, sel: dict) -> dict:
    hit = [r for r in read_csv(rel) if all(r[k] == v for k, v in sel.items())]
    if len(hit) != 1:
        raise ValueError(f"{rel}: {len(hit)} rows for {sel}")
    return hit[0]


def replay_csv_cell(rel: str, col: str, sel: dict) -> float:
    return float(one(rel, sel)[col])


def replay_input(spec: tuple) -> float:
    if spec[0] == "csv":
        _, rel, col, sel = spec
        return replay_csv_cell(rel, col, sel)
    if spec[0] == "lit":
        _, rel, needle, value = spec
        text = (ROOT / rel).read_text(encoding="utf-8")
        if needle not in text:
            raise ValueError(f"{rel}: needle missing {needle!r}")
        return float(value)
    if spec[0] == "const":
        return float(spec[2])
    raise ValueError(spec)


FORMULAS = {
    "pct_change": lambda a, b: 100 * (b / a - 1),
    "usd": lambda h, r: h * r,
    "time_per_answer": lambda nfe2, nfe0, ratio: 100 * (nfe2 / nfe0 * ratio - 1),
}


def check_entry(e: dict) -> None:
    global checked
    t = e["type"]
    if t == "csv":
        v = replay_csv_cell(e["src"], e["col"], e["sel"])
        want = ok_fmt(v, e["kind"])
    elif t == "calc":
        vals = [replay_input(i) for i in e["inputs"]]
        want = ok_fmt(FORMULAS[e["name"]](*vals), e["kind"])
    elif t == "lit":
        text = (ROOT / e["src"]).read_text(encoding="utf-8")
        if e["needle"] not in text:
            fail(f"lit: {e['src']} lacks {e['needle']!r}")
        want = ok_fmt(float(e["value"]), e["kind"])
    elif t == "konst":
        if abs(RATES[e["name"]] - float(e["value"])) > 1e-12:
            fail(f"konst {e['name']}: {e['value']} != {RATES[e['name']]}")
        want = ok_fmt(RATES[e["name"]], e["kind"])
    elif t == "items":
        vals = {r[e["col"]] for r in read_csv(e["src"])}
        if vals != {e["value"]}:
            fail(f"items: {e['src']} {e['col']} takes {vals}")
        want = e["value"]
    elif t == "raw":
        run = ROOT / e["run"] / "samples" / e["sample"] / "result.json"
        out = json.loads(run.read_text(encoding="utf-8"))["output_text"]
        if e["phrase"] not in out:
            fail(f"raw: {e['sample']} lacks {e['phrase'][:60]!r}")
        want = e["phrase"]
    else:
        fail(f"unknown registry type {t}")
        return
    checked += 1
    if want != e["text"]:
        fail(f"{t}: printed {e['text']!r} but source gives {want!r} ({e})")


def check_recomputed() -> None:
    """Side-by-side means and rates from the raw items, against the tool's CSV."""
    items = read_csv(build_pdf.ITEMS)
    sbs = {r["metric"]: r for r in read_csv(build_pdf.SBS)}
    names = {
        "M0": "nemotron-labs-diffusion-3b",
        "M1": "nemotron-labs-diffusion-3b-ft-m1",
        "M2": "nemotron-labs-diffusion-3b-ft-m2",
    }
    for m, name in names.items():
        rows = [r for r in items if r["model"] == name]
        if len(rows) != 962:
            fail(f"{m}: {len(rows)} items")
            continue
        tpf = sum(float(r["tpf_content"]) for r in rows) / len(rows)
        nfe = sum(float(r["nfe_total"]) for r in rows) / len(rows)
        cont = sum(float(r["n_content"]) for r in rows) / len(rows)
        cap = sum(1 for r in rows if r["truncated"] == "true") / len(rows)
        broken = (
            100 * sum(float(r["bw_broken"]) for r in rows) / sum(float(r["bw_words"]) for r in rows)
        )
        for metric, val in (
            ("tpf", tpf),
            ("nfe", nfe),
            ("content_tokens", cont),
            ("cap_hits", cap),
            ("broken_per_100", broken),
        ):
            tool = float(sbs[metric][m])
            if abs(tool - val) > 1e-6 * max(1.0, abs(tool)):
                fail(f"recomputed {metric} {m}: items give {val!r}, tool CSV {tool!r}")
            else:
                global checked
                checked += 1


def check_pdf_text(registered: set[str]) -> None:
    from pypdf import PdfReader

    text = "\n".join(p.extract_text() or "" for p in PdfReader(str(PDF)).pages)
    text = text.replace("\u2009", " ").replace("\xa0", " ")
    # numbers: not glued to letters, slashes, dashes or dots from a path, date or identifier
    toks = re.findall(r"(?<![\w@/\-.])[+−]?\d+(?:[.,]\d+)*(?![\w/\-])", text)
    seen = {}
    for t in toks:
        key = t.lstrip("+−")
        seen.setdefault(key, 0)
        seen[key] += 1
    reg_keys = {r.lstrip("+−") for r in registered}
    for r in sorted(reg_keys):
        if r not in seen:
            fail(f"registered number not found in the PDF text: {r!r}")
    for key in sorted(seen):
        if key in reg_keys or key in SMALL:
            continue
        fail(f"number in the PDF text with no registry entry: {key!r} (x{seen[key]})")


def main() -> int:
    build_pdf.main()
    reg = build_pdf.REG
    print(f"PDF written with {len(reg)} registered numbers")
    for e in reg:
        check_entry(e)
    check_recomputed()
    registered = {e["text"] for e in reg if e["type"] != "raw"}
    check_pdf_text(registered)
    if fails:
        print(f"FAIL: {len(fails)} problem(s)")
        for f in fails:
            print(" -", f)
        return 1
    print(
        f"OK: {checked} checks passed (registry replayed, side-by-side recomputed from items.csv, PDF text scanned)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
