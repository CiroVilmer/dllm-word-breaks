# ruff: noqa: E501
"""Locators for the numbers of the report: every printed number is read from a source file through one
of these locators, so `check_numbers.py` can read it again and compare.

Locator kinds (a dict with key "t"):
- csv: {"t": "csv", "file": path, "where": {col: value, ...}, "col": col, ["rev": git revision]}
  The row whose `where` columns equal the given strings (exactly one row must match). With "rev", the
  file is read at that git revision (`git show rev:file`), for files that changed later.
- json: {"t": "json", "file": path, "path": [key, ...]}
- text: {"t": "text", "file": path, "literal": "...", "num": "..."}: the literal must occur in the file and
  contain `num`, the number as the source writes it (thousands commas allowed).
- derived: {"t": "derived", "expr": "100*(a+b)/c", "args": {name: locator}}: arithmetic on other locators.

Paths are relative to the repository root, except the ones that start with "../" (sibling folders of the
repository, read-only) or are absolute.
"""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def path_of(file: str) -> Path:
    p = Path(file)
    return p if p.is_absolute() else (ROOT / p)


@cache
def _text(file: str, rev: str | None = None) -> str:
    if rev:
        out = subprocess.run(
            ["git", "show", f"{rev}:{file}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return out.stdout
    return path_of(file).read_text(encoding="utf-8")


@cache
def csv_rows(file: str, rev: str | None = None) -> tuple:
    return tuple(csv.DictReader(io.StringIO(_text(file, rev))))


@cache
def json_doc(file: str):
    return json.loads(_text(file))


def text_of(file: str) -> str:
    return _text(file)


NUM = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def parse(v: str):
    """CSV cell to a Python value: int, float, or the string itself (unstripped, so leading spaces of
    token pieces survive)."""
    if v is None:
        return None
    s = v.strip()
    if s == "":
        return None
    if NUM.fullmatch(s):
        if re.fullmatch(r"[-+]?\d+", s):
            return int(s)
        return float(s)
    return v


def find_row(file: str, where: dict, rev: str | None = None) -> dict:
    hits = [r for r in csv_rows(file, rev) if all(r.get(k) == str(v) for k, v in where.items())]
    if len(hits) != 1:
        raise KeyError(f"{file}{'@' + rev if rev else ''}: {len(hits)} rows match {where}")
    return hits[0]


def resolve(loc: dict):
    t = loc["t"]
    if t == "csv":
        row = find_row(loc["file"], loc["where"], loc.get("rev"))
        if loc["col"] not in row:
            raise KeyError(f"{loc['file']}: no column {loc['col']}")
        return parse(row[loc["col"]])
    if t == "json":
        d = json_doc(loc["file"])
        for k in loc["path"]:
            d = d[k]
        return d
    if t == "text":
        txt = _text(loc["file"])
        if loc["literal"] not in txt:
            raise KeyError(f"{loc['file']}: literal not found: {loc['literal']!r}")
        if loc["num"] not in loc["literal"]:
            raise KeyError(f"number {loc['num']!r} not inside literal {loc['literal']!r}")
        num = loc["num"]
        if re.fullmatch(r"[-+]?[\d,]+(\.\d+)?", num):
            return parse(num.replace(",", ""))
        return num
    if t == "csvcount":
        where = loc.get("where", {})
        return sum(
            1
            for r in csv_rows(loc["file"], loc.get("rev"))
            if all(r.get(k) == str(v) for k, v in where.items())
        )
    if t == "derived":
        env = {name: resolve(a) for name, a in loc["args"].items()}
        return eval(loc["expr"], {"__builtins__": {}, "min": min, "max": max, "abs": abs}, env)  # noqa: S307
    raise ValueError(f"unknown locator kind {t}")


def source_of(loc: dict) -> str:
    t = loc["t"]
    if t == "csv":
        w = ", ".join(f"{k}={v}" for k, v in loc["where"].items())
        rev = f" (git {loc['rev']})" if loc.get("rev") else ""
        return f"{loc['file']}{rev} [{w}] col {loc['col']}"
    if t == "json":
        return f"{loc['file']} {'/'.join(str(p) for p in loc['path'])}"
    if t == "text":
        return f"{loc['file']} (texto: “{loc['literal']}”)"
    if t == "csvcount":
        w = ", ".join(f"{k}={v}" for k, v in loc.get("where", {}).items())
        return f"{loc['file']}: número de filas{' con ' + w if w else ''}"
    if t == "derived":
        parts = "; ".join(f"{n} = {source_of(a)}" for n, a in loc["args"].items())
        return f"derivado: {loc['expr']} con {parts}"
    return "?"


def files_of(loc: dict) -> list[str]:
    if loc["t"] == "derived":
        out = []
        for a in loc["args"].values():
            out += files_of(a)
        return sorted(set(out))
    return [loc["file"] + (f"@{loc['rev']}" if loc.get("rev") else "")]


def key_of(loc: dict) -> str:
    """A readable, unique key for values.json."""
    t = loc["t"]

    def short(f):
        f = f.replace("results/comparison-final/", "").replace("results/", "")
        f = f.replace("../dllm-planners-analysis/", "analysis:")
        return f

    if t == "csv":
        w = ",".join(f"{k}={v}" for k, v in loc["where"].items())
        rev = f"@{loc['rev']}" if loc.get("rev") else ""
        return f"{short(loc['file'])}{rev}[{w}].{loc['col']}"
    if t == "json":
        return f"{short(loc['file'])}:{'/'.join(str(p) for p in loc['path'])}"
    if t == "text":
        return f"{short(loc['file'])}~{loc['literal']}#{loc['num']}"
    if t == "csvcount":
        w = ",".join(f"{k}={v}" for k, v in loc.get("where", {}).items())
        return f"{short(loc['file'])}#rows[{w}]"
    if t == "derived":
        args = ";".join(f"{n}={key_of(a)}" for n, a in loc["args"].items())
        return f"=({loc['expr']}|{args})"
    raise ValueError(t)
