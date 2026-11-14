# ruff: noqa: E501
"""Number registry of the report. Every number printed in the PDF goes through `X.num` (or a helper that
calls it): the value is read from its source file through a locator (`registry.py`), stored in
values.json under a readable key, formatted in Spanish style and recorded with the section where it is
printed (numbers.md). `check_numbers.py` reads every source again and compares."""

from __future__ import annotations

import re

import registry


def fmt(x, d=2, sign=False, scale=1.0, pct=False, unit=""):
    """Spanish style: decimal comma, dot for thousands from five digits up, true minus sign."""
    if x is None:
        return "n/d"
    if isinstance(x, bool):
        return "sí" if x else "no"
    if isinstance(x, str):
        return x
    x = x * scale
    if d == 0:
        r = round(x)
        s = f"{abs(r):,}".replace(",", ".")
        if abs(r) < 10000:
            s = s.replace(".", "")
        neg = r < 0
        pos = r > 0
    else:
        s = f"{abs(x):,.{d}f}"
        intpart, _, dec = s.partition(".")
        intpart = intpart.replace(",", ".")
        if len(intpart.replace(".", "")) < 5:
            intpart = intpart.replace(".", "")
        s = intpart + ("," + dec if dec else "")
        neg = x < 0 and float(f"{abs(x):.{d}f}") != 0
        pos = x > 0 and float(f"{abs(x):.{d}f}") != 0
    if neg:
        s = "−" + s
    elif sign and pos:
        s = "+" + s
    if pct:
        s += " %"
    return s + unit


class Ctx:
    def __init__(self):
        self.V: dict[str, dict] = {}
        self.used: list[dict] = []
        self.section = ""
        self.cov: list[dict] = []

    # ----------------------------------------------------------------------------- numbers
    def num(self, loc, d=2, sign=False, scale=1.0, pct=False, unit=""):
        val = registry.resolve(loc)
        key = registry.key_of(loc)
        self.V[key] = {"value": val, "source": registry.source_of(loc), "loc": loc}
        text = fmt(val, d, sign=sign, scale=scale, pct=pct, unit=unit)
        self.used.append(
            {
                "section": self.section,
                "text": text,
                "key": key,
                "fmt": {"d": d, "sign": sign, "scale": scale, "pct": pct, "unit": unit},
            }
        )
        return text

    def row(self, file, rev=None, **where):
        return Row(self, file, where, rev)

    def j(self, file, *path, d=2, **kw):
        return self.num({"t": "json", "file": file, "path": list(path)}, d, **kw)

    def jraw(self, file, *path):
        return registry.resolve({"t": "json", "file": file, "path": list(path)})

    def t(self, file, literal, num=None, d=None, **kw):
        """A number written in a markdown source (RESULT.md, COST.md, ...). `num` is the number as the
        source writes it (default: the whole literal); `d` defaults to its decimals."""
        num = num if num is not None else literal
        if d is None:
            m = re.search(r"\.(\d+)", num)
            d = len(m.group(1)) if m else 0
        return self.num({"t": "text", "file": file, "literal": literal, "num": num}, d, **kw)

    def der(self, expr, d=2, **args):
        """Arithmetic on other locators (hand arithmetic on counts)."""
        return self.num({"t": "derived", "expr": expr, "args": args}, d)

    def derloc(self, expr, **args):
        return {"t": "derived", "expr": expr, "args": args}

    def ci(self, lo_loc, hi_loc, d=2, **kw):
        return f"[{self.num(lo_loc, d, **kw)}; {self.num(hi_loc, d, **kw)}]"

    # ----------------------------------------------------------------------------- coverage
    def covered(self, kind, paths, label):
        c = {"kind": kind, "paths": list(paths), "label": label, "section": self.section}
        self.cov.append(c)
        return c


class Row:
    def __init__(self, ctx, file, where, rev):
        self.ctx, self.file, self.where, self.rev = (
            ctx,
            file,
            {k: str(v) for k, v in where.items()},
            rev,
        )

    def loc(self, col):
        loc = {"t": "csv", "file": self.file, "where": self.where, "col": col}
        if self.rev:
            loc["rev"] = self.rev
        return loc

    def __call__(self, col, d=2, **kw):
        return self.ctx.num(self.loc(col), d, **kw)

    def raw(self, col):
        return registry.resolve(self.loc(col))

    def ci(self, lo, hi, d=2, **kw):
        return f"[{self(lo, d, **kw)}; {self(hi, d, **kw)}]"
