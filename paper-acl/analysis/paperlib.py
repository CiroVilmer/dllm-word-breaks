"""Number registry of the ACL paper.

Every number printed in the paper is one registry entry: a key, a value, a display string
and the file it comes from. `build.py` writes the entries as LaTeX macros
(`generated/numbers.tex`, used as `\\N{key}`) and as `generated/registry.json`;
`check.py` reads each entry again from its source and fails on any mismatch.

Entry kinds
- cell:     one cell of a published CSV (results/ or reports/), read verbatim.
- computed: derived in this folder from per-item files (`results/<exp>/items.csv`) or from
            other cells; may carry a `published` cell that the checker compares it with.
- literal:  a design constant that a named file states (spec, table note); the checker
            looks for `pattern` in that file.

All paths are relative to the data root: the main checkout of the repo, because
`results/*/items.csv` and `runs/` are gitignored and exist only there.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

csv.field_size_limit(10**9)

PAPER_DIR = Path(__file__).resolve().parent.parent
GENERATED = PAPER_DIR / "generated"
KEY_RE = re.compile(r"^[a-z0-9]+(?:[.\-][a-z0-9]+)*$")


def default_data_root() -> Path:
    """Main checkout of the repo (parent of the shared .git directory)."""
    out = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=PAPER_DIR,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return Path(out).parent


class RegistryError(ValueError):
    pass


# --------------------------------------------------------------------------- formatting


def fmt_value(value: float, fmt: str) -> str:
    """Display string in plain text (ASCII minus). `fmt` is a Python format spec; two extras:
    'int' (rounded integer with thousands separator) and 'x.1f'-style specs pass through."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise RegistryError("cannot format a missing value")
    if fmt == "int":
        return f"{int(round(value)):,}"
    return format(value, fmt)


def tex_number(display: str) -> str:
    """LaTeX form of a display string: math minus, thin-space thousands."""
    out = re.sub(r"(?<=\d),(?=\d{3})", "{,}", display)
    if out.startswith("-"):
        out = "$-$" + out[1:]
    return out.replace("[-", "[$-$").replace(" -", " $-$")


# --------------------------------------------------------------------------- CSV access


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def find_row(
    rows: Sequence[Mapping[str, str]], where: Mapping[str, Any], path: Path
) -> Mapping[str, str]:
    hits = [r for r in rows if all(str(r.get(k, "")) == str(v) for k, v in where.items())]
    if len(hits) != 1:
        raise RegistryError(f"{path}: {len(hits)} rows match {dict(where)} (need exactly 1)")
    return hits[0]


def to_float(text: Any) -> float:
    if text is None or str(text).strip() == "":
        return float("nan")
    return float(text)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- registry


@dataclass
class Entry:
    key: str
    value: float
    display: str
    kind: str  # cell | computed | literal
    fmt: str
    source: str  # human-readable: file (+ selector)
    files: list[str] = field(default_factory=list)  # data-root-relative paths behind the value
    where: dict[str, Any] | None = None  # cell: row selector
    column: str | None = None  # cell: column
    scale: float = 1.0  # cell: display value = cell * scale
    published: dict[str, Any] | None = None  # computed: {path, where, column, scale, tol}
    pattern: str | None = None  # literal: regex expected in the file
    status: str = "measured"  # measured | exploratory | sourced
    pending: str = ""  # gap run this number depends on (H1..H7), if any
    note: str = ""


class Registry:
    def __init__(self, data_root: Path | None = None):
        self.root = Path(data_root) if data_root else default_data_root()
        self.entries: dict[str, Entry] = {}
        self._csv_cache: dict[Path, list[dict[str, str]]] = {}

    # ---- access
    def path(self, rel: str) -> Path:
        p = self.root / rel
        if not p.exists():
            raise RegistryError(f"missing source file: {rel} (data root {self.root})")
        return p

    def csv(self, rel: str) -> list[dict[str, str]]:
        p = self.path(rel)
        if p not in self._csv_cache:
            self._csv_cache[p] = read_csv(p)
        return self._csv_cache[p]

    def value(self, key: str) -> float:
        return self.entries[key].value

    def display(self, key: str) -> str:
        return self.entries[key].display

    # ---- registration
    def _add(self, entry: Entry) -> float:
        if not KEY_RE.match(entry.key):
            raise RegistryError(
                f"bad key {entry.key!r}: lowercase letters, digits, '.' and '-' only"
            )
        if entry.key in self.entries:
            raise RegistryError(f"duplicate key {entry.key!r}")
        self.entries[entry.key] = entry
        return entry.value

    def cell(
        self,
        key: str,
        rel: str,
        where: Mapping[str, Any],
        column: str,
        fmt: str,
        *,
        scale: float = 1.0,
        status: str = "measured",
        pending: str = "",
        note: str = "",
    ) -> float:
        """One cell of a published CSV. `scale` converts units (0.615 -> 61.5 with scale=100)."""
        row = find_row(self.csv(rel), where, self.path(rel))
        if column not in row:
            raise RegistryError(f"{rel}: no column {column!r}")
        value = to_float(row[column]) * scale
        return self._add(
            Entry(
                key=key,
                value=value,
                display=fmt_value(value, fmt),
                kind="cell",
                fmt=fmt,
                source=f"{rel} [{', '.join(f'{k}={v}' for k, v in where.items())}] {column}",
                files=[rel],
                where=dict(where),
                column=column,
                scale=scale,
                status=status,
                pending=pending,
                note=note,
            )
        )

    def computed(
        self,
        key: str,
        value: float,
        fmt: str,
        *,
        source: str,
        files: Sequence[str],
        published: Mapping[str, Any] | None = None,
        status: str = "measured",
        pending: str = "",
        note: str = "",
    ) -> float:
        """A value derived here. `published` = {path, where, column, scale?, tol?}: a published
        cell the checker compares it with (default tolerance: half a unit of the last printed digit)."""
        for rel in files:
            self.path(rel)
        pub = None
        if published is not None:
            pub = dict(published)
            pub.setdefault("scale", 1.0)
            pub.setdefault("tol", half_unit(fmt))
            row = find_row(self.csv(pub["path"]), pub["where"], self.path(pub["path"]))
            ref = to_float(row[pub["column"]]) * pub["scale"]
            if not abs(ref - value) <= pub["tol"]:
                raise RegistryError(
                    f"{key}: computed {value!r} differs from published {ref!r} "
                    f"({pub['path']} {pub['where']} {pub['column']}), tol {pub['tol']}"
                )
        return self._add(
            Entry(
                key=key,
                value=float(value),
                display=fmt_value(float(value), fmt),
                kind="computed",
                fmt=fmt,
                source=source,
                files=list(files),
                published=pub,
                status=status,
                pending=pending,
                note=note,
            )
        )

    def literal(
        self,
        key: str,
        value: float,
        fmt: str,
        *,
        rel: str,
        pattern: str,
        status: str = "measured",
        note: str = "",
    ) -> float:
        """A design constant stated by a named file; `pattern` (regex) must occur in that file."""
        text = self.path(rel).read_text(encoding="utf-8", errors="replace")
        if not re.search(pattern, text):
            raise RegistryError(f"{key}: pattern {pattern!r} not found in {rel}")
        return self._add(
            Entry(
                key=key,
                value=float(value),
                display=fmt_value(float(value), fmt),
                kind="literal",
                fmt=fmt,
                source=f"{rel} ~ /{pattern}/",
                files=[rel],
                pattern=pattern,
                status=status,
                note=note,
            )
        )

    def quoted(
        self,
        key: str,
        value: float,
        fmt: str,
        *,
        paper: str,
        log: str,
        pattern: str,
        note: str = "",
    ) -> float:
        """A number reported by another paper (never ours). `log` is a reading log under
        paper-acl/ that quotes the passage; `pattern` (regex) must occur in it. `paper` is the
        citation key plus the section or table read."""
        text = (PAPER_DIR / log).read_text(encoding="utf-8", errors="replace")
        if not re.search(pattern, text):
            raise RegistryError(f"{key}: pattern {pattern!r} not found in reading log {log}")
        return self._add(
            Entry(
                key=key,
                value=float(value),
                display=fmt_value(float(value), fmt),
                kind="quoted",
                fmt=fmt,
                source=f"reported by {paper}; reading log paper-acl/{log} ~ /{pattern}/",
                files=[],
                pattern=pattern,
                status="sourced",
                note=(note + " " if note else "") + f"log={log}",
            )
        )

    def derived(
        self,
        key: str,
        fn: Callable[..., float],
        from_keys: Sequence[str],
        fmt: str,
        *,
        how: str,
        note: str = "",
    ) -> float:
        """Arithmetic on registered entries (a difference, a ratio, a maximum): `fn(*values)`.
        The entry inherits files, status and pending marks from its inputs; `how` says the formula."""
        src = [self.entries[k] for k in from_keys]
        value = float(fn(*[e.value for e in src]))
        statuses = {e.status for e in src}
        return self._add(
            Entry(
                key=key,
                value=value,
                display=fmt_value(value, fmt),
                kind="derived",
                fmt=fmt,
                source=f"{how} of {', '.join(from_keys)}",
                files=sorted({f for e in src for f in e.files}),
                status="exploratory" if "exploratory" in statuses else sorted(statuses)[0],
                pending=",".join(sorted({e.pending for e in src if e.pending})),
                note=note,
            )
        )

    def interval(self, key: str, lo_key: str, hi_key: str) -> None:
        """Register `key` as the display '[lo, hi]' of two existing entries (no new number)."""
        lo, hi = self.entries[lo_key], self.entries[hi_key]
        self._add(
            Entry(
                key=key,
                value=float("nan"),
                display=f"[{lo.display}, {hi.display}]",
                kind="interval",
                fmt="",
                source=f"{lo_key}, {hi_key}",
                files=sorted(set(lo.files) | set(hi.files)),
                status=lo.status,
                pending=lo.pending,
            )
        )

    # ---- output
    def write(self, out_dir: Path = GENERATED) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        lines = [
            "% GENERATED by paper-acl/analysis/build.py. Do not edit: rerun the build.",
            "\\makeatletter",
            "\\newcommand{\\N}[1]{\\@ifundefined{num@#1}{\\errmessage{Undefined paper number: #1}}{\\csname num@#1\\endcsname}}",
            "\\makeatother",
        ]
        for key in sorted(self.entries):
            e = self.entries[key]
            lines.append(
                f"\\expandafter\\def\\csname num@{key}\\endcsname{{{tex_number(e.display)}}}"
            )
        (out_dir / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        files = sorted({f for e in self.entries.values() for f in e.files})
        payload = {
            "data_root_head": git_head(self.root),
            "sources": {f: sha256_file(self.root / f) for f in files},
            "entries": [asdict_clean(self.entries[k]) for k in sorted(self.entries)],
        }
        (out_dir / "registry.json").write_text(
            json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=True) + "\n",
            encoding="utf-8",
        )
        rows = ["| key | value | kind | status | pending | source |", "|---|---|---|---|---|---|"]
        for key in sorted(self.entries):
            e = self.entries[key]
            src = (e.source + (f" ; note: {e.note}" if e.note else "")).replace("|", "/")
            rows.append(f"| `{key}` | {e.display} | {e.kind} | {e.status} | {e.pending} | {src} |")
        (out_dir / "keys_all.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def asdict_clean(entry: Entry) -> dict[str, Any]:
    d = asdict(entry)
    if isinstance(d["value"], float) and math.isnan(d["value"]):
        d["value"] = None
    return d


def half_unit(fmt: str) -> float:
    """Half a unit of the last printed digit of a format spec ('+.2f' -> 0.005)."""
    if fmt == "int":
        return 0.5
    m = re.search(r"\.(\d+)f", fmt)
    return 0.5 * 10 ** (-int(m.group(1))) if m else 0.5


def git_head(root: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- per-item data


def load_items(root: Path, experiments: Sequence[str]) -> list[dict[str, str]]:
    """Rows of results/<experiment>/items.csv for each experiment, in order."""
    rows: list[dict[str, str]] = []
    for exp in experiments:
        p = root / "results" / exp / "items.csv"
        if not p.exists():
            raise RegistryError(f"missing per-item file: results/{exp}/items.csv")
        rows += read_csv(p)
    return rows


def items_files(experiments: Sequence[str]) -> list[str]:
    return [f"results/{exp}/items.csv" for exp in experiments]


def index_cells(
    rows: Sequence[Mapping[str, str]], key: Callable[[Mapping[str, str]], tuple] | None = None
) -> dict[tuple, dict[str, Mapping[str, str]]]:
    """(model, benchmark, setting, lang) -> {pair id: row}. The first experiment that has a
    cell wins, so list the experiment that owns a cell first."""
    key = key or (lambda r: (r["model"], r["benchmark"], r["setting"], r["lang"]))
    idx: dict[tuple, dict[str, Mapping[str, str]]] = {}
    owner: dict[tuple, str] = {}
    for r in rows:
        k = key(r)
        if owner.setdefault(k, r["experiment"]) != r["experiment"]:
            continue
        cell = idx.setdefault(k, {})
        if r["pair"] in cell:
            raise RegistryError(f"duplicate pair {r['pair']} in cell {k} of {r['experiment']}")
        cell[r["pair"]] = r
    return idx


def ifeval_language_exclusion(idx: Mapping[tuple, Mapping[str, Mapping[str, str]]]) -> set[str]:
    """Pairs whose IFEval prompt asks, in either language, for a response in another language."""
    out: set[str] = set()
    for (_, bench, _, _), cell in idx.items():
        if bench != "ifeval":
            continue
        for pair, r in cell.items():
            if str(r.get("ifeval_has_language_instr", "")).strip().lower() in ("true", "1", "1.0"):
                out.add(pair)
    return out


# --------------------------------------------------------------------------- bootstrap


def paired_bootstrap(
    stat: Callable[[np.ndarray], float],
    n: int,
    *,
    strata: Sequence[Any] | None = None,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap over paired items. `stat(idx)` maps an index array (rows 0..n-1,
    with repeats) to a number. With `strata`, items are resampled within each stratum.
    Returns (estimate on all items, 2.5th percentile, 97.5th percentile)."""
    if n <= 0:
        raise RegistryError("paired_bootstrap needs at least one item")
    rng = np.random.default_rng(seed)
    full = np.arange(n)
    est = float(stat(full))
    if strata is None:
        groups = [full]
    else:
        s = np.asarray(strata)
        if len(s) != n:
            raise RegistryError("strata length differs from n")
        groups = [np.flatnonzero(s == g) for g in dict.fromkeys(s.tolist())]
    reps = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        reps[i] = stat(idx)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return est, float(lo), float(hi)


def ratio_of_sums(
    num: np.ndarray, den: np.ndarray, scale: float = 100.0
) -> Callable[[np.ndarray], float]:
    """Statistic scale * sum(num[idx]) / sum(den[idx]); NaN when the denominator is zero."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)

    def stat(idx: np.ndarray) -> float:
        d = den[idx].sum()
        return float(scale * num[idx].sum() / d) if d else float("nan")

    return stat


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) != len(b) or len(a) < 3:
        raise RegistryError("pearson needs two equal-length vectors with at least 3 points")
    return float(np.corrcoef(a, b)[0, 1])
