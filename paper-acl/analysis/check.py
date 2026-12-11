"""Checker of the paper's numbers. Exit code 1 on any failure.

    python paper-acl/analysis/check.py [--data-root DIR] [--report PATH]

1. Rebuilds the registry from the sources and compares it with generated/registry.json
   and generated/numbers.tex (a stale or hand-edited generated file fails).
2. Reads every `cell` entry again with a reader of its own (csv.reader, positional) and
   compares the formatted value with the display string; compares every `computed` entry
   that names a published cell with that cell; searches every `literal` pattern.
3. TeX: every \\N{key} used in sections/ and generated/tables/ is registered; any other
   number written in sections/*.tex must match analysis/literal_whitelist.txt.
4. Figures: every figure sidecar (figures/*.json) lists registry keys and the values drawn;
   they must equal the registry.
Entries with no published counterpart are listed (exploratory analyses), not failed.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paperlib import GENERATED, PAPER_DIR, fmt_value, tex_number  # noqa: E402

csv.field_size_limit(10**9)
WHITELIST = Path(__file__).resolve().parent / "literal_whitelist.txt"
N_RE = re.compile(r"\\N\{([^}]*)\}")
# Commands whose braces hold names, not numbers printed as results.
STRIP_RE = re.compile(
    r"\\(?:N|ex|ref|autoref|cref|Cref|label|cite[a-z]*|input|include|includegraphics|bibliography|"
    r"begin|end|usepackage|documentclass|vspace|hspace|resizebox|scalebox|multicolumn|multirow|"
    r"cmidrule|setlength|addtolength|footnotesize|url|href)\*?(?:\[[^\]]*\])*(?:\{[^{}]*\})*"
)
NUM_RE = re.compile(r"(?<![A-Za-z\\@])[+\-]?\d[\d,]*(?:\.\d+)?%?")


def independent_cell(root: Path, rel: str, where: dict, column: str) -> float:
    """Positional re-read of one CSV cell (does not share code with paperlib.read_csv)."""
    with open(root / rel, encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        pos = {name: i for i, name in enumerate(header)}
        hits = [row for row in reader if all(row[pos[k]] == str(v) for k, v in where.items())]
    if len(hits) != 1:
        raise ValueError(f"{rel}: {len(hits)} rows match {where}")
    text = hits[0][pos[column]].strip()
    return float(text) if text else float("nan")


def load_whitelist() -> list[re.Pattern[str]]:
    pats = []
    if WHITELIST.exists():
        for line in WHITELIST.read_text(encoding="utf-8").splitlines():
            line = line.rstrip()
            if line and not line.startswith("#"):
                pats.append(re.compile(line))
    return pats


def strip_tex(text: str) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)  # comments
    prev = None
    while prev != text:
        prev = text
        text = STRIP_RE.sub(" ", text)
    return text


def lint_tex(keys: set[str]) -> tuple[list[str], set[str]]:
    problems: list[str] = []
    used: set[str] = set()
    whitelist = load_whitelist()
    files = sorted((PAPER_DIR / "sections").glob("*.tex")) + sorted(
        (GENERATED / "tables").glob("*.tex")
    )
    for path in files:
        raw = path.read_text(encoding="utf-8")
        for key in N_RE.findall(raw):
            used.add(key)
            if key not in keys:
                problems.append(f"{path.name}: \\N{{{key}}} is not a registered number")
        if path.parent.name != "sections":
            continue  # generated tables hold only \N{} macros and labels
        for lineno, line in enumerate(raw.splitlines(), 1):
            body = strip_tex(line)
            for wl in whitelist:
                body = wl.sub(" ", body)
            for m in NUM_RE.finditer(body):
                problems.append(
                    f"{path.name}:{lineno}: literal number {m.group(0)!r} (use \\N{{key}} or whitelist it)"
                )
    return problems, used


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=GENERATED / "check_report.md")
    args = ap.parse_args(argv)

    from build import build_registry  # noqa: PLC0415

    problems: list[str] = []
    reg = build_registry(args.data_root)
    root = reg.root

    # 1. generated files are current
    reg_path = GENERATED / "registry.json"
    if not reg_path.exists():
        problems.append("generated/registry.json is missing: run build.py")
        stored = {}
    else:
        stored = {e["key"]: e for e in json.loads(reg_path.read_text(encoding="utf-8"))["entries"]}
    for key in sorted(set(stored) | set(reg.entries)):
        if key not in stored:
            problems.append(f"{key}: not in generated/registry.json (stale build)")
        elif key not in reg.entries:
            problems.append(
                f"{key}: in generated/registry.json but no longer registered (stale build)"
            )
        elif stored[key]["display"] != reg.entries[key].display:
            problems.append(
                f"{key}: generated {stored[key]['display']!r} != rebuilt {reg.entries[key].display!r}"
            )
    tex_path = GENERATED / "numbers.tex"
    tex = tex_path.read_text(encoding="utf-8") if tex_path.exists() else ""
    for key, e in reg.entries.items():
        if f"\\csname num@{key}\\endcsname{{{tex_number(e.display)}}}" not in tex:
            problems.append(f"{key}: generated/numbers.tex does not hold {e.display!r}")

    # 2. every entry against its source
    counts = {
        "cell": 0,
        "computed_vs_published": 0,
        "computed_no_counterpart": 0,
        "literal": 0,
        "quoted": 0,
        "derived": 0,
        "interval": 0,
    }
    unverified: list[str] = []
    for key, e in sorted(reg.entries.items()):
        if e.kind == "cell":
            counts["cell"] += 1
            try:
                again = independent_cell(root, e.files[0], e.where, e.column) * e.scale
                if fmt_value(again, e.fmt) != e.display:
                    problems.append(
                        f"{key}: display {e.display!r} != source {fmt_value(again, e.fmt)!r} ({e.source})"
                    )
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{key}: cannot re-read source ({exc})")
        elif e.kind == "computed" and e.published:
            counts["computed_vs_published"] += 1
            p = e.published
            try:
                ref = independent_cell(root, p["path"], p["where"], p["column"]) * p["scale"]
                if not abs(ref - e.value) <= p["tol"] or math.isnan(ref):
                    problems.append(
                        f"{key}: computed {e.value!r} vs published {ref!r} ({p['path']})"
                    )
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{key}: cannot read published cell ({exc})")
        elif e.kind == "computed":
            counts["computed_no_counterpart"] += 1
            unverified.append(key)
        elif e.kind == "literal":
            counts["literal"] += 1
            text = (root / e.files[0]).read_text(encoding="utf-8", errors="replace")
            if not re.search(e.pattern, text):
                problems.append(f"{key}: pattern /{e.pattern}/ not found in {e.files[0]}")
        elif e.kind == "derived":
            counts["derived"] += 1  # recomputed from its inputs by the rebuild in step 1
        elif e.kind == "quoted":
            counts["quoted"] += 1
            log = e.note.rsplit("log=", 1)[-1]
            text = (PAPER_DIR / log).read_text(encoding="utf-8", errors="replace")
            if not re.search(e.pattern, text):
                problems.append(f"{key}: pattern /{e.pattern}/ not found in reading log {log}")
        else:
            counts["interval"] += 1

    # 3. TeX
    tex_problems, used = lint_tex(set(reg.entries))
    problems += tex_problems
    unused = sorted(set(reg.entries) - used)

    # 4. figure sidecars
    n_fig = 0
    for side in sorted((PAPER_DIR / "figures").glob("*.json")):
        n_fig += 1
        drawn = json.loads(side.read_text(encoding="utf-8"))
        if not (PAPER_DIR / "figures" / (side.stem + ".pdf")).exists():
            problems.append(f"figures/{side.stem}.pdf is missing")
        for key, value in drawn.get("keys", {}).items():
            if key not in reg.entries:
                problems.append(f"figures/{side.name}: key {key} is not registered")
            elif not math.isclose(float(value), reg.entries[key].value, rel_tol=1e-9, abs_tol=1e-9):
                problems.append(
                    f"figures/{side.name}: {key} drew {value} but the registry holds {reg.entries[key].value}"
                )

    pending = sorted((e.pending, k) for k, e in reg.entries.items() if e.pending)
    lines = [
        "# Number check report",
        "",
        f"Data root: `{root}` at `{json.loads(reg_path.read_text(encoding='utf-8'))['data_root_head'] if reg_path.exists() else '?'}`.",
        f"Entries: {len(reg.entries)} ({', '.join(f'{k} {v}' for k, v in counts.items())}). Figure sidecars: {n_fig}.",
        f"Result: {'FAIL, ' + str(len(problems)) + ' problem(s)' if problems else 'PASS'}.",
        "",
        "## Problems",
        *([f"- {p}" for p in problems] or ["None."]),
        "",
        "## Computed here with no published counterpart (exploratory; covered by unit tests only)",
        *(
            [f"- `{k}`: {reg.entries[k].display} ({reg.entries[k].source})" for k in unverified]
            or ["None."]
        ),
        "",
        "## Numbers that depend on a pending gap run",
        *([f"- {h}: `{k}`" for h, k in pending] or ["None."]),
        "",
        "## Registered but not used in the text or tables",
        *([f"- `{k}`" for k in unused] or ["None."]),
        "",
    ]
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(f"check: {len(reg.entries)} entries, {len(problems)} problem(s); report -> {args.report}")
    for p in problems[:60]:
        print("  FAIL", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
