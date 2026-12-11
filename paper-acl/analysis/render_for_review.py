"""Material for reviewers: each section as plain text with every number annotated by its key.

    python paper-acl/analysis/render_for_review.py [--out paper-acl/reviews/material]

Writes, per section, `<name>.txt` where `\\N{key}` becomes `value [[key]]`, the generated
tables it inputs (expanded the same way), `registry-used.md` (key, value, kind, status,
pending, source for every key the paper uses), `paper.txt` (text of main.pdf) and PNG renders
of the figures. Reads generated/registry.json; run build.py first. Needs pymupdf for the PDF
text and the figure renders (skipped with a note when it is missing).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
N_RE = re.compile(r"\\N\{([^}]*)\}")
INPUT_RE = re.compile(r"\\input\{(generated/tables/[^}]*)\}")


def expand(text: str, entries: dict, used: set[str]) -> str:
    def table(m: re.Match) -> str:
        body = (PAPER / (m.group(1) + ".tex")).read_text(encoding="utf-8")
        return f"\n%%% BEGIN {m.group(1)}\n{body}\n%%% END {m.group(1)}\n"

    text = INPUT_RE.sub(table, text)

    def num(m: re.Match) -> str:
        key = m.group(1)
        used.add(key)
        e = entries.get(key)
        return f"{e['display']} [[{key}]]" if e else f"??? [[{key}: NOT REGISTERED]]"

    return N_RE.sub(num, text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=PAPER / "reviews" / "material")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    reg = json.loads((PAPER / "generated" / "registry.json").read_text(encoding="utf-8"))
    entries = {e["key"]: e for e in reg["entries"]}
    used: set[str] = set()
    for path in sorted((PAPER / "sections").glob("*.tex")):
        text = expand(path.read_text(encoding="utf-8"), entries, used)
        (out / f"{path.stem}.txt").write_text(text, encoding="utf-8")
    lines = [
        "# Registry entries used by the paper",
        "",
        f"Data root HEAD: `{reg['data_root_head']}`. Paths are relative to the main checkout.",
        "",
        "| key | value | kind | status | pending | source |",
        "|---|---|---|---|---|---|",
    ]
    for key in sorted(used):
        e = entries.get(key)
        if not e:
            lines.append(f"| `{key}` | NOT REGISTERED | | | | |")
            continue
        src = e["source"].replace("|", "/")
        extra = ""
        if e.get("published"):
            p = e["published"]
            extra = f" ; checked against {p['path']} {p['where']} {p['column']}"
        if e.get("note"):
            extra += f" ; note: {e['note']}".replace("|", "/")
        lines.append(
            f"| `{key}` | {e['display']} | {e['kind']} | {e['status']} | {e['pending']} "
            f"| {src}{extra} |"
        )
    (out / "registry-used.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import pymupdf  # noqa: PLC0415
    except ImportError:
        print("pymupdf missing: no paper.txt and no figure renders")
        return 0
    pdf = PAPER / "main.pdf"
    if pdf.exists():
        doc = pymupdf.open(pdf)
        text = "\n".join(f"\n===== page {i + 1} =====\n{p.get_text()}" for i, p in enumerate(doc))
        (out / "paper.txt").write_text(text, encoding="utf-8")
        for i, page in enumerate(doc):
            page.get_pixmap(dpi=110).save(out / f"page-{i + 1:02d}.png")
    for fig in sorted((PAPER / "figures").glob("*.pdf")):
        pymupdf.open(fig)[0].get_pixmap(dpi=200).save(out / f"{fig.stem}.png")
    print(f"review material -> {out} ({len(used)} keys used)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
