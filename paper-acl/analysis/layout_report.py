"""Layout report of main.pdf (run after latexmk): where each section starts, and for each
float the page of its first mention in the text against the page where LaTeX placed it.

    python paper-acl/analysis/layout_report.py [paper-dir]

A float is flagged when it sits two or more pages from its first mention. Double-column
floats land at the top of the page after their declaration, so a far float is fixed by
declaring it earlier in the source. Needs pymupdf.
"""

from __future__ import annotations

import pathlib
import re
import sys

import pymupdf

HEADS = [
    "Introduction",
    "Background and Related Work",
    "Experimental Setup",
    "RQ1",
    "RQ2",
    "RQ3",
    "RQ4",
    "Conclusion",
    "Limitations",
    "References",
]


def main(argv: list[str]) -> int:
    paper = pathlib.Path(argv[0]) if argv else pathlib.Path(__file__).resolve().parent.parent
    doc = pymupdf.open(paper / "main.pdf")
    flat = [" ".join(p.get_text().split()) for p in doc]
    print("pages:", len(flat))
    for head in HEADS:
        pattern = re.compile(r"^(\d+ )?" + re.escape(head))
        for i, page in enumerate(doc):
            blocks = [b for b in page.get_text("blocks") if len(" ".join(b[4].split())) < 70]
            hit = next((b for b in blocks if pattern.match(" ".join(b[4].split()))), None)
            if hit:
                col = "left" if hit[0] < 290 else "right"
                down = round(100 * hit[1] / page.rect.height)
                print(f"  {head:<28} page {i + 1}, {col} column, {down}% down")
                break

    aux = (paper / "main.aux").read_text(encoding="utf-8", errors="replace")
    backslash = chr(92)
    label = re.compile(
        re.escape(backslash + "newlabel{") + r"((?:tab|fig):[^}]*)\}\{\{([^}]*)\}\{(\d+)\}"
    )
    far = 0
    print("floats (first mention -> placed):")
    for name, number, placed in label.findall(aux):
        kind = "Table" if name.startswith("tab") else "Figure"
        mention = re.compile(re.escape(f"{kind} {number}") + r"(?![\d:])")
        first = next((i + 1 for i, text in enumerate(flat) if mention.search(text)), None)
        gap = int(placed) - first if first else None
        flag = ""
        if gap is not None and abs(gap) >= 2:
            flag = "  <-- far"
            far += 1
        print(
            f"  {kind} {number:<3} {name:<18} mention p.{first}  placed p.{placed}  gap {gap}{flag}"
        )
    return 1 if far else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
