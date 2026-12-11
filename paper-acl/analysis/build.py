"""Rebuild every number, table and figure of the paper from files.

    python paper-acl/analysis/build.py [--data-root DIR] [--no-figures] [--check]

Writes paper-acl/generated/numbers.tex, registry.json, tables/*.tex and paper-acl/figures/*.pdf.
`--check` then runs check.py and returns its exit code. No GPU; reads results/ and reports/
of the main checkout (per-item files are gitignored and exist only there).
Figures need matplotlib: `uv run --no-project --with numpy --with matplotlib python ...`.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paperlib import GENERATED, Registry  # noqa: E402

# Modules that register numbers, in order. Each exposes register(reg: Registry) -> None.
NUMBER_MODULES = [
    "numbers_literature",
    "numbers_design",
    "numbers_exp1",
    "numbers_exp1b",
    "numbers_nemotron",
    "numbers_ftes",
    "numbers_extra",
    "numbers_derived",
]


def build_registry(data_root: Path | None = None) -> Registry:
    reg = Registry(data_root)
    for name in NUMBER_MODULES:
        importlib.import_module(name).register(reg)
    return reg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--data-root", type=Path, default=None, help="main checkout (default: found through git)"
    )
    ap.add_argument("--no-figures", action="store_true", help="skip figures (no matplotlib needed)")
    ap.add_argument("--check", action="store_true", help="run check.py after building")
    args = ap.parse_args(argv)

    reg = build_registry(args.data_root)
    reg.write(GENERATED)
    print(f"numbers: {len(reg.entries)} entries -> {GENERATED / 'numbers.tex'}")

    import tables  # noqa: PLC0415

    for path in tables.write_all(reg):
        print(f"table: {path}")
    if not args.no_figures:
        import figures  # noqa: PLC0415

        for path in figures.write_all(reg):
            print(f"figure: {path}")
    if args.check:
        import check  # noqa: PLC0415

        return check.main(["--data-root", str(reg.root)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
