"""Download the Hunspell dictionaries that `broken_words@2` needs (no GPU, about 22 MB).

The files come from LibreOffice/dictionaries at a pinned commit and every sha256 is checked
(`dllm_planners.metrics.hunspell`). They go to .cache/hunspell/<commit>/ (gitignored). Existing
files are only re-checked, so re-running is cheap.

Usage:
    uv run python scripts/fetch_dictionaries.py [--lang es --lang en] [--dest DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dllm_planners.metrics.hunspell import DEFAULT_DICT_DIR, LANG_DICTS, fetch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", action="append", choices=sorted(LANG_DICTS))
    parser.add_argument("--dest", type=Path, default=DEFAULT_DICT_DIR)
    args = parser.parse_args(argv)
    try:
        paths = fetch(args.dest, args.lang or sorted(LANG_DICTS))
    except (OSError, ValueError) as err:
        print(f"fetch failed: {err}", file=sys.stderr)
        return 1
    print(f"{len(paths)} file(s) checked in {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
