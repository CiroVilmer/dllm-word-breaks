"""Download the fastText language-identification model that `language_fidelity@1` needs (no GPU,
about 126 MB; licence CC BY-SA 3.0).

The file `lid.176.bin` comes from Meta's pinned URL and its sha256 is checked
(`dllm_planners.metrics.lid`). It goes to .cache/fasttext/ (gitignored). An existing file is only
re-checked, so re-running is cheap.

Usage:
    uv run python scripts/fetch_lid.py [--dest PATH]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dllm_planners.metrics.lid import DEFAULT_LID_PATH, fetch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_LID_PATH)
    args = parser.parse_args(argv)
    try:
        path = fetch(args.dest)
    except (OSError, ValueError) as err:
        print(f"fetch failed: {err}", file=sys.stderr)
        return 1
    print(f"checked {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
