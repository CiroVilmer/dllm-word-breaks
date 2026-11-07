"""Download the LanguageTool release that `grammar@1` needs (no GPU, no Java needed to fetch;
about 250 MB zip; LanguageTool is LGPL 2.1, see COPYING.txt in the release).

The zip comes from language-tool-python's GitHub releases, at the release pinned in
`dllm_planners.metrics.languagetool` (the default of language-tool-python 3.4.0), and its sha256
(from that package's manifest) is checked before it is unpacked into
.cache/language_tool_python/LanguageTool-<version>/ (gitignored). An existing release folder is
reused. Running the server needs Java >= 17; the script reports whether it is on the PATH.

Usage:
    uv run python scripts/fetch_languagetool.py [--dest DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dllm_planners.metrics.languagetool import DEFAULT_LT_DIR, fetch, java_status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_LT_DIR)
    args = parser.parse_args(argv)
    try:
        path = fetch(args.dest)
    except (OSError, ValueError) as err:
        print(f"fetch failed: {err}", file=sys.stderr)
        return 1
    ok, reason = java_status()
    print(f"LanguageTool in {path}; {reason}" + ("" if ok else " (grammar@1 cannot run yet)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
