"""List the registry keys a .tex file uses and flag the ones that are not registered.

    python paper-acl/analysis/keys_used.py sections/04-rq1.tex [more.tex ...] [--values]

Reads generated/registry.json (run build.py first). Exit code 1 when a key is missing.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent
N_RE = re.compile(r"\\N\{([^}]*)\}")


def main(argv: list[str]) -> int:
    show = "--values" in argv
    files = [a for a in argv if not a.startswith("--")]
    reg = json.loads((PAPER / "generated" / "registry.json").read_text(encoding="utf-8"))
    entries = {e["key"]: e for e in reg["entries"]}
    missing = 0
    for name in files:
        path = Path(name) if Path(name).is_absolute() else PAPER / name
        text = path.read_text(encoding="utf-8")
        keys = list(dict.fromkeys(N_RE.findall(text)))
        words = len(re.sub(r"\\[a-zA-Z]+|[{}$~]", " ", text).split())
        print(f"{path.name}: {len(keys)} keys, about {words} words")
        for key in keys:
            if key not in entries:
                missing += 1
                print(f"  MISSING {key}")
            elif show:
                e = entries[key]
                flag = f" [{e['status']}{', pending ' + e['pending'] if e['pending'] else ''}]"
                print(f"  {key} = {e['display']}{flag}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
