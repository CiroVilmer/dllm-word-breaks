"""Redact a Claude Code session trace before committing it.

Issue #14 asks for a pass over the trace for keys and personal data before it is committed.

Usage: python redact_trace.py IN OUT   (IN is a .jsonl trace or a plain-text tool-result file)

What it removes, in every string of every JSON line (or in the whole text of a non-JSONL file):
- the body of the runner's global ~/.claude/CLAUDE.md, both where it is rendered into a prompt
  ("Contents of ...") and where an "instructions" attachment stores it raw ({path, content});
- email addresses (this also hits author emails that pdftotext printed from papers);
- API-key-like tokens (Anthropic, GitHub, OpenAI).
It keeps everything else, including the project CLAUDE.md/AGENTS.md and the project memory index.
It prints a count per rule. Check the output by hand for anything else personal before committing.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

GLOBAL_CLAUDE_MD = re.compile(
    r"(Contents of [^\n]*?[\\/]\.claude[\\/]CLAUDE\.md[^\n]*\n)"
    r"(.*?)(?=\n\s*Contents of |</system-reminder>|\Z)",
    re.DOTALL,
)
GLOBAL_PATH = re.compile(r"[\\/]\.claude[\\/]CLAUDE\.md$")
GLOBAL_NOTE = (
    "[REDACTED: the runner's global ~/.claude/CLAUDE.md (personal instructions); "
    "not part of this repo]\n"
)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
KEYS = re.compile(
    r"\b(?:sk-ant-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9]{32,}"
    r"|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"
)


def redact(text: str, counts: Counter) -> str:
    text, n = GLOBAL_CLAUDE_MD.subn(lambda m: m.group(1) + GLOBAL_NOTE, text)
    counts["global_claude_md"] += n
    text, n = KEYS.subn("[REDACTED-KEY]", text)
    counts["api_key"] += n
    text, n = EMAIL.subn("[REDACTED-EMAIL]", text)
    counts["email"] += n
    return text


def walk(obj: object, counts: Counter) -> object:
    if isinstance(obj, str):
        return redact(obj, counts)
    if isinstance(obj, list):
        return [walk(v, counts) for v in obj]
    if isinstance(obj, dict):
        path, content = obj.get("path"), obj.get("content")
        if isinstance(path, str) and GLOBAL_PATH.search(path) and isinstance(content, str):
            counts["global_claude_md"] += 1  # an "instructions" attachment: {path, content}
            obj = {**obj, "content": GLOBAL_NOTE}
        return {k: walk(v, counts) for k, v in obj.items()}
    return obj


def main(src: Path, dst: Path) -> None:
    counts: Counter = Counter()
    raw = src.read_text(encoding="utf-8")
    if src.suffix == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line]
        out = "".join(json.dumps(walk(r, counts), ensure_ascii=False) + "\n" for r in rows)
    else:
        out = redact(raw, counts)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not out.endswith("\n"):
        out += "\n"  # the repo's end-of-file-fixer hook requires a final newline
    dst.write_text(out, encoding="utf-8", newline="\n")  # LF on every OS, like the source traces
    print(f"{src.name} -> {dst}: {dict(counts)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
