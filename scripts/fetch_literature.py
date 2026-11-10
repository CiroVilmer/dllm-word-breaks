"""Download the arXiv PDFs listed in literature/papers.txt.

Each non-comment line of papers.txt is "<arxiv-id> <filename>". Missing files are fetched from
https://arxiv.org/pdf/<arxiv-id> into literature/pdfs/<filename>, after checking the %PDF header.
Existing files are skipped, so re-running only fetches what is missing. Requests are spaced by
3 seconds to respect arXiv's rate limits.

Usage:
    uv run python scripts/fetch_literature.py [--help]
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LITERATURE = ROOT / "literature"
LIST_FILE = LITERATURE / "papers.txt"
PDF_DIR = LITERATURE / "pdfs"

PDF_URL = "https://arxiv.org/pdf/{arxiv_id}"
USER_AGENT = "dllm-planners-literature-fetch/1.0 (research use; python urllib)"
DELAY_SECONDS = 3.0
TIMEOUT_SECONDS = 120


def read_entries(path: Path) -> list[tuple[str, str]]:
    """Return (arxiv_id, filename) pairs, skipping blank lines and comments."""
    entries: list[tuple[str, str]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2:
            raise SystemExit(f"{path}:{lineno}: expected '<arxiv-id> <filename>', got {raw!r}")
        entries.append((parts[0], parts[1]))
    return entries


def fetch(arxiv_id: str) -> bytes:
    request = urllib.request.Request(
        PDF_URL.format(arxiv_id=arxiv_id), headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        description=(
            "Download the arXiv PDFs listed in literature/papers.txt into literature/pdfs/ "
            "(existing files are skipped; requests are spaced by 3 seconds). Takes no options."
        )
    )


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    if not LIST_FILE.exists():
        raise SystemExit(f"missing {LIST_FILE}")
    entries = read_entries(LIST_FILE)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    present = 0
    downloaded = 0
    failures: list[str] = []
    requests_made = 0

    for arxiv_id, filename in entries:
        target = PDF_DIR / filename
        if target.exists():
            present += 1
            continue
        if requests_made:
            time.sleep(DELAY_SECONDS)
        requests_made += 1
        try:
            data = fetch(arxiv_id)
        except OSError as exc:
            failures.append(f"{arxiv_id}: request failed ({exc})")
            continue
        if not data.startswith(b"%PDF"):
            failures.append(f"{arxiv_id}: response is not a PDF")
            continue
        partial = target.with_suffix(target.suffix + ".part")
        partial.write_bytes(data)
        partial.replace(target)
        downloaded += 1
        print(f"downloaded {arxiv_id} -> {filename} ({len(data) / 1e6:.2f} MB)")

    total_mb = sum((PDF_DIR / f).stat().st_size for _, f in entries if (PDF_DIR / f).exists())
    print(
        f"listed {len(entries)}: present {present}, downloaded {downloaded}, "
        f"failed {len(failures)}; on disk {total_mb / 1e6:.1f} MB"
    )
    for failure in failures:
        print(f"FAILED {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
