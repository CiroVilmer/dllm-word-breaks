"""Download a pinned file into the gitignored cache and check its sha256 (the large scoring assets:
fastText `lid.176.bin`, the LanguageTool zip). Streams to a temp file next to the target and only
renames it into place when the hash matches, so a bad or partial download is never kept."""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

CHUNK = 1 << 20

Opener = Callable[[str], Iterable[bytes]]


def _urlopen_chunks(url: str) -> Iterator[bytes]:
    with urllib.request.urlopen(url, timeout=300) as response:  # noqa: S310 (pinned https)
        while chunk := response.read(CHUNK):
            yield chunk


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, sha256: str) -> None:
    """Raise ValueError unless the file's sha256 is the pinned one."""
    got = sha256_file(path)
    if got != sha256:
        raise ValueError(f"{path}: sha256 {got} differs from the pinned {sha256}")


def download_verified(
    url: str,
    path: Path,
    sha256: str,
    *,
    opener: Opener | None = None,
    log: Callable[[str], None] = print,
) -> Path:
    """`path` with the pinned sha256: downloaded from `url` if missing, re-checked if present."""
    path = Path(path)
    if path.is_file():
        verify_file(path, sha256)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    digest = hashlib.sha256()
    with tmp.open("wb") as handle:
        for chunk in (opener or _urlopen_chunks)(url):
            digest.update(chunk)
            handle.write(chunk)
    got = digest.hexdigest()
    if got != sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"{url}: sha256 {got} differs from the pinned {sha256}")
    tmp.replace(path)
    log(f"fetched {path.name}")
    return path
