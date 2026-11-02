"""Read datasets from JSONL and hash their canonical form.

Canonical bytes: items sorted by id, one JSON object per line (UTF-8, ensure_ascii=False, sorted
keys, compact separators), "\n" line endings, trailing newline. The sha256 is taken over that
form, so re-saving or reformatting the file does not change it. Fields in
`schema.OMIT_WHEN_DEFAULT` are left out while at their default (None), so a dataset written before
they existed keeps its sha256.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from dllm_planners.data.schema import OMIT_WHEN_DEFAULT, DatasetItem


def canonical_bytes(items: Sequence[DatasetItem]) -> bytes:
    lines = []
    for item in sorted(items, key=lambda i: i.id):
        obj = dataclasses.asdict(item)
        obj["tags"] = list(item.tags)
        for name in OMIT_WHEN_DEFAULT:
            if obj[name] is None:
                del obj[name]
        lines.append(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    return "".join(line + "\n" for line in lines).encode("utf-8")


def dataset_sha256(items: Sequence[DatasetItem]) -> str:
    return hashlib.sha256(canonical_bytes(items)).hexdigest()


def read_dataset(path: str | Path) -> tuple[list[DatasetItem], str]:
    fields = {f.name for f in dataclasses.fields(DatasetItem)}
    items: list[DatasetItem] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8-sig") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                unknown = set(obj) - fields
                if unknown:
                    raise ValueError(f"unknown fields {sorted(unknown)}")
                item = DatasetItem(**obj)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            if item.id in seen:
                raise ValueError(f"{path}:{lineno}: duplicate id {item.id!r}")
            seen.add(item.id)
            items.append(item)
    if not items:
        raise ValueError(f"{path}: dataset is empty")
    return items, dataset_sha256(items)
