"""Synthetic es + en dataset for the speed-script tests: the shape of the MGSM pilot file
(`mgsm-<lang>-NNNN` ids, `pair` = `mgsm-NNNN`, the language as the first tag)."""

import dataclasses
import json
from pathlib import Path

from dllm_planners.data.schema import DatasetItem


def synthetic_items(n_per_lang: int = 50, langs: tuple[str, ...] = ("es", "en")):
    items = []
    for lang in langs:
        for n in range(1, n_per_lang + 1):
            items.append(
                DatasetItem(
                    id=f"mgsm-{lang}-{n:04d}",
                    lang=lang,
                    text=f"Question {n} in {lang}",
                    source="synthetic",
                    license="MIT",
                    author="tests",
                    tags=(lang,),
                    pair=f"mgsm-{n:04d}",
                )
            )
    return items


def write_dataset(path: Path, items) -> Path:
    lines = []
    for item in items:
        obj = dataclasses.asdict(item)
        obj["tags"] = list(item.tags)
        lines.append(json.dumps(obj))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
