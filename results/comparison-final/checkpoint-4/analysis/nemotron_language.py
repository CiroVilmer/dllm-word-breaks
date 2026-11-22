# ruff: noqa: E501
"""Language of a sample of the LLaMA-Nemotron post-training dataset (the adaptation data of Fast-dLLM
v2, per its paper §4.1), 2026-11-22. Descriptive, not preregistered.

For each jsonl file of nvidia/Llama-Nemotron-Post-Training-Dataset it downloads a few byte ranges at
random offsets (HTTP Range, seed 0; never the whole file), keeps the complete lines of each range and
detects the language of the prompt and of the response with langdetect (seeded). Known bias: sampling
by byte offset favours long rows. The paper uses "a subset" of this dataset without saying which, so
this describes the dataset, not the exact subset.

Writes results/comparison-final/checkpoint-4/analysis/nemotron/language.csv (per file and field: n and
counts per detected language) and rows.csv (one row per sampled record: file, field, lang, chars).

Run: uv run python results/comparison-final/checkpoint-4/analysis/nemotron_language.py
Research note: vault/10-research/investigations/2026-11-21-checkpoint4-analysis.md.
Not reviewed by a human.
"""

from __future__ import annotations

import csv
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

from langdetect import DetectorFactory, detect

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "results/comparison-final/checkpoint-4/analysis/nemotron"
REPO = "https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset/resolve/main/"
FILES = [
    "SFT/math/math_v1.1.jsonl",
    "SFT/math/math_v1.jsonl",
    "SFT/code/code_v1.1.jsonl",
    "SFT/code/code_v1.jsonl",
    "SFT/science/science.jsonl",
    "SFT/chat/chat.jsonl",
    "SFT/safety/safety.jsonl",
    "RL/instruction_following/instruction_following.jsonl",
]
N_OFFSETS, CHUNK, PER_CHUNK, SEED = 10, 1_500_000, 20, 0
UA = {"User-Agent": "dllm-planners-research/0.1"}


def size_of(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])


def chunk(url: str, start: int, n: int) -> bytes:
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{start + n - 1}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def text_of(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return "\n".join(text_of(x) for x in v)
    if isinstance(v, dict):
        return text_of(v.get("content", ""))
    return ""


def lang_of(s: str) -> str:
    s = s.strip()[:2000]
    if len(s) < 20:
        return "short"
    try:
        return detect(s)
    except Exception:
        return "unknown"


def main() -> None:
    DetectorFactory.seed = 0
    rng = random.Random(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in FILES:
        url = REPO + f
        total = size_of(url)
        for _ in range(N_OFFSETS):
            start = rng.randrange(0, max(1, total - CHUNK))
            lines = chunk(url, start, CHUNK).split(b"\n")[
                1:-1
            ]  # drop the partial first and last line
            for raw in lines[:PER_CHUNK]:
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                for field in ("input", "output"):
                    t = text_of(rec.get(field, ""))
                    rows.append(
                        {
                            "file": f,
                            "field": field,
                            "lang": lang_of(t),
                            "chars": len(t),
                            "category": rec.get("category", ""),
                            "reasoning": rec.get("reasoning", ""),
                        }
                    )
        print(f"{f}: {total / 1e9:.2f} GB, {sum(1 for r in rows if r['file'] == f) // 2} records")
    with open(OUT / "rows.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    summary = []
    for f in FILES:
        for field in ("input", "output"):
            c = Counter(r["lang"] for r in rows if r["file"] == f and r["field"] == field)
            n = sum(c.values())
            summary.append(
                {
                    "file": f,
                    "field": field,
                    "n": n,
                    "en": c.get("en", 0),
                    "es": c.get("es", 0),
                    "other": n - c.get("en", 0) - c.get("es", 0),
                    "top_other": ";".join(
                        f"{k}:{v}" for k, v in c.most_common() if k not in ("en", "es")
                    )[:120],
                }
            )
    with open(OUT / "language.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
