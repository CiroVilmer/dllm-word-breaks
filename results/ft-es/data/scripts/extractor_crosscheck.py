"""Automatic cross-check of the math extractor on the ft-es training data.

    HF_HUB_OFFLINE=1 uv run python results/ft-es/data/scripts/extractor_crosscheck.py
        --out results/ft-es/data/extractor-crosscheck-v1.json

It replaces the human audit: Ciro decided on 2026-12-04 not to label the blinded sheet. Every
math example kept by the filter (train-v1 + val-v1, ids gsm-*) passed
`final_answer(text) == gold`. Here each kept answer is decoded from its target ids (the EOS
dropped) with the pinned NLD tokenizer and read again by `final_answer` (a self-check: it must
give the gold again, else the decoding is not the text the filter read) and by two other readers:
  - `lenient_answer`: the last `\boxed{}`, else the last number (issue #30 rule);
  - `last_number`: the last number in the text (lm-eval `flexible-extract`'s idea).
A kept example where a second reader does not give the gold is "suspicious": the output may
commit to another final number than the one `final_answer` picked. Agreement does not prove the
answer right, and a disagreement does not prove it wrong: it is a proxy, not a measured error
rate. Prints counts; `--out` writes them with the suspicious ids (no text). Loads the tokenizer
only; no GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoTokenizer

    from dllm_planners.data.io import read_dataset
    from dllm_planners.models.registry import load_registry
    from dllm_planners.scoring.extractors import (
        _numbers,
        final_answer,
        lenient_answer,
        same_number,
        strip_stop,
        wilson_ci,
    )
    from dllm_planners.training.filter import EOS_ID, read_train, sha256_file

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "datasets/ft-es")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)

    entry = load_registry()["nemotron-labs-diffusion-3b"]
    tok = AutoTokenizer.from_pretrained(entry["hf_id"], revision=entry["revision"])
    items, items_sha = read_dataset(args.data_dir / f"prompts-{args.tag}.jsonl")
    gold = {it.id: float(it.answer) for it in items if it.id.startswith("gsm-")}

    def last_number(text: str) -> float | None:
        nums = _numbers(strip_stop(text))
        return nums[-1] if nums else None

    rows, files = [], {}
    for split in ("train", "val"):
        path = args.data_dir / f"{split}-{args.tag}.jsonl"
        files[path.name] = sha256_file(path)
        for ex in read_train(path, eos_id=EOS_ID):
            if not ex.id.startswith("gsm-"):
                continue
            text = tok.decode(ex.target_ids[:-1], skip_special_tokens=False)
            g = gold[ex.id]
            rows.append(
                {
                    "id": ex.id,
                    "split": split,
                    "final": same_number(final_answer(text), g),
                    "lenient": same_number(lenient_answer(text), g),
                    "last": same_number(last_number(text), g),
                }
            )
    n = len(rows)
    self_check = sum(r["final"] for r in rows)
    out = {
        "kind": "ft-es-extractor-crosscheck",
        "decided": "Ciro, 2026-12-04: automatic cross-check instead of the human audit",
        "inputs": {"prompts_items_sha256": items_sha, "files": files},
        "tokenizer": {"hf_id": entry["hf_id"], "revision": entry["revision"]},
        "n_kept_math": n,
        "self_check_final_answer_equals_gold": self_check,
    }
    for name in ("lenient", "last"):
        bad = [r["id"] for r in rows if not r[name]]
        lo, hi = wilson_ci(len(bad), n)
        out[name] = {
            "suspicious": len(bad),
            "rate": len(bad) / n if n else None,
            "wilson_95": [lo, hi],
            "ids": sorted(bad),
        }
    both = [r["id"] for r in rows if not r["lenient"] and not r["last"]]
    out["suspicious_by_both"] = {"n": len(both), "ids": sorted(both)}
    print(f"kept math examples: {n}; final_answer gives the gold again in {self_check}")
    for name in ("lenient", "last"):
        o = out[name]
        print(f"{name}: {o['suspicious']} suspicious ({o['rate']:.4f}, wilson95 {o['wilson_95']})")
    print(f"suspicious by both readers: {len(both)}")
    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"written {args.out}")
    return 0 if self_check == n else 1


if __name__ == "__main__":
    sys.exit(main())
