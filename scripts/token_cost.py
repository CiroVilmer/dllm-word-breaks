"""Per-language token cost on parallel MGSM questions.

Usage:
    uv run python scripts/token_cost.py --out-dir DIR [--n-resamples 2000] [--seed 0]

Reads the raw `question` column of `juletxara/mgsm` (test split, 250 pairs, 11 languages) at the
pinned revision, not the lm-eval prompt. Pair = row index (`mgsm-NNNN`). Loads two tokenizers only
(no weights, no GPU), at the revisions pinned in configs/models.yaml: qwen2.5 (fast-dllm-v2-7b)
and nemotron (nemotron-labs-diffusion-3b), whole question, `add_special_tokens=False`.
Writes token_cost.csv, token_cost.md and token_cost.json (manifest).
Definitions: `dllm_planners.tokenization.token_cost`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping
from pathlib import Path

from dllm_planners.models.registry import get_entry
from dllm_planners.tokenization.fertility import TokenizerSpec
from dllm_planners.tokenization.token_cost import token_cost_table

MGSM_REPO = "juletxara/mgsm"
MGSM_REVISION = "b2f13d426afe3be8d69a7e739b36724db8b66bbc"
MGSM_LANGS = ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")
TOKENIZER_MODELS = {
    "qwen2.5": ("fast-dllm-v2-7b", "Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct"),
    "nemotron": ("nemotron-labs-diffusion-3b", "Nemotron-Labs Diffusion 3B"),
}
COLUMNS = (
    "tokenizer_id",
    "revision",
    "models",
    "lang",
    "pairs",
    "mean_ratio",
    "ci_lo",
    "ci_hi",
    "median_ratio",
    "mean_tokens",
)


def load_questions() -> dict[str, dict[str, str]]:
    from datasets import load_dataset

    out: dict[str, dict[str, str]] = {}
    for lang in MGSM_LANGS:
        ds = load_dataset(MGSM_REPO, lang, split="test", revision=MGSM_REVISION)
        out[lang] = {f"mgsm-{i:04d}": row["question"] for i, row in enumerate(ds)}
    return out


def load_tokenizers() -> dict[str, TokenizerSpec]:
    from transformers import AutoTokenizer

    specs = {}
    for key, (model_key, models) in TOKENIZER_MODELS.items():
        entry = get_entry(model_key)
        tok = AutoTokenizer.from_pretrained(
            entry["hf_id"], revision=entry["revision"], trust_remote_code=True
        )
        if not tok.is_fast:
            raise RuntimeError(f"{entry['hf_id']} tokenizer is not fast: no offset mapping")

        def offsets(text, tok=tok):
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            return [tuple(o) for o in enc["offset_mapping"]]

        specs[key] = TokenizerSpec(key, entry["revision"], models, offsets)
    return specs


def _fmt(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def write_outputs(out_dir: Path, rows: list[dict], manifest: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "token_cost.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lines = [
        "# Per-language token cost: tokens(lang) / tokens(en) on parallel MGSM questions",
        "",
        "draft, not reviewed by a human",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    lines += ["| " + " | ".join(_fmt(r[c]) for c in COLUMNS) + " |" for r in rows]
    (out_dir / "token_cost.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "token_cost.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def main(
    argv: list[str] | None = None,
    tokenizers: Mapping[str, TokenizerSpec] | None = None,
    questions: Mapping[str, Mapping[str, str]] | None = None,
) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        qs = questions if questions is not None else load_questions()
        specs = tokenizers if tokenizers is not None else load_tokenizers()
        rows = token_cost_table(qs, specs, n_resamples=args.n_resamples, seed=args.seed)
    except (ValueError, RuntimeError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    from dllm_planners.trace.manifest import git_info

    manifest = {
        "status": "draft, not reviewed by a human",
        "git": git_info(),
        "dataset": f"{MGSM_REPO}@{MGSM_REVISION}",
        "column": "question",
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "pairs": {lang: len(v) for lang, v in qs.items()},
        "tokenizers": {k: {"revision": s.revision, "models": s.models} for k, s in specs.items()},
        "add_special_tokens": False,
    }
    write_outputs(args.out_dir, rows, manifest)
    for r in rows:
        print(
            f"{r['tokenizer_id']:8s} {r['lang']} ratio={r['mean_ratio']:.3f} "
            f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] median={r['median_ratio']:.3f}"
        )
    print(f"wrote {args.out_dir / 'token_cost.csv'}, .md, .json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
