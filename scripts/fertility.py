"""Table 35: tokens per word and % multi-token words on the FLORES+ devtest references.

Usage:
    uv run python scripts/fertility.py --out-dir results/comparison-final/checkpoint-0/tables \
        [--datasets-dir datasets/gated] [--n-resamples 2000] [--seed 0]

Reads the 1012 es + 1012 en reference sentences from the built, gated benchmark file
`flores-plus-devtest-v1.jsonl` (`scripts/build_benchmarks.py build flores-plus-devtest`); fails
if it is missing. Loads two tokenizers only (no weights, no GPU), at the revisions pinned in
configs/models.yaml: qwen2.5 (fast-dllm-v2-7b) and llada (llada-8b-instruct), whole sentence,
`add_special_tokens=False`. Writes 35.csv and 35.md (numbers only, never FLORES text) and 35.json
(manifest). Definitions: `dllm_planners.tokenization.fertility`.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping
from pathlib import Path

from dllm_planners.data.benchmarks import file_name, read_jsonl
from dllm_planners.models.registry import get_entry
from dllm_planners.tokenization.fertility import LANGS, TokenizerSpec, fertility_table

ROOT = Path(__file__).resolve().parents[1]
BENCH = "flores-plus-devtest"
FLORES_DEVTEST_SENTENCES = 1012  # per language [sourced: datasets/flores-plus-devtest-v1.meta.json]
TOKENIZER_MODELS = {
    "qwen2.5": ("fast-dllm-v2-7b", "Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct"),
    "llada": ("llada-8b-instruct", "LLaDA-8B-Instruct"),
}
COLUMNS = (
    "tokenizer_id",
    "revision",
    "models",
    "text_source",
    "lang",
    "sentences",
    "words",
    "tokens_per_word_all",
    "tpw_ci_lo",
    "tpw_ci_hi",
    "tokens_per_word_assigned",
    "pct_multi_token",
    "multi_ci_lo",
    "multi_ci_hi",
    "es_en_ratio_tpw",
    "es_en_ratio_multi",
    "pair_flag",
    "tokens",
    "assigned_tokens",
    "multi_token_words",
    "words_without_tokens",
)


def load_references(datasets_dir: Path) -> dict[str, list[str]]:
    path = datasets_dir / file_name(BENCH)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing: FLORES+ is gated and is not committed. Build it with "
            f"`uv run python scripts/build_benchmarks.py build {BENCH}` (needs HF access to "
            "openlanguagedata/flores_plus)."
        )
    out: dict[str, list[str]] = {lang: [] for lang in LANGS}
    pairs: dict[str, set[str]] = {lang: set() for lang in LANGS}
    for row in read_jsonl(path):
        if row["lang"] in out:
            out[row["lang"]].append(row["reference"])
            pairs[row["lang"]].add(row["pair"])
    counts = {lang: len(v) for lang, v in out.items()}
    if any(n != FLORES_DEVTEST_SENTENCES for n in counts.values()):
        raise ValueError(
            f"{path} has {counts} references per language, expected {FLORES_DEVTEST_SENTENCES} "
            "each (FLORES+ devtest); rebuild it with scripts/build_benchmarks.py."
        )
    if pairs["es"] != pairs["en"]:
        raise ValueError(f"{path}: the es and en pair ids differ; rebuild it.")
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
    with (out_dir / "35.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    lines = [
        "# Table 35: tokens per word and % multi-token words, FLORES+ devtest references",
        "",
        "draft, not reviewed by a human",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    lines += ["| " + " | ".join(_fmt(r[c]) for c in COLUMNS) + " |" for r in rows]
    lines += [
        "",
        "tokens_per_word_all = all tokens / words (primary); tokens_per_word_assigned = "
        "word-assigned tokens / words; word = `\\p{L}+` run; a token spanning two words goes to "
        "the first; CI95 = percentile bootstrap over sentences.",
        "",
    ]
    (out_dir / "35.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "35.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main(
    argv: list[str] | None = None, tokenizers: Mapping[str, TokenizerSpec] | None = None
) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--datasets-dir", type=Path, default=ROOT / "datasets" / "gated")
    ap.add_argument("--n-resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        sentences = load_references(args.datasets_dir)
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    specs = tokenizers if tokenizers is not None else load_tokenizers()
    rows = fertility_table(sentences, specs, n_resamples=args.n_resamples, seed=args.seed)
    from dllm_planners.trace.manifest import git_info

    manifest = {
        "table": 35,
        "status": "draft, not reviewed by a human",
        "git": git_info(),
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "sentences": {lang: len(s) for lang, s in sentences.items()},
        "tokenizers": {k: {"revision": s.revision, "models": s.models} for k, s in specs.items()},
        "add_special_tokens": False,
    }
    write_outputs(args.out_dir, rows, manifest)
    for r in rows:
        print(
            f"{r['tokenizer_id']:8s} {r['lang']} words={r['words']} "
            f"tpw_all={r['tokens_per_word_all']:.3f} assigned={r['tokens_per_word_assigned']:.3f} "
            f"multi={r['pct_multi_token']:.1f}%"
        )
    print(f"wrote {args.out_dir / '35.csv'}, 35.md, 35.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
