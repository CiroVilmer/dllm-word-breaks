"""H4 analysis of one model's five-language MGSM cells (CPU only; no model, no GPU).

Usage:
    uv run python scripts/gap_h4.py --items results/gap-h4-nemo-mgsm5/items.csv \
        --model nemotron-labs-diffusion-3b \
        --out-dir results/paper-gaps/h4/nemotron-labs-diffusion-3b [--bw-dir DIR] \
        [--token-cost results/nemotron/token_cost/token_cost.csv --tokenizer nemotron] \
        [--k-low 1] [--k-high 4] [--tau 1.5] [--n-resamples 10000] [--seed 0]

Writes `<out-dir>/cells.csv`, `rises.csv`, `contrasts.csv`, `word_mix_groups.csv`,
`word_mix_parts.csv`, `h4.json` and `h4.md`. `--bw-dir`: the per-word broken_words@2 rows
(default `<items dir>/metrics/broken_words@2/`). Definitions and the preregistered contract:
`dllm_planners.analysis.gap_h4`, `specs/paper_gaps/preregistration.md` §3.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from dllm_planners.analysis import gap_h4 as H
from dllm_planners.analysis import table37 as T
from dllm_planners.analysis.items import read_items_csv


def read_token_cost(path: Path, tokenizer: str) -> dict[str, float]:
    with open(path, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["tokenizer_id"] == tokenizer]
    if not rows:
        raise ValueError(f"{path}: no rows for tokenizer {tokenizer!r}")
    return {r["lang"]: float(r["mean_ratio"]) for r in rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bw-dir", type=Path)
    ap.add_argument("--token-cost", type=Path)
    ap.add_argument("--tokenizer")
    ap.add_argument("--k-low", type=int, default=1)
    ap.add_argument("--k-high", type=int, default=4)
    ap.add_argument("--tau", type=float, default=1.5)
    ap.add_argument("--n-resamples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        token_cost = None
        if args.token_cost is not None:
            if not args.tokenizer:
                raise ValueError("--token-cost needs --tokenizer")
            token_cost = read_token_cost(args.token_cost, args.tokenizer)
        rows = read_items_csv(args.items)
        prep = H.prepare(rows, model=args.model, k_low=args.k_low, k_high=args.k_high, tau=args.tau)
        bw_dir = args.bw_dir or args.items.parent / "metrics" / "broken_words@2"
        paths = sorted(bw_dir.glob("*.jsonl"))
        if not paths:
            raise ValueError(f"no broken_words@2 rows in {bw_dir}")
        words = H.load_word_rows(paths, model=args.model, settings=(prep.low, prep.high))
        counts = H.group_counts(words, prep, tau=args.tau)
        out = H.analyze(
            prep, counts, token_cost=token_cost, n_resamples=args.n_resamples, seed=args.seed
        )
    except (OSError, ValueError) as err:
        raise SystemExit(f"error: {err}") from err
    d = args.out_dir
    T.write_csv(d / "cells.csv", H.CELL_COLUMNS, out["cells"])
    T.write_csv(d / "rises.csv", H.RISE_COLUMNS, out["rises"])
    T.write_csv(d / "contrasts.csv", H.CONTRAST_COLUMNS, out["contrasts"])
    T.write_csv(d / "word_mix_groups.csv", H.GROUP_COLUMNS, out["groups"])
    T.write_csv(d / "word_mix_parts.csv", H.PART_COLUMNS, out["parts"])
    meta = {
        k: out[k]
        for k in (
            "model",
            "setting_low",
            "setting_high",
            "n_pairs",
            "dropped_pairs",
            "spearman",
            "word_mix_draws_match_contrast",
        )
    }
    meta.update(
        items=args.items.as_posix(),
        bw_files=[p.as_posix() for p in paths],
        tau=args.tau,
        n_resamples=args.n_resamples,
        seed=args.seed,
        token_cost=None if token_cost is None else args.tokenizer,
    )
    (d / "h4.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    md = H.markdown(out)
    (d / "h4.md").write_text(md, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
