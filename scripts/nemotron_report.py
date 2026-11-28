"""Tables T1-T6 and figures A1-A3, B1-B3 of the Nemotron experiment (design §7).

Usage (matplotlib is not a project dependency yet, hence `--with`; `--no-figures` writes the
tables without it):
    uv run --with matplotlib python scripts/nemotron_report.py --out-dir results/nemotron/report \
        --items results/nemo-a-mgsm/items.csv results/nemo-a-flores/items.csv \
                results/nemo-b-mgsm11/items.csv [results/nemo-b-mgsm11-l2r/items.csv] \
        --ref-items results/cp4-dllm-mgsm/items.csv results/cp4-dllm-flores/items.csv \
                    results/cp1-main-mgsm/items.csv results/cp1-main-flores/items.csv \
                    results/cp3-ar-mgsm/items.csv results/cp3-ar-flores/items.csv \
        [--token-cost results/nemotron/token_cost/token_cost.csv] [--tokenizer nemotron] \
        [--n-resamples 10000] [--seed 0] [--no-figures]

Reference cells (exactly these files; `cp3-dllm-*` is NOT an input, its PARD cell duplicates
cp4's): Fast-dLLM v2 L2R and PARD from cp4-dllm, Fast-dLLM v2 top-k k=2 and k=4 from cp1-main,
Qwen2.5-7B AR from cp3-ar. A repeated (cell, pair, seed) raises an error naming both files.

Reads `items.csv` files (`bench.py rows`) and, optionally, the `scripts/token_cost.py` CSV; no
GPU, no model. Without `--token-cost` (or when that file does not exist) T5 and figure B3 are
absent, each with a `<name>.absent.txt` that says why, and T1-T4 and T6 (which use only the item
rows) are written as usual.
Every value is raw per cell with a CI95 (bootstrap over pairs); differences only in T6, in three
families (AR -> diffusion and L2R -> diffusion decoder, both on the same Nemotron weights, and
Qwen -> Fast-dLLM v2). The worker runs this script with `--no-figures` after each checkpoint (the
Nemotron items only, so the Qwen family is empty there); the humans run it with matplotlib and the
reference items for the figures and the full T6.
The T1 intervals of record are this script's (percentile bootstrap over pairs, seed 0, 10,000
resamples); `scripts/table37.py scores` intervals are a cross-check with another RNG stream, so
their bounds differ slightly.
MGSM scores: the primary score is the final-answer extractor (`mgsm_final_correct`, unvalidated
against human labels), the lm-eval flexible-extract mean is the `secondary_*` columns of T1; an
items.csv without `mgsm_final_correct` is refused (rerun `bench.py rows`).
Definitions: `dllm_planners.analysis.nemotron`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from dllm_planners.analysis import nemotron as N
from dllm_planners.analysis.items import items_csv_has_columns, read_items_csv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--items", type=Path, nargs="+", required=True, help="Nemotron items.csv")
    p.add_argument("--ref-items", type=Path, nargs="*", default=[], help="experiment 1 items.csv")
    p.add_argument(
        "--token-cost",
        type=Path,
        default=None,
        help="scripts/token_cost.py CSV (optional: without it T5 and B3 are absent, with a reason)",
    )
    p.add_argument(
        "--tokenizer", default="nemotron", help="substring of the tokenizer id for B3 (Nemotron)"
    )
    p.add_argument(
        "--fast-tokenizer",
        default="qwen2.5",
        help="substring of the tokenizer id for the Fast-dLLM v2 points of B3",
    )
    p.add_argument("--n-resamples", type=int, default=N.N_RESAMPLES)
    p.add_argument("--seed", type=int, default=N.BOOT_SEED)
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    rows = []
    for path in (*a.items, *a.ref_items):
        part = read_items_csv(path)
        has_mgsm = any(N.bench_of(r) == "mgsm" for r in part)
        if has_mgsm and not items_csv_has_columns(path, [N.MGSM_PRIMARY]):
            p.error(
                f"{path} has no {N.MGSM_PRIMARY} column (built before the final-answer MGSM score "
                f"existed): rerun `uv run python scripts/bench.py rows <spec>` to rebuild it"
            )
        for r in part:
            r["_source"] = str(path)
            rows.append(r)
    cost = None
    absent = "no --token-cost file was given"
    if a.token_cost is not None:
        if a.token_cost.is_file():
            with a.token_cost.open(newline="", encoding="utf-8") as fh:
                cost = list(csv.DictReader(fh))
        else:
            absent = (
                f"the token-cost file {a.token_cost} does not exist "
                "(scripts/token_cost.py failed or was not run)"
            )
    if cost is None:
        print(f"T5 and B3 absent: {absent}", file=sys.stderr)
    for path in N.build_report(
        rows,
        cost,
        a.out_dir,
        tokenizer=a.tokenizer,
        fast_tokenizer=a.fast_tokenizer,
        n_resamples=a.n_resamples,
        seed=a.seed,
        figures=not a.no_figures,
        token_cost_absent=absent,
    ):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
