"""Tables T1-T6 and figures A1-A3, B1-B3 of the Nemotron experiment (design §7).

Usage:
    uv run python scripts/nemotron_report.py --out-dir results/nemotron/report \
        --items results/nemotron-a/items.csv results/nemotron-b/items.csv \
        --ref-items results/cp1-main-*/items.csv results/cp3-*/items.csv results/cp4-*/items.csv \
        --token-cost results/nemotron/token_cost/token_cost.csv [--tokenizer nemotron] \
        [--n-resamples 10000] [--seed 0] [--no-figures]

Reads `items.csv` files (`bench.py rows`) and the `scripts/token_cost.py` CSV; no GPU, no model.
Every value is raw per cell with a CI95 (bootstrap over pairs); differences only in T6.
Definitions: `dllm_planners.analysis.nemotron`.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from dllm_planners.analysis import nemotron as N
from dllm_planners.analysis.items import read_items_csv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--items", type=Path, nargs="+", required=True, help="Nemotron items.csv")
    p.add_argument("--ref-items", type=Path, nargs="*", default=[], help="experiment 1 items.csv")
    p.add_argument("--token-cost", type=Path, required=True)
    p.add_argument("--tokenizer", default="nemotron", help="substring of the tokenizer id for B3")
    p.add_argument("--n-resamples", type=int, default=N.N_RESAMPLES)
    p.add_argument("--seed", type=int, default=N.BOOT_SEED)
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    rows = [r for path in (*a.items, *a.ref_items) for r in read_items_csv(path)]
    with a.token_cost.open(newline="", encoding="utf-8") as fh:
        cost = list(csv.DictReader(fh))
    for path in N.build_report(
        rows,
        cost,
        a.out_dir,
        tokenizer=a.tokenizer,
        n_resamples=a.n_resamples,
        seed=a.seed,
        figures=not a.no_figures,
    ):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
