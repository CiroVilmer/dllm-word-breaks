"""Blinded annotation sheet across benchmark specs (table 36). No GPU, no model.

    uv run python scripts/annotation_sheet.py --specs A.yaml B.yaml C.yaml --lang es \
        --out-dir results/comparison-final/checkpoint-0/annotation [--tau 1.5] [--seed 0] [--top-up]

`--top-up` appends rows from the given specs (checkpoint 1, k = 8) to the sheet already in
--out-dir without changing existing row ids.

WARNING: annotation-<lang>-key.csv un-blinds the sheet (cell, flag, subtype). Never share it with
labellers and never commit it (gitignored as results/**/annotation-*-key.csv). Give them
annotation-<lang>.csv, and the second labeller only annotation-<lang>-second.csv.
Code: `dllm_planners.analysis.annotation`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    from dllm_planners.analysis import annotation as ann
    from dllm_planners.bench.spec import load_spec
    from dllm_planners.metrics.base import DEFAULT_RESULTS_ROOT
    from dllm_planners.metrics.broken_words import spec_cells
    from dllm_planners.metrics.broken_words_v2 import TAU, read_scored_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", nargs="+", type=Path, required=True)
    parser.add_argument("--lang", choices=("es", "en"), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tau", type=float, default=TAU)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--top-up", action="store_true")
    args = parser.parse_args(argv)
    try:
        words = []
        for path in args.specs:
            spec = load_spec(path)
            rows = list(read_scored_rows(spec.name, args.results_dir, spec_cells(spec)))
            if not rows:
                raise ValueError(
                    f"no broken_words@2 rows for {spec.name!r}: run "
                    f"`bench.py score {path} --metric broken_words@2`"
                )
            words += rows
        if args.top_up:
            existing = ann.read_existing(args.out_dir, args.lang)
            drawn = ann.top_up(existing, words, args.lang, tau=args.tau, seed=args.seed)
        else:
            drawn = ann.draw_sheet(words, args.lang, tau=args.tau, seed=args.seed)
        written = ann.write_sheet(drawn, args.out_dir, args.lang)
    except (FileNotFoundError, ValueError) as err:
        print(err, file=sys.stderr)
        return 1
    print(drawn["shortfall"])
    for name, path in written.items():
        print(f"wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
