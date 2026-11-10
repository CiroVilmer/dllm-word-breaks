"""Table 37 and the checkpoint-0 power recompute from items.csv files (CPU only; no model, no GPU).

Usage:
    uv run python scripts/table37.py power --items F... --out-dir D [--tau 1.5|2.0] \
        [--draw-sizes mgsm=200,flores=962,ifeval=491] \
        [--model KEY] [--k-low 1] [--k-high 4] [--n-resamples N] [--seed S] \
        [--metric word_break|all]
    uv run python scripts/table37.py scores --items F... --out-dir D
    uv run python scripts/table37.py table --items F... --out-dir D [--validation F] \
        [--tau 1.5|2.0] [--model KEY] [--k-low 1] [--k-high 4] [--n-resamples N] [--seed S] \
        [--metric word_break|all]

`--metric`: `word_break` (default, primary since 2026-11-10) = non_word + splice per 100 words,
duplicates excluded, IFEval items asking for another response language excluded (ids printed and
written to `<out-dir>/table37_excluded.csv`); `all` = the old pooled metric (every broken-word
subtype, no exclusion), a sensitivity. `table` also writes `<out-dir>/table37_descriptive.csv`:
repetition (duplicates per 100 words) and the loop-sample rate, never labelled.

`scores` writes `<out-dir>/scores.csv`: the task score per experiment, model, setting and
language (any split; no label): mean `quality_primary` for MGSM and IFEval, corpus chrF++ for
FLORES+, each with a percentile 95% interval from a bootstrap over the cell's items
(`--n-resamples`, `--seed`; `--n-resamples 0` gives none). It is the source of the batch-effect
check's MGSM score, because `summary.csv` holds no task score.

`--items`: the `results/<exp>/items.csv` of each benchmark's experiment (`bench.py rows`); the
pilot ones for `power`, the main ones for `table`. `power` writes `<out-dir>/sde.csv` and prints
"SDE m=1: x.xx vs margin 1" first, then the benchmarks it used. `--draw-sizes`: the main n per
benchmark (default all three); name a subset to run without a benchmark (e.g. FLORES+ absent,
`--draw-sizes mgsm=200,ifeval=491`); without the flag a missing benchmark is refused. `table`
writes `<out-dir>/table37.csv` and `table37.md`. `--tau`: the Zipf tau; rows stored at another
tau are rebuilt from the broken_words@2 rows next to each items.csv
(`<results>/<exp>/metrics/broken_words@2/`), never rescored. `--validation`: a JSON file
{"es": {"precision": P, "kappa": K}, "en": {...}} or a CSV of table 36 rows (columns lang,
precision, kappa; its "absent: ..." and "undefined" strings read as missing); a language absent
is "unvalidated". Definitions: `dllm_planners.analysis.table37`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from dllm_planners.analysis import table37 as T
from dllm_planners.analysis.items import read_items_csv, rows_at_tau

DEFAULT_MODEL = "fast-dllm-v2-7b"


def load_rows(paths: list[Path], *, model: str, ks: tuple[int, int], tau: float) -> list[dict]:
    """Rows of the model's plain top-k cells at the two k (grouping arms left out, so they need
    no broken_words@2 rows) of every items file; rebuilt at `tau` when any of them carries
    broken words at another tau (results root = the items file's grandparent)."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        part = [r for r in read_items_csv(path) if T.is_plain_topk(r, model, ks)]
        if any(r["bw_tau"] is not None and r["bw_tau"] != tau for r in part):
            part = rows_at_tau(part, tau, results_root=path.resolve().parent.parent)
        rows += part
    return rows


def parse_draw_sizes(text: str) -> dict[str, int]:
    """`mgsm=200,ifeval=491` -> {"mgsm": 200, "ifeval": 491}; names must be table 37's."""
    out: dict[str, int] = {}
    for part in text.split(","):
        name, sep, value = part.strip().partition("=")
        if not sep or name not in T.STRATA or name in out:
            raise argparse.ArgumentTypeError(
                f"--draw-sizes: {part!r} is not <benchmark>=<n> with a new benchmark of {T.STRATA}"
            )
        try:
            out[name] = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"--draw-sizes: {value!r} is not an int") from None
        if out[name] < 1:
            raise argparse.ArgumentTypeError(f"--draw-sizes: {name} must be >= 1")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("power", "table", "scores"))
    parser.add_argument("--items", nargs="+", type=Path, required=True, help="items.csv files")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tau", type=float, choices=(1.5, 2.0), default=1.5, help="Zipf tau")
    parser.add_argument(
        "--metric",
        choices=tuple(T.METRICS),
        default=T.DEFAULT_METRIC,
        help="word_break (non_word + splice, default) or all (old pooled sensitivity)",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--k-low", type=int, default=1)
    parser.add_argument("--k-high", type=int, default=4)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--draw-sizes",
        type=parse_draw_sizes,
        default=dict(T.MAIN_DRAW_SIZES),
        help="power: main n per benchmark, e.g. mgsm=200,ifeval=491 (default all three)",
    )
    parser.add_argument(
        "--validation", type=Path, help="table: JSON {lang: {precision, kappa}} or table 36 CSV"
    )
    args = parser.parse_args(argv)
    kw = {
        "model": args.model,
        "k_low": args.k_low,
        "k_high": args.k_high,
        "tau": args.tau,
        "n_resamples": args.n_resamples,
        "seed": args.seed,
        "metric": args.metric,
    }
    if args.command == "scores":
        try:
            rows = [r for path in args.items for r in read_items_csv(path)]
        except (OSError, ValueError) as err:
            raise SystemExit(f"error: {err}") from err
        scores = T.quality_scores(rows, n_resamples=args.n_resamples, seed=args.seed)
        T.write_csv(args.out_dir / "scores.csv", T.SCORE_COLUMNS, scores)
        for sc in scores:
            ci = (
                f" CI95 [{sc['ci95_low']:.4f}, {sc['ci95_high']:.4f}]"
                if sc["ci95_low"] is not None
                else ""
            )
            print(
                f"{sc['experiment']} {sc['model']} {sc['setting']} {sc['lang']}: "
                f"{sc['score']:.4f} (n={sc['n_items']}){ci}, {sc['metric']}"
            )
        return 0
    try:
        rows = load_rows(args.items, model=args.model, ks=(args.k_low, args.k_high), tau=args.tau)
        if args.command == "power":
            power = T.power_recompute(rows, draw_sizes=args.draw_sizes, **kw)
            T.write_csv(args.out_dir / "sde.csv", T.SDE_COLUMNS, [power])
            lines = T.sde_lines(power)
            used = ", ".join(sorted(args.draw_sizes))
            left = sorted(set(T.STRATA) - set(args.draw_sizes))
            lines.insert(
                1, f"Benchmarks used: {used}" + (f" (left out: {', '.join(left)})" if left else "")
            )
            print("\n".join(lines))
            return 0
        validation = None if args.validation is None else T.read_validation(args.validation)
        details: dict[str, Any] = {}
        table = T.table37(rows, validation=validation, details=details, **kw)
    except (OSError, ValueError, TypeError) as err:
        raise SystemExit(f"error: {err}") from err
    T.write_csv(args.out_dir / "table37.csv", T.TABLE_COLUMNS, table)
    T.write_csv(
        args.out_dir / "table37_descriptive.csv", T.DESCRIPTIVE_COLUMNS, details["descriptive"]
    )
    T.write_csv(
        args.out_dir / "table37_excluded.csv",
        ("item_id", "pair", "lang"),
        details["excluded_items"],
    )
    md = T.markdown(table, details)
    (args.out_dir / "table37.md").write_text(md, encoding="utf-8", newline="\n")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
