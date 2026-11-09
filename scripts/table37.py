"""Table 37 and the checkpoint-0 power recompute from items.csv files (CPU only; no model, no GPU).

Usage:
    uv run python scripts/table37.py power --items F... --out-dir D [--tau 1.5|2.0] \
        [--model KEY] [--k-low 1] [--k-high 4] [--n-resamples N] [--seed S]
    uv run python scripts/table37.py table --items F... --out-dir D [--validation F] \
        [--tau 1.5|2.0] [--model KEY] [--k-low 1] [--k-high 4] [--n-resamples N] [--seed S]

`--items`: the `results/<exp>/items.csv` of each benchmark's experiment (`bench.py rows`); the
pilot ones for `power`, the main ones for `table`. `power` writes `<out-dir>/sde.csv` and prints
"SDE m=1: x.xx vs margin 1" first. `table` writes `<out-dir>/table37.csv` and `table37.md`.
`--tau`: the Zipf tau; rows stored at another tau are rebuilt from the broken_words@2 rows next
to each items.csv (`<results>/<exp>/metrics/broken_words@2/`), never rescored. `--validation`: a
JSON file {"es": {"precision": P, "kappa": K}, "en": {...}} from table 36; a language absent is
"unvalidated". Definitions: `dllm_planners.analysis.table37`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from dllm_planners.analysis import table37 as T
from dllm_planners.analysis.items import read_items_csv, rows_at_tau

DEFAULT_MODEL = "fast-dllm-v2-7b"


def load_rows(paths: list[Path], *, model: str, ks: tuple[int, int], tau: float) -> list[dict]:
    """Rows of the model at the two k of every items file; rebuilt at `tau` when any of them
    carries broken words at another tau (results root = the items file's grandparent)."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        part = [r for r in read_items_csv(path) if r["model"] == model and r["k"] in ks]
        if any(r["bw_tau"] is not None and r["bw_tau"] != tau for r in part):
            part = rows_at_tau(part, tau, results_root=path.resolve().parent.parent)
        rows += part
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("power", "table"))
    parser.add_argument("--items", nargs="+", type=Path, required=True, help="items.csv files")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tau", type=float, choices=(1.5, 2.0), default=1.5, help="Zipf tau")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--k-low", type=int, default=1)
    parser.add_argument("--k-high", type=int, default=4)
    parser.add_argument("--n-resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation", type=Path, help="table: JSON {lang: {precision, kappa}}")
    args = parser.parse_args(argv)
    kw = {
        "model": args.model,
        "k_low": args.k_low,
        "k_high": args.k_high,
        "tau": args.tau,
        "n_resamples": args.n_resamples,
        "seed": args.seed,
    }
    try:
        rows = load_rows(args.items, model=args.model, ks=(args.k_low, args.k_high), tau=args.tau)
        if args.command == "power":
            power = T.power_recompute(rows, **kw)
            T.write_csv(args.out_dir / "sde.csv", T.SDE_COLUMNS, [power])
            print("\n".join(T.sde_lines(power)))
            return 0
        validation = None
        if args.validation is not None:
            validation = json.loads(args.validation.read_text(encoding="utf-8"))
        table = T.table37(rows, validation=validation, **kw)
    except (OSError, ValueError) as err:
        raise SystemExit(f"error: {err}") from err
    T.write_csv(args.out_dir / "table37.csv", T.TABLE_COLUMNS, table)
    md = T.markdown(table)
    (args.out_dir / "table37.md").write_text(md, encoding="utf-8", newline="\n")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
