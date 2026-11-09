"""Checkpoint 0 latency smoke and memory summary (tables 40 and 43; CPU only, loads no model).

Usage:
    uv run python scripts/smoke_ratio.py literature --out FILE --source S --figure F --gpu G \
        --batch N --rule R --ar-model M --quantity speedup|time-ratio --lo X --hi Y --notes TEXT
    uv run python scripts/smoke_ratio.py table --literature FILE --dllm F... --ar F... \
        [--drop F...] [--drop-agreement F...] --out-csv FILE --out-md FILE
    uv run python scripts/smoke_ratio.py memory --dllm F... --ar F... --out-csv FILE \
        --out-md FILE [--max-new-tokens 1280]

`literature` writes the published case BEFORE any timing (refuses an existing file); its numbers
are typed in, never hard-coded. `table` reads the speed JSON files of scripts/speed_dllm.py
(finished_rows keep; `--drop` for the drop sensitivity files) and scripts/speed_ar.py, one file
per (language, batch), and writes table 40. The English in-range flag is descriptive (Ciro
decision 1, 2026-11-08): an out-of-range ratio is reported, the exit code stays 0. `memory`
reads the memory-check pairs (batch 16, and 8 on a fallback) and writes the global batch (16 if
the 16 pair fit, else 8 if an 8 pair fit, else none fits) and the peaks for table 43.
Any refusal prints `error: ...` and exits 1.
Code: `dllm_planners.analysis.smoke`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dllm_planners.analysis.smoke import (
    COLUMNS,
    MEMORY_CAP,
    MEMORY_COLUMNS,
    QUANTITIES,
    memory_summary,
    render_table40,
    render_table43_memory,
    smoke_table,
    write_csv,
    write_literature_range,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    lit = sub.add_parser("literature", help="write the literature range before any timing")
    lit.add_argument("--out", type=Path, required=True)
    lit.add_argument("--source", required=True, help="paper, e.g. arXiv id")
    lit.add_argument("--figure", required=True, help="figure or table of the case")
    lit.add_argument("--gpu", required=True)
    lit.add_argument("--batch", type=int, required=True, help="batch size of the case")
    lit.add_argument("--rule", required=True, help="decoding rule as stated, or 'not stated'")
    lit.add_argument("--ar-model", required=True, help="the AR base of the case")
    lit.add_argument("--quantity", choices=QUANTITIES, required=True)
    lit.add_argument("--lo", type=float, required=True)
    lit.add_argument("--hi", type=float, required=True)
    lit.add_argument("--notes", required=True, help="how the numbers were read (provenance)")

    tab = sub.add_parser("table", help="table 40 from the speed JSON files")
    tab.add_argument("--literature", type=Path, required=True)
    tab.add_argument("--dllm", type=Path, nargs="+", required=True)
    tab.add_argument("--ar", type=Path, nargs="+", required=True)
    tab.add_argument("--drop", type=Path, nargs="+", default=[])
    tab.add_argument("--drop-agreement", type=Path, nargs="+", default=None)
    tab.add_argument("--out-csv", type=Path, required=True)
    tab.add_argument("--out-md", type=Path, required=True)

    mem = sub.add_parser("memory", help="global batch and peak memory for table 43")
    mem.add_argument("--dllm", type=Path, nargs="+", required=True, help="batch 16 (and 8)")
    mem.add_argument("--ar", type=Path, nargs="+", required=True, help="batch 16 (and 8)")
    mem.add_argument("--out-csv", type=Path, required=True)
    mem.add_argument("--out-md", type=Path, required=True)
    mem.add_argument("--max-new-tokens", type=int, default=MEMORY_CAP)
    return parser


def _write_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "literature":
            rec = write_literature_range(
                args.out,
                source=args.source,
                figure=args.figure,
                gpu=args.gpu,
                batch=args.batch,
                decoding_rule=args.rule,
                ar_model=args.ar_model,
                quantity=args.quantity,
                lo=args.lo,
                hi=args.hi,
                notes=args.notes,
            )
            sp = rec["speedup"]
            print(
                f"literature range speedup {sp['lo']:.4g} to {sp['hi']:.4g} "
                f"(written {rec['written_at_utc']}) -> {args.out}"
            )
        elif args.command == "table":
            rows = smoke_table(args.literature, args.dllm, args.ar, args.drop, args.drop_agreement)
            literature = json.loads(args.literature.read_text(encoding="utf-8"))
            write_csv(rows, args.out_csv, COLUMNS)
            _write_md(args.out_md, render_table40(rows, literature))
            for r in rows:
                flag = "" if r["in_range"] is None else f", in range {r['in_range']} (descriptive)"
                sp = r["speedup_ar_over_dllm"]
                speed = "absent" if sp is None else f"speedup t_AR/t_dLLM {sp:.3f}"
                print(f"{r['lang']} batch {r['batch']}: {r['status']}, {speed}{flag}")
            print(f"-> {args.out_csv}, {args.out_md}")
        else:
            summary = memory_summary(args.dllm, args.ar, max_new_tokens=args.max_new_tokens)
            write_csv(summary["rows"], args.out_csv, MEMORY_COLUMNS)
            _write_md(args.out_md, render_table43_memory(summary))
            chosen = summary["global_batch"] or summary["status"]
            print(f"global batch {chosen}: {summary['reason']}")
            print(f"-> {args.out_csv}, {args.out_md}")
    except (ValueError, FileExistsError, FileNotFoundError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
