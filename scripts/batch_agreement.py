"""Batch-vs-batch-1 agreement (check d; CPU only, loads no model): are the generated tokens at
batch size B > 1 the same as at B = 1 for the same decoder, item by item?

Usage:
    uv run python scripts/batch_agreement.py --reference FILE_OR_RUN --other FILE_OR_RUN \
        [--json OUT] [--intersect] [--keep-vs-drop | --replicate]

Each side is a timing file of scripts/speed_dllm.py or scripts/speed_ar.py (runs/speed/*.json,
repeat 0 compared; items whose repeats differ are reported) or a run directory (runs/<run_id>/,
engine `batched` or `hf-generate`; loop-engine runs are refused). Check d: --reference is the
B = 1 side, --other the B > 1 side (any B). Both sides must be the same decoder (the batched
loop against the batched loop, HF generate against HF generate) and hold the same items; a
dLLM side against an AR side, two different model keys, different token-determining settings
(max_new_tokens, dtype, revision, stop ids, block cache, planner / tau, fixed length;
finished_rows is exempt), or different item sets are refused.
--intersect compares only the items both sides hold (default: strict, different item sets
are refused) and always prints and records the excluded ids; the report also gives, per
differing item, the block and sub-block of the first difference (block 32, sub-block 8) when a
side records prompt lengths.
--keep-vs-drop switches to a separate mode (the smoke's drop sensitivity row, never check d):
--reference is a `finished_rows: keep` side, --other a `drop` side, both dLLM batched (timing
file `dllm-batched` or a `batched` run directory) at the same realized batch size, with every
other token-determining setting equal; anything else is refused. The report is labelled
`comparison: "keep-vs-drop"` and carries both batch sizes. Without the flag nothing changes.
--replicate switches to another separate mode (never check d): two runs of the same decoder,
settings, items and realized batch size, e.g. a rerun on another VM or under another experiment
name; --reference is the earlier run, --other the later one. Different batch sizes, models,
revisions, token-determining settings or finished_rows are refused, and so are different item
sets unless --intersect is given. The report is labelled `comparison: "replicate"`. Experiment
names and git SHAs may differ.
Prints one summary line; --json writes the full report (inputs, scopes, realized batch sizes,
n_items, n_identical, share_identical, first_diff_token, median_first_diff, first_diff_fwd).
Code: `dllm_planners.analysis.batch_agreement`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dllm_planners.analysis.batch_agreement import (
    compare,
    keep_vs_drop,
    load_source,
    replicate,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--reference",
        required=True,
        help="speed JSON or run dir; check d: the B = 1 side; --keep-vs-drop: the keep side",
    )
    parser.add_argument(
        "--other",
        required=True,
        help="speed JSON or run dir; check d: the B > 1 side; --keep-vs-drop: the drop side",
    )
    parser.add_argument("--json", type=Path, help="write the full report here")
    parser.add_argument(
        "--keep-vs-drop",
        action="store_true",
        help="keep (--reference) vs drop (--other) at the same batch size; not check d",
    )
    parser.add_argument(
        "--replicate",
        action="store_true",
        help="two runs of the same decoder, settings, items and batch size; not check d",
    )
    parser.add_argument(
        "--intersect",
        action="store_true",
        help="compare only the items both sides hold and list the excluded ids "
        "(check d and --replicate)",
    )
    args = parser.parse_args(argv)
    if args.replicate and args.keep_vs_drop:
        parser.error("--replicate and --keep-vs-drop are separate modes; pass one")
    if args.intersect and args.keep_vs_drop:
        parser.error("--intersect applies to check d and --replicate, not to --keep-vs-drop")
    try:
        reference, other = load_source(args.reference), load_source(args.other)
        if args.keep_vs_drop:
            report = keep_vs_drop(reference, other)
        elif args.replicate:
            report = replicate(reference, other, intersect=args.intersect)
        else:
            report = compare(reference, other, intersect=args.intersect)
    except ValueError as err:
        raise SystemExit(f"error: {err}") from err
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        args.json.write_text(text, encoding="utf-8")
    ref, other = report["reference"], report["other"]
    label = f"{report['comparison']} " if "comparison" in report else ""
    print(
        f"{label}batch {ref['batch']} vs {other['batch']}: "
        f"{report['n_identical']}/{report['n_items']} "
        f"identical (share {report['share_identical']:.3f}), median first diff "
        f"{report['median_first_diff']}"
    )
    if report["intersect"]:
        print(
            f"intersect: excluded {len(report['excluded_reference'])} reference, "
            f"{len(report['excluded_other'])} other; reference only: "
            f"{report['excluded_reference']}, other only: {report['excluded_other']}"
        )
    for side in (ref, other):
        if side["repeat_mismatch"]:
            print(
                f"warning: {side['path']}: outputs differ between repeats for "
                f"{side['repeat_mismatch']}"
            )
    if args.json is not None:
        print(f"-> {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
