"""Batch-vs-batch-1 agreement (check d; CPU only, loads no model): are the generated tokens at
batch size B > 1 the same as at B = 1 for the same decoder, item by item?

Usage:
    uv run python scripts/batch_agreement.py --reference FILE_OR_RUN --other FILE_OR_RUN \
        [--json OUT]

Each side is a timing file of scripts/speed_dllm.py or scripts/speed_ar.py (runs/speed/*.json,
repeat 0 compared; items whose repeats differ are reported) or a run directory (runs/<run_id>/,
engine `batched` or `hf-generate`; loop-engine runs are refused). --reference is the B = 1 side,
--other the B > 1 side. Both sides must be the same decoder (the batched loop against the
batched loop, HF generate against HF generate) and hold the same items; a dLLM side against an
AR side, two different model keys, different token-determining settings (max_new_tokens, dtype,
revision, stop ids, block cache, planner / tau, fixed length; finished_rows is exempt), or
different item sets are refused.
Prints one summary line; --json writes the full report (inputs, scopes, realized batch sizes,
n_items, n_identical, share_identical, first_diff_token, median_first_diff, first_diff_fwd).
Code: `dllm_planners.analysis.batch_agreement`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dllm_planners.analysis.batch_agreement import compare, load_source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", required=True, help="B = 1 side: speed JSON or run dir")
    parser.add_argument("--other", required=True, help="B > 1 side: speed JSON or run dir")
    parser.add_argument("--json", type=Path, help="write the full report here")
    args = parser.parse_args(argv)
    try:
        report = compare(load_source(args.reference), load_source(args.other))
    except ValueError as err:
        raise SystemExit(f"error: {err}") from err
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        args.json.write_text(text, encoding="utf-8")
    ref, other = report["reference"], report["other"]
    print(
        f"batch {ref['batch']} vs {other['batch']}: {report['n_identical']}/{report['n_items']} "
        f"identical (share {report['share_identical']:.3f}), median first diff "
        f"{report['median_first_diff']}"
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
