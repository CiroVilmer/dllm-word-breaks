"""Check that an L2R cell (threshold-prefix tau = 1.0) decodes left to right, on its first samples.

Usage (CPU, reads the run directory only; safe to run while the cell is still decoding):
    uv run python scripts/check_l2r_trace.py --run-dir runs/<run_id> --langs es en

For each language, takes the first finished sample (in id order) that has decode steps and checks
every `decode` row of its `steps.jsonl`: exactly one chosen position, equal to the smallest of
`cand`, with
`why == ["forced_leftmost"]` (commit and prefill rows are not checked). One line per language:
`ok`, `fail` (sample, decode steps checked, reason, the forward index `fwd` of the first bad step),
`no-decode-steps` (its finished samples all stopped at prefill: a valid stop, the next finished
sample is checked) or `pending` (no finished sample of that language yet).
Exit code: 1 if any language failed (a model/harness failure), else 3 if any is pending or has
only no-decode-steps samples, else 0. A sample is written only when its whole batch is done, so a
language can stay pending until a later batch finishes.
Definitions: `dllm_planners.analysis.l2r_check`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dllm_planners.analysis.l2r_check import check_run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=Path, required=True, help="runs/<run_id> of the L2R cell")
    p.add_argument("--langs", nargs="+", required=True, help="languages to check, e.g. es en")
    a = p.parse_args(argv)
    if not (a.run_dir / "samples").is_dir():
        print(f"pending: {a.run_dir / 'samples'} does not exist yet")
        return 3
    verdicts = check_run(a.run_dir, a.langs)
    for v in verdicts:
        if v["status"] == "ok":
            print(f"ok {v['lang']}: {v['sample']}, {v['decode_steps']} decode steps checked")
        elif v["status"] == "fail":
            print(
                f"FAIL {v['lang']}: {v['sample']} after {v['decode_steps']} decode steps, "
                f"fwd {v['fwd']}: {v['reason']}"
            )
        elif v["status"] == "no-decode-steps":
            print(
                f"no-decode-steps {v['lang']}: {v['skipped']} finished sample(s), all stopped at "
                "prefill (a valid stop, nothing to check yet)"
            )
        else:
            print(f"pending {v['lang']}: no finished sample yet")
    if any(v["status"] == "fail" for v in verdicts):
        return 1
    return 0 if all(v["status"] == "ok" for v in verdicts) else 3


if __name__ == "__main__":
    sys.exit(main())
