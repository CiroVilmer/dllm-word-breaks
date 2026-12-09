"""End-to-end projection of the ft-es speed options from the phase 1 microbenchmark. No GPU.

Replaces the linear fit of `analyze_traces.py` (which extrapolated below B = 8) with the
per-forward times measured by `scripts/fwd_bench.py` on the L4 (2026-12-06,
`results/ft-es/speed/fwd-bench/timing.csv`): median ms of one denoise forward per LoRA impl
(and M0), B in {1, 2, 4, 8, 16, 32} and two cache lengths (200 and 456 tokens), mean of the
two rounds. Each decode forward of the checkpoint 1 bench traces (M0 and M2 cells) gets the
time of its row count and physical cache length, interpolated linearly in B between the grid
points and in cache length between 200 and 456 (extrapolated linearly outside). Row counts:
- `keep`: the batch size (32; 8 in the last batch), `slice`/`full` times (no gather);
- `drop`: rows not finished before the block started, `slice`/`full` times;
- `compact`: the forward's active rows, `compact` times (gather and masked path included) below
  B = 32, `full` at 32.
Projected total = the timing job's total - the bench's decode model time + the projected decode
time; commits, prefill and harness time are held at their measured values. These are
hypotheses: the tokens are assumed unchanged (fidelity is measured separately), and the
interpolation and the bench-vs-timing gap are approximations. The script also prints the
projected decode time of the measured configuration (M0 and M2 peft-fp32 with keep) against
the bench's measured decode time, as a check of the interpolation.

Usage (repo root): uv run python reports/experiment_3_ft_es/speed_options/phase1_projection.py
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_traces as at  # noqa: E402

TIMING = at.ROOT / "results/ft-es/speed/fwd-bench/timing.csv"
OUT = HERE / "data" / "phase1_projection.csv"
GRID = (1, 2, 4, 8, 16, 32)
CTXS = (200, 456)
IMPLS = ("peft-fp32", "peft-bf16", "fused-bf16", "merged-bf16")


def load_times() -> dict:
    """(impl, policy) -> {(B, ctx): mean of the rounds' medians, ms}; `none` is M0."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    with TIMING.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            acc[(r["impl"], r["policy"])][(int(r["B"]), int(r["ctx_actual"]))].append(
                float(r["median_ms"])
            )
    return {k: {kk: sum(v) / len(v) for kk, v in d.items()} for k, d in acc.items()}


def lerp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def time_at(times: dict, impl: str, policy: str, n: int, ctx: int) -> float:
    """Interpolated ms of one denoise forward with n rows at cache length ctx."""

    def table(b: int) -> dict:
        if b == 32:
            return times[(impl, "full")]
        return times[(impl, "compact" if policy == "compact" else "slice")]

    def at_b(b: int) -> float:
        t = table(b)
        return lerp(ctx, CTXS[0], CTXS[1], t[(b, CTXS[0])], t[(b, CTXS[1])])

    if n in GRID:
        return at_b(n)
    lo = max(b for b in GRID if b < n)
    hi = min(b for b in GRID if b > n)
    return lerp(n, lo, hi, at_b(lo), at_b(hi))


def main() -> None:
    times = load_times()
    timing = at.timing_totals()
    out = []
    for model in ("M0", "M2"):
        fw, rows = at.load(at.RUNS / at.CELLS[model])
        dec = at.decode_forwards(fw, rows)
        bench_decode_s = sum(d["ms"] for d in dec) / 1000
        impls = ("none",) if model == "M0" else IMPLS
        for impl in impls:
            for policy in ("keep", "drop", "compact"):
                total_ms = 0.0
                for d in dec:
                    n = {"keep": d["bsz"], "drop": d["alive"], "compact": d["active"]}[policy]
                    total_ms += time_at(times, impl, policy, n, d["phys"])
                decode_s = total_ms / 1000
                out.append(
                    {
                        "model": model,
                        "impl": "M0" if impl == "none" else impl,
                        "policy": policy,
                        "decode_s": round(decode_s, 1),
                        "total_s": round(timing[model] - bench_decode_s + decode_s, 1),
                        "bench_decode_s_measured": round(bench_decode_s, 1),
                    }
                )
    m0 = {r["policy"]: r["total_s"] for r in out if r["model"] == "M0"}
    for r in out:
        r["ratio_to_m0_same_policy"] = round(r["total_s"] / m0[r["policy"]], 3)
        r["ratio_to_m0_keep_measured"] = round(r["total_s"] / timing["M0"], 3)
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
