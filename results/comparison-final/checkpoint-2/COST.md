# COST: checkpoint 2

Not reviewed by a human. "Measured" means taken from `job.sh` (RUNLOG.md, `jobs/<name>/start_epoch` and `end_epoch`) or from run-directory mtimes. Projections are hypotheses built from throughput measured in checkpoints 1 and 2, not from `bench.py plan`, whose hours ignore the batch size.

## Measured

VM wall clock for this checkpoint, one launch: 2026-11-13T14:47:05Z (`launch-env.txt`) to about 2026-11-14T02:05Z, when DONE was written. That is **about 11.3 h** of the 36.8 h cap. The `LAUNCH END` line that the launcher writes to RUNLOG.md gives the exact end.

L4-hours of GPU jobs (sum of the `--gpu` job durations): **39,268 s = 10.91 h**. No overrun.

| Job | Command | Seconds | L4-hours |
|---|---|---|---|
| cp2-arms-mgsm | `bench.py run configs/experiments/cp2-arms-mgsm.yaml` (4 cells x 400 samples, B = 16) | 4,767 | 1.32 |
| cp2-arms-ifeval | `bench.py run configs/experiments/cp2-arms-ifeval.yaml` (4 cells x 982 samples, B = 16) | 34,501 | 9.58 |
| **total** | | **39,268** | **10.91** |

The checkpoint table projected 10 to 15 L4-hours at batch 16, and checkpoint 1's COST.md projected 9.7 to 14.9 at k = 2. The measured 10.91 is inside both ranges.

### Decode time per cell (seconds)

Each time is the mtime of the run's `samples/` (last sample written) minus the mtime of its `manifest.json` (cell opened). Model load and the end-of-job report fall outside this window. The cell times sum to 97% (MGSM) and 99% (IFEval) of each job.

| Arm (k = 2, B = 16) | MGSM (400 samples, 25 batches) | IFEval (982 samples, 62 batches) | Sum | x co-reveal k = 2 |
|---|---|---|---|---|
| co-reveal (checkpoint 1, Ciro's VM, not rerun) | 1,079 | 7,680 | 8,759 | 1.00 |
| one-per-word | 1,125 | 8,419 | 9,544 | 1.09 |
| random-paced | 1,168 | 8,737 | 9,905 | 1.13 |
| no-adjacent-pair | 1,205 | 8,121 | 9,326 | 1.06 |
| shifted-boundary | 1,140 | 8,977 | 10,117 | 1.16 |

The last column compares times from two VMs (same GPU model, driver, torch and transformers versions), so it is indicative only.

## Projection of the remaining checkpoint

All numbers below are hypotheses (projections), not measurements. They are built from the per-cell decode times above and in checkpoint 1's COST.md, plus about 150 s per model load and report.

| Checkpoint | Item | Projected L4-hours | Basis |
|---|---|---|---|
| 3 | Frontier: `one-per-word` at k = 4 and k = 8, MGSM + IFEval, es and en, B = 16 | 2.9 to 7.5 (central about 3.2) | extrapolated. Lower bound: measured co-reveal at the same k (k = 4: 719 + 5,419 = 6,138 s; k = 8: 524 + 3,818 = 4,342 s). Upper bound: the measured k = 1 cost (13,428 s per cell), because a shortfall reveals fewer than k tokens per step. The central value scales co-reveal by the 1.09 that one-per-word cost over co-reveal at k = 2 here. The shortfall at k = 4 and 8 may be larger than at k = 2, with at most 8 positions in a sub-block [hypothesis] |
| 3 | PARD (threshold-prefix, τ = 0.9 expected), MGSM + IFEval | 2.5 to 3.7 | extrapolated, unchanged from checkpoint 1. It lies between the measured τ = 0.9 cost (1,369 + 7,565 = 8,934 s) and the k = 1 cost (13,428 s) [hypothesis] |
| 3 | Qwen2.5-7B AR anchor, 3 benchmarks, main items, B = 16 | about 3.5 (upper) | unchanged from checkpoint 0 and 1 (no new AR measurement). Qwen2.5-7B-Instruct is not in this VM's HF cache (its tokenizer tests skip), so it must be downloaded first (about 15 GB; download time not measured) |
| 3 | **total** | **8.9 to 14.7** (cap 45.5) | |

Used so far:
- checkpoint 0: 3.85 L4-hours (4.12 h VM);
- checkpoint 1: 20.85 L4-hours (about 21.3 h VM);
- checkpoint 2: 10.91 L4-hours (about 11.3 h VM).

That is 35.6 L4-hours out of about 270 available. The vault log of 2026-11-12 mentions possible checkpoint 3 additions (SetCommit, the threshold family) that are not in `prompt-final.md` yet. They are not projected here.
