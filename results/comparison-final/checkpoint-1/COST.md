# COST: checkpoint 1

Not reviewed by a human. "Measured" means taken from `job.sh` (RUNLOG.md, `jobs/<name>/start_epoch` and `end_epoch`) or from run-directory mtimes. Projections are hypotheses built from the throughput measured here, not from `bench.py plan`.

## Measured

VM wall clock for this checkpoint (one launch): 2026-11-10T02:32:00Z (`launch-env.txt`) to about 23:50Z, when DONE was written. That is **about 21.3 h** of the 99 h cap. The `LAUNCH END` line that the launcher writes to RUNLOG.md gives the exact end.

L4-hours of GPU jobs (sum of the `--gpu` job durations): **75,073 s = 20.85 h**. No overrun.

| Job | Command | Seconds | L4-hours |
|---|---|---|---|
| cp1-v2-mgsm | `bench.py run configs/experiments/cp1-main-mgsm.yaml` (5 cells x 400 samples, B = 16) | 5,697 | 1.58 |
| cp1-v2-flores | `bench.py run configs/experiments/cp1-main-flores.yaml` (5 cells x 1,924, B = 16) | 5,901 | 1.64 |
| cp1-v2-ifeval | `bench.py run configs/experiments/cp1-main-ifeval.yaml` (5 cells x 982, B = 16) | 36,634 | 10.18 |
| cp1-llada-mgsm | `bench.py run configs/experiments/cp1-llada-mgsm.yaml` (2 cells x 100, B = 1) | 18,255 | 5.07 |
| cp1-llada-flores | `bench.py run configs/experiments/cp1-llada-flores.yaml` (2 cells x 480, B = 1) | 8,586 | 2.39 |
| **total** | | **75,073** | **20.85** |

Totals by item: Fast-dLLM v2 k sweep plus τ = 0.9 took 48,232 s (13.40 h; the checkpoint table's batch-1 ceiling is 63 + 13 to 30 h). The LLaDA control took 26,841 s (7.46 h; the table's batch-1 ceiling is 5.8 h, so the measured cost is **above** that ceiling, but within the cap).

### Decode time per cell

Measured, in seconds: the mtime of the run directory's `samples/` (last sample written) minus the mtime of its `manifest.json` (written when the cell opens). Model load and the end-of-job report are outside this window. Per job, the cell times sum to 97 to 99% of the job.

| Model, benchmark (cap) | items | k = 1 | k = 2 | k = 4 | k = 8 | τ = 0.9 |
|---|---|---|---|---|---|---|
| Fast-dLLM v2, MGSM (512), B = 16 | 400 (25 batches) | 1,863 | 1,079 | 719 | 524 | 1,369 |
| Fast-dLLM v2, FLORES+ (128), B = 16 | 1,924 (121 batches) | 1,752 | 1,091 | 820 | 594 | 1,527 |
| Fast-dLLM v2, IFEval (1280), B = 16 | 982 (62 batches) | 11,565 | 7,680 | 5,419 | 3,818 | 7,565 |
| LLaDA-8B, MGSM (512), B = 1 | 100 | 14,479 (144.8 s/item) | | 3,626 (36.3 s/item) | | |
| LLaDA-8B, FLORES+ (128), B = 1 | 480 | 6,771 (14.1 s/item) | | 1,688 (3.5 s/item) | | |

Measured, and not monotone in k: IFEval k = 2 (7,680 s) took longer than τ = 0.9 (7,565 s) and 1.42x as long as k = 4. Why is not examined. One candidate is output length, since loops that run to the 1,280 cap cost the most forwards [hypothesis].

## Projection of the remaining checkpoints

All numbers below are hypotheses (projections), not measurements. They are built from the per-cell decode times above, plus about 150 s per model load and report.

| Checkpoint | Item | Projected L4-hours | Basis |
|---|---|---|---|
| 2 | 4 grouping arms at k = 4 (`one-per-word`, `random-paced`, no-adjacent-pair, shifted-boundary), MGSM + IFEval, es and en, main items, B = 16; `co-reveal` reused | 6.9 to 15.0 | extrapolated. Each arm lies between the measured co-reveal k = 4 cost on MGSM + IFEval (719 + 5,419 s = 1.70 h) and the measured k = 1 cost (1,863 + 11,565 s = 3.73 h), because a shortfall reveals fewer than 4 tokens per step. The per-step word-map overhead of the arms was not timed |
| 2 | **total** | **6.9 to 15.0** (cap 36.8) | |
| 3 | `one-per-word` at k = 2 and k = 8, MGSM + IFEval | 3.7 to 7.5 | extrapolated. k = 2 lies between measured co-reveal k = 2 (1,079 + 7,680 s = 2.43 h) and k = 1 (3.73 h); k = 8 lies between measured co-reveal k = 8 (524 + 3,818 s = 1.21 h) and k = 1 |
| 3 | PARD (threshold-prefix τ = 0.9), MGSM + IFEval | 2.5 to 3.7 | extrapolated. Between the measured τ = 0.9 cost (1,369 + 7,565 s = 2.48 h) and the k = 1 cost: the prefix rule accepts at most the tokens the threshold accepts [hypothesis] |
| 3 | Qwen2.5-7B AR anchor, 3 benchmarks, main items, B = 16 | about 3.5 (upper) | unchanged from checkpoint 0 (no new AR measurement). MGSM is from the checkpoint 0 smoke (about 38.5 s per batch of 16, measured): 0.27 h. IFEval is extrapolated from the memory check (at most about 170 s per batch at 1,280 tokens): up to 2.9 h. FLORES+ is extrapolated (about 10 s per batch, not measured): 0.34 h |
| 3 | **total** | **9.7 to 14.7** (cap 45.5) | |

Each remaining checkpoint fits its cap with margin. Used so far: checkpoint 0, 3.85 L4-hours (4.12 h VM); checkpoint 1, 20.85 L4-hours (about 21.3 h VM). That is 24.7 L4-hours out of about 270 available. The largest uncertainties are the arms' shortfall and word-map overhead, and the AR anchor on IFEval (never timed at its real output lengths).
