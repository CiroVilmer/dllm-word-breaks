# COST: checkpoint 3

Not reviewed by a human. "Measured" means taken from `job.sh` (RUNLOG.md, `jobs/<name>/start_epoch` and `end_epoch`) or from run-directory mtimes. Projections are hypotheses, not measurements.

## Measured

**VM wall clock**, one launch: 2026-11-14T17:40:54Z (`launch-env.txt`) to about 2026-11-15T09:00Z, when DONE was written. That is **about 15.3 h** of the 45.5 h cap. The `LAUNCH END` line that the launcher writes to RUNLOG.md gives the exact end.

**L4-hours of GPU jobs** (sum of the `--gpu` job durations): **52,708 s = 14.64 h**. No overrun.

| Job | Command | Seconds | L4-hours |
|---|---|---|---|
| cp3-dllm-mgsm | `bench.py run configs/experiments/cp3-dllm-mgsm.yaml` (5 cells x 400 samples, B = 16) | 4,811 | 1.34 |
| cp3-dllm-ifeval | `bench.py run configs/experiments/cp3-dllm-ifeval.yaml` (5 cells x 982 samples, B = 16) | 39,571 | 10.99 |
| cp3-download-qwen | `download_models.py qwen2.5-7b-instruct-ar` (snapshot already cached) | 2 | 0.00 |
| cp3-ar-mgsm | `bench.py run configs/experiments/cp3-ar-mgsm.yaml` (400 samples, B = 16) | 1,202 | 0.33 |
| cp3-ar-ifeval | `bench.py run configs/experiments/cp3-ar-ifeval.yaml` (982 samples, B = 16) | 6,276 | 1.74 |
| cp3-ar-flores | `bench.py run configs/experiments/cp3-ar-flores.yaml` (1,924 samples, B = 16) | 846 | 0.24 |
| **total** | | **52,708** | **14.64** |

The checkpoint table projected 9 to 22 L4-hours at batch 16; checkpoint 2's COST.md projected 8.9 to 14.7. The measured 14.64 is inside both ranges, at the top of the second. That projection covered only `one-per-word` among the frontier arms. `random-paced`, which the checkpoint 3 prompt adds, took 5.90 L4-hours of decode on its own (below).

The GPU was idle for about 21 min between `cp3-download-qwen` and `cp3-ar-mgsm`, while I ran IFEval CPU scoring (RESULT.md, Deviations, item 14). That idle time counts in VM hours, not in L4-hours.

### Decode time per cell (seconds)

Each time is the mtime of the run's `samples/` (last sample written) minus the mtime of its `manifest.json` (cell opened). Model load and the end-of-job report fall outside this window. The cell times sum to 96.5% (dLLM MGSM) and 97.4% (dLLM IFEval) of each job.

| Cell (B = 16) | MGSM (400 samples, 25 batches) | IFEval (982 samples, 62 batches) | Sum | Reference at the same k (checkpoint 1, Ciro's VM) |
|---|---|---|---|---|
| one-per-word k = 4 | 855 | 7,047 | 7,902 | co-reveal k = 4: 719 + 5,419 = 6,138 (x 1.29) |
| random-paced k = 4 | 922 | 9,547 | 10,469 | co-reveal k = 4: 6,138 (x 1.71) |
| one-per-word k = 8 | 666 | 5,356 | 6,022 | co-reveal k = 8: 524 + 3,818 = 4,342 (x 1.39) |
| random-paced k = 8 | 1,042 | 9,727 | 10,769 | co-reveal k = 8: 4,342 (x 2.48) |
| PARD τ = 0.9 | 1,158 | 6,855 | 8,013 | threshold τ = 0.9: 1,369 + 7,565 = 8,934 (x 0.90) |

Qwen2.5-7B-Instruct, HF generate, B = 16: MGSM 1,038 s (25 batches), IFEval 6,165 s (62 batches), FLORES+ 766 s (121 batches).

The reference ratios compare two VMs (same GPU model, driver, torch and transformers versions), so they are indicative only.

## Projection of the remaining checkpoints

None remain: checkpoint 3 is the last checkpoint in `prompt-final.md`. The vault log of 2026-11-12 mentions possible additions (SetCommit, the threshold family) that are not in the prompt; they are not projected.

For sizing any addition, the per-cell decode times above and in checkpoints 1 and 2 are the measured basis at B = 16 on the L4:
- a Fast-dLLM v2 top-k arm costs 1.06 to 2.48x co-reveal at the same k (checkpoint 2 at k = 2; checkpoint 3 at k = 4 and 8);
- a threshold-type rule costs about 8,000 to 9,000 s over MGSM + IFEval;
- Qwen at B = 16 costs about 8,000 s over all three benchmarks.

Used so far:
- checkpoint 0: 3.85 L4-hours (4.12 h VM);
- checkpoint 1: 20.85 L4-hours (about 21.3 h VM);
- checkpoint 2: 10.91 L4-hours (about 11.3 h VM);
- checkpoint 3: 14.64 L4-hours (about 15.3 h VM).

That is **50.25 L4-hours** in total, out of about 270 available and against the 197 L4-hour ceiling estimated at batch 1.
