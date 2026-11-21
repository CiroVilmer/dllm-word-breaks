# COST: checkpoint 4

Not reviewed by a human. "Measured" means taken from `job.sh` (RUNLOG.md, `jobs/<name>/start_epoch` and `end_epoch`) or from run-directory mtimes. Projections are hypotheses, not measurements.

## Measured

**VM wall clock**, one launch: from 2026-11-21T02:33:04Z (`launch-env.txt`) to about 07:10Z, when DONE was written. That is **about 4.6 h** of the 20 h cap. The `LAUNCH END` line that the launcher writes to RUNLOG.md gives the exact end.

**L4-hours of GPU jobs** (sum of the `--gpu` job durations): **15,573 s = 4.33 h**. No overrun.

| Job | Command | Seconds | L4-hours |
|---|---|---|---|
| cp4-dllm-mgsm | `bench.py run configs/experiments/cp4-dllm-mgsm.yaml` (L2R + PARD replicate, 2 x 400 samples, B = 16) | 2,771 | 0.77 |
| cp4-dllm-flores | `bench.py run configs/experiments/cp4-dllm-flores.yaml` (L2R + PARD, 2 x 1,924 samples, B = 16) | 3,084 | 0.86 |
| cp4-dllm-ifeval | `bench.py run configs/experiments/cp4-dllm-ifeval.yaml` (L2R only, 982 samples, B = 16) | 9,718 | 2.70 |
| **total** | | **15,573** | **4.33** |

**Against the projection.** Preregistration §7 projected about 5.1 L4-hours without the IFEval PARD rerun and about 7.0 with it. The rerun was not needed, and the measured 4.33 is below 5.1.

**GPU idle time** between jobs: 12 s and 18 s. CPU scoring and unit tests ran while GPU jobs decoded.

### Decode time per cell (seconds)

Each time is the mtime of the run's `samples/` (last sample written) minus the mtime of its `manifest.json` (cell opened). The cell times sum to 94.2% (MGSM), 96.7% (FLORES+) and 98.9% (IFEval) of each job. The rest is model load (142 s for the first job, about 65 s later), dataset preparation and the end-of-job report.

| Cell (B = 16) | Measured | Preregistration §7 projection [hypothesis there] |
|---|---|---|
| MGSM L2R (400 samples, 25 batches) | 1,480 | ~1,863 (k = 1, checkpoint 1, Ciro's VM) |
| MGSM PARD replicate | 1,130 | ~1,158 (PARD, checkpoint 3) |
| FLORES+ L2R (1,924 samples, 121 batches) | 1,551 | ~1,752 |
| FLORES+ PARD | 1,432 | ~1,400-1,750 |
| IFEval L2R (982 samples, 62 batches) | 9,610 | ~11,565 |

## Projection of the remaining checkpoints

None remain: checkpoint 4 is the last checkpoint in `prompt-final.md`.

For sizing any addition, these are the measured costs at B = 16 on this L4:
- **One-token-per-step L2R:** about 1,480 s (MGSM), 1,551 s (FLORES+) and 9,610 s (IFEval) of decode.
- **PARD τ = 0.9:** about 1,130 to 1,158 s (MGSM), 1,432 s (FLORES+) and 6,855 s (IFEval, checkpoint 3) of decode.
- **The IFEval PARD rerun that was not needed** would have cost about 6,855 s + 65 s load ≈ 1.9 L4-hours [extrapolated from checkpoint 3's cell].
- **A cross-VM replicate** (RESULT.md, Failures) is extrapolated from these numbers: about 0.35 L4-hours for one MGSM PARD cell on another VM [extrapolated].

**Used so far:**
- checkpoint 0: 3.85 L4-hours;
- checkpoint 1: 20.85;
- checkpoint 2: 10.91;
- checkpoint 3: 14.64;
- checkpoint 4: 4.33.

That is **54.58 L4-hours** in total, out of about 270 available and against the 197 L4-hour ceiling estimated at batch 1.
