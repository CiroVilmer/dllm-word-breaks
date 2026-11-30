# COST: checkpoint 2 (experiment B)

Cap: 8.5 L4-hours. Reporting reserve: 0.4 L4-hours, applied when admitting a GPU cell.

## Counted L4-hours (union of the launch interval and the job intervals)

| interval | from | to | hours |
|---|---|---|---|
| launch 1 (this launch; `launch-env.txt` `date_utc`) | 2026-11-29T02:53:33Z | 2026-11-29T05:41:03Z (`date -u` when this file was written) | 2.792 |

- Every job interval in RUNLOG.md (02:56:24Z to 05:37:20Z) lies inside the launch interval, so the union equals the launch interval: **2.79 L4-hours counted at the time of writing**.
- The launch goes on for a few more minutes to write `DONE`. The launcher's `LAUNCH END` line in RUNLOG.md gives the final end. I expect the total to be about 2.8 L4-hours [hypothesis: a few minutes of writing].
- Unmatched intervals: none. This was the first launch of checkpoint 2, and every START in RUNLOG.md has its END.
- Remaining allowance at the time of writing: 8.5 − 2.79 = 5.71 L4-hours (unused).

## Per job (RUNLOG.md `elapsed=`; hours = s / 3600)

| job | kind | elapsed s | hours | samples | s/sample (incl. model load) |
|---|---|---|---|---|---|
| mgsm11-ar | GPU cell | 3516 | 0.977 | 1800 | 1.953 |
| mgsm11-pard | GPU cell | 5561 | 1.545 | 1800 | 3.089 |
| mgsm11-report | CPU | 63 | 0.018 | - | - |
| mgsm11-bw-score | CPU | 78 | 0.022 | - | - |
| mgsm11-bw-agg | CPU | 25 | 0.007 | - | - |
| mgsm11-rows | CPU | 121 | 0.034 | - | - |
| token-cost | CPU | 14 | 0.004 | - | - |
| report-final | CPU | 30 | 0.008 | - | - |
| table37-scores | CPU | 13 | 0.004 | - | - |

Totals of job time (not additive with the launch interval):
- GPU cells: 9077 s = 2.521 h.
- GPU preflight: none. The snapshot was already on the VM, and the GPU tests are not repeated in checkpoint 2.
- CPU jobs: 344 s = 0.096 h.
- The remaining ~0.18 h of the launch interval is CPU preflight (dictionaries, plan, check-prompts), polling gaps between jobs, the read-only inspection of a few outputs, and writing the files.

**Reports really took:** from the end of the last GPU cell (mgsm11-pard, 05:29:07Z) to the end of the last CPU report (table37-scores, 05:37:20Z), 0.137 h. Writing RESULT.md, COST.md and `tables/batch_fwd.md` until 05:41:03Z added 0.063 h, for about 0.20 h in total against the 0.4 h reserve.

## Projection at the launch of each cell (rule: counted + hours(cell) + 0.4 ≤ 8.5)

| cell | counted h at launch | s/sample used (source) | hours(cell) | total | fits | actual hours |
|---|---|---|---|---|---|---|
| mgsm11-ar (1c99591ade83) | 0.045 (02:56:14Z) | 3.973 (checkpoint 1 `mgsm-l2r`, the highest MGSM value measured so far; this language set not timed; extrapolated) | 1.987 | 2.432 | yes | 0.977 |
| mgsm11-pard (3d9bcab57c4d) | 1.047 (03:56:22Z) | 3.973 (still the highest MGSM value; mgsm11-ar measured 1.953; extrapolated) | 1.987 | 3.434 | yes | 1.545 |

- No cell was dropped.
- The L2R cell (`nemo-b-mgsm11-l2r`) was not projected or run: `L2R_DECISION.md` says `l2r: skip`.
- The projections were high, by ×2.0 for AR and ×1.3 for PARD.

Measured s/sample on mgsm11 against es/en (checkpoint 1, same B = 32 padded, model load included):
- AR: 1.953 vs 1.865.
- PARD: 3.089 vs 2.653.

## Projection for every remaining checkpoint

Experiment 2 has checkpoints 1 and 2 only, so no checkpoint remains.

If the humans ever decide to run the conditional L2R cell on the nine languages (1800 samples, B = 32 padded), two extrapolations from measured values give:
- 1800 × 3.973 s (checkpoint 1 `mgsm-l2r`, es/en; extrapolated) = 1.99 h;
- 1800 × 1.953 × (3.973 / 1.865) = 1800 × 4.16 s, i.e. this checkpoint's AR value scaled by the checkpoint 1 L2R/AR ratio (extrapolated) = 2.08 h.

Add about 0.2 h for its CPU reports (measured here: 0.20 h). L2R is not timed on these languages: both numbers are extrapolations.
