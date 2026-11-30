# COST: checkpoint 1 (experiment A)

Cap: 5.5 L4-hours. Reporting reserve: 0.4 L4-hours, applied when admitting a GPU cell.

## Counted L4-hours (union of the launch interval and the job intervals)

| interval | from | to | hours |
|---|---|---|---|
| launch 1 (this launch; `launch-env.txt` `date_utc`) | 2026-11-28T19:55:05Z | 2026-11-28T23:20:09Z (`date -u` when this file was written) | 3.418 |

- Every job interval in RUNLOG.md (19:59:34Z to 23:15:39Z) lies inside the launch interval, so the union equals the launch interval: **3.42 L4-hours counted at the time of writing**. The launch goes on for a few more minutes to write this file and `DONE`; the launcher's `LAUNCH END` line in RUNLOG.md gives the final end. I expect the total to be about 3.45 L4-hours [hypothesis: a few minutes of writing].
- Unmatched intervals: none. This was the first launch, and every START in RUNLOG.md has its END.
- Remaining allowance at the time of writing: 5.5 − 3.42 = 2.08 L4-hours (unused).

## Per job (RUNLOG.md `elapsed=`; hours = s / 3600)

| job | kind | elapsed s | hours | samples | s/sample (incl. model load) |
|---|---|---|---|---|---|
| download | GPU (snapshot already cached) | 0 | 0.000 | - | - |
| checkenv-diff | GPU | 51 | 0.014 | - | - |
| checkenv-ar | GPU | 11 | 0.003 | - | - |
| gpu-tests | GPU (4 passed) | 83 | 0.023 | - | - |
| mgsm-ar | GPU cell | 746 | 0.207 | 400 | 1.865 |
| mgsm-l2r | GPU cell | 1589 | 0.441 | 400 | 3.973 |
| mgsm-pard | GPU cell | 1061 | 0.295 | 400 | 2.653 |
| mgsm-k4 | GPU cell | 533 | 0.148 | 400 | 1.333 |
| mgsm-k2 | GPU cell | 929 | 0.258 | 400 | 2.323 |
| flores-ar | GPU cell (overlapped with the MGSM CPU jobs below) | 628 | 0.174 | 1924 | 0.326 |
| mgsm-report | CPU | 44 | 0.012 | - | - |
| mgsm-bw-score | CPU | 79 | 0.022 | - | - |
| mgsm-bw-agg | CPU | 24 | 0.007 | - | - |
| mgsm-rows | CPU | 81 | 0.023 | - | - |
| token-cost | CPU | 14 | 0.004 | - | - |
| report-mgsm-interim | CPU | 6 | 0.002 | - | - |
| flores-l2r | GPU cell | 1764 | 0.490 | 1924 | 0.917 |
| flores-pard | GPU cell | 1503 | 0.418 | 1924 | 0.781 |
| flores-k4 | GPU cell | 569 | 0.158 | 1924 | 0.296 |
| flores-k2 | GPU cell | 986 | 0.274 | 1924 | 0.512 |
| flores-report | CPU | 105 | 0.029 | - | - |
| flores-bw-score | CPU | 89 | 0.025 | - | - |
| flores-bw-agg | CPU | 57 | 0.016 | - | - |
| flores-rows | CPU | 85 | 0.024 | - | - |
| token-cost-final | CPU | 14 | 0.004 | - | - |
| report-final | CPU | 23 | 0.006 | - | - |
| table37-scores | CPU | 9 | 0.003 | - | - |

Totals of job time (not additive with the launch interval):
- GPU cells: 10308 s = 2.863 h.
- GPU preflight: 145 s = 0.040 h.
- CPU jobs: 630 s = 0.175 h. Of these, 248 s ran during the flores-ar GPU job and added no wall-clock.
- The remaining ~0.34 h of the launch interval is CPU preflight (plan, check-prompts), polling gaps between jobs (about 1-1.5 min per cell), and writing the files.

**Reports really took:** from the end of the last GPU cell (flores-k2, 23:06:22Z) to the end of the last CPU report (table37-scores, 23:15:39Z), 0.155 h. Writing RESULT.md, COST.md and the tables until 23:20:09Z added 0.074 h, for about 0.23 h in total against the 0.4 h reserve. The MGSM reports ran earlier, overlapped with a GPU cell.

## Projection at the launch of each cell (rule: counted + hours(cell) + 0.4 ≤ 5.5)

| cell | counted h at launch | s/sample used (source) | hours(cell) | total | fits | actual hours |
|---|---|---|---|---|---|---|
| mgsm-ar | 0.126 | 1.667 (smoke §3, AR B = 32) | 0.185 | 0.711 | yes | 0.207 |
| mgsm-l2r | 0.358 | 2.428 (smoke PARD B = 32, highest MGSM so far; extrapolated) | 0.270 | 1.028 | yes | 0.441 |
| mgsm-pard | 0.819 | 2.428 (smoke §3, PARD B = 32) | 0.270 | 1.489 | yes | 0.295 |
| mgsm-k4 | 1.135 | 3.973 (own mgsm-l2r, highest MGSM; extrapolated) | 0.441 | 1.976 | yes | 0.148 |
| mgsm-k2 | 1.304 | 3.973 (own mgsm-l2r; extrapolated) | 0.441 | 2.145 | yes | 0.258 |
| flores-ar | 1.585 | 0.993 = 3.973 × 128/512 (extrapolated) | 0.531 | 2.516 | yes | 0.174 |
| flores-l2r | 1.783 | 0.326 (own flores-ar, highest FLORES+ then; extrapolated) | 0.174 | 2.357 | yes | 0.490 |
| flores-pard | 2.295 | 0.917 (own flores-l2r; extrapolated) | 0.490 | 3.185 | yes | 0.418 |
| flores-k4 | 2.733 | 0.917 (own flores-l2r; extrapolated) | 0.490 | 3.623 | yes | 0.158 |
| flores-k2 | 2.913 | 0.917 (own flores-l2r; extrapolated) | 0.490 | 3.803 | yes | 0.274 |

No cell was dropped. The projection for flores-l2r was low by ×2.8, and for mgsm-l2r by ×1.6. Both cells still fitted with a wide margin.

## Projection for checkpoint 2 (cap 8.5 L4-hours)

Checkpoint 2 has 1800 samples per cell (9 languages × 200). All values below are extrapolated from this checkpoint's es/en MGSM cells (s/sample including model load, B = 32 padded):

| item | basis | hours |
|---|---|---|
| AR cell (`nemo-b-mgsm11`) | 1800 × 1.865 s (mgsm-ar; extrapolated) | 0.93 |
| PARD cell (`nemo-b-mgsm11`) | 1800 × 2.653 s (mgsm-pard; extrapolated) | 1.33 |
| PARD cell, upper sensitivity | 1800 × 3.973 s, if PARD revealed about one token per forward in the new languages, as L2R does [hypothesis] | 1.99 |
| L2R cell (`nemo-b-mgsm11-l2r`, only if `l2r: run`) | 1800 × 3.973 s (mgsm-l2r; extrapolated) | 1.99 |
| CPU preflight, gaps, reports, files | this checkpoint: about 0.34 h outside GPU jobs plus 0.04 h of GPU preflight (no GPU tests in checkpoint 2) | about 0.35 |

- **Total without L2R:** about 2.6 h (up to 3.3 h with the PARD upper sensitivity).
- **Total with L2R:** about 4.6 h (up to 5.3 h).
- Both are below the 8.5 h cap [hypothesis: extrapolated from es/en].

Two known threats to these numbers:
- The smoke measured longer outputs in sw: AR mean 428 generated tokens and 66% at the cap, against 235 and 2% in es, on 50 items (`results/nemotron/smoke/report.md` §6).
- Prompts are up to 2.07× longer in tokens (te, T5).

On MGSM es/en, 8 of 13 AR batches and 6 of 13 L2R batches already ran to the 512/513-forward bound (`tables/batch_fwd.md`). So the per-batch forward count of AR and L2R can rise only a little [measured for es/en; the new languages are not measured]. PARD batches (197-415 forwards) have more room to rise.
