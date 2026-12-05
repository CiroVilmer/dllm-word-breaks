# COST: ft-es checkpoint 1

- Cap: 6.0 L4-hours. Reporting reserve: 0.4 L4-hours.
- Admission rule for each GPU job: counted + hours(job) + 0.4 ≤ 6.0.

## Counted L4-hours (union of the launch and job intervals)

| interval | from | to | hours |
|---|---|---|---|
| launch 1 (this launch, `launch-env.txt` `date_utc`) | 2026-12-05T14:45:04Z | 2026-12-05T18:38:26Z (`date -u` when this file was written) | 3.889 |

- Every job interval in RUNLOG.md (14:46:33Z to 18:34:59Z) lies inside the launch interval. So the union equals the launch interval: **3.89 L4-hours counted when this file was written**.
- The launch goes on for a few more minutes to write `DONE`; the launcher's `LAUNCH END` line in RUNLOG.md gives the final end. I expect a total of about 3.9 L4-hours [hypothesis: a few minutes of writing].
- Unmatched intervals: none. This was the first launch, and every START in RUNLOG.md has its END.
- Remaining allowance when this file was written: 6.0 − 3.89 = 2.11 L4-hours, unused.

## Per job (RUNLOG.md `elapsed=`; hours = s / 3600)

| job | kind | elapsed s | hours | samples | s/sample (model load included) |
|---|---|---|---|---|---|
| c1-gate | GPU acceptance gate (5 passed) | 2374 | 0.659 | - | - |
| es-m0 | GPU cell | 512 | 0.142 | 200 | 2.560 |
| es-m1 | GPU cell | 602 | 0.167 | 200 | 3.010 |
| es-m2 | GPU cell | 615 | 0.171 | 200 | 3.075 |
| es-m1-p25 | GPU cell | 559 | 0.155 | 200 | 2.795 |
| es-m1-p50 | GPU cell | 579 | 0.161 | 200 | 2.895 |
| es-m1-p75 | GPU cell | 608 | 0.169 | 200 | 3.040 |
| es-m2-p25 | GPU cell | 606 | 0.168 | 200 | 3.030 |
| es-m2-p50 | GPU cell | 591 | 0.164 | 200 | 2.955 |
| es-m2-p75 | GPU cell | 586 | 0.163 | 200 | 2.930 |
| es-m1-cs1.15 | GPU cell | 558 | 0.155 | 200 | 2.790 |
| es-m1-cs1.3 | GPU cell | 539 | 0.150 | 200 | 2.695 |
| en-m0 | GPU cell (MGSM-es CPU jobs ran during it) | 555 | 0.154 | 200 | 2.775 |
| es-report | CPU | 45 | 0.013 | - | - |
| es-bw-score | CPU | 68 | 0.019 | - | - |
| es-bw-agg | CPU | 23 | 0.006 | - | - |
| es-rows | CPU | 75 | 0.021 | - | - |
| en-m1 | GPU cell | 676 | 0.188 | 200 | 3.380 |
| report-es-interim | CPU (interim ft_report, MGSM-es only) | 16 | 0.004 | - | - |
| en-m2 | GPU cell | 663 | 0.184 | 200 | 3.315 |
| d1-commits | GPU diagnostic D1 (`--ar-teacher`; MGSM-en CPU jobs ran during it) | 64 | 0.018 | 600 outputs | - |
| en-report | CPU | 17 | 0.005 | - | - |
| en-bw-score | CPU | 56 | 0.016 | - | - |
| en-bw-agg | CPU | 10 | 0.003 | - | - |
| en-rows | CPU | 31 | 0.009 | - | - |
| d2b-argmax | GPU diagnostic D2b | 262 | 0.073 | 2689 canvases | - |
| timing | GPU diagnostic, timing (3 loads, 3 warm-up batches, 21 timed batches) | 1872 | 0.520 | 600 timed | - |
| report-final | CPU (ft_report of record) | 21 | 0.006 | - | - |

Totals of job time (not additive with the launch interval):
- GPU cells: 8249 s = 2.291 h (14 cells, 2800 samples).
- GPU gate and diagnostics: 4572 s = 1.270 h. The gate alone took 0.659 h; the design's cost table does not include it.
- CPU jobs: 362 s = 0.101 h. Of these, 284 s ran during GPU jobs and added no wall clock:
  - es-report, es-bw-score, es-bw-agg and es-rows during en-m0;
  - report-es-interim during en-m1;
  - en-report, and 40 s of en-bw-score, during d1-commits.

  The other 78 s ran between GPU jobs or after them: the rest of en-bw-score, en-bw-agg, en-rows and report-final.
- Rest of the launch interval, about 0.23 h: CPU preflight (plan, check-prompts), polling gaps between jobs (about 1 min per job), and writing the files.

**The reports really took** about 0.07 h, against the 0.4 h reserve:
- from the end of the last GPU job (timing, 18:34:28Z) to the end of the report of record (report-final, 18:34:59Z): 31 s;
- then writing RESULT.md and COST.md until about 18:39Z.

The bench reports (step 4) had run earlier, during GPU jobs.

## Projection at the launch of each GPU job (rule: counted + hours(job) + 0.4 ≤ 6.0)

| job | counted h at launch | s/sample or hours used (source) | hours(job) | total incl. reserve | fits | actual hours |
|---|---|---|---|---|---|---|
| c1-gate | 0.03 | not projected (mandatory preflight) | - | - | - | 0.659 |
| es-m0 | 0.69 | 2.653 (Nemotron ckpt-1 `mgsm-pard`; extrapolated) | 0.147 | 1.24 | yes | 0.142 |
| es-m1 | 0.84 | 2.560 (own es-m0) | 0.142 | 1.39 | yes | 0.167 |
| es-m2 | 1.01 | 3.010 (own es-m1, highest MGSM-es then) | 0.167 | 1.58 | yes | 0.171 |
| es-m1-p25 | 1.21 | 3.075 (own es-m2, highest MGSM-es) | 0.171 | 1.78 | yes | 0.155 |
| es-m1-p50 | 1.38 | 3.075 (own es-m2) | 0.171 | 1.95 | yes | 0.161 |
| es-m1-p75 | 1.55 | 3.075 (own es-m2) | 0.171 | 2.12 | yes | 0.169 |
| es-m2-p25 | 1.74 | 3.075 (own es-m2) | 0.171 | 2.31 | yes | 0.168 |
| es-m2-p50 | 1.92 | 3.075 (own es-m2) | 0.171 | 2.49 | yes | 0.164 |
| es-m2-p75 | 2.10 | 3.075 (own es-m2) | 0.171 | 2.67 | yes | 0.163 |
| es-m1-cs1.15 | 2.28 | 3.075 (own es-m2) | 0.171 | 2.85 | yes | 0.155 |
| es-m1-cs1.3 | 2.45 | 3.075 (own es-m2) | 0.171 | 3.02 | yes | 0.150 |
| en-m0 | 2.61 | 3.075 (highest MGSM-es; extrapolated to MGSM-en) | 0.171 | 3.18 | yes | 0.154 |
| en-m1 | 2.78 | 3.26 = es-m1 3.010 × en-m0/es-m0 (2.775/2.560); extrapolated | 0.181 | 3.36 | yes | 0.188 |
| en-m2 | 2.98 | 3.380 (own en-m1) | 0.188 | 3.57 | yes | 0.184 |
| d1-commits | 3.18 | 0.3 h (prompt's figure before it ran; hypothesis) | 0.300 | 3.88 | yes | 0.018 |
| d2b-argmax | 3.23 | 0.3 h (prompt's figure before it ran; hypothesis) | 0.300 | 3.93 | yes | 0.073 |
| timing | 3.30 | 600 × 3.075 s (highest MGSM-es PARD; extrapolated) | 0.513 | 4.22 | yes | 0.520 |

No job was dropped.

## Projection for checkpoint 2 (E5, FLORES+ en→es, cap 2.5 L4-hours)

The spec has 3 cells × 962 items at 256 new tokens. No FLORES+ cell has run in this experiment, so every value is extrapolated.

| item | basis | hours |
|---|---|---|
| M0 cell | 962 × 1.562 s, where 1.562 = Nemotron ckpt-1 `flores-pard` 0.781 s × 256/128 (the prompt's rule; extrapolated) | 0.417 |
| M1 cell | 962 × 1.837 s = 1.562 × 1.176 (this checkpoint's es-m1 / es-m0 cell time, 602/512; extrapolated) | 0.491 |
| M2 cell | 962 × 1.876 s = 1.562 × 1.201 (es-m2 / es-m0, 615/512; extrapolated) | 0.501 |
| CPU preflight, polling gaps, the four bench CPU jobs, ft_report, files | this checkpoint: about 0.23 h outside jobs; the Nemotron FLORES+ CPU jobs took 0.09 h for five cells | about 0.3 |

- **Total: about 1.7 L4-hours**, of which 1.41 h is GPU cells [hypothesis: extrapolated]. Under the 2.5 h cap.
- **Threat:** at 128 tokens, 84.1 % of PARD's en→es outputs hit the cap (Nemotron ckpt-1, T4). If most outputs also run to 256, and time grows faster than the token cap, the cells could cost up to about 1.5 × the figures above, about 2.1 h of GPU [hypothesis]. Then the last cell (M2) might not fit under the admission rule.

## Projection for checkpoint 3 (E2, τ sweep on MGSM-es, cap 2.5 L4-hours)

The spec has 9 cells × 200 items: M0, M1 and M2, each at τ 0.7, 0.8 and 0.95.

| item | basis | hours |
|---|---|---|
| 3 M0 cells | 600 × 2.560 s (this checkpoint's es-m0 at τ 0.9; extrapolated to other τ) | 0.427 |
| 3 M1 cells | 600 × 3.010 s (es-m1 at τ 0.9; extrapolated) | 0.502 |
| 3 M2 cells | 600 × 3.075 s (es-m2 at τ 0.9; extrapolated) | 0.513 |
| CPU preflight, polling gaps, CPU jobs, files | this checkpoint, scaled to 9 cells | about 0.25 |

- **Total: about 1.7 L4-hours** [hypothesis: extrapolated]. Under the 2.5 h cap.
- At τ 0.95, PARD accepts fewer tokens per forward than at τ 0.9, and at τ 0.7 and 0.8 more. So I expect the τ 0.95 cells to be slower and the others faster [hypothesis]. If the τ 0.95 cells cost 1.3 × the τ 0.9 value, the total rises by about 0.15 h [hypothesis].
