# COST: ft-es checkpoint 2 (E5, FLORES+ en→es)

- Cap: 2.5 L4-hours. Reporting reserve: 0.4 L4-hours.
- Admission rule for each GPU job: counted + hours(job) + 0.4 ≤ 2.5.
- Every value in this file was measured on the L4 VM by this worker in one launch, or projected from those measurements. No human has reviewed it.

## Counted L4-hours (union of the launch and job intervals)

| interval | from | to | hours |
|---|---|---|---|
| launch 1 (this launch, `launch-env.txt` `date_utc`) | 2026-12-05T19:57:00Z | 2026-12-05T21:41:07Z (`date -u` when this file was written) | 1.735 |

- Every job interval in RUNLOG.md (19:58:20Z to 21:39:35Z) lies inside the launch interval, so the union is the launch interval alone. **1.74 L4-hours were counted when this file was written.**
- The launch runs a few more minutes to write RESULT.md and `DONE`. The launcher's `LAUNCH END` line in RUNLOG.md gives the final end. I expect a total of about 1.9 L4-hours [hypothesis: about 10 minutes of writing].
- Unmatched intervals: none. This is the first launch of checkpoint 2, and every START in RUNLOG.md has its END.
- Remaining allowance when this file was written: 2.5 − 1.74 = 0.76 L4-hours, unused.

## Per job (RUNLOG.md `elapsed=`; hours = s / 3600)

| job | kind | elapsed s | hours | samples | s/sample (model load included) |
|---|---|---|---|---|---|
| fl-m0 | GPU cell, M0 | 1587 | 0.441 | 962 | 1.650 |
| fl-m1 | GPU cell, M1 | 1988 | 0.552 | 962 | 2.067 |
| fl-m2 | GPU cell, M2 | 2001 | 0.556 | 962 | 2.080 |
| fl-report | CPU, `bench.py report` | 53 | 0.015 | - | - |
| fl-bw-score | CPU, `bench.py score --metric broken_words@2 --taus 1.5,2.0` | 51 | 0.014 | - | - |
| fl-bw-agg | CPU, `bench.py aggregate --metric broken_words@2` | 18 | 0.005 | - | - |
| fl-rows | CPU, `bench.py rows --complete-only` | 52 | 0.014 | - | - |
| ft-report | CPU, `ft_report.py` (report of record) | 111 | 0.031 | - | - |

Totals of job time (not additive with the launch interval):
- GPU cells: 5576 s = 1.549 h (3 cells, 2886 samples).
- CPU jobs: 285 s = 0.079 h. They ran one at a time, after the last GPU cell, with no GPU job running.
- The rest of the launch interval, about 0.11 h: the CPU preflight (`plan --check-prompts`), the gaps between jobs (under 1 min each), and writing the files.

**How long the reports really took:** about 0.14 h, against the 0.4 h reserve.
- From the end of the last GPU cell (fl-m2, 21:33:00Z) to the end of the report of record (ft-report, 21:39:35Z): 395 s.
- Then writing COST.md and RESULT.md, from about 21:40Z.

Seconds per sample are the cell job's wall clock over its samples, with the model load included. They are cost bookkeeping, not a speed measurement. Checkpoint 2 ran no `timing` job.

## Projection at the launch of each GPU job (rule: counted + hours(job) + 0.4 ≤ 2.5)

| job | counted h at launch | s/sample used (source) | hours(job) | total incl. reserve | fits | actual hours |
|---|---|---|---|---|---|---|
| fl-m0 | 0.02 (19:57:00Z to 19:58:20Z) | 1.562 = 0.781 × 256/128. Source: the Nemotron ckpt-1 FLORES+ PARD value at 128 tokens, scaled to the token cap, as the prompt prescribes; extrapolated | 0.417 | 0.84 | yes | 0.441 |
| fl-m1 | 0.48 (to 20:25:40Z) | 1.650 (own fl-m0). Check: × 1.176 (ckpt-1 es-m1/es-m0) gives 1.940 s, 0.518 h, total 1.40; it also fits | 0.441 | 1.32 | yes | 0.552 |
| fl-m2 | 1.04 (to 20:59:35Z) | 2.067 (own fl-m1, the highest so far). Check: × 1.022 (ckpt-1 es-m2/es-m1) gives 0.564 h, total 2.01; it also fits | 0.552 | 1.99 | yes | 0.556 |

- No job was dropped.
- The projection from M0's rate was low for M1, by a factor of 1.25 (0.441 h projected, 0.552 h actual). The check that scaled it by checkpoint 1's M1/M0 cell ratio was closer (0.518 h).

## Projection for checkpoint 3 (E2, τ sweep on MGSM-es, cap 2.5 L4-hours)

The spec `ft-es-c3-tau.yaml` has 9 cells × 200 items: M0, M1 and M2, each at τ 0.7, 0.8 and 0.95. No MGSM cell at those τ has run, so every value below is extrapolated from checkpoint 1's MGSM-es cells at τ 0.9 (`results/ft-es/checkpoint-1/COST.md`).

| item | basis | hours |
|---|---|---|
| 3 M0 cells | 600 × 2.560 s (ckpt-1 es-m0 at τ 0.9; extrapolated to other τ) | 0.427 |
| 3 M1 cells | 600 × 3.010 s (ckpt-1 es-m1 at τ 0.9; extrapolated) | 0.502 |
| 3 M2 cells | 600 × 3.075 s (ckpt-1 es-m2 at τ 0.9; extrapolated) | 0.513 |
| CPU preflight, gaps between jobs, the four bench CPU jobs, `ft_report.py`, files | ckpt-1 (14 cells) took about 0.23 h outside jobs; this checkpoint (3 cells) about 0.11 h outside jobs, plus 0.08 h of CPU jobs | about 0.25 |

- **Total: about 1.7 L4-hours** [hypothesis: extrapolated], of which 1.44 h is GPU cells. That is under the 2.5 h cap.
- Threat: if every cell cost 1.3 × its τ 0.9 value, the total would be 0.25 + 1.3 × 1.44 + 0.4 ≈ 2.52 h, at the cap. Then the last cell might fail its admission check (counted + cell + 0.4 ≤ 2.5) [hypothesis].
- At τ 0.95 PARD accepts fewer tokens per forward than at τ 0.9, so I expect those cells to be the slowest [hypothesis, not measured on these models].
