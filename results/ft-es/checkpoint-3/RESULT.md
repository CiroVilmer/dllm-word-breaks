ft-es checkpoint 3 (E2), MGSM-es, PARD τ sweep, n = 200 per cell. Score (`final_answer`) and tokens per forward: M0 τ 0.95 / 0.9 / 0.8 / 0.7 / 0.6 / 0.55 = 84.0 % 2.04 / 83.5 % 2.27 / 83.5 % 2.64 / 81.5 % 2.99 / 79.5 % 3.32 / 74.5 % 3.56; M1 τ 0.95 / 0.9 / 0.8 / 0.7 = 85.5 % 2.44 / 84.0 % 2.74 / 83.5 % 3.15 / 81.0 % 3.54; M2 τ 0.95 / 0.9 / 0.8 / 0.7 = 86.0 % 2.74 / 84.0 % 3.08 / 80.0 % 3.55 / 75.0 % 4.01.

Descriptive only. **No human has reviewed any of it.** Written by Claude Code (not the worker) on 2026-12-10, under the worker prompt's rules for RESULT.md (`specs/ft_es_experiment/worker/prompt.md`, "What RESULT.md must not say").

- **Where and how** (deviation from the worker flow, decided by Ciro on 2026-12-09; `specs/paper_gaps/preregistration.md` §4):
  - Run on a new VM `cv-l4`: project `dllm-planners-baltasar`, us-central1-c, NVIDIA L4, driver 580.196.07, `g2-standard-8`. Billing was disabled on `fs-l4`'s project.
  - Run by `specs/paper_gaps/run_gpu.sh`, not by the worker: `bench.py run configs/experiments/ft-es-c3-tau.yaml --max-hours 3.0 --no-report`, then `report`, `score --metric broken_words@2 --taus 1.5,2.0`, `aggregate`, `rows`.
  - Commit `f8818513`, dirty 0 [measured: `results/paper-gaps/RUNLOG.md`]. The `HUMAN_APPROVED` gate of the worker was not used.
- **Cells:** the 9 preregistered E2 cells ({M0, M1, M2} × τ {0.7, 0.8, 0.95}) and **M0 at τ 0.6 and 0.55**. The last two are a deviation declared before the run (Ciro, 2026-12-09; `specs/ft_es_experiment/preregistration.md` §3). All 11 cells decoded 200 / 200 items (2,200 samples) [measured: `bench.py status` in RUNLOG].
- **Settings:** bf16, greedy, seed 0, PARD = `threshold-prefix` × `co-reveal`, block 32, engine batched, B = 32 padded, finished rows keep, cap 512. The PEFT adapter as the bench loads it (not merged).
- **τ = 0.9 points:** from ft-es checkpoint 1 (`results/ft-es-c1-mgsm-es/items.csv`). The preregistered rule allowed this only if a replicate on the new VM matched them, and it did: M0, M1 and M2 at τ 0.9 rerun on `cv-l4` (`configs/experiments/gap-h3-ftes-rep.yaml`) are **200 / 200 token-identical** to checkpoint 1's cells on `fs-l4` [measured: `results/paper-gaps/h3/replicate-m{0,1,2}.json`].
- **Report of record:** `tables/report-20261210T001403Z/`, from `scripts/ft_report.py --items results/ft-es-c1-mgsm-es/items.csv results/ft-es-c3-tau/items.csv --runs-dir runs` (exit 0). Its manifest has `incomplete_groups: []`, `exit_ok: true`, git `f55770e`, dirty false. Inputs: 2,200 + 2,200 rows.
- **Intervals:** from the tool, 95 % percentile bootstrap over items, 10,000 resamples, seed 0. Marginal per cell; the interpolated values have no interval.
- **Validation status:** the `final_answer` extractor and the word-break metric (`broken_words@2`) have no human validation.

## Tables

### Q6: points (`mgsm-es_e2_points.csv`)

| model | τ | tokens per forward [95 % CI] | accuracy, `final_answer` [95 % CI] |
|---|---|---|---|
| M0 | 0.95 | 2.039 [1.992, 2.088] | 0.840 [0.785, 0.890] |
| M0 | 0.9 (checkpoint 1) | 2.269 [2.213, 2.325] | 0.835 [0.780, 0.885] |
| M0 | 0.8 | 2.641 [2.569, 2.714] | 0.835 [0.780, 0.885] |
| M0 | 0.7 | 2.990 [2.907, 3.073] | 0.815 [0.760, 0.870] |
| M0 | 0.6 (deviation) | 3.322 [3.234, 3.411] | 0.795 [0.740, 0.850] |
| M0 | 0.55 (deviation) | 3.558 [3.456, 3.668] | 0.745 [0.685, 0.805] |
| M1 | 0.95 | 2.443 [2.377, 2.510] | 0.855 [0.805, 0.900] |
| M1 | 0.9 (checkpoint 1) | 2.738 [2.661, 2.815] | 0.840 [0.790, 0.890] |
| M1 | 0.8 | 3.154 [3.063, 3.246] | 0.835 [0.780, 0.885] |
| M1 | 0.7 | 3.537 [3.435, 3.638] | 0.810 [0.755, 0.860] |
| M2 | 0.95 | 2.736 [2.652, 2.821] | 0.860 [0.810, 0.905] |
| M2 | 0.9 (checkpoint 1) | 3.078 [2.982, 3.175] | 0.840 [0.790, 0.890] |
| M2 | 0.8 | 3.552 [3.442, 3.662] | 0.800 [0.745, 0.855] |
| M2 | 0.7 | 4.008 [3.881, 4.138] | 0.750 [0.690, 0.810] |

### Q6: accuracy at equal tokens per forward (`mgsm-es_e2_overlap.csv`)

Linear interpolation inside the range all three models cover: 2.736 to 3.537 tokens per forward. Point estimates only, no interval: descriptive.

| tokens per forward | M0 | M1 | M2 | M1 − M0 | M2 − M0 | M2 − M1 |
|---|---|---|---|---|---|---|
| 2.736 | 0.830 | 0.840 | 0.860 | +0.011 | +0.030 | +0.020 |
| 2.738 | 0.829 | 0.840 | 0.860 | +0.011 | +0.030 | +0.020 |
| 2.990 | 0.815 | 0.837 | 0.845 | +0.022 | +0.030 | +0.008 |
| 3.078 | 0.810 | 0.836 | 0.840 | +0.026 | +0.030 | +0.004 |
| 3.154 | 0.805 | 0.835 | 0.834 | +0.030 | +0.028 | −0.001 |
| 3.322 | 0.795 | 0.824 | 0.819 | +0.029 | +0.024 | −0.005 |
| 3.537 | 0.749 | 0.810 | 0.801 | +0.061 | +0.052 | −0.009 |

- Without M0's two extra cells, M0's range would end at 2.990 and the common range would be 2.736 to 2.990.
- Each cell's own 95 % CI is about ±5-6 pp (table above), wider than every interpolated difference except the last row's.

### Per cell: length, empty outputs, word breaks, decode time

| model | τ | cap hits (512) | empty outputs | word breaks per 100 words (non_word + splice, Zipf τ 1.5; metric unvalidated) | decode s (L4, B = 32, PEFT adapter) |
|---|---|---|---|---|---|
| M0 | 0.95 | 5 | 0 | 0.17 | 514 |
| M0 | 0.9 (checkpoint 1) | — | — | 0.21 | — |
| M0 | 0.8 | 7 | 0 | 0.28 | 447 |
| M0 | 0.7 | 4 | 0 | 0.66 | 395 |
| M0 | 0.6 | 3 | 0 | 1.15 | 342 |
| M0 | 0.55 | 7 | 0 | 1.50 | 336 |
| M1 | 0.95 | 7 | 0 | 0.07 | 601 |
| M1 | 0.9 (checkpoint 1) | — | — | 0.11 | — |
| M1 | 0.8 | 7 | 0 | 0.28 | 492 |
| M1 | 0.7 | 5 | 0 | 0.50 | 440 |
| M2 | 0.95 | 7 | 0 | 0.11 | 614 |
| M2 | 0.9 (checkpoint 1) | — | — | 0.17 | — |
| M2 | 0.8 | 5 | 0 | 0.43 | 494 |
| M2 | 0.7 | 8 | 0 | 0.83 | 463 |

- Cap hits and empty outputs are counted from `items.csv` (`truncated`, `n_content`).
- Word breaks come from `summary_broken_words_v2.csv` (this checkpoint and checkpoint 1).
- Decode time is the mtime of the last sample minus that of the cell's manifest. It excludes model load. It is wall clock with the unmerged PEFT adapter, so it says nothing about speed with merged weights.

### Run directories (all under `runs/`, on the laptop and on `cv-l4`)

`ft-es-c3-tau-nemotron-labs-diffusion-3b-ptau{0.95,0.8,0.7,0.6,0.55}-b32-s0`, `ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m1-ptau{0.95,0.8,0.7}-b32-s0`, `ft-es-c3-tau-nemotron-labs-diffusion-3b-ft-m2-ptau{0.95,0.8,0.7}-b32-s0`. The τ = 0.9 replicates: `gap-h3-ftes-rep-nemotron-labs-diffusion-3b{,-ft-m1,-ft-m2}-ptau0.9-b32-s0`.

## Deviations and choices

1. Run without the worker, on a new VM (see the header).
2. M0 at τ 0.6 and 0.55 added before the run. The counterfactual estimate behind them predicted 3.45 and 3.74 tokens per forward [hypothesis: `specs/paper_gaps/evidence/h3_tau/`]. The measured values are 3.32 and 3.56, about 4-5 % lower. The estimate held output length fixed and was an extrapolation below τ 0.7.
3. `broken_words@2` scored at Zipf τ 1.5 and 2.0 (as the worker's step 4); only 1.5 is shown.

## Cost

The 11 cells took 5,166 s of `bench.py run` (1.43 L4-hours, model loads included); the reports about 4 min more [measured: RUNLOG]. The τ = 0.9 replicate took 1,654 s (0.46 L4-hours).

## Absent

- Plots: none.
- Timing with merged weights: not part of E2.

## Failures

None: every step of the launcher exited 0 [measured: RUNLOG].

## Not reviewed by a human

Everything above: every number, the interpolated table, the choice of the τ = 0.9 rows (by the preregistered rule) and the descriptive per-cell table.
