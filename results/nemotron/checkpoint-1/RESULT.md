Checkpoint 1 (experiment A): Nemotron-Labs-Diffusion-3B MGSM final-answer exact match in pp, es / en, 95% CI, n = 200 per language, extractor not yet validated against human labels: AR 86.0 [81.0, 90.5] / 90.5 [86.5, 94.5]; L2R 86.5 [81.5, 91.0] / 89.5 [85.0, 93.5]; PARD t=0.9 85.5 [80.5, 90.0] / 89.5 [85.0, 93.5]; k=4 71.0 [64.5, 77.0] / 80.0 [74.5, 85.5]; k=2 82.5 [77.0, 87.5] / 85.5 [80.5, 90.0].

All ten cells are complete: 5 decoders × {MGSM 400 samples, FLORES+ 1924 samples}, all samples done. The preflight passed: CPU checks, download, both keys loaded, and `tests/gpu/test_nemotron_gpu.py` 4 passed with none skipped. The L2R check reads `ok` in es and en for both L2R cells. The L2R-gate rows of T6 are present (see "Tables", T6). Everything below is measured by this worker on the L4 VM and descriptive only. No human has reviewed it.

## Tables

The source of record is `tables/report-20261128T231418Z/` (`scripts/nemotron_report.py --no-figures`, job `report-final`, exit 0, inputs `results/nemo-a-mgsm/items.csv` and `results/nemo-a-flores/items.csv`, both rebuilt with `rows --complete-only` after the last cell job of their spec, plus `--token-cost tables/token_cost/token_cost.csv`). Values below are rounded from those CSVs. Intervals are percentile bootstrap over pairs (10,000 resamples, seed 0), from the tool. Spanish and English sit side by side. On FLORES+, "es" is the en→es direction (the Spanish condition) and "en" is es→en.

An earlier folder, `tables/report-20261128T213529Z/`, is an interim MGSM-only run of the same tool (see "Deviations and choices"). It is not the report of record. Its MGSM rows are identical to the final ones.

### T1: scores

MGSM: the primary score is final-answer exact match (`mgsm_final_correct`, extractor `final_answer`), status unvalidated: it is not yet validated against human labels. The secondary column is lm-eval 0.4.13 flexible-extract (`quality_primary`, the experiment 1 scorer), reported as is. The smoke measured that flexible-extract takes the closing LaTeX `$$` of Nemotron's answers as the answer (`vault/30-experiments/2026-11-28-nemotron-smoke.md` §4; a smoke finding, not a result of this checkpoint).

| benchmark | decoder | es: value [95% CI] | en: value [95% CI] | n per lang | es: flexible-extract [95% CI] | en: flexible-extract [95% CI] |
|---|---|---|---|---|---|---|
| MGSM (pp) | AR | 86.0 [81.0, 90.5] | 90.5 [86.5, 94.5] | 200 | 34.5 [28.0, 41.0] | 9.0 [5.0, 13.0] |
| MGSM (pp) | L2R | 86.5 [81.5, 91.0] | 89.5 [85.0, 93.5] | 200 | 29.5 [23.5, 36.0] | 5.5 [2.5, 9.0] |
| MGSM (pp) | PARD t=0.9 | 85.5 [80.5, 90.0] | 89.5 [85.0, 93.5] | 200 | 29.5 [23.5, 35.5] | 5.0 [2.0, 8.0] |
| MGSM (pp) | k=4 | 71.0 [64.5, 77.0] | 80.0 [74.5, 85.5] | 200 | 39.0 [32.5, 46.0] | 12.5 [8.0, 17.0] |
| MGSM (pp) | k=2 | 82.5 [77.0, 87.5] | 85.5 [80.5, 90.0] | 200 | 43.0 [36.0, 50.0] | 8.5 [5.0, 12.5] |
| FLORES+ (corpus chrF++) | AR | 28.95 [27.46, 30.48] | 51.32 [50.26, 52.36] | 962 | - | - |
| FLORES+ (corpus chrF++) | L2R | 12.98 [11.58, 14.41] | 53.16 [52.25, 54.06] | 962 | - | - |
| FLORES+ (corpus chrF++) | PARD t=0.9 | 12.94 [11.54, 14.36] | 53.07 [52.17, 53.97] | 962 | - | - |
| FLORES+ (corpus chrF++) | k=4 | 30.86 [29.57, 32.09] | 52.01 [51.08, 52.90] | 962 | - | - |
| FLORES+ (corpus chrF++) | k=2 | 27.15 [25.73, 28.52] | 53.65 [52.87, 54.41] | 962 | - | - |

FLORES+ outputs are stripped of leading whitespace, then cut at the first newline (OD-74) before scoring. See "Failures", item 1, for a related observation on the Spanish outputs, which I have not quantified.

**Cross-check** (`tables/scores.csv`, `scripts/table37.py scores`, job `table37-scores`, exit 0). MGSM `scores.csv` × 100 equals T1's flexible-extract point estimate in all 10 MGSM rows (AR 34.5 / 9.0, L2R 29.5 / 5.5, PARD 29.5 / 5.0, k=4 39.0 / 12.5, k=2 43.0 / 8.5). FLORES+ `scores.csv` chrF++ equals T1's `value` in all 10 FLORES+ rows, to every printed digit. Only the bounds differ slightly, because the two tools use different RNG streams (for example FLORES+ AR es: T1 [27.46, 30.48] vs cross-check [27.46, 30.48]; k=2 es: T1 [25.73, 28.52] vs [25.75, 28.56]). No point-estimate discrepancy. This cross-check covers only the flexible-extract column and FLORES+: the primary final-answer MGSM score was not cross-checked.

### T2: speed (definitions of `analysis/items.py` and `analysis/nemotron.py` `t2_speed`)

- tokens/fwd: per-item mean of `n_content / nfe_to_last_content`.
- fwd/token: pooled ratio of the same two counts.
- fwd/word: per-item mean of (decode + commit forwards of the whole row) over output words: `\p{L}+` words of the output before the stop; FLORES+ first line only.
- NFE: per-item mean of the row's total forwards, prefill included.

fwd/word and tokens/fwd are different counts and are not to be equated. Value [95% CI], n = 200 (MGSM) or 962 (FLORES+) per language.

| benchmark | decoder | lang | tokens/fwd | fwd/token | fwd/word | NFE (nfe_total) |
|---|---|---|---|---|---|---|
| MGSM | AR | es | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2.95 [2.85, 3.05] | 241.4 [228.0, 255.6] |
| MGSM | AR | en | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2.42 [2.36, 2.50] | 298.4 [284.9, 312.2] |
| MGSM | L2R | es | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3.00 [2.91, 3.10] | 242.7 [228.9, 257.6] |
| MGSM | L2R | en | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2.43 [2.37, 2.49] | 291.9 [278.9, 305.6] |
| MGSM | PARD t=0.9 | es | 2.290 [2.233, 2.346] | 0.445 [0.433, 0.457] | 1.32 [1.28, 1.35] | 107.8 [101.3, 115.1] |
| MGSM | PARD t=0.9 | en | 2.427 [2.366, 2.489] | 0.429 [0.416, 0.441] | 1.01 [0.99, 1.03] | 124.9 [117.8, 132.2] |
| MGSM | k=4 | es | 3.322 [3.298, 3.345] | 0.298 [0.296, 0.299] | 0.91 [0.87, 0.96] | 75.4 [71.3, 79.8] |
| MGSM | k=4 | en | 3.381 [3.364, 3.398] | 0.294 [0.293, 0.295] | 0.73 [0.71, 0.76] | 82.8 [79.3, 86.6] |
| MGSM | k=2 | es | 1.766 [1.754, 1.778] | 0.560 [0.557, 0.563] | 1.70 [1.64, 1.76] | 138.6 [131.3, 146.7] |
| MGSM | k=2 | en | 1.807 [1.798, 1.817] | 0.551 [0.548, 0.553] | 1.34 [1.31, 1.37] | 153.4 [147.4, 160.0] |
| FLORES+ | AR | es | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 22.77 [21.07, 24.44] | 91.6 [88.8, 94.5] |
| FLORES+ | AR | en | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 3.26 [2.93, 3.61] | 47.5 [45.3, 49.8] |
| FLORES+ | L2R | es | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 46.72 [45.06, 48.39] | 115.7 [113.6, 117.8] |
| FLORES+ | L2R | en | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 2.82 [2.48, 3.20] | 44.6 [42.5, 46.7] |
| FLORES+ | PARD t=0.9 | es | 1.509 [1.496, 1.522] | 0.663 [0.658, 0.668] | 30.36 [29.27, 31.46] | 77.1 [75.7, 78.5] |
| FLORES+ | PARD t=0.9 | en | 1.585 [1.566, 1.603] | 0.650 [0.642, 0.657] | 1.84 [1.63, 2.09] | 29.7 [28.3, 31.1] |
| FLORES+ | k=4 | es | 3.231 [3.194, 3.266] | 0.293 [0.291, 0.295] | 5.34 [4.86, 5.85] | 28.6 [27.8, 29.3] |
| FLORES+ | k=4 | en | 2.828 [2.794, 2.863] | 0.334 [0.330, 0.339] | 0.73 [0.69, 0.78] | 17.3 [16.6, 17.9] |
| FLORES+ | k=2 | es | 1.700 [1.678, 1.722] | 0.554 [0.551, 0.558] | 14.34 [13.31, 15.37] | 55.1 [53.7, 56.5] |
| FLORES+ | k=2 | en | 1.476 [1.458, 1.495] | 0.652 [0.643, 0.662] | 1.55 [1.40, 1.71] | 29.0 [27.9, 30.1] |

- Prefill forwards (`nfe_prefill` in items.csv) are not tabulated by the report (humans' analysis). They are included in NFE above.
- Batch forwards (`totals.batch.batch_fwd`, one number per batch; finished rows `keep`) are read with Grep, one line per `batch_index`, in `tables/batch_fwd.md`. T2 does not tabulate them. Per cell, sums by hand over the batches: MGSM AR 6130, L2R 6003, PARD 4114, k=4 1781, k=2 3363 (13 batches each); FLORES+ AR 7792, L2R 7869, PARD 6854, k=4 2229, k=2 4209 (61 batches each). These are forwards, not time.

### T3: word breaks per 100 scored words (`broken_words@2`, non_word + splice, Zipf τ = 1.5)

Status: "unvalidated" in es and en. There are no table 36 human labels: `results/comparison-final/human_labels/` does not exist and experiment 1 checkpoint 1 lists table 36 as absent. Value [95% CI] from T3, pooled over the cell's items.

The τ = 2.0 sensitivity (non_word + splice per 100 words) and the repetition (duplicates per 100 words) are point estimates. I read them by hand from `results/<exp>/summary_broken_words_v2.csv` and summed non_word + splice myself. They have **no interval**: the summary's bootstrap bounds cover all broken words (duplicates included), and aggregate counts cannot rebuild a paired resample. Duplicates are the same at τ 1.5 and 2.0 in every row.

| benchmark | decoder | es: τ 1.5 [95% CI] | en: τ 1.5 [95% CI] | es: τ 2.0 (point) | en: τ 2.0 (point) | es: duplicates /100 (point) | en: duplicates /100 (point) |
|---|---|---|---|---|---|---|---|
| MGSM | AR | 0.076 [0.030, 0.130] | 0.008 [0.000, 0.020] | 0.123 | 0.028 | 0.006 | 0.020 |
| MGSM | L2R | 0.161 [0.083, 0.260] | 0.016 [0.000, 0.039] | 0.208 | 0.057 | 0.024 | 0.012 |
| MGSM | PARD t=0.9 | 0.209 [0.125, 0.314] | 0.020 [0.004, 0.045] | 0.269 | 0.061 | 0.012 | 0.012 |
| MGSM | k=4 | 2.780 [2.396, 3.190] | 0.485 [0.371, 0.605] | 2.933 | 0.520 | 6.971 | 2.128 |
| MGSM | k=2 | 1.055 [0.898, 1.221] | 0.197 [0.138, 0.261] | 1.136 | 0.252 | 0.530 | 0.248 |
| FLORES+ | AR | 0.449 [0.345, 0.563] | 0.112 [0.065, 0.164] | 0.538 | 0.144 | 0.041 | 0.019 |
| FLORES+ | L2R | 0.353 [0.224, 0.493] | 0.104 [0.058, 0.154] | 0.427 | 0.144 | 0.015 | 0.027 |
| FLORES+ | PARD t=0.9 | 0.412 [0.274, 0.562] | 0.126 [0.077, 0.181] | 0.486 | 0.167 | 0.044 | 0.050 |
| FLORES+ | k=4 | 2.766 [2.498, 3.045] | 0.701 [0.593, 0.815] | 2.868 | 0.743 | 8.979 | 5.150 |
| FLORES+ | k=2 | 1.718 [1.488, 1.952] | 0.339 [0.263, 0.420] | 1.829 | 0.388 | 0.993 | 0.379 |

The T3 τ 1.5 values equal non_word + splice of the τ 1.5 summary rows (checked by hand on AR en and es, k=4 es of both benchmarks). The T3 `lexicon` column reads `full` in every row.

### T4: outputs cut at the token cap (% of items; cap 512 on MGSM, 128 on FLORES+)

| benchmark | decoder | es [95% CI] | en [95% CI] | n per lang |
|---|---|---|---|---|
| MGSM | AR | 2.0 [0.5, 4.0] | 3.5 [1.0, 6.5] | 200 |
| MGSM | L2R | 3.5 [1.0, 6.5] | 5.0 [2.0, 8.5] | 200 |
| MGSM | PARD t=0.9 | 3.5 [1.0, 6.5] | 4.5 [2.0, 7.5] | 200 |
| MGSM | k=4 | 6.0 [3.0, 9.5] | 4.5 [2.0, 7.5] | 200 |
| MGSM | k=2 | 3.0 [1.0, 5.5] | 1.0 [0.0, 2.5] | 200 |
| FLORES+ | AR | 58.3 [55.2, 61.4] | 14.0 [11.9, 16.3] | 962 |
| FLORES+ | L2R | 83.9 [81.5, 86.2] | 10.9 [9.0, 13.0] | 962 |
| FLORES+ | PARD t=0.9 | 84.1 [81.7, 86.4] | 11.6 [9.7, 13.7] | 962 |
| FLORES+ | k=4 | 64.1 [61.1, 67.2] | 15.1 [12.9, 17.3] | 962 |
| FLORES+ | k=2 | 67.0 [63.9, 70.1] | 10.6 [8.7, 12.6] | 962 |

### T5: token cost of the MGSM question relative to English, per tokenizer

`tables/token_cost/token_cost.csv` (job `token-cost-final`) and `T5_token_cost.csv`. This is a tokenizer measurement over the 250 parallel MGSM questions per language (pilot questions included), not over the generation items. Ratio [95% CI].

| lang | Nemotron tokenizer | Qwen2.5 tokenizer (Fast-dLLM v2 7B, Dream-v0-Instruct-7B, Qwen2.5-7B-Instruct) |
|---|---|---|
| en | 1.000 | 1.000 |
| es | 1.158 [1.142, 1.174] | 1.269 [1.252, 1.287] |
| de | 1.176 [1.162, 1.190] | 1.328 [1.312, 1.344] |
| fr | 1.161 [1.145, 1.177] | 1.322 [1.304, 1.340] |
| ja | 1.406 [1.381, 1.430] | 1.322 [1.300, 1.345] |
| zh | 1.373 [1.350, 1.396] | 1.082 [1.064, 1.101] |
| ru | 1.337 [1.318, 1.356] | 1.490 [1.467, 1.513] |
| th | 1.970 [1.938, 2.001] | 2.125 [2.090, 2.161] |
| bn | 1.877 [1.848, 1.906] | 4.194 [4.121, 4.268] |
| sw | 1.602 [1.578, 1.624] | 1.728 [1.704, 1.752] |
| te | 2.074 [2.042, 2.107] | 6.254 [6.140, 6.369] |

### T6: paired differences (decoder minus anchor), copied from `T6_paired_differences.csv`, not read

Paired bootstrap over items, from the tool. The "Qwen → Fast-dLLM v2 (different weights)" family is empty here (see "Absent cells").

| comparison | benchmark | decoder | lang | anchor | value | ci_lo | ci_hi | n |
|---|---|---|---|---|---|---|---|---|
| AR -> diffusion, same weights (Nemotron) | mgsm | L2R | en | Nemotron-3B AR | -1.0 | -4.5 | 2.5 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | L2R | es | Nemotron-3B AR | 0.5 | -4.5 | 5.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | en | Nemotron-3B AR | -1.0 | -4.5 | 2.5 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | es | Nemotron-3B AR | -0.5 | -5.5 | 4.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | k=2 | en | Nemotron-3B AR | -5.0 | -9.5 | -1.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | k=2 | es | Nemotron-3B AR | -3.5 | -8.5 | 1.5 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | k=4 | en | Nemotron-3B AR | -10.5 | -15.5 | -5.5 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | k=4 | es | Nemotron-3B AR | -15.0 | -21.0 | -9.0 | 200 |
| L2R -> diffusion decoder, same weights (Nemotron) | mgsm | PARD t=0.9 | en | Nemotron-3B L2R | 0.0 | -1.5 | 1.5 | 200 |
| L2R -> diffusion decoder, same weights (Nemotron) | mgsm | PARD t=0.9 | es | Nemotron-3B L2R | -1.0 | -2.5 | 0.0 | 200 |
| L2R -> diffusion decoder, same weights (Nemotron) | mgsm | k=2 | en | Nemotron-3B L2R | -4.0 | -9.0 | 1.0 | 200 |
| L2R -> diffusion decoder, same weights (Nemotron) | mgsm | k=2 | es | Nemotron-3B L2R | -4.0 | -9.0 | 1.0 | 200 |
| L2R -> diffusion decoder, same weights (Nemotron) | mgsm | k=4 | en | Nemotron-3B L2R | -9.5 | -14.5 | -5.0 | 200 |
| L2R -> diffusion decoder, same weights (Nemotron) | mgsm | k=4 | es | Nemotron-3B L2R | -15.5 | -21.5 | -9.5 | 200 |
| AR -> diffusion, same weights (Nemotron) | flores | L2R | en | Nemotron-3B AR | 1.84 | 0.98 | 2.69 | 962 |
| AR -> diffusion, same weights (Nemotron) | flores | L2R | es | Nemotron-3B AR | -15.97 | -17.63 | -14.38 | 962 |
| AR -> diffusion, same weights (Nemotron) | flores | PARD t=0.9 | en | Nemotron-3B AR | 1.75 | 0.89 | 2.60 | 962 |
| AR -> diffusion, same weights (Nemotron) | flores | PARD t=0.9 | es | Nemotron-3B AR | -16.01 | -17.67 | -14.42 | 962 |
| AR -> diffusion, same weights (Nemotron) | flores | k=2 | en | Nemotron-3B AR | 2.33 | 1.50 | 3.21 | 962 |
| AR -> diffusion, same weights (Nemotron) | flores | k=2 | es | Nemotron-3B AR | -1.80 | -3.54 | -0.08 | 962 |
| AR -> diffusion, same weights (Nemotron) | flores | k=4 | en | Nemotron-3B AR | 0.69 | -0.40 | 1.76 | 962 |
| AR -> diffusion, same weights (Nemotron) | flores | k=4 | es | Nemotron-3B AR | 1.90 | 0.25 | 3.56 | 962 |
| L2R -> diffusion decoder, same weights (Nemotron) | flores | PARD t=0.9 | en | Nemotron-3B L2R | -0.09 | -0.16 | -0.04 | 962 |
| L2R -> diffusion decoder, same weights (Nemotron) | flores | PARD t=0.9 | es | Nemotron-3B L2R | -0.04 | -0.08 | -0.01 | 962 |
| L2R -> diffusion decoder, same weights (Nemotron) | flores | k=2 | en | Nemotron-3B L2R | 0.49 | -0.16 | 1.18 | 962 |
| L2R -> diffusion decoder, same weights (Nemotron) | flores | k=2 | es | Nemotron-3B L2R | 14.17 | 12.59 | 15.75 | 962 |
| L2R -> diffusion decoder, same weights (Nemotron) | flores | k=4 | en | Nemotron-3B L2R | -1.14 | -2.03 | -0.24 | 962 |
| L2R -> diffusion decoder, same weights (Nemotron) | flores | k=4 | es | Nemotron-3B L2R | 17.88 | 16.25 | 19.51 | 962 |

MGSM differences are in pp; FLORES+ differences are in chrF++ points, rounded here to 2 decimals (the CSV has full precision).

**L2R-gate evidence (checked, not interpreted).** I checked with Grep on `PARD t=0.9`. `tables/report-20261128T231418Z/T6_paired_differences.csv` lines 10 and 11 hold the rows with comparison `L2R -> diffusion decoder, same weights (Nemotron)`, benchmark `mgsm`, decoder `PARD t=0.9`, for lang `en` and `es`, each with n = 200 and finite value, ci_lo and ci_hi. These rows come from the last `nemotron_report.py` job that ended with exit 0 (`report-final`), which was given the accepted `results/nemo-a-mgsm/items.csv`. The L2R condition is read by the humans: absent here, reason "humans' analysis, preregistration".

### Predictions and the L2R condition

P1-P5 and the L2R condition are absent: humans' analysis, preregistration. I read nothing from T6.

### Run directories (`runs/<run_id>`, left in place) and results files

| benchmark | decoder | cell_id | run directory (es and en items in the same directory) |
|---|---|---|---|
| MGSM | AR | 2f202656c7da | runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-ar-ar-b32-s0 |
| MGSM | L2R | 299462f96904 | runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau1.0-b32-s0 |
| MGSM | PARD t=0.9 | 0d5261565025 | runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 |
| MGSM | k=4 | b006c87cc6c0 | runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-k4-b32-s0 |
| MGSM | k=2 | e963a3eabd9d | runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-k2-b32-s0 |
| FLORES+ | AR | fa767aed99e2 | runs/nemo-a-flores-nemotron-labs-diffusion-3b-ar-ar-b32-s0 |
| FLORES+ | L2R | b48031538c97 | runs/nemo-a-flores-nemotron-labs-diffusion-3b-ptau1.0-b32-s0 |
| FLORES+ | PARD t=0.9 | 978515905b82 | runs/nemo-a-flores-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 |
| FLORES+ | k=4 | 704c0b4bd52b | runs/nemo-a-flores-nemotron-labs-diffusion-3b-k4-b32-s0 |
| FLORES+ | k=2 | b01acd937a47 | runs/nemo-a-flores-nemotron-labs-diffusion-3b-k2-b32-s0 |

Sample ids are `mgsm-es-NNNN` / `mgsm-en-NNNN` and `flores-es-NNNN` / `flores-en-NNNN` inside each directory (`samples/<id>/result.json`, `steps.jsonl`).

Bench outputs:
- `results/nemo-a-mgsm/`: `report.json`, `summary.csv`, `paired.csv`, `summary_broken_words_v2.csv`, `items.csv`.
- `results/nemo-a-flores/`: the same set.
- The `items.csv` files are gitignored. The bench printed "not paired: ... no_reference" for every cell: these specs have no reference cell.

## Plots

None. Figures A1-A3 and B1-B3 are absent, reason: humans' report (`scripts/nemotron_report.py`). I ran the tool only with `--no-figures`.

## Deviations and choices

1. **Batch of every cell:** padded canonical batches, B = 32, for all ten cells. `bench.py plan` shows `batch=32` on every cell, and neither spec has a `batching:` key (it appears only in a comment), so the default `padded` applies (`bench/spec.py`). Realized batches: MGSM 12 of 32 + 1 of 16 (400 samples); FLORES+ 60 of 32 + 1 of 4 (1924 samples), as printed in the job logs. Finished rows `keep`.
2. **Git SHA of every cell:** `9f8992bfff68f3cc967bf1c2621aed4849dbc0b1`, `dirty: false`, read with Grep from each `runs/<run_id>/manifest.json` (all ten cells). Each cell ran in one job, with no resume, so no provenance refusal and no `--allow-provenance-change`.
3. **CPU reporting in parallel with a GPU cell.** After the five MGSM cells, the MGSM spec's CPU jobs ran while the FLORES+ AR GPU cell decoded. These were `report`, `score --metric broken_words@2 --taus 1.5,2.0`, `aggregate --metric broken_words@2`, `rows --complete-only`, a first `token_cost.py`, and an interim `nemotron_report.py` on the MGSM items only (`tables/report-20261128T213529Z/`). They ran one at a time, without `--gpu`. Reason: write the MGSM results to disk early, against the hard stop, at no extra wall-clock. Consequence: the FLORES+ AR cell's elapsed time (628 s) may include CPU contention from those jobs [hypothesis; not measured].
4. **token_cost ran twice** with the same command and seed: `token-cost` before the FLORES+ cells and `token-cost-final` after the last cell job, following the order of "Reports" literally. The second run overwrote the same files. The final T5 values equal the interim ones in the rows I compared (bn, te).
5. **Report of record:** `tables/report-20261128T231418Z/` (job `report-final`, exit 0, both items.csv files, with `--token-cost`). The interim MGSM-only folder is kept, not deleted, and is not the record.
6. **Projection choices** (all in `COST.md`).
   - MGSM AR and PARD used the smoke's seconds per sample at B = 32 (1.667 and 2.428).
   - Untimed decoders used the highest seconds per sample measured so far on the same benchmark ("extrapolated").
   - FLORES+ AR, before any FLORES+ cell, used the highest MGSM value × 128/512.
   - FLORES+ L2R was projected from FLORES+ AR (0.326 s/sample, the only FLORES+ value then), as the rule says. It took 0.917 s/sample, so the projection was low by ×2.8. Every cell still fitted with a wide margin; the most conservative projection would also have fitted.
   - No cell was dropped.
7. **L2R check.** For each L2R cell I ran `scripts/check_l2r_trace.py --langs es en` once while the job ran: both languages read `ok` on the first poll, so I stopped polling. I ran it once more after the job ended (`ok` again). Details are under "Failures: none".
8. **Hand-read values.** The τ = 2.0 and duplicate rates in T3 are my own sums and readings from `summary_broken_words_v2.csv`, and so are the batch forward sums in `tables/batch_fwd.md`. All other numbers are copied (rounded) from the tool CSVs.
9. **No code changes, no dependencies added, no tests skipped.** I created no `exp` branch because there is no code to commit. A draft `RESULT.md` was written mid-run and is replaced by this file.
10. **Download:** the snapshot was already in the local HF cache (`download` job: 23 files, 7.80 GB, 0 s). `check_env --forward` loaded both keys with finite logits (peak 7.16 / 7.15 GiB).

## Absent cells

- **Cells:** none. All 10 cells are complete. `bench.py rows --complete-only` excluded 0 cells in both specs: 2000 MGSM rows and 9620 FLORES+ rows.
- **Figures** A1-A3 and B1-B3: absent, humans' report (`scripts/nemotron_report.py`).
- **Predictions P1-P5 and the L2R condition:** absent, humans' analysis, preregistration.
- **T6 family "Qwen → Fast-dLLM v2 (different weights)":** empty. No `--ref-items` was passed, as the prompt says: the experiment 1 items.csv files are not on this VM.
- **Prefill forwards per cell** (`nfe_prefill`): not tabulated by the report (humans' analysis). They remain in the items.csv files.
- **Paired difference-in-differences for P2** (es loss − en loss): no tool computes it (preregistration §11). Not computed here.

## Failures

No execution failure. The preflight passed (4/4 GPU tests passed, 0 skipped). Every cell job ended with exit 0 and shows all its samples in `bench.py status`. Both L2R checks read `ok`:
- MGSM L2R, during the run: es mgsm-es-0004 (248 decode steps), en mgsm-en-0041 (395). After the job: es mgsm-es-0000 (105), en mgsm-en-0000 (129).
- FLORES+ L2R, during the run: es flores-es-0003 (124), en flores-en-0001 (54). After the job: es flores-es-0000 (124), en flores-en-0000 (124).

There is no cross-check discrepancy.

1. **Observation, possible spec issue, not established; flagged for the humans.** On the FLORES+ Spanish condition (en→es), I read by hand the start of `output_text` for item `flores-es-0000` in two cells:
   - AR: `"\nHere’s a natural and grammatically correct Spanish translation of the sentence:  \n\n**..."`
   - L2R: `"\n**Spanish sentence:**  \n\"Hoy tenemos ratones de 4 meses ...\""`

   With the OD-74 rule (strip leading whitespace, then cut at the first newline), the scored text of both outputs is a preamble line, not the translation. I did not measure how many of the 962 × 5 Spanish outputs have this form (n = 2 outputs read). So I make no claim about its effect on T1, T2 (FLORES+ fwd/word uses the first line) or T6. If it is frequent, the FLORES+ es scores and forwards per word would measure the first line as cut, not the translation [hypothesis]. Classification if confirmed: spec (scoring rule vs this model's output format), not model/harness. The humans decide.

## Not reviewed by a human

Everything in this folder: all tables, the hand-read τ = 2.0 and duplicate rates, the batch forward sums, the cost accounting, the observation in "Failures", and the choices in "Deviations and choices". The MGSM primary score (final-answer extractor) and the word-break metric are unvalidated against human labels in both languages.
