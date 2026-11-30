Checkpoint 2 (experiment B), L2R branch `l2r: skip` (L2R not run): Nemotron-Labs-Diffusion-3B MGSM final-answer exact match in pp, AR / PARD t=0.9, 95% CI, n = 200 per language, extractor not yet validated against human labels: en 90.5 [86.5, 94.5] / 89.5 [85.0, 93.5] and es 86.0 [81.0, 90.5] / 85.5 [80.5, 90.0] (both from checkpoint 1); de 79.5 [73.5, 85.0] / 78.5 [73.0, 84.0]; fr 76.5 [70.5, 82.0] / 78.0 [72.0, 83.5]; ja 69.5 [63.0, 75.5] / 75.5 [69.5, 81.5]; zh 76.0 [70.0, 82.0] / 76.0 [70.0, 81.5]; ru 82.0 [76.5, 87.0] / 80.5 [75.0, 86.0]; th 73.0 [66.5, 79.0] / 76.5 [70.5, 82.0]; bn 42.0 [35.5, 49.0] / 39.0 [32.5, 46.0]; sw 10.5 [6.5, 15.0] / 11.5 [7.5, 16.0]; te 2.5 [0.5, 5.0] / 3.0 [1.0, 5.5].

Both cells of `nemo-b-mgsm11` (AR and PARD t=0.9, 9 languages × 200 problems, 1800 samples each) are complete: all samples done, exit 0, and one job each with no resume.
- `L2R_DECISION.md` holds one directive line, `l2r: skip` (Grep `l2r:` matches line 5 only), so `nemo-b-mgsm11-l2r` was not run.
- The model snapshot was on the VM: the first load succeeded, so no download or check_env jobs ran. The GPU tests are not repeated in this checkpoint.
- I measured everything below on the L4 VM. It is descriptive only, and no human has reviewed it.

## Tables

The source of record is `tables/report-20261129T053620Z/`, written by `scripts/nemotron_report.py --no-figures`, job `report-final`, exit 0. Its inputs:
- `results/nemo-a-mgsm/items.csv` and `results/nemo-a-flores/items.csv`, from checkpoint 1, complete;
- `results/nemo-b-mgsm11/items.csv`, rebuilt with `rows --complete-only` after this checkpoint's last cell job;
- `--token-cost tables/token_cost/token_cost.csv`, from job `token-cost`.

Values below are rounded from those CSVs; the CSVs have full precision. Intervals are percentile bootstrap over pairs (10,000 resamples, seed 0), from the tool.

The es and en rows come from checkpoint 1's cells. They are in the same CSV files, and I spot-checked them equal to checkpoint 1's RESULT.md tables (T1 MGSM AR and k=4 es, FLORES+ AR es, T2 PARD es tokens/fwd, T3 AR and PARD es, the whole T6 MGSM block).
- Below, es and en of AR and PARD appear side by side with the nine new languages.
- The other es/en rows (L2R, k=2, k=4, and all of FLORES+) are in the CSVs and in `results/nemotron/checkpoint-1/RESULT.md`. I do not repeat them here, except in T6, which is copied whole.

### T1: MGSM scores (pp)

Primary: final-answer exact match (`mgsm_final_correct`, extractor `final_answer`), status unvalidated: it is not yet validated against human labels, in any language.

Secondary: lm-eval 0.4.13 flexible-extract (`quality_primary`, the experiment 1 scorer), reported as is. The smoke measured that flexible-extract takes the closing LaTeX `$$` of Nemotron's answers as the answer (`vault/30-experiments/2026-11-28-nemotron-smoke.md` §4; a smoke finding on es/en, not a result of this checkpoint).

n = 200 per row.

| lang | AR: final-answer [95% CI] | PARD t=0.9: final-answer [95% CI] | AR: flexible-extract [95% CI] | PARD t=0.9: flexible-extract [95% CI] |
|---|---|---|---|---|
| es (checkpoint 1) | 86.0 [81.0, 90.5] | 85.5 [80.5, 90.0] | 34.5 [28.0, 41.0] | 29.5 [23.5, 35.5] |
| en (checkpoint 1) | 90.5 [86.5, 94.5] | 89.5 [85.0, 93.5] | 9.0 [5.0, 13.0] | 5.0 [2.0, 8.0] |
| de | 79.5 [73.5, 85.0] | 78.5 [73.0, 84.0] | 37.5 [31.0, 44.5] | 36.0 [29.5, 42.5] |
| fr | 76.5 [70.5, 82.0] | 78.0 [72.0, 83.5] | 39.5 [32.5, 46.0] | 27.5 [21.5, 33.5] |
| ja | 69.5 [63.0, 75.5] | 75.5 [69.5, 81.5] | 43.5 [36.5, 50.5] | 56.0 [49.0, 62.5] |
| zh | 76.0 [70.0, 82.0] | 76.0 [70.0, 81.5] | 38.5 [31.5, 45.5] | 35.0 [28.5, 42.0] |
| ru | 82.0 [76.5, 87.0] | 80.5 [75.0, 86.0] | 39.0 [32.0, 45.5] | 39.5 [33.0, 46.0] |
| th | 73.0 [66.5, 79.0] | 76.5 [70.5, 82.0] | 36.0 [29.5, 42.5] | 27.0 [21.0, 33.0] |
| bn | 42.0 [35.5, 49.0] | 39.0 [32.5, 46.0] | 39.5 [33.0, 46.5] | 33.5 [27.0, 40.0] |
| sw | 10.5 [6.5, 15.0] | 11.5 [7.5, 16.0] | 9.5 [5.5, 13.5] | 8.5 [5.0, 12.5] |
| te | 2.5 [0.5, 5.0] | 3.0 [1.0, 5.5] | 2.5 [0.5, 5.0] | 2.5 [0.5, 5.0] |

L2R on the nine languages is absent: L2R condition not met (L2R_DECISION.md). See "Failures", observations 1 and 2, about te and sw.

**Cross-check** (`tables/scores.csv`, `scripts/table37.py scores`, job `table37-scores`, exit 0):
- MGSM: `scores.csv` × 100 equals T1's flexible-extract point estimate in all 18 rows of the nine new languages (AR: bn 39.5, de 37.5, fr 39.5, ja 43.5, ru 39.0, sw 9.5, te 2.5, th 36.0, zh 38.5; PARD: bn 33.5, de 36.0, fr 27.5, ja 56.0, ru 39.5, sw 8.5, te 2.5, th 27.0, zh 35.0). It also equals T1 in the 10 es/en MGSM rows.
- FLORES+: `scores.csv` chrF++ equals T1's `value` in all 10 rows.
- No point-estimate discrepancy.
- Only the bounds differ slightly, because the two tools use different RNG streams. For example, AR fr flexible-extract is T1 [32.5, 46.0] vs cross-check [33.0, 46.5], and AR ja is T1 [36.5, 50.5] vs [36.5, 50.0].
- This cross-check covers only the flexible-extract column and FLORES+. The primary final-answer MGSM score was not cross-checked.

### T2: speed on MGSM (definitions of `analysis/items.py` and `analysis/nemotron.py` `t2_speed`)

- tokens/fwd: per-item mean of `n_content / nfe_to_last_content`.
- fwd/token: pooled ratio of the same two counts.
- fwd/word: per-item mean of (decode + commit forwards of the whole row, prefill left out) over output words, taken over the items that have words. Words are `\p{L}+` in es, en, de, fr, ru and sw, and the `broken_words@2` word (a letter run with its combining marks) in bn and te. fwd/word is absent in ja, th and zh (the tool's note: "absent: no whitespace word boundaries, so no word count").
- NFE: per-item mean of the row's total forwards, prefill included.

fwd/word and tokens/fwd are different counts, so they must not be equated. Value [95% CI], n = 200 unless stated.

AR (one token per forward: tokens/fwd and fwd/token are 1.000 [1.000, 1.000] in every language):

| lang | fwd/word | NFE (nfe_total) |
|---|---|---|
| es (checkpoint 1) | 2.95 [2.85, 3.05] | 241.4 [228.0, 255.6] |
| en (checkpoint 1) | 2.42 [2.36, 2.50] | 298.4 [284.9, 312.2] |
| de | 3.34 [3.20, 3.49] | 236.6 [221.7, 252.1] |
| fr | 2.95 [2.84, 3.07] | 232.6 [217.4, 248.8] |
| ja | absent (no whitespace word boundaries) | 277.9 [261.5, 295.3] |
| zh | absent (no whitespace word boundaries) | 295.5 [277.7, 313.7] |
| ru | 3.98 [3.85, 4.12] | 232.0 [218.9, 245.9] |
| th | absent (no whitespace word boundaries) | 282.9 [266.1, 300.6] |
| bn | 4.81 [4.65, 4.97] (broken_words@2 word) | 303.7 [282.2, 325.5] |
| sw | 3.10 [2.98, 3.24] | 423.6 [405.0, 441.2] |
| te | 4.83 [4.62, 5.05] (broken_words@2 word; n = 194 items with words) | 53.9 [41.1, 68.1] |

PARD t=0.9:

| lang | tokens/fwd | fwd/token | fwd/word | NFE (nfe_total) |
|---|---|---|---|---|
| es (checkpoint 1) | 2.290 [2.233, 2.346] | 0.445 [0.433, 0.457] | 1.32 [1.28, 1.35] | 107.8 [101.3, 115.1] |
| en (checkpoint 1) | 2.427 [2.366, 2.489] | 0.429 [0.416, 0.441] | 1.01 [0.99, 1.03] | 124.9 [117.8, 132.2] |
| de | 2.130 [2.073, 2.189] | 0.474 [0.462, 0.486] | 1.56 [1.51, 1.61] | 116.4 [109.4, 123.6] |
| fr | 2.142 [2.089, 2.194] | 0.476 [0.463, 0.491] | 1.38 [1.34, 1.43] | 117.6 [109.8, 125.7] |
| ja | 1.933 [1.887, 1.982] | 0.525 [0.511, 0.539] | absent (no whitespace word boundaries) | 143.9 [135.3, 152.8] |
| zh | 2.058 [2.010, 2.108] | 0.494 [0.482, 0.507] | absent (no whitespace word boundaries) | 142.8 [133.6, 152.4] |
| ru | 2.065 [2.019, 2.111] | 0.492 [0.480, 0.505] | 1.94 [1.89, 1.99] | 118.9 [111.3, 127.0] |
| th | 2.164 [2.116, 2.212] | 0.471 [0.460, 0.482] | absent (no whitespace word boundaries) | 136.9 [128.5, 145.6] |
| bn | 1.507 [1.475, 1.541] | 0.658 [0.645, 0.671] | 3.46 [3.36, 3.56] (broken_words@2 word) | 213.6 [199.2, 228.1] |
| sw | 2.521 [2.385, 2.665] | 0.425 [0.405, 0.445] | 1.40 [1.32, 1.49] | 177.2 [168.5, 185.9] |
| te | 1.127 [1.102, 1.158] | 0.752 [0.699, 0.811] | 5.28 [5.06, 5.50] (broken_words@2 word; n = 197 items with words) | 37.6 [29.7, 46.4] |

- Prefill forwards (`nfe_prefill` in items.csv): not tabulated by the report (humans' analysis). They are included in NFE above.
- Batch forwards (`totals.batch.batch_fwd`, one number per batch; finished rows `keep`): read with Grep, one line per `batch_index`, in `tables/batch_fwd.md`. T2 does not tabulate them. Per cell, summed by hand over the 57 batches: AR 29084 (every batch 512 except batch 45, 412) and PARD 22239 (min 275, max 475). These are forwards, not time.

### T3: word breaks per 100 scored words on MGSM (`broken_words@2`, non_word + splice, Zipf τ = 1.5)

Status: **unvalidated** in every language.
- es and en: there are no table 36 human labels (checkpoint 1, T3).
- de, fr, ru, bn, sw and te: no labels are planned.

Lexicon (T3 `lexicon` column): `full` in es, en, de, fr and ru; `wordfreq only` in bn; `Hunspell only` in sw and te.

Value [95% CI] from T3, pooled over the cell's items, n = 200 items per row.
- The τ = 2.0 sensitivity (non_word + splice per 100 words) and the repetition (duplicates per 100 words) are point estimates. I read them by hand from `results/nemo-b-mgsm11/summary_broken_words_v2.csv` (es/en: `results/nemo-a-mgsm/summary_broken_words_v2.csv`) and summed non_word + splice myself.
- They have **no interval**: the summary's bootstrap bounds cover all broken words (duplicates included), and aggregate counts cannot rebuild a paired resample.
- Duplicates are the same at τ 1.5 and 2.0 in every row.

| lang | lexicon | AR: τ 1.5 [95% CI] | PARD: τ 1.5 [95% CI] | AR: τ 2.0 (point) | PARD: τ 2.0 (point) | AR: duplicates /100 (point) | PARD: duplicates /100 (point) |
|---|---|---|---|---|---|---|---|
| es (checkpoint 1) | full | 0.076 [0.030, 0.130] | 0.209 [0.125, 0.314] | 0.123 | 0.269 | 0.006 | 0.012 |
| en (checkpoint 1) | full | 0.008 [0.000, 0.020] | 0.020 [0.004, 0.045] | 0.028 | 0.061 | 0.020 | 0.012 |
| de | full | 0.480 [0.323, 0.664] | 0.567 [0.377, 0.788] | 0.679 | 0.726 | 0.047 | 0.083 |
| fr | full | 0.053 [0.023, 0.091] | 0.127 [0.068, 0.199] | 0.113 | 0.166 | 0.024 | 0.067 |
| ru | full | 0.398 [0.199, 0.647] | 0.415 [0.291, 0.553] | 0.601 | 0.697 | 0.019 | 0.044 |
| bn | wordfreq only | 6.023 [4.969, 7.214] | 7.302 [6.140, 8.562] | 7.003 | 8.957 | 4.925 | 4.500 |
| sw | Hunspell only | 3.829 [2.954, 4.815] | 3.246 [2.485, 4.121] | 3.957 | 3.371 | 15.668 | 8.923 |
| te | Hunspell only | 46.651 [43.461, 49.820] | 44.416 [39.727, 49.824] | 46.651 | 44.416 | 0.076 | 0.085 |
| ja, th, zh | - | absent | absent | absent | absent | absent | absent |

- ja, th and zh: absent, because they have no whitespace word boundaries. The scorer skipped 400 samples in each of the three (200 per cell) and their word-break columns are null (job `mgsm11-bw-score` log).
- I checked by hand that the T3 τ 1.5 values equal non_word + splice of the τ 1.5 summary rows, in all 12 rows of the new languages.
- Scored words per cell (summary `n_words`) are 1314 (AR) and 1182 (PARD) for te, out of 200 items, against 10,809 to 28,990 in the other five new languages. See "Failures", observation 1.

### T4: MGSM outputs cut at the 512-token cap (% of items, n = 200 per row)

| lang | AR [95% CI] | PARD t=0.9 [95% CI] |
|---|---|---|
| es (checkpoint 1) | 2.0 [0.5, 4.0] | 3.5 [1.0, 6.5] |
| en (checkpoint 1) | 3.5 [1.0, 6.5] | 4.5 [2.0, 7.5] |
| de | 3.0 [1.0, 5.5] | 2.0 [0.5, 4.0] |
| fr | 5.0 [2.0, 8.0] | 5.0 [2.0, 8.0] |
| ja | 9.0 [5.5, 13.0] | 6.0 [3.0, 9.5] |
| zh | 8.0 [4.5, 12.0] | 7.5 [4.0, 11.5] |
| ru | 1.5 [0.0, 3.5] | 3.0 [1.0, 5.5] |
| th | 7.5 [4.0, 11.5] | 10.5 [6.5, 15.0] |
| bn | 21.0 [15.5, 26.5] | 23.0 [17.5, 29.0] |
| sw | 61.5 [55.0, 68.0] | 55.0 [48.0, 61.5] |
| te | 2.5 [0.5, 5.0] | 2.0 [0.5, 4.0] |

### T5: token cost of the MGSM question relative to English, per tokenizer

Sources: `tables/token_cost/token_cost.csv` (job `token-cost`) and `T5_token_cost.csv`. This is a tokenizer measurement over the 250 parallel MGSM questions per language (pilot questions included), not over the generation items. Ratio [95% CI]. The values equal checkpoint 1's T5.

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

Paired bootstrap over items, from the tool. MGSM differences are in pp. FLORES+ differences are in chrF++ points, rounded here to 2 decimals (the CSV has full precision).
- The "Qwen → Fast-dLLM v2 (different weights)" family is empty: no `--ref-items` was passed.
- The L2R family has no rows for the nine new languages: no L2R cell ran there.

| comparison | benchmark | decoder | lang | anchor | value | ci_lo | ci_hi | n |
|---|---|---|---|---|---|---|---|---|
| AR -> diffusion, same weights (Nemotron) | mgsm | L2R | en | Nemotron-3B AR | -1.0 | -4.5 | 2.5 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | L2R | es | Nemotron-3B AR | 0.5 | -4.5 | 5.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | en | Nemotron-3B AR | -1.0 | -4.5 | 2.5 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | de | Nemotron-3B AR | -1.0 | -5.5 | 3.5 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | es | Nemotron-3B AR | -0.5 | -5.5 | 4.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | fr | Nemotron-3B AR | 1.5 | -3.0 | 6.5 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | ja | Nemotron-3B AR | 6.0 | 1.0 | 11.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | zh | Nemotron-3B AR | 0.0 | -5.5 | 6.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | ru | Nemotron-3B AR | -1.5 | -6.0 | 3.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | th | Nemotron-3B AR | 3.5 | -2.0 | 9.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | bn | Nemotron-3B AR | -3.0 | -10.0 | 4.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | sw | Nemotron-3B AR | 1.0 | -4.0 | 6.0 | 200 |
| AR -> diffusion, same weights (Nemotron) | mgsm | PARD t=0.9 | te | Nemotron-3B AR | 0.5 | -2.0 | 3.0 | 200 |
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

### Predictions and the L2R condition

P1-P5 and the L2R condition are absent: humans' analysis, preregistration. I read nothing from T6.

### Run directories (`runs/<run_id>`, left in place) and results files

| benchmark | decoder | cell_id | run directory | languages |
|---|---|---|---|---|
| MGSM (mgsm11) | AR | 1c99591ade83 | runs/nemo-b-mgsm11-nemotron-labs-diffusion-3b-ar-ar-b32-s0 | bn, de, fr, ja, ru, sw, te, th, zh (sample ids `mgsm-<lang>-NNNN`) |
| MGSM (mgsm11) | PARD t=0.9 | 3d9bcab57c4d | runs/nemo-b-mgsm11-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 | the same nine |
| MGSM | AR | 2f202656c7da | runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-ar-ar-b32-s0 | es, en (checkpoint 1) |
| MGSM | PARD t=0.9 | 0d5261565025 | runs/nemo-a-mgsm-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 | es, en (checkpoint 1) |

The other checkpoint 1 run directories (L2R, k=2, k=4, FLORES+) are listed in `results/nemotron/checkpoint-1/RESULT.md`.

Bench outputs of this checkpoint:
- `results/nemo-b-mgsm11/`: `report.json`, `summary.csv`, `paired.csv`, `summary_broken_words_v2.csv`, `items.csv` (3600 rows from 2 cells; gitignored).
- The bench printed "not paired: ... no_reference" for both cells: the spec has no reference cell.

## Plots

None. Figures A1-A3 and B1-B3 are absent, reason: humans' report (`scripts/nemotron_report.py`). I ran the tool only with `--no-figures`.

## Deviations and choices

1. **Batch of every cell:** padded canonical batches, B = 32, in both cells.
   - `bench.py plan` shows `batch=32` on both cells. `nemo-b-mgsm11.yaml` has no `batching:` key (it appears only in a comment), so the default `padded` applies.
   - Realized batches: 56 of 32 plus 1 of 8 (batch 56), 1800 samples, as printed in both job logs. Finished rows `keep`.
2. **Git SHA of every cell:** `9f8992bfff68f3cc967bf1c2621aed4849dbc0b1`, `dirty: false`, read with Grep from both `runs/<run_id>/manifest.json` files. The es/en cells of checkpoint 1 ran under the same SHA. Each cell ran in one job with no resume, so there was no provenance refusal and no `--allow-provenance-change`.
3. **L2R branch:** `l2r: skip`. I checked `HUMAN_APPROVED` and `L2R_DECISION.md` in checkpoint 1's folder, and Grep `l2r:` matched only line 5, `l2r: skip`.
   - I did not run `nemo-b-mgsm11-l2r.yaml`. I ran a plain `bench.py plan` on it only to record its cell id (1da3f330d51d) and run id. `plan` loads no model.
   - `plan --check-prompts` on `nemo-b-mgsm11.yaml` printed "no problems".
4. **Projection choices** (in `COST.md`). The mgsm11 language set had not been timed, so both cells were projected at the highest MGSM s/sample measured so far: 3.973, from checkpoint 1 `mgsm-l2r` ("extrapolated").
   - I read "measured so far" as including checkpoint 1's cells, because the smoke did not time these languages with these decoders.
   - The measured AR value of this checkpoint (1.953) was lower, so I kept 3.973 for PARD too.
   - Both cells fitted with a wide margin. No cell was dropped.
5. **Model snapshot:** the first load (AR cell) succeeded, so I ran no download or `check_env` jobs. The GPU tests are not repeated in checkpoint 2, as the prompt says. `fetch_dictionaries.py` checked 58 files (sha256) before any job.
6. **Hand-read values:** I read the τ = 2.0 and duplicate rates in T3 from `summary_broken_words_v2.csv` and summed them myself. The batch forward sums in `tables/batch_fwd.md` are also my own sums. All other numbers are copied (rounded) from the tool CSVs.
7. **Read-only inspection for the observations under "Failures":** I read four stored `result.json` files with Grep: three Telugu outputs and one Telugu prompt. I changed nothing.
8. **Report inputs check:** the `ls` of the four report inputs ran in the same tool batch as the start of `report-final`, not strictly before it. It confirmed that all four files existed.
9. **No code changes, no dependencies added, no tests skipped.** I created no `exp` branch because there is no code to commit. An interim `COST.md`, written at the start of the launch, is replaced by the final one.

## Absent cells

- **L2R on bn, de, fr, ja, ru, sw, te, th, zh** (`nemo-b-mgsm11-l2r.yaml`, cell 1da3f330d51d, run id `nemo-b-mgsm11-l2r-nemotron-labs-diffusion-3b-ptau1.0-b32-s0`): not run. Reason: L2R condition not met (L2R_DECISION.md); the file says `l2r: skip`. Its T6 L2R-family rows for the nine languages are absent with it.
- **Other cells:** none absent. `bench.py rows --complete-only` excluded 0 cells: 3600 rows from 2 cells.
- **Word breaks in ja, th and zh** (T3): absent, no whitespace word boundaries. The scorer skipped their items, as designed.
- **Forwards per word in ja, th and zh** (T2): absent, no whitespace word boundaries (the tool's `note`).
- **Figures** A1-A3 and B1-B3: absent, humans' report (`scripts/nemotron_report.py`).
- **Predictions P1-P5 and the L2R condition:** absent, humans' analysis, preregistration.
- **T6 family "Qwen → Fast-dLLM v2 (different weights)":** empty. No `--ref-items` was passed: the experiment 1 items.csv files are not on this VM.
- **Prefill forwards per cell** (`nfe_prefill`): not tabulated by the report (humans' analysis). They remain in `results/nemo-b-mgsm11/items.csv`.
- **Paired difference-in-differences for P2:** no tool computes it (preregistration §11). Not computed.

## Failures

No execution failure.
- Both cell jobs ended with exit 0 and show 1800/1800 in `bench.py status`.
- All seven CPU jobs ended with exit 0: report, score, aggregate, rows, token cost, nemotron_report and table37.
- No cross-check discrepancy.
- There is no L2R cell in this checkpoint, so no L2R check was run.

Observations, flagged for the humans and not established:

1. **Telugu outputs are short.**
   - [Measured] In T2, the mean NFE in te is 53.9 (AR) and 37.6 (PARD), against 232-424 (AR) and 116-214 (PARD) in the other eight new languages.
   - [Measured] T3 scored only 1314 (AR) and 1182 (PARD) words over 200 te items. Of the te items, 6 (AR) and 3 (PARD) have no output words at all: T2 fwd/word has n = 194 and 197.
   - I read three te outputs, n = 3, and each stops early with `<|im_end|>`:
     - AR `mgsm-te-0000` (39 generated tokens) restates the start of the question and stops mid-sentence;
     - AR `mgsm-te-0002` is `**దశల` and then the stop token;
     - PARD `mgsm-te-0000` is `జోష్ ఒక` and then the stop token.
   - The stored question of `mgsm-te-0000` reads as a normal native-CoT prompt (question, then the te form of "step-by-step answer:").
   - I did not measure how many te outputs have this form, and I did not look for a cause. The te scores, word breaks and speed values in the tables are measured on these outputs as they are.
   - Classification: unknown. If a defect is found, it would be spec (prompt or task format) or model/harness (for example, the rendered prompt). I have no evidence for either.
2. **Swahili outputs often reach the cap.**
   - [Measured] In T4, 61.5% (AR) and 55.0% (PARD) of sw outputs are cut at 512 tokens.
   - [Measured] The repetition rate is 15.7 (AR) and 8.9 (PARD) duplicates per 100 words (T3, point estimates).
   - The smoke measured the same pattern on 50 sw items: AR 66% at the cap (`results/nemotron/smoke/report.md` §6).
   - This is reported as measured. It is not an execution failure.
3. **Carried over from checkpoint 1, not re-examined here:** the FLORES+ Spanish-condition preamble observation (checkpoint 1 RESULT.md, "Failures", item 1).

## Not reviewed by a human

Everything in this folder:
- all tables, the hand-read τ = 2.0 and duplicate rates, and the batch forward sums;
- the cost accounting and the projection choices;
- the observations in "Failures" and the choices in "Deviations and choices".

Two metrics remain unvalidated against human labels in every language:
- the MGSM primary score (final-answer extractor), including on the native-script outputs of bn, ja, ru, te, th and zh;
- the word-break metric.
