ft-es checkpoint 1, MGSM-es, PARD τ 0.9, n = 200 per model: final-answer exact match (unvalidated extractor) M0 83.5 % [78.0, 88.5] / M1 84.0 % [79.0, 89.0] / M2 84.0 % [79.0, 89.0]; tokens per forward M0 2.269 [2.213, 2.325] / M1 2.738 [2.661, 2.815] / M2 3.078 [2.982, 3.175]; automatic Q2 verdict `more_tpf_quality_loss_not_ruled_out` (automatic, from the unvalidated `final_answer` extractor; the humans' audit may correct it).

Everything below was measured by this worker on the L4 VM in one launch (2026-12-05), and it is descriptive only. No human has reviewed it.

- HEAD SHA of this launch (`git log -1 --format=%H`): `b297fe8ebd48f29e3fc7b82d78d47b59ca082c74`, branch `cv/ftes-eval`.
- Report of record: `tables/report-20261205T183436Z/`. It comes from job `report-final` (exit 0), which ran `scripts/ft_report.py` on `results/ft-es-c1-mgsm-es/items.csv` (2200 rows) and `results/ft-es-c1-mgsm-en/items.csv` (600 rows), both rebuilt with `rows --complete-only` after the last cell job of their spec. The manifest has `incomplete_groups: []` and `exit_ok: true`.
- Intervals come from the tool: 95 % percentile bootstrap, paired over items, 10,000 resamples, seed 0, δ = 0.05.
- In the tables, scores are proportions in [0, 1], printed as the tool wrote them (rounded here).
- Validation status:
  - the `final_answer` extractor (`accuracy`, the primary score) is unvalidated against human labels;
  - the word-break metric (`broken_per_100`, broken_words@2) is unvalidated in Spanish and English;
  - flexible-extract (`accuracy_flexible`) is the secondary column, reported as is.

## Tables

### Q1: MGSM-es, side by side (`mgsm-es_side_by_side.csv`)

Value [95 % CI], n = 200 per model, 0 null rows in every cell.

| metric | M0 | M1 | M2 |
|---|---|---|---|
| accuracy (final_answer, unvalidated) | 0.835 [0.780, 0.885] | 0.840 [0.790, 0.890] | 0.840 [0.790, 0.890] |
| accuracy_flexible (secondary) | 0.270 [0.210, 0.330] | 0.275 [0.215, 0.340] | 0.310 [0.245, 0.375] |
| tokens per forward | 2.269 [2.213, 2.325] | 2.738 [2.661, 2.815] | 3.078 [2.982, 3.175] |
| forwards per word (pooled) | 1.287 [1.257, 1.319] | 1.053 [1.026, 1.081] | 0.959 [0.933, 0.987] |
| NFE per answer (prefill incl.) | 109.31 [102.63, 116.61] | 90.81 [84.60, 97.54] | 84.89 [78.79, 91.57] |
| broken words / 100 (unvalidated) | 0.220 [0.136, 0.324] | 0.164 [0.097, 0.239] | 0.229 [0.154, 0.311] |
| cap hits (512) | 0.025 [0.005, 0.050] | 0.040 [0.015, 0.070] | 0.030 [0.010, 0.055] |
| empty outputs | 0.000 | 0.000 | 0.000 |
| content tokens | 241.21 [227.86, 255.63] | 238.81 [224.55, 254.00] | 245.31 [231.44, 260.06] |
| output words | 84.19 [78.80, 90.20] | 85.28 [79.59, 91.43] | 87.47 [81.45, 93.84] |
| batch forwards | 307.64 [298.31, 317.17] | 273.80 [265.23, 282.45] | 280.80 [273.51, 288.18] |

### Q1: MGSM-es, paired differences (`mgsm-es_differences.csv`)

Difference [paired 95 % CI].
- n_paired = 200 in every row, with 0 null and 0 unpaired rows.
- For accuracy, "a only / b only" counts the discordant items: correct only in the first model of the comparison, and correct only in the second.

| metric | M1 − M0 | M2 − M0 | M2 − M1 |
|---|---|---|---|
| accuracy (unvalidated) | +0.005 [−0.040, +0.050]; 11 / 10 | +0.005 [−0.040, +0.045]; 10 / 9 | 0.000 [−0.055, +0.050]; 14 / 14 |
| accuracy_flexible | +0.005 [−0.065, +0.080]; 27 / 26 | +0.040 [−0.025, +0.105]; 27 / 19 | +0.035 [−0.030, +0.100]; 26 / 19 |
| tokens per forward | +0.470 [+0.421, +0.518] | +0.809 [+0.741, +0.879] | +0.340 [+0.282, +0.399] |
| forwards per word | −0.234 [−0.259, −0.208] | −0.327 [−0.354, −0.302] | −0.094 [−0.114, −0.075] |
| NFE per answer | −18.51 [−22.04, −15.09] | −24.42 [−28.63, −20.19] | −5.92 [−9.54, −2.12] |
| broken words / 100 (unvalidated) | −0.056 [−0.166, +0.041] | +0.009 [−0.093, +0.101] | +0.064 [−0.014, +0.144] |
| cap hits | +0.015 [−0.005, +0.040] | +0.005 [−0.020, +0.030] | −0.010 [−0.040, +0.015] |
| empty outputs | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| content tokens | −2.41 [−9.94, +4.91] | +4.10 [−4.05, +12.16] | +6.50 [−1.52, +14.73] |
| output words | +1.10 [−2.34, +4.43] | +3.29 [−0.47, +7.11] | +2.19 [−1.49, +6.05] |
| batch forwards | −33.84 [−38.03, −29.64] | −26.84 [−30.22, −23.33] | +7.00 [+3.34, +10.71] |

### Q2 (`q2.csv`, with `mgsm-es_empty_outputs.csv`)

The verdict is automatic and comes from the unvalidated `final_answer` extractor; the humans' audit may correct it. This file reads nothing more from it.

| field | value |
|---|---|
| comparison | M2 − M1 |
| δ | 0.05 |
| tokens per forward, M2 − M1 | +0.3397 [+0.2820, +0.3985], n_paired 200, null M1 0, null M2 0 |
| accuracy M1 / M2 | 0.840 / 0.840 |
| accuracy, M2 − M1 | 0.000 [−0.0550, +0.0500], n_paired 200, unpaired 0 / 0 |
| discordant items | M2 only correct 14, M1 only correct 14 |
| **verdict (automatic)** | `more_tpf_quality_loss_not_ruled_out` |
| all-item tokens per forward (empty = 0), M2 − M1 | +0.3376 [+0.2798, +0.3963], n_paired 200 |
| verdict on the all-item metric (automatic) | `more_tpf_quality_loss_not_ruled_out` |
| speed_reading_changes | false |

The tool reads the lower score bound as −0.0550 (the CSV holds −0.05499999999999994, and the verdict rounds to 9 decimals). That is below −δ = −0.05.

Empty outputs (`mgsm-es_empty_outputs.csv`):
- no model produced an empty output (n_empty = 0 of 200 for M0, M1 and M2);
- the all-item metric (content tokens / total NFE of the answer) per arm: M0 2.253 [2.198, 2.309], M1 2.734 [2.657, 2.811], M2 3.071 [2.975, 3.168];
- its paired differences: M1 − M0 +0.481 [+0.433, +0.530], M2 − M0 +0.818 [+0.750, +0.888], M2 − M1 +0.338 [+0.280, +0.396], all with n_paired 200.

### MGSM-es agreement (`mgsm-es_agreement.csv`)

| base | other | n_paired | same answer | same-answer rate | identical output ids | identical content ids |
|---|---|---|---|---|---|---|
| M0 | M1 | 200 | 167 | 0.835 | 4 (0.020) | 4 (0.020) |
| M0 | M2 | 200 | 169 | 0.845 | 0 (0.000) | 0 (0.000) |
| M1 | M2 | 200 | 161 | 0.805 | 4 (0.020) | 4 (0.020) |

### Q3: MGSM-en, side by side (`mgsm-en_side_by_side.csv`)

Value [95 % CI], n = 200 per model, 0 null rows.

| metric | M0 | M1 | M2 |
|---|---|---|---|
| accuracy (final_answer, unvalidated) | 0.895 [0.850, 0.935] | 0.890 [0.845, 0.930] | 0.875 [0.830, 0.920] |
| accuracy_flexible (secondary) | 0.070 [0.035, 0.105] | 0.065 [0.035, 0.100] | 0.060 [0.030, 0.095] |
| tokens per forward | 2.404 [2.343, 2.466] | 2.828 [2.744, 2.910] | 3.129 [3.029, 3.228] |
| forwards per word (pooled) | 1.013 [0.990, 1.036] | 0.919 [0.892, 0.946] | 0.823 [0.799, 0.848] |
| NFE per answer | 126.63 [119.50, 134.01] | 104.26 [97.87, 111.21] | 99.10 [92.71, 105.80] |
| broken words / 100 (unvalidated) | 0.024 [0.004, 0.050] | 0.027 [0.009, 0.050] | 0.059 [0.031, 0.091] |
| cap hits (512) | 0.030 [0.010, 0.055] | 0.030 [0.010, 0.055] | 0.025 [0.005, 0.050] |
| empty outputs | 0.000 | 0.000 | 0.000 |
| content tokens | 290.82 [277.71, 304.51] | 277.07 [264.10, 290.29] | 287.76 [274.41, 301.65] |
| output words | 124.03 [117.58, 130.71] | 112.41 [106.45, 118.78] | 119.17 [112.97, 125.54] |
| batch forwards | 335.88 [325.83, 345.65] | 311.00 [302.52, 319.16] | 305.00 [296.66, 313.01] |

### Q3: MGSM-en, paired differences (`mgsm-en_differences.csv`)

Same layout as the MGSM-es differences: n_paired = 200 in every row, 0 null and 0 unpaired rows, and accuracy shows "a only / b only".

| metric | M1 − M0 | M2 − M0 | M2 − M1 |
|---|---|---|---|
| accuracy (unvalidated) | −0.005 [−0.045, +0.035]; 8 / 9 | −0.020 [−0.060, +0.020]; 7 / 11 | −0.015 [−0.060, +0.030]; 9 / 12 |
| accuracy_flexible | −0.005 [−0.050, +0.040]; 11 / 12 | −0.010 [−0.050, +0.030]; 8 / 10 | −0.005 [−0.050, +0.040]; 9 / 10 |
| tokens per forward | +0.423 [+0.373, +0.476] | +0.725 [+0.658, +0.794] | +0.301 [+0.245, +0.359] |
| forwards per word | −0.094 [−0.111, −0.077] | −0.190 [−0.208, −0.172] | −0.095 [−0.113, −0.079] |
| NFE per answer | −22.37 [−26.38, −18.49] | −27.53 [−31.47, −23.60] | −5.17 [−8.91, −1.38] |
| broken words / 100 (unvalidated) | +0.003 [−0.018, +0.023] | +0.035 [+0.009, +0.063] | +0.032 [+0.006, +0.061] |
| cap hits | 0.000 [−0.020, +0.020] | −0.005 [−0.030, +0.020] | −0.005 [−0.030, +0.020] |
| empty outputs | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| content tokens | −13.75 [−21.13, −6.66] | −3.06 [−10.67, +4.45] | +10.70 [+2.85, +18.71] |
| output words | −11.62 [−15.61, −7.71] | −4.87 [−8.77, −1.03] | +6.76 [+2.78, +10.79] |
| batch forwards | −24.88 [−29.10, −20.78] | −30.88 [−36.09, −25.88] | −6.00 [−11.02, −1.17] |

### Q3 (`mgsm-en_q3.csv`)

The verdicts are automatic and come from the unvalidated `final_answer` extractor; the humans' audit may correct them.

| comparison | accuracy base / arm | difference [95 % CI] | lower bound | δ | verdict (automatic) | detection limit | n_paired | improved | worsened | same-answer rate | identical output ids rate | identical content ids rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 − M0 | 0.895 / 0.890 | −0.005 [−0.045, +0.035] | −0.045 | 0.05 | `no_detectable_forgetting` | 0.040 | 200 | 8 | 9 | 0.885 | 0.000 | 0.000 |
| M2 − M0 | 0.895 / 0.875 | −0.020 [−0.060, +0.020] | −0.060 | 0.05 | `forgetting_not_ruled_out` | 0.040 | 200 | 7 | 11 | 0.895 | 0.000 | 0.000 |

### MGSM-en agreement (`mgsm-en_agreement.csv`) and empty outputs (`mgsm-en_empty_outputs.csv`)

| base | other | n_paired | same answer | same-answer rate | identical output ids | identical content ids |
|---|---|---|---|---|---|---|
| M0 | M1 | 200 | 177 | 0.885 | 0 (0.000) | 0 (0.000) |
| M0 | M2 | 200 | 179 | 0.895 | 0 (0.000) | 0 (0.000) |
| M1 | M2 | 200 | 173 | 0.865 | 3 (0.015) | 3 (0.015) |

Empty outputs, MGSM-en:
- no model produced an empty output (0 of 200 for M0, M1 and M2);
- the all-item metric per arm: M0 2.389 [2.328, 2.449], M1 2.824 [2.740, 2.907], M2 3.123 [3.024, 3.222];
- its paired differences: M1 − M0 +0.436 [+0.385, +0.488], M2 − M0 +0.735 [+0.668, +0.804], M2 − M1 +0.299 [+0.244, +0.357].

### Q4: E7 (`mgsm-es_e7.csv`)

The steps run to a horizon of 676. Tokens seen come from `artifacts/ft-es/<arm>/log.jsonl`, as the tool reads them. Each row's differences are paired against M0, n_paired = 200. For accuracy, "a / b only" counts the items correct only in the checkpoint and the items correct only in M0.

| arm | % | step | training tokens seen | tokens per forward | tpf − M0 [95 % CI] | accuracy (unvalidated) | accuracy − M0 [95 % CI]; a / b only |
|---|---|---|---|---|---|---|---|
| M1 | 25 | 169 | 1,535,228 | 2.591 | +0.322 [+0.277, +0.366] | 0.880 | +0.045 [+0.005, +0.090]; 14 / 5 |
| M1 | 50 | 338 | 3,062,320 | 2.675 | +0.406 [+0.359, +0.455] | 0.835 | 0.000 [−0.045, +0.045]; 10 / 10 |
| M1 | 75 | 507 | 4,594,986 | 2.716 | +0.447 [+0.399, +0.495] | 0.825 | −0.010 [−0.060, +0.040]; 11 / 13 |
| M1 | 100 | 676 | 6,135,703 | 2.738 | +0.470 [+0.421, +0.518] | 0.840 | +0.005 [−0.040, +0.050]; 11 / 10 |
| M2 | 25 | 169 | 1,535,228 | 2.946 | +0.678 [+0.623, +0.734] | 0.840 | +0.005 [−0.040, +0.050]; 11 / 10 |
| M2 | 50 | 338 | 3,062,320 | 3.065 | +0.796 [+0.729, +0.866] | 0.835 | 0.000 [−0.045, +0.045]; 10 / 10 |
| M2 | 75 | 507 | 4,594,986 | 3.133 | +0.864 [+0.792, +0.937] | 0.845 | +0.010 [−0.030, +0.050]; 9 / 7 |
| M2 | 100 | 676 | 6,135,703 | 3.078 | +0.809 [+0.741, +0.879] | 0.840 | +0.005 [−0.040, +0.045]; 10 / 9 |

M0 for reference: tokens per forward 2.269, accuracy 0.835. The tool writes the same tokens-seen value for M1 and M2 at each checkpoint. I did not check the logs by hand.

### D2: scale diagnostic (`mgsm-es_d2.csv`)

Paired differences against M2, n_paired = 200.

| cell | accuracy (unvalidated) [95 % CI] | accuracy − M2 [95 % CI] | tokens per forward [95 % CI] | tpf − M2 [95 % CI] |
|---|---|---|---|---|
| M1 @ conf_scale 1.15 | 0.825 [0.770, 0.875] | −0.015 [−0.065, +0.035] | 2.990 [2.904, 3.074] | −0.088 [−0.146, −0.031] |
| M1 @ conf_scale 1.3 | 0.830 [0.775, 0.880] | −0.010 [−0.060, +0.040] | 3.161 [3.069, 3.251] | +0.083 [+0.024, +0.142] |
| M1 (conf_scale 1) | 0.840 [0.790, 0.890] | - | 2.738 [2.661, 2.815] | - |
| M2 | 0.840 [0.790, 0.890] | - | 3.078 [2.982, 3.175] | - |

### D1: commit diagnostics (`tables/d1/commits-summary.csv`; per commit: `tables/d1/commits.csv`)

The diagnostic ran on the PARD traces of the three MGSM-es τ 0.9 cells (200 samples each), plus one causal AR pass of the base model per output (`--ar-teacher`, bf16). Column names are the tool's:
- `frac_disagree`: the fraction of commits that disagree with the AR mode on the same prefix;
- `mean_ar_prefix`: the mean length of the commit prefix that matches the AR mode;
- f = 1: the first frontier of a block; "later": every other frontier.

| model | commits | mean commit length | forced-leftmost rate | mean frontier confidence | frac_disagree | mean_ar_prefix | f = 1: n / frac_disagree / mean_ar_prefix | later: n / frac_disagree / mean_ar_prefix | frontier frequency at f = 1 |
|---|---|---|---|---|---|---|---|---|---|
| M0 | 20240 | 2.313 | 0.405 | 0.854 | 0.0895 | 2.218 | 1612 / 0.0540 / 4.450 | 18628 / 0.0926 / 2.024 | 0.0796 |
| M1 | 16564 | 2.799 | 0.350 | 0.876 | 0.1101 | 2.675 | 1586 / 0.0744 / 5.293 | 14978 / 0.1138 / 2.398 | 0.0957 |
| M2 | 15348 | 3.103 | 0.403 | 0.857 | 0.1104 | 2.951 | 1619 / 0.0667 / 6.085 | 13729 / 0.1156 / 2.582 | 0.1055 |

The per-frontier frequency and confidence (frontiers 1 to 31) are in the `frontier_freq` and `frontier_conf` columns of the summary CSV. They are not copied here. Manifest: `tables/d1/commits-manifest.json` (git `b297fe8e…`, dirty false).

### D2b: argmax comparison (`tables/d2b/argmax-summary.csv`; per canvas: `tables/d2b/argmax.csv`)

The tool compared M1 (a) and M2 (b) on the same seeded PARD-state canvases of `datasets/ft-es/val-v1.jsonl`, with `--n-blocks all --seed 0`. The tool accepted the validation file: its sha256 `e44d7590d3e3ee6bf9023fb8dceb0db8a96e1730a246eccb077ac6187596721b` matched both adapters' `val_sha256`.

| source | canvases | masked slots | argmax differs | fraction |
|---|---|---|---|---|
| all | 2689 | 41699 | 9378 | 0.2249 |
| bactrian-x | 980 | 15120 | 3791 | 0.2507 |
| gsm8k-es | 1709 | 26579 | 5587 | 0.2102 |

### Timing (`tables/timing/timing.csv`)

The timed population is the 200 MGSM-es items in the same 7 frozen batches for every model (6 × 32 + 1 × 8).
- Each model was loaded outside the timer and ran one untimed warm-up batch.
- Each batch was timed once, with no repeats, so no interval exists.
- Seconds per sample is the sum of the 7 batch times in `timing.csv` divided by 200. I summed them by hand; the tool does not write these totals.
- No other job ran during the timing job.

| model | total s (7 batches) | s per sample | ratio to M0 |
|---|---|---|---|
| M0 | 443.93 | 2.220 | 1.000 |
| M1 | 533.71 | 2.669 | 1.202 |
| M2 | 546.87 | 2.734 | 1.232 |

Per batch (s), M0 / M1 / M2:
- b0 99.5 / 109.4 / 117.1;
- b1 77.2 / 97.5 / 87.6;
- b2 89.4 / 111.3 / 108.4;
- b3 54.7 / 52.5 / 69.3;
- b4 50.9 / 76.2 / 77.2;
- b5 58.8 / 71.2 / 74.0;
- b6 (8 rows) 13.4 / 15.7 / 13.2.

M2 took longer than M1 on 4 of the 7 batches. These are wall-clock seconds of padded batches on one L4, one measurement each. They do not follow from tokens per forward: a padded batch ends when its longest row ends, and the unmerged LoRA adds cost to each forward.

### M0 reproducibility check

This check is approximate: the Nemotron experiment's checkpoint 1 batched es and en together, so its batches had other neighbours and other padding. The Nemotron values come from `results/nemotron/checkpoint-1/RESULT.md`, T1 and T2, cell PARD τ 0.9; no human has reviewed them.

| quantity | M0 here, es | Nemotron ckpt-1, es | M0 here, en | Nemotron ckpt-1, en |
|---|---|---|---|---|
| final-answer exact match | 0.835 [0.780, 0.885] | 0.855 [0.805, 0.900] | 0.895 [0.850, 0.935] | 0.895 [0.850, 0.935] |
| tokens per forward | 2.269 [2.213, 2.325] | 2.290 [2.233, 2.346] | 2.404 [2.343, 2.466] | 2.427 [2.366, 2.489] |
| NFE per answer (prefill incl.) | 109.31 [102.63, 116.61] | 107.8 [101.3, 115.1] | 126.63 [119.50, 134.01] | 124.9 [117.8, 132.2] |
| forwards per word | 1.287 (pooled) | 1.32 (per-item mean) | 1.013 (pooled) | 1.01 (per-item mean) |

The forwards-per-word rows aggregate differently: `analysis/ft_es.py` pools `nfe_gen` / `out_words`, while the Nemotron T2 took a per-item mean. They are listed for orientation only. No paired comparison between the two runs was computed.

### Run directories (all under `runs/`, left in place)

| spec | cell_id | run_id (= `runs/<run_id>`) |
|---|---|---|
| ft-es-c1-mgsm-es | 335791aa0556 | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-es | 6b6a1168690b | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-es | e7ceab68a4b8 | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-es | a2b086436396 | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-p25-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-es | c196d8b3ccb9 | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-p50-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-es | 6376124d36df | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-p75-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-es | dd8185f9aedc | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-p25-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-es | 3b9310216e4c | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-p50-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-es | c99266854004 | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-p75-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-es | dd676ce46daa | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-cs1.15-s0 |
| ft-es-c1-mgsm-es | cc000e0c17ab | ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-cs1.3-s0 |
| ft-es-c1-mgsm-en | ad6f450329c5 | ft-es-c1-mgsm-en-nemotron-labs-diffusion-3b-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-en | a23edea6f13b | ft-es-c1-mgsm-en-nemotron-labs-diffusion-3b-ft-m1-ptau0.9-b32-s0 |
| ft-es-c1-mgsm-en | a29bb2882d2b | ft-es-c1-mgsm-en-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0 |

The bench also wrote these outputs, left in place:
- `results/ft-es-c1-mgsm-es/`: `report.json`, `summary.csv`, `paired.csv`, `summary_broken_words_v2.csv`, `items.csv`, `metrics/`;
- `results/ft-es-c1-mgsm-en/`: the same files.

## Plots

None: the figures and the Spanish PDF report belong to the humans' report (S5).

## Gate

Accepted. Job `c1-gate` ran the command exactly as the prompt gives it, with ` -rA` appended:
`FT_REQUIRE_KEYS=1 FT_ADAPTER_KEYS=nemotron-labs-diffusion-3b-ft-m1,nemotron-labs-diffusion-3b-ft-m2 FT_RECORD=results/ft-es/checkpoint-1/adapter_acceptance.json uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py -rA`

| condition | required | observed | pass |
|---|---|---|---|
| job exit | 0 | 0 (RUNLOG: `END c1-gate exit=0 elapsed=2374s`) | yes |
| pytest summary | 5 passed, none failed, skipped or errored | `5 passed in 2370.98s (0:39:30)`; PASSED x1, x2, x4, reload, changes | yes |
| `status` | complete | complete | yes |
| `all_passed` | true | true | yes |
| `mode` | trained | trained | yes |
| `require_keys` | true | true | yes |
| `adapter_keys` | [ft-m1, ft-m2], in that order | ["nemotron-labs-diffusion-3b-ft-m1", "nemotron-labs-diffusion-3b-ft-m2"] | yes |
| `started_at` ≥ job start | job start 2026-12-05T14:46:33Z | 2026-12-05T14:46:37 (truncated) | yes |
| `finished_at` ≤ job end | job end 2026-12-05T15:26:07Z | 2026-12-05T15:26:05 (truncated) | yes |
| `provenance.git.sha` | b297fe8ebd48f29e3fc7b82d78d47b59ca082c74 | b297fe8ebd48f29e3fc7b82d78d47b59ca082c74 | yes |
| `provenance.git.dirty` | recorded | false | - |

Record fields, from `results/ft-es/checkpoint-1/adapter_acceptance.json`:
- for both keys, the loaded fingerprint equals the registry's (m1 `fca0f00a…78c8`, m2 `c3ec7263…bb85`), at step 676 with 182 LoRA layers;
- model `nvidia/Nemotron-Labs-Diffusion-3B` @ `0d51902da1f8869f83413ce642fab402fa5641e0`;
- NVIDIA L4, driver 580.178.04;
- torch 2.9.1+cu128, transformers 4.57.6, peft 0.22.0, python 3.11.18.

Test outcomes in the log, the same for both keys:
- **X1:** the AR mode with the adapter loaded is identical to M0 (b1 16/16, b32 32/32), with 0 LoRA calls in AR.
- **X2:** PARD with the adapter forced off is identical to M0 (b1 16/16, b32 32/32).
- **X4:** leak_delta 0.0 and other-row changes 0.0; pass.
- **Reload on a fresh base:** tensors equal, logits delta 0.0, PARD 4/4 identical.
- **Enabled adapter:** it changes PARD (0/16 and 0/32 outputs identical to M0), and 0 causal forwards used the LoRA.

Peak allocated memory: M0 9.95 GiB; each adapter 10.15 GiB in bf16 and 14.92 GiB in fp32.

## Deviations and choices

1. **Preflight.**
   - `bench.py plan --check-prompts` printed "no problems" on both specs.
   - Every cell shows `batch=32`.
   - Neither YAML has a `batching:` key (it appears only in comments), so `padded` applies.
   - The cell_id and run_id of each cell are in the run-directory table above, in the printed order.
   - All required files of "Data" were present (`ls`).
2. **Batch of every cell.** All 14 cells used padded canonical batches, B = 32, finished rows `keep`. The job logs show 6 batches of 32 plus 1 of 8 for each cell: 200 samples, one model load.
3. **Git SHA of every cell.** All 14 cells, and the D1, D2b, timing and ft_report manifests, carry `b297fe8ebd48f29e3fc7b82d78d47b59ca082c74` with dirty false. No provenance refusal and no resume happened.
   - `launch-env.txt` says `dirty: true`. At launch, `git status --short` listed only the untracked paths `.cache`, `datasets/gated` and `results/ft-es/checkpoint-1/`.
   - I expect the harness's `git_info` to ignore untracked files [hypothesis, not checked in the code].
4. **CPU reporting during GPU jobs.** The MGSM-es CPU jobs of step 4 (`report`, `score --metric broken_words@2 --taus 1.5,2.0`, `aggregate --metric broken_words@2`, `rows --complete-only`) ran one at a time, without `--gpu`, while the GPU cell `en-m0` decoded. The MGSM-en CPU jobs also ran one at a time, without `--gpu`, after the last MGSM-en cell:
   - `en-report` and the first 40 s of `en-bw-score` overlapped `d1-commits`;
   - `en-bw-agg` and `en-rows` ran after D1 ended, before `d2b-argmax` started.

   The interim `ft_report` ran during `en-m1`.
   - Reason: get results on disk early, against the hard stop, at no extra wall clock.
   - Consequence: the elapsed times of `en-m0` (555 s), `en-m1` (676 s) and `d1-commits` (64 s) may include CPU contention [hypothesis, not measured]. These values are used only for cost; no reported metric depends on them.
   - The `timing` job ran with no other job at the same time.
5. **Interim report.** I ran `ft_report.py` once on the MGSM-es items only (`tables/report-20261205T173156Z/`, job `report-es-interim`, exit 0), to write the core tables early.
   - It is not the report of record.
   - Its 7 files are byte-identical to the same files of the final report (`git diff --no-index --stat`, empty output for each).
6. **Order of the diagnostics.** I ran them in the prompt's order: D1, D2b, timing. D1 got the three run directories in the order M0, M1, M2.
7. **Projections.** COST.md lists the projection for each GPU job and the seconds per sample it used. The two MGSM-en adapter cells were projected with extrapolated values (the MGSM-es M1 value scaled by en-m0 / es-m0, then en-m1's own value).
8. **No code changes.** I made no code change, added no dependency and skipped no test, so I created no `exp` branch and made no commit.
9. **bench report pairing.** `bench.py report` printed `not paired: <cell>: no_reference` for every cell of both specs. These specs have no reference cell for the bench's own `paired.csv`; the M0/M1/M2 pairing comes from `ft_report.py`. It is recorded here as printed, not as a failure.
10. **Timing totals.** The per-model totals and seconds per sample in the Timing table are my sums of `timing.csv` rows, not tool outputs.

## Absent cells

None. All 14 cells are complete, and `bench.py status` shows 200/200 for each:
- 11 in `ft-es-c1-mgsm-es` (2200/2200 samples);
- 3 in `ft-es-c1-mgsm-en` (600/600 samples).

`rows --complete-only` excluded 0 cells in both specs: 2200 and 600 rows.

## Absent diagnostics

None. D1 (`d1-commits`), D2b (`d2b-argmax`) and timing (`timing`) all ended with exit 0.

Absent tables:
- None of checkpoint 1's tables is missing.
- The figures are absent: humans' report (S5).

## Failures

None. Every job ended with exit 0, and no job was LOST or resumed.

Observation, not classified as a failure: each model load prints the transformers warning ``Unrecognized keys in `rope_scaling` for 'rope_type'='yarn': {'llama_4_scaling_beta', 'rope_theta'}``. The gate run printed it too. I did not investigate it.

## Not reviewed by a human

Everything in this folder:
- every table and value above;
- the gate check;
- the M0 reproducibility comparison;
- the timing sums;
- the cost accounting;
- the choices under "Deviations and choices".

Two metrics are unvalidated against human labels: the MGSM primary score (`final_answer` extractor) and the word-break metric. So are the automatic Q2 and Q3 verdicts.
