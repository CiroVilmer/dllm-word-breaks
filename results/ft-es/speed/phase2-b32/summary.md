# Speed report (ft-es speed plan, phase 3)

Measured by the timing job (`scripts/ft_diagnostics.py timing --config`); read by `scripts/speed_report.py`. Descriptive only, no acceptance thresholds. Not reviewed by a human.

- Timing CSV: `b32.csv`; timing job git `3c021f7c9cb6aa4eb5685df3434779bf3ac69f1e` (dirty False); 10 configs, 2 pass(es), 200 items in 7 frozen batches (batch size 32).
- Speed reference: `M0 peft-fp32 all/keep`.
- Intervals: 95 % percentile bootstrap paired by item, 10000 resamples, seed 0; each pass read on its own. Batch forwards (`quality.csv`, `differences.csv`) resample the 7 frozen batches as clusters instead (one value per batch), same draws on both sides of a comparison.
- Tokens per forward here = content tokens / NFE per answer (empty = 0), checkpoint 1's all-item metric; its primary `tpf_content` needs per-step traces the timing job does not store.
- Accuracy uses the `final_answer` extractor, unvalidated against human labels.

## Speed

| config | s/sample p1 | ratio p1 | s/sample p2 | ratio p2 | s/sample mean | ratio mean |
|---|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 2.239 | 1.000 | 2.241 | 1.000 | 2.240 | 1.000 |
| M0 peft-fp32 all/drop | 1.492 | 0.666 | 1.495 | 0.667 | 1.494 | 0.667 |
| M0 peft-fp32 active/keep | 1.090 | 0.487 | 1.093 | 0.487 | 1.091 | 0.487 |
| M2 peft-fp32 all/keep | 2.782 | 1.242 | 2.782 | 1.241 | 2.782 | 1.242 |
| M2 peft-fp32 all/drop | 1.933 | 0.863 | 1.932 | 0.862 | 1.933 | 0.863 |
| M2 peft-fp32 active/keep | 1.209 | 0.540 | 1.204 | 0.537 | 1.206 | 0.538 |
| M2 merged-bf16 all/keep | 1.930 | 0.862 | 1.931 | 0.861 | 1.930 | 0.862 |
| M2 merged-bf16 active/keep | 0.933 | 0.417 | 0.932 | 0.416 | 0.933 | 0.416 |
| M2 fused-bf16 all/keep | 2.151 | 0.961 | 2.151 | 0.960 | 2.151 | 0.960 |
| M2 fused-bf16 active/keep | 1.032 | 0.461 | 1.033 | 0.461 | 1.033 | 0.461 |

## Quality and forwards, pass 1 (value [95 % CI])

| config | accuracy (final_answer, unvalidated) | tokens per forward (n_content / nfe_total) | NFE per answer (prefill incl.) | cap hits | empty outputs |
|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 0.835 [0.780, 0.885] | 2.253 [2.198, 2.309] | 109.31 [102.63, 116.61] | 0.025 [0.005, 0.050] | 0.000 [0.000, 0.000] |
| M0 peft-fp32 all/drop | 0.835 [0.780, 0.885] | 2.255 [2.200, 2.311] | 109.20 [102.58, 116.40] | 0.025 [0.005, 0.050] | 0.000 [0.000, 0.000] |
| M0 peft-fp32 active/keep | 0.840 [0.785, 0.890] | 2.261 [2.206, 2.319] | 109.30 [102.67, 116.60] | 0.020 [0.005, 0.040] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 all/keep | 0.840 [0.790, 0.890] | 3.071 [2.975, 3.168] | 84.89 [78.78, 91.57] | 0.030 [0.010, 0.055] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 all/drop | 0.840 [0.790, 0.890] | 3.058 [2.961, 3.156] | 86.24 [79.58, 93.50] | 0.040 [0.015, 0.070] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 active/keep | 0.840 [0.785, 0.890] | 3.071 [2.973, 3.171] | 84.35 [78.17, 91.10] | 0.020 [0.005, 0.040] | 0.000 [0.000, 0.000] |
| M2 merged-bf16 all/keep | 0.855 [0.805, 0.900] | 3.066 [2.971, 3.164] | 84.44 [78.38, 91.07] | 0.035 [0.010, 0.065] | 0.000 [0.000, 0.000] |
| M2 merged-bf16 active/keep | 0.835 [0.780, 0.885] | 3.062 [2.964, 3.161] | 85.95 [79.47, 93.09] | 0.035 [0.010, 0.060] | 0.000 [0.000, 0.000] |
| M2 fused-bf16 all/keep | 0.825 [0.770, 0.875] | 3.062 [2.964, 3.161] | 85.69 [79.44, 92.31] | 0.020 [0.005, 0.040] | 0.000 [0.000, 0.000] |
| M2 fused-bf16 active/keep | 0.835 [0.780, 0.885] | 3.066 [2.969, 3.167] | 86.28 [79.78, 93.41] | 0.035 [0.015, 0.065] | 0.000 [0.000, 0.000] |

## Quality and forwards, pass 2 (value [95 % CI])

| config | accuracy (final_answer, unvalidated) | tokens per forward (n_content / nfe_total) | NFE per answer (prefill incl.) | cap hits | empty outputs |
|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 0.835 [0.780, 0.885] | 2.253 [2.198, 2.309] | 109.31 [102.63, 116.61] | 0.025 [0.005, 0.050] | 0.000 [0.000, 0.000] |
| M0 peft-fp32 all/drop | 0.835 [0.780, 0.885] | 2.255 [2.200, 2.311] | 109.20 [102.58, 116.40] | 0.025 [0.005, 0.050] | 0.000 [0.000, 0.000] |
| M0 peft-fp32 active/keep | 0.840 [0.785, 0.890] | 2.261 [2.206, 2.319] | 109.30 [102.67, 116.60] | 0.020 [0.005, 0.040] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 all/keep | 0.840 [0.790, 0.890] | 3.071 [2.975, 3.168] | 84.89 [78.78, 91.57] | 0.030 [0.010, 0.055] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 all/drop | 0.840 [0.790, 0.890] | 3.058 [2.961, 3.156] | 86.24 [79.58, 93.50] | 0.040 [0.015, 0.070] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 active/keep | 0.840 [0.785, 0.890] | 3.071 [2.973, 3.171] | 84.35 [78.17, 91.10] | 0.020 [0.005, 0.040] | 0.000 [0.000, 0.000] |
| M2 merged-bf16 all/keep | 0.855 [0.805, 0.900] | 3.066 [2.971, 3.164] | 84.44 [78.38, 91.07] | 0.035 [0.010, 0.065] | 0.000 [0.000, 0.000] |
| M2 merged-bf16 active/keep | 0.835 [0.780, 0.885] | 3.062 [2.964, 3.161] | 85.95 [79.47, 93.09] | 0.035 [0.010, 0.060] | 0.000 [0.000, 0.000] |
| M2 fused-bf16 all/keep | 0.825 [0.770, 0.875] | 3.062 [2.964, 3.161] | 85.69 [79.44, 92.31] | 0.020 [0.005, 0.040] | 0.000 [0.000, 0.000] |
| M2 fused-bf16 active/keep | 0.835 [0.780, 0.885] | 3.066 [2.969, 3.167] | 86.28 [79.78, 93.41] | 0.035 [0.015, 0.065] | 0.000 [0.000, 0.000] |

## Comparisons (a against its fixed comparator b; paired by item)

| rule | a | b | pass | time a/b | accuracy a−b | tpf a−b | NFE a−b | identical outputs | first diff median (n differ) |
|---|---|---|---|---|---|---|---|---|---|
| policy | M0 peft-fp32 all/drop | M0 peft-fp32 all/keep | 1 | 0.666 | 0.000 [-0.020, 0.020] | 0.002 [-0.002, 0.007] | -0.11 [-0.73, 0.48] | 175/200 | 249.0 (25) |
| policy | M0 peft-fp32 all/drop | M0 peft-fp32 all/keep | 2 | 0.667 | 0.000 [-0.020, 0.020] | 0.002 [-0.002, 0.007] | -0.11 [-0.73, 0.48] | 175/200 | 249.0 (25) |
| policy | M0 peft-fp32 all/drop | M0 peft-fp32 all/keep | mean | 0.667 | | | | | |
| policy | M0 peft-fp32 active/keep | M0 peft-fp32 all/keep | 1 | 0.487 | 0.005 [-0.015, 0.025] | 0.009 [-0.004, 0.025] | -0.01 [-1.22, 1.31] | 152/200 | 142.5 (48) |
| policy | M0 peft-fp32 active/keep | M0 peft-fp32 all/keep | 2 | 0.487 | 0.005 [-0.015, 0.025] | 0.009 [-0.004, 0.025] | -0.01 [-1.22, 1.31] | 152/200 | 142.5 (48) |
| policy | M0 peft-fp32 active/keep | M0 peft-fp32 all/keep | mean | 0.487 | | | | | |
| model | M2 peft-fp32 all/keep | M0 peft-fp32 all/keep | 1 | 1.242 | 0.005 [-0.040, 0.045] | 0.818 [0.750, 0.888] | -24.42 [-28.62, -20.19] | 0/200 | 13.0 (200) |
| model | M2 peft-fp32 all/keep | M0 peft-fp32 all/keep | 2 | 1.241 | 0.005 [-0.040, 0.045] | 0.818 [0.750, 0.888] | -24.42 [-28.62, -20.19] | 0/200 | 13.0 (200) |
| model | M2 peft-fp32 all/keep | M0 peft-fp32 all/keep | mean | 1.242 | | | | | |
| policy | M2 peft-fp32 all/drop | M2 peft-fp32 all/keep | 1 | 0.695 | 0.000 [-0.015, 0.015] | -0.013 [-0.022, -0.004] | 1.35 [0.19, 2.79] | 167/200 | 199.0 (33) |
| policy | M2 peft-fp32 all/drop | M2 peft-fp32 all/keep | 2 | 0.695 | 0.000 [-0.015, 0.015] | -0.013 [-0.022, -0.004] | 1.35 [0.19, 2.79] | 167/200 | 199.0 (33) |
| policy | M2 peft-fp32 all/drop | M2 peft-fp32 all/keep | mean | 0.695 | | | | | |
| model | M2 peft-fp32 all/drop | M0 peft-fp32 all/drop | 1 | 1.295 | 0.005 [-0.040, 0.050] | 0.803 [0.733, 0.873] | -22.96 [-27.57, -18.21] | 0/200 | 13.0 (200) |
| model | M2 peft-fp32 all/drop | M0 peft-fp32 all/drop | 2 | 1.292 | 0.005 [-0.040, 0.050] | 0.803 [0.733, 0.873] | -22.96 [-27.57, -18.21] | 0/200 | 13.0 (200) |
| model | M2 peft-fp32 all/drop | M0 peft-fp32 all/drop | mean | 1.294 | | | | | |
| policy | M2 peft-fp32 active/keep | M2 peft-fp32 all/keep | 1 | 0.434 | 0.000 [-0.020, 0.020] | -0.000 [-0.018, 0.019] | -0.54 [-2.05, 0.69] | 146/200 | 120.0 (54) |
| policy | M2 peft-fp32 active/keep | M2 peft-fp32 all/keep | 2 | 0.433 | 0.000 [-0.020, 0.020] | -0.000 [-0.018, 0.019] | -0.54 [-2.05, 0.69] | 146/200 | 120.0 (54) |
| policy | M2 peft-fp32 active/keep | M2 peft-fp32 all/keep | mean | 0.434 | | | | | |
| model | M2 peft-fp32 active/keep | M0 peft-fp32 active/keep | 1 | 1.109 | 0.000 [-0.045, 0.045] | 0.809 [0.738, 0.882] | -24.95 [-29.37, -20.52] | 0/200 | 13.0 (200) |
| model | M2 peft-fp32 active/keep | M0 peft-fp32 active/keep | 2 | 1.102 | 0.000 [-0.045, 0.045] | 0.809 [0.738, 0.882] | -24.95 [-29.37, -20.52] | 0/200 | 13.0 (200) |
| model | M2 peft-fp32 active/keep | M0 peft-fp32 active/keep | mean | 1.105 | | | | | |
| variant | M2 merged-bf16 all/keep | M2 peft-fp32 all/keep | 1 | 0.694 | 0.015 [-0.010, 0.040] | -0.005 [-0.039, 0.028] | -0.45 [-2.67, 1.64] | 123/200 | 55.0 (77) |
| variant | M2 merged-bf16 all/keep | M2 peft-fp32 all/keep | 2 | 0.694 | 0.015 [-0.010, 0.040] | -0.005 [-0.039, 0.028] | -0.45 [-2.67, 1.64] | 123/200 | 55.0 (77) |
| variant | M2 merged-bf16 all/keep | M2 peft-fp32 all/keep | mean | 0.694 | | | | | |
| model | M2 merged-bf16 all/keep | M0 peft-fp32 all/keep | 1 | 0.862 | 0.020 [-0.020, 0.060] | 0.813 [0.747, 0.881] | -24.87 [-28.83, -20.77] | 0/200 | 13.0 (200) |
| model | M2 merged-bf16 all/keep | M0 peft-fp32 all/keep | 2 | 0.861 | 0.020 [-0.020, 0.060] | 0.813 [0.747, 0.881] | -24.87 [-28.83, -20.77] | 0/200 | 13.0 (200) |
| model | M2 merged-bf16 all/keep | M0 peft-fp32 all/keep | mean | 0.862 | | | | | |
| variant | M2 merged-bf16 active/keep | M2 peft-fp32 active/keep | 1 | 0.772 | -0.005 [-0.035, 0.025] | -0.009 [-0.040, 0.021] | 1.60 [-0.47, 3.94] | 123/200 | 58.0 (77) |
| variant | M2 merged-bf16 active/keep | M2 peft-fp32 active/keep | 2 | 0.775 | -0.005 [-0.035, 0.025] | -0.009 [-0.040, 0.021] | 1.60 [-0.47, 3.94] | 123/200 | 58.0 (77) |
| variant | M2 merged-bf16 active/keep | M2 peft-fp32 active/keep | mean | 0.773 | | | | | |
| policy | M2 merged-bf16 active/keep | M2 merged-bf16 all/keep | 1 | 0.483 | -0.020 [-0.045, 0.000] | -0.004 [-0.024, 0.013] | 1.51 [-0.57, 4.05] | 155/200 | 119.0 (45) |
| policy | M2 merged-bf16 active/keep | M2 merged-bf16 all/keep | 2 | 0.483 | -0.020 [-0.045, 0.000] | -0.004 [-0.024, 0.013] | 1.51 [-0.57, 4.05] | 155/200 | 119.0 (45) |
| policy | M2 merged-bf16 active/keep | M2 merged-bf16 all/keep | mean | 0.483 | | | | | |
| model | M2 merged-bf16 active/keep | M0 peft-fp32 active/keep | 1 | 0.856 | -0.005 [-0.050, 0.040] | 0.801 [0.731, 0.870] | -23.35 [-27.98, -18.56] | 0/200 | 13.0 (200) |
| model | M2 merged-bf16 active/keep | M0 peft-fp32 active/keep | 2 | 0.854 | -0.005 [-0.050, 0.040] | 0.801 [0.731, 0.870] | -23.35 [-27.98, -18.56] | 0/200 | 13.0 (200) |
| model | M2 merged-bf16 active/keep | M0 peft-fp32 active/keep | mean | 0.855 | | | | | |
| variant | M2 fused-bf16 all/keep | M2 peft-fp32 all/keep | 1 | 0.773 | -0.015 [-0.040, 0.010] | -0.009 [-0.034, 0.014] | 0.80 [-1.41, 3.02] | 125/200 | 66.0 (75) |
| variant | M2 fused-bf16 all/keep | M2 peft-fp32 all/keep | 2 | 0.773 | -0.015 [-0.040, 0.010] | -0.009 [-0.034, 0.014] | 0.80 [-1.41, 3.02] | 125/200 | 66.0 (75) |
| variant | M2 fused-bf16 all/keep | M2 peft-fp32 all/keep | mean | 0.773 | | | | | |
| model | M2 fused-bf16 all/keep | M0 peft-fp32 all/keep | 1 | 0.961 | -0.010 [-0.055, 0.035] | 0.809 [0.740, 0.880] | -23.62 [-27.92, -19.26] | 0/200 | 13.0 (200) |
| model | M2 fused-bf16 all/keep | M0 peft-fp32 all/keep | 2 | 0.960 | -0.010 [-0.055, 0.035] | 0.809 [0.740, 0.880] | -23.62 [-27.92, -19.26] | 0/200 | 13.0 (200) |
| model | M2 fused-bf16 all/keep | M0 peft-fp32 all/keep | mean | 0.960 | | | | | |
| variant | M2 fused-bf16 active/keep | M2 peft-fp32 active/keep | 1 | 0.854 | -0.005 [-0.035, 0.025] | -0.005 [-0.032, 0.023] | 1.93 [-0.64, 4.88] | 125/200 | 65.0 (75) |
| variant | M2 fused-bf16 active/keep | M2 peft-fp32 active/keep | 2 | 0.858 | -0.005 [-0.035, 0.025] | -0.005 [-0.032, 0.023] | 1.93 [-0.64, 4.88] | 125/200 | 65.0 (75) |
| variant | M2 fused-bf16 active/keep | M2 peft-fp32 active/keep | mean | 0.856 | | | | | |
| policy | M2 fused-bf16 active/keep | M2 fused-bf16 all/keep | 1 | 0.480 | 0.010 [-0.015, 0.035] | 0.004 [-0.013, 0.021] | 0.59 [-0.81, 2.23] | 136/200 | 117.0 (64) |
| policy | M2 fused-bf16 active/keep | M2 fused-bf16 all/keep | 2 | 0.480 | 0.010 [-0.015, 0.035] | 0.004 [-0.013, 0.021] | 0.59 [-0.81, 2.23] | 136/200 | 117.0 (64) |
| policy | M2 fused-bf16 active/keep | M2 fused-bf16 all/keep | mean | 0.480 | | | | | |
| model | M2 fused-bf16 active/keep | M0 peft-fp32 active/keep | 1 | 0.947 | -0.005 [-0.045, 0.040] | 0.805 [0.733, 0.877] | -23.02 [-27.46, -18.32] | 0/200 | 13.0 (200) |
| model | M2 fused-bf16 active/keep | M0 peft-fp32 active/keep | 2 | 0.946 | -0.005 [-0.045, 0.040] | 0.805 [0.733, 0.877] | -23.02 [-27.46, -18.32] | 0/200 | 13.0 (200) |
| model | M2 fused-bf16 active/keep | M0 peft-fp32 active/keep | mean | 0.946 | | | | | |

## Repeatability (pass p against pass 1, same config)

| config | pass | time ratio | identical outputs | first diff median (n differ) |
|---|---|---|---|---|
| M0 peft-fp32 all/keep | 2 | 1.001 | 200/200 | - (0) |
| M0 peft-fp32 all/drop | 2 | 1.002 | 200/200 | - (0) |
| M0 peft-fp32 active/keep | 2 | 1.002 | 200/200 | - (0) |
| M2 peft-fp32 all/keep | 2 | 1.000 | 200/200 | - (0) |
| M2 peft-fp32 all/drop | 2 | 1.000 | 200/200 | - (0) |
| M2 peft-fp32 active/keep | 2 | 0.996 | 200/200 | - (0) |
| M2 merged-bf16 all/keep | 2 | 1.001 | 200/200 | - (0) |
| M2 merged-bf16 active/keep | 2 | 1.000 | 200/200 | - (0) |
| M2 fused-bf16 all/keep | 2 | 1.000 | 200/200 | - (0) |
| M2 fused-bf16 active/keep | 2 | 1.001 | 200/200 | - (0) |

## Against the reference run `runs\ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0`

| config | pass | identical prompts | identical outputs | identical content | first diff median (n differ) |
|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 1 | 200/200 | 0/200 | 0/200 | 13.0 (200) |
| M0 peft-fp32 all/keep | 2 | 200/200 | 0/200 | 0/200 | 13.0 (200) |
| M0 peft-fp32 all/drop | 1 | 200/200 | 0/200 | 0/200 | 13.0 (200) |
| M0 peft-fp32 all/drop | 2 | 200/200 | 0/200 | 0/200 | 13.0 (200) |
| M0 peft-fp32 active/keep | 1 | 200/200 | 0/200 | 0/200 | 13.0 (200) |
| M0 peft-fp32 active/keep | 2 | 200/200 | 0/200 | 0/200 | 13.0 (200) |
| M2 peft-fp32 all/keep | 1 | 200/200 | 200/200 | 200/200 | - (0) |
| M2 peft-fp32 all/keep | 2 | 200/200 | 200/200 | 200/200 | - (0) |
| M2 peft-fp32 all/drop | 1 | 200/200 | 167/200 | 167/200 | 199.0 (33) |
| M2 peft-fp32 all/drop | 2 | 200/200 | 167/200 | 167/200 | 199.0 (33) |
| M2 peft-fp32 active/keep | 1 | 200/200 | 146/200 | 146/200 | 120.0 (54) |
| M2 peft-fp32 active/keep | 2 | 200/200 | 146/200 | 146/200 | 120.0 (54) |
| M2 merged-bf16 all/keep | 1 | 200/200 | 123/200 | 123/200 | 55.0 (77) |
| M2 merged-bf16 all/keep | 2 | 200/200 | 123/200 | 123/200 | 55.0 (77) |
| M2 merged-bf16 active/keep | 1 | 200/200 | 127/200 | 127/200 | 57.0 (73) |
| M2 merged-bf16 active/keep | 2 | 200/200 | 127/200 | 127/200 | 57.0 (73) |
| M2 fused-bf16 all/keep | 1 | 200/200 | 125/200 | 125/200 | 66.0 (75) |
| M2 fused-bf16 all/keep | 2 | 200/200 | 125/200 | 125/200 | 66.0 (75) |
| M2 fused-bf16 active/keep | 1 | 200/200 | 121/200 | 121/200 | 79.0 (79) |
| M2 fused-bf16 active/keep | 2 | 200/200 | 121/200 | 121/200 | 79.0 (79) |

Files: speed.csv, quality.csv, differences.csv, pairs.csv, repeatability.csv, first_diff_items.csv, items.csv, reference_run.csv, manifest.json.
