# Speed report (ft-es speed plan, phase 3)

Measured by the timing job (`scripts/ft_diagnostics.py timing --config`); read by `scripts/speed_report.py`. Descriptive only, no acceptance thresholds. Not reviewed by a human.

- Timing CSV: `b1.csv`; timing job git `3c021f7c9cb6aa4eb5685df3434779bf3ac69f1e` (dirty False); 4 configs, 2 pass(es), 50 items in 50 frozen batches (batch size 1).
- Speed reference: `M0 peft-fp32 all/keep`.
- Intervals: 95 % percentile bootstrap paired by item, 10000 resamples, seed 0; each pass read on its own. Batch forwards (`quality.csv`, `differences.csv`) resample the 50 frozen batches as clusters instead (one value per batch), same draws on both sides of a comparison.
- Tokens per forward here = content tokens / NFE per answer (empty = 0), checkpoint 1's all-item metric; its primary `tpf_content` needs per-step traces the timing job does not store.
- Accuracy uses the `final_answer` extractor, unvalidated against human labels.

## Speed

| config | s/sample p1 | ratio p1 | s/sample p2 | ratio p2 | s/sample mean | ratio mean |
|---|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 4.392 | 1.000 | 4.431 | 1.000 | 4.411 | 1.000 |
| M2 peft-fp32 all/keep | 6.539 | 1.489 | 6.496 | 1.466 | 6.517 | 1.477 |
| M2 merged-bf16 all/keep | 3.483 | 0.793 | 3.467 | 0.782 | 3.475 | 0.788 |
| M2 fused-bf16 all/keep | 4.601 | 1.048 | 4.588 | 1.035 | 4.595 | 1.042 |

## Quality and forwards, pass 1 (value [95 % CI])

| config | accuracy (final_answer, unvalidated) | tokens per forward (n_content / nfe_total) | NFE per answer (prefill incl.) | cap hits | empty outputs |
|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 0.780 [0.660, 0.880] | 2.191 [2.078, 2.305] | 110.26 [95.66, 125.48] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 all/keep | 0.840 [0.740, 0.940] | 2.955 [2.756, 3.167] | 90.62 [76.20, 106.40] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 merged-bf16 all/keep | 0.820 [0.720, 0.920] | 2.977 [2.772, 3.194] | 85.24 [72.72, 98.98] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 fused-bf16 all/keep | 0.800 [0.680, 0.900] | 2.948 [2.744, 3.164] | 87.80 [74.62, 102.36] | 0.040 [0.000, 0.100] | 0.000 [0.000, 0.000] |

## Quality and forwards, pass 2 (value [95 % CI])

| config | accuracy (final_answer, unvalidated) | tokens per forward (n_content / nfe_total) | NFE per answer (prefill incl.) | cap hits | empty outputs |
|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 0.780 [0.660, 0.880] | 2.191 [2.078, 2.305] | 110.26 [95.66, 125.48] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 all/keep | 0.840 [0.740, 0.940] | 2.955 [2.756, 3.167] | 90.62 [76.20, 106.40] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 merged-bf16 all/keep | 0.820 [0.720, 0.920] | 2.977 [2.772, 3.194] | 85.24 [72.72, 98.98] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 fused-bf16 all/keep | 0.800 [0.680, 0.900] | 2.948 [2.744, 3.164] | 87.80 [74.62, 102.36] | 0.040 [0.000, 0.100] | 0.000 [0.000, 0.000] |

## Comparisons (a against its fixed comparator b; paired by item)

| rule | a | b | pass | time a/b | accuracy a−b | tpf a−b | NFE a−b | identical outputs | first diff median (n differ) |
|---|---|---|---|---|---|---|---|---|---|
| model | M2 peft-fp32 all/keep | M0 peft-fp32 all/keep | 1 | 1.489 | 0.060 [-0.040, 0.160] | 0.763 [0.637, 0.898] | -19.64 [-30.00, -7.98] | 0/50 | 10.5 (50) |
| model | M2 peft-fp32 all/keep | M0 peft-fp32 all/keep | 2 | 1.466 | 0.060 [-0.040, 0.160] | 0.763 [0.637, 0.898] | -19.64 [-30.00, -7.98] | 0/50 | 10.5 (50) |
| model | M2 peft-fp32 all/keep | M0 peft-fp32 all/keep | mean | 1.477 | | | | | |
| variant | M2 merged-bf16 all/keep | M2 peft-fp32 all/keep | 1 | 0.533 | -0.020 [-0.060, 0.000] | 0.022 [-0.047, 0.097] | -5.38 [-11.78, -0.36] | 25/50 | 82.0 (25) |
| variant | M2 merged-bf16 all/keep | M2 peft-fp32 all/keep | 2 | 0.534 | -0.020 [-0.060, 0.000] | 0.022 [-0.047, 0.097] | -5.38 [-11.78, -0.36] | 25/50 | 82.0 (25) |
| variant | M2 merged-bf16 all/keep | M2 peft-fp32 all/keep | mean | 0.533 | | | | | |
| model | M2 merged-bf16 all/keep | M0 peft-fp32 all/keep | 1 | 0.793 | 0.040 [-0.060, 0.140] | 0.786 [0.649, 0.925] | -25.02 [-33.32, -16.90] | 0/50 | 11.0 (50) |
| model | M2 merged-bf16 all/keep | M0 peft-fp32 all/keep | 2 | 0.782 | 0.040 [-0.060, 0.140] | 0.786 [0.649, 0.925] | -25.02 [-33.32, -16.90] | 0/50 | 11.0 (50) |
| model | M2 merged-bf16 all/keep | M0 peft-fp32 all/keep | mean | 0.788 | | | | | |
| variant | M2 fused-bf16 all/keep | M2 peft-fp32 all/keep | 1 | 0.704 | -0.040 [-0.100, 0.000] | -0.007 [-0.064, 0.050] | -2.82 [-7.88, 0.70] | 35/50 | 72.0 (15) |
| variant | M2 fused-bf16 all/keep | M2 peft-fp32 all/keep | 2 | 0.706 | -0.040 [-0.100, 0.000] | -0.007 [-0.064, 0.050] | -2.82 [-7.88, 0.70] | 35/50 | 72.0 (15) |
| variant | M2 fused-bf16 all/keep | M2 peft-fp32 all/keep | mean | 0.705 | | | | | |
| model | M2 fused-bf16 all/keep | M0 peft-fp32 all/keep | 1 | 1.048 | 0.020 [-0.080, 0.120] | 0.757 [0.619, 0.898] | -22.46 [-33.20, -10.94] | 0/50 | 12.0 (50) |
| model | M2 fused-bf16 all/keep | M0 peft-fp32 all/keep | 2 | 1.035 | 0.020 [-0.080, 0.120] | 0.757 [0.619, 0.898] | -22.46 [-33.20, -10.94] | 0/50 | 12.0 (50) |
| model | M2 fused-bf16 all/keep | M0 peft-fp32 all/keep | mean | 1.042 | | | | | |

## Repeatability (pass p against pass 1, same config)

| config | pass | time ratio | identical outputs | first diff median (n differ) |
|---|---|---|---|---|
| M0 peft-fp32 all/keep | 2 | 1.009 | 50/50 | - (0) |
| M2 peft-fp32 all/keep | 2 | 0.993 | 50/50 | - (0) |
| M2 merged-bf16 all/keep | 2 | 0.995 | 50/50 | - (0) |
| M2 fused-bf16 all/keep | 2 | 0.997 | 50/50 | - (0) |

## Against the reference run `runs\ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0`

| config | pass | identical prompts | identical outputs | identical content | first diff median (n differ) |
|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 1 | 50/50 | 0/50 | 0/50 | 13.0 (50) |
| M0 peft-fp32 all/keep | 2 | 50/50 | 0/50 | 0/50 | 13.0 (50) |
| M2 peft-fp32 all/keep | 1 | 50/50 | 26/50 | 26/50 | 107.0 (24) |
| M2 peft-fp32 all/keep | 2 | 50/50 | 26/50 | 26/50 | 107.0 (24) |
| M2 merged-bf16 all/keep | 1 | 50/50 | 23/50 | 23/50 | 82.0 (27) |
| M2 merged-bf16 all/keep | 2 | 50/50 | 23/50 | 23/50 | 82.0 (27) |
| M2 fused-bf16 all/keep | 1 | 50/50 | 29/50 | 29/50 | 99.0 (21) |
| M2 fused-bf16 all/keep | 2 | 50/50 | 29/50 | 29/50 | 99.0 (21) |

Files: speed.csv, quality.csv, differences.csv, pairs.csv, repeatability.csv, first_diff_items.csv, items.csv, reference_run.csv, manifest.json.
