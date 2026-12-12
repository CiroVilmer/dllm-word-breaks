# Speed report (ft-es speed plan, phase 3)

Measured by the timing job (`scripts/ft_diagnostics.py timing --config`); read by `scripts/speed_report.py`. Descriptive only, no acceptance thresholds. Not reviewed by a human.

- Timing CSV: `b1.csv`; timing job git `73dbe2d2993d19541d8b4e461738af3fe294534f` (dirty False); 5 configs, 2 pass(es), 50 items in 50 frozen batches (batch size 1).
- Speed reference: `M0 peft-fp32 all/keep`.
- Intervals: 95 % percentile bootstrap paired by item, 10000 resamples, seed 0; each pass read on its own. Batch forwards (`quality.csv`, `differences.csv`) resample the 50 frozen batches as clusters instead (one value per batch), same draws on both sides of a comparison.
- Tokens per forward here = content tokens / NFE per answer (empty = 0), checkpoint 1's all-item metric; its primary `tpf_content` needs per-step traces the timing job does not store.
- Accuracy uses the `final_answer` extractor, unvalidated against human labels.

## Speed

| config | s/sample p1 | ratio p1 | s/sample p2 | ratio p2 | s/sample mean | ratio mean |
|---|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 4.384 | 1.000 | 4.444 | 1.000 | 4.414 | 1.000 |
| M1 peft-fp32 all/keep | 6.531 | 1.490 | 6.453 | 1.452 | 6.492 | 1.471 |
| M1 merged-bf16 all/keep | 3.702 | 0.844 | 3.716 | 0.836 | 3.709 | 0.840 |
| M2 peft-fp32 all/keep | 6.681 | 1.524 | 6.657 | 1.498 | 6.669 | 1.511 |
| M2 merged-bf16 all/keep | 3.504 | 0.799 | 3.528 | 0.794 | 3.516 | 0.797 |

## Quality and forwards, pass 1 (value [95 % CI])

| config | accuracy (final_answer, unvalidated) | tokens per forward (n_content / nfe_total) | NFE per answer (prefill incl.) | cap hits | empty outputs |
|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 0.780 [0.660, 0.880] | 2.191 [2.078, 2.305] | 110.26 [95.66, 125.48] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M1 peft-fp32 all/keep | 0.820 [0.700, 0.920] | 2.668 [2.513, 2.833] | 88.00 [77.60, 98.76] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M1 merged-bf16 all/keep | 0.800 [0.680, 0.900] | 2.659 [2.512, 2.814] | 89.88 [79.16, 101.04] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 all/keep | 0.840 [0.740, 0.940] | 2.955 [2.756, 3.167] | 90.62 [76.20, 106.40] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 merged-bf16 all/keep | 0.820 [0.720, 0.920] | 2.977 [2.772, 3.194] | 85.24 [72.72, 98.98] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |

## Quality and forwards, pass 2 (value [95 % CI])

| config | accuracy (final_answer, unvalidated) | tokens per forward (n_content / nfe_total) | NFE per answer (prefill incl.) | cap hits | empty outputs |
|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 0.780 [0.660, 0.880] | 2.191 [2.078, 2.305] | 110.26 [95.66, 125.48] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M1 peft-fp32 all/keep | 0.820 [0.700, 0.920] | 2.668 [2.513, 2.833] | 88.00 [77.60, 98.76] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M1 merged-bf16 all/keep | 0.800 [0.680, 0.900] | 2.659 [2.512, 2.814] | 89.88 [79.16, 101.04] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 peft-fp32 all/keep | 0.840 [0.740, 0.940] | 2.955 [2.756, 3.167] | 90.62 [76.20, 106.40] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |
| M2 merged-bf16 all/keep | 0.820 [0.720, 0.920] | 2.977 [2.772, 3.194] | 85.24 [72.72, 98.98] | 0.020 [0.000, 0.060] | 0.000 [0.000, 0.000] |

## Comparisons (a against its fixed comparator b; paired by item)

| rule | a | b | pass | time a/b | accuracy a−b | tpf a−b | NFE a−b | identical outputs | first diff median (n differ) |
|---|---|---|---|---|---|---|---|---|---|
| model | M1 peft-fp32 all/keep | M0 peft-fp32 all/keep | 1 | 1.490 | 0.040 [-0.040, 0.120] | 0.477 [0.391, 0.567] | -22.26 [-32.40, -12.52] | 0/50 | 13.0 (50) |
| model | M1 peft-fp32 all/keep | M0 peft-fp32 all/keep | 2 | 1.452 | 0.040 [-0.040, 0.120] | 0.477 [0.391, 0.567] | -22.26 [-32.40, -12.52] | 0/50 | 13.0 (50) |
| model | M1 peft-fp32 all/keep | M0 peft-fp32 all/keep | mean | 1.471 | | | | | |
| variant | M1 merged-bf16 all/keep | M1 peft-fp32 all/keep | 1 | 0.567 | -0.020 [-0.060, 0.000] | -0.009 [-0.046, 0.022] | 1.88 [0.42, 3.82] | 35/50 | 76.0 (15) |
| variant | M1 merged-bf16 all/keep | M1 peft-fp32 all/keep | 2 | 0.576 | -0.020 [-0.060, 0.000] | -0.009 [-0.046, 0.022] | 1.88 [0.42, 3.82] | 35/50 | 76.0 (15) |
| variant | M1 merged-bf16 all/keep | M1 peft-fp32 all/keep | mean | 0.571 | | | | | |
| model | M1 merged-bf16 all/keep | M0 peft-fp32 all/keep | 1 | 0.844 | 0.020 [-0.060, 0.100] | 0.468 [0.384, 0.553] | -20.38 [-30.06, -10.82] | 0/50 | 11.5 (50) |
| model | M1 merged-bf16 all/keep | M0 peft-fp32 all/keep | 2 | 0.836 | 0.020 [-0.060, 0.100] | 0.468 [0.384, 0.553] | -20.38 [-30.06, -10.82] | 0/50 | 11.5 (50) |
| model | M1 merged-bf16 all/keep | M0 peft-fp32 all/keep | mean | 0.840 | | | | | |
| model | M2 peft-fp32 all/keep | M0 peft-fp32 all/keep | 1 | 1.524 | 0.060 [-0.040, 0.160] | 0.763 [0.637, 0.898] | -19.64 [-30.00, -7.98] | 0/50 | 10.5 (50) |
| model | M2 peft-fp32 all/keep | M0 peft-fp32 all/keep | 2 | 1.498 | 0.060 [-0.040, 0.160] | 0.763 [0.637, 0.898] | -19.64 [-30.00, -7.98] | 0/50 | 10.5 (50) |
| model | M2 peft-fp32 all/keep | M0 peft-fp32 all/keep | mean | 1.511 | | | | | |
| variant | M2 merged-bf16 all/keep | M2 peft-fp32 all/keep | 1 | 0.524 | -0.020 [-0.060, 0.000] | 0.022 [-0.047, 0.097] | -5.38 [-11.78, -0.36] | 25/50 | 82.0 (25) |
| variant | M2 merged-bf16 all/keep | M2 peft-fp32 all/keep | 2 | 0.530 | -0.020 [-0.060, 0.000] | 0.022 [-0.047, 0.097] | -5.38 [-11.78, -0.36] | 25/50 | 82.0 (25) |
| variant | M2 merged-bf16 all/keep | M2 peft-fp32 all/keep | mean | 0.527 | | | | | |
| model | M2 merged-bf16 all/keep | M0 peft-fp32 all/keep | 1 | 0.799 | 0.040 [-0.060, 0.140] | 0.786 [0.649, 0.925] | -25.02 [-33.32, -16.90] | 0/50 | 11.0 (50) |
| model | M2 merged-bf16 all/keep | M0 peft-fp32 all/keep | 2 | 0.794 | 0.040 [-0.060, 0.140] | 0.786 [0.649, 0.925] | -25.02 [-33.32, -16.90] | 0/50 | 11.0 (50) |
| model | M2 merged-bf16 all/keep | M0 peft-fp32 all/keep | mean | 0.797 | | | | | |

## Repeatability (pass p against pass 1, same config)

| config | pass | time ratio | identical outputs | first diff median (n differ) |
|---|---|---|---|---|
| M0 peft-fp32 all/keep | 2 | 1.014 | 50/50 | - (0) |
| M1 peft-fp32 all/keep | 2 | 0.988 | 50/50 | - (0) |
| M1 merged-bf16 all/keep | 2 | 1.004 | 50/50 | - (0) |
| M2 peft-fp32 all/keep | 2 | 0.996 | 50/50 | - (0) |
| M2 merged-bf16 all/keep | 2 | 1.007 | 50/50 | - (0) |

## Against the reference run `runs\ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b-ft-m2-ptau0.9-b32-s0`

| config | pass | identical prompts | identical outputs | identical content | first diff median (n differ) |
|---|---|---|---|---|---|
| M0 peft-fp32 all/keep | 1 | 50/50 | 0/50 | 0/50 | 13.0 (50) |
| M0 peft-fp32 all/keep | 2 | 50/50 | 0/50 | 0/50 | 13.0 (50) |
| M1 peft-fp32 all/keep | 1 | 50/50 | 1/50 | 1/50 | 18.0 (49) |
| M1 peft-fp32 all/keep | 2 | 50/50 | 1/50 | 1/50 | 18.0 (49) |
| M1 merged-bf16 all/keep | 1 | 50/50 | 1/50 | 1/50 | 17.0 (49) |
| M1 merged-bf16 all/keep | 2 | 50/50 | 1/50 | 1/50 | 17.0 (49) |
| M2 peft-fp32 all/keep | 1 | 50/50 | 26/50 | 26/50 | 107.0 (24) |
| M2 peft-fp32 all/keep | 2 | 50/50 | 26/50 | 26/50 | 107.0 (24) |
| M2 merged-bf16 all/keep | 1 | 50/50 | 23/50 | 23/50 | 82.0 (27) |
| M2 merged-bf16 all/keep | 2 | 50/50 | 23/50 | 23/50 | 82.0 (27) |

Files: speed.csv, quality.csv, differences.csv, pairs.csv, repeatability.csv, first_diff_items.csv, items.csv, reference_run.csv, manifest.json.
