# Output length per cell and language

| Benchmark | Cell | Experiment | Lang | n | Generated tokens | Content tokens | Output words | Share truncated |
|---|---|---|---|---|---|---|---|---|
| flores | k = 1 | cp1-main-flores | es | 962 | 48.1 | 47.2 | 24.3 | 0.058 |
| flores | k = 1 | cp1-main-flores | en | 962 | 37.0 | 36.0 | 25.9 | 0.019 |
| flores | L2R (threshold-prefix tau 1.0) | cp4-dllm-flores | es | 962 | 54.5 | 53.6 | 23.6 | 0.086 |
| flores | L2R (threshold-prefix tau 1.0) | cp4-dllm-flores | en | 962 | 37.6 | 36.6 | 25.7 | 0.018 |
| flores | PARD tau 0.9 | cp4-dllm-flores | es | 962 | 54.4 | 53.5 | 23.6 | 0.085 |
| flores | PARD tau 0.9 | cp4-dllm-flores | en | 962 | 37.7 | 36.7 | 25.7 | 0.018 |
| flores | Qwen2.5-7B-Instruct AR | cp3-ar-flores | es | 962 | 44.7 | 43.8 | 23.6 | 0.020 |
| flores | Qwen2.5-7B-Instruct AR | cp3-ar-flores | en | 962 | 32.7 | 31.7 | 23.0 | 0.005 |
| flores | threshold tau 0.9 | cp1-main-flores | es | 962 | 48.4 | 47.5 | 24.4 | 0.061 |
| flores | threshold tau 0.9 | cp1-main-flores | en | 962 | 36.7 | 35.7 | 25.9 | 0.017 |
| ifeval | k = 1 | cp1-main-ifeval | es | 491 | 490.2 | 489.4 | 276.4 | 0.171 |
| ifeval | k = 1 | cp1-main-ifeval | en | 491 | 389.1 | 388.2 | 270.8 | 0.106 |
| ifeval | L2R (threshold-prefix tau 1.0) | cp4-dllm-ifeval | es | 491 | 448.3 | 447.5 | 259.3 | 0.106 |
| ifeval | L2R (threshold-prefix tau 1.0) | cp4-dllm-ifeval | en | 491 | 383.9 | 383.0 | 262.3 | 0.094 |
| ifeval | PARD tau 0.9 | cp3-dllm-ifeval | es | 491 | 448.8 | 447.9 | 257.5 | 0.106 |
| ifeval | PARD tau 0.9 | cp3-dllm-ifeval | en | 491 | 379.3 | 378.4 | 258.7 | 0.086 |
| ifeval | Qwen2.5-7B-Instruct AR | cp3-ar-ifeval | es | 491 | 321.2 | 320.2 | 172.3 | 0.029 |
| ifeval | Qwen2.5-7B-Instruct AR | cp3-ar-ifeval | en | 491 | 291.8 | 290.9 | 199.4 | 0.024 |
| ifeval | threshold tau 0.9 | cp1-main-ifeval | es | 491 | 494.8 | 494.0 | 277.8 | 0.169 |
| ifeval | threshold tau 0.9 | cp1-main-ifeval | en | 491 | 398.1 | 397.3 | 278.3 | 0.116 |
| mgsm | k = 1 | cp1-main-mgsm | es | 200 | 259.3 | 258.4 | 118.2 | 0.070 |
| mgsm | k = 1 | cp1-main-mgsm | en | 200 | 256.5 | 255.6 | 129.3 | 0.030 |
| mgsm | L2R (threshold-prefix tau 1.0) | cp4-dllm-mgsm | es | 200 | 255.0 | 254.0 | 111.7 | 0.050 |
| mgsm | L2R (threshold-prefix tau 1.0) | cp4-dllm-mgsm | en | 200 | 247.1 | 246.1 | 124.4 | 0.035 |
| mgsm | PARD tau 0.9 | cp3-dllm-mgsm | es | 200 | 253.6 | 252.6 | 110.0 | 0.060 |
| mgsm | PARD tau 0.9 | cp3-dllm-mgsm | en | 200 | 246.8 | 245.8 | 124.2 | 0.035 |
| mgsm | PARD tau 0.9, replicate | cp4-dllm-mgsm | es | 200 | 253.6 | 252.6 | 110.0 | 0.060 |
| mgsm | PARD tau 0.9, replicate | cp4-dllm-mgsm | en | 200 | 246.8 | 245.8 | 124.2 | 0.035 |
| mgsm | Qwen2.5-7B-Instruct AR | cp3-ar-mgsm | es | 200 | 254.0 | 253.0 | 93.8 | 0.015 |
| mgsm | Qwen2.5-7B-Instruct AR | cp3-ar-mgsm | en | 200 | 279.0 | 278.0 | 122.0 | 0.010 |
| mgsm | threshold tau 0.9 | cp1-main-mgsm | es | 200 | 269.5 | 268.6 | 124.3 | 0.085 |
| mgsm | threshold tau 0.9 | cp1-main-mgsm | en | 200 | 258.7 | 257.7 | 130.4 | 0.040 |

Token identity between L2R and PARD cannot be computed from items.csv (it holds no token ids). It belongs to the exploratory mechanism analysis (preregistration §8), from the run directories; scripts/batch_agreement.py refuses two runs with different settings. The dose table gives an upper bound of the identical share.

Sources: results/cp1-main-flores/items.csv, results/cp1-main-ifeval/items.csv, results/cp1-main-mgsm/items.csv, results/cp3-ar-flores/items.csv, results/cp3-ar-ifeval/items.csv, results/cp3-ar-mgsm/items.csv, results/cp3-dllm-ifeval/items.csv, results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-flores/items.csv, results/cp4-dllm-ifeval/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: Descriptive. Means of n_generated, n_content and out_words; share of items with truncated true. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Not reviewed by a human.
