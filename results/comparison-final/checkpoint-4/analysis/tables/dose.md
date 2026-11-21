# Dose: how much PARD commits in parallel (§6 reading 3)

| Benchmark | Lang | Pairs | Tokens per forward, L2R | Tokens per forward, PARD | Same output, upper bound |
|---|---|---|---|---|---|
| mgsm | es | 200 | 1.00 | 1.76 | 0.300 |
| mgsm | en | 200 | 1.00 | 2.25 | 0.860 |
| flores | es | 962 | 1.00 | 1.18 | 0.710 |
| flores | en | 962 | 1.00 | 1.32 | 0.885 |
| ifeval | es | 491 | 1.00 | 1.47 | 0.560 |
| ifeval | en | 491 | 1.00 | 1.46 | 0.743 |

Sources: results/cp3-dllm-ifeval/items.csv, results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-flores/items.csv, results/cp4-dllm-ifeval/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: Descriptive. Tokens per forward = sum of n_content over sum of n_content_fwds. Same output: share of pairs whose L2R and PARD rows have equal score statistics and equal n_content; identical tokens imply both, so it is an upper bound of the token-identical share. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Not reviewed by a human.
