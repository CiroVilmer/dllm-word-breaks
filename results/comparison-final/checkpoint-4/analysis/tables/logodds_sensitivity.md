# Q2 on the log-odds scale (MGSM, IFEval)

| Scope | n | Log-odds interaction | 95% CI | Additive (pp) | Same sign |
|---|---|---|---|---|---|
| mgsm | 200 | +0.079 | [-0.090, +0.260] | +1.50 | yes |
| ifeval | 491 | +0.024 | [-0.065, +0.116] | +0.61 | yes |

Sources: results/cp3-dllm-ifeval/items.csv, results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-ifeval/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: Sensitivity, not tested. Q2 with each cell's accuracy on the log-odds scale: the es and en baselines differ, so an interaction in pp can change sign on another scale. Undefined (NaN) when a cell's accuracy is 0 or 1. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Not reviewed by a human.
