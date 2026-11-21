# Decomposition: G(PARD) = I + G(L2R)

| Scope | n | G(PARD) | G(L2R) | I = Q2 | Identity gap | Share I / G(PARD) |
|---|---|---|---|---|---|---|
| mgsm | 200 | +16.50 [+8.00, +24.50] | +15.00 [+6.50, +23.50] | +1.50 [-2.00, +5.50] | 0.0e+00 (ok) | +0.09 [-0.17, +0.36] |
| flores | 962 | +4.28 [+2.89, +5.68] | +4.05 [+2.66, +5.46] | +0.23 [+0.10, +0.36] | 0.0e+00 (ok) | +0.05 [+0.02, +0.10] |
| ifeval | 491 | +5.70 [-0.41, +11.81] | +5.09 [-1.02, +11.00] | +0.61 [-1.63, +2.85] | 7.1e-15 (ok) | +0.11 [-0.74, +1.00] |
| mgsm+ifeval | 691 | +8.83 [+3.76, +13.75] | +7.96 [+2.89, +13.02] | +0.87 [-1.01, +2.75] | 0.0e+00 (ok) | +0.10 [-0.13, +0.38] |

Sources: results/cp3-ar-flores/items.csv, results/cp3-ar-ifeval/items.csv, results/cp3-ar-mgsm/items.csv, results/cp3-dllm-ifeval/items.csv, results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-flores/items.csv, results/cp4-dllm-ifeval/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: G(X) = (en - es)_X - (en - es)_Qwen; I = Q2. Reported, not tested. Scores only (pp, chrF++); pairs present in all six cells; one draw shared by the three contrasts; the identity is checked on the estimate and every replicate. Share CI from the replicates with G(PARD) != 0. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Not reviewed by a human.
