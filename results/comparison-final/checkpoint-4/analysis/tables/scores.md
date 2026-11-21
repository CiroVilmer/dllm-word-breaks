# Q1 and Q2 on scores (L2R vs PARD)

| Scope | Question | Role | Estimate | 95% CI | 90% CI | SE | n | Relevant | Against threshold | Effect-first | No-first | Category |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mgsm | Q1 | descriptive; bound | +1.00 pp | [-2.50, +5.00] | [-2.00, +4.00] | +1.88 | 200 | no | cannot tell 0 from 2 pp | no | no | below δ |
| mgsm | Q2 | descriptive; bound | +1.50 pp | [-2.00, +5.50] | [-1.50, +4.50] | +1.94 | 200 | no | cannot tell 0 from 2 pp | no | no | below δ |
| flores | Q1 | tested | +0.40 chrF++ | [+0.29, +0.50] | [+0.31, +0.49] | +0.06 | 962 | no | above 0, below 1 chrF++ | yes | no (effect below δ) | present |
| flores | Q2 | tested | +0.23 chrF++ | [+0.10, +0.36] | [+0.12, +0.34] | +0.07 | 962 | no | above 0, below 1 chrF++ | yes | no (effect below δ) | present |
| ifeval | Q1 | bound | +0.61 pp | [-1.22, +2.44] | [-0.81, +2.04] | +0.89 | 491 | no | cannot tell 0 from 2 pp | no | no | below δ |
| ifeval | Q2 | bound | +0.61 pp | [-1.63, +2.85] | [-1.22, +2.44] | +1.10 | 491 | no | cannot tell 0 from 2 pp | no | no | below δ |
| mgsm+ifeval | Q1 | bound (pooled) | +0.72 pp | [-0.87, +2.32] | [-0.58, +2.17] | +0.82 | 691 | no | cannot tell 0 from 2 pp | no | no | below δ |
| mgsm+ifeval | Q2 | bound (pooled) | +0.87 pp | [-1.01, +2.75] | [-0.72, +2.46] | +0.95 | 691 | no | cannot tell 0 from 2 pp | no | no | below δ |

Sources: results/cp3-dllm-ifeval/items.csv, results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-flores/items.csv, results/cp4-dllm-ifeval/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: Q1 margin_es = score_es(L2R) - score_es(PARD); Q2 = margin_es - margin_en; word breaks are PARD - L2R (positive = PARD worse). Labels: effect-first (used) and no-first (printed); relevant = 95% CI lower bound above the relevance threshold (2 pp, 1 chrF++, none for word breaks); below δ = 90% CI inside ±δ (5 pp, 1 chrF++, 0.25 breaks per 100 words). 'Against threshold' reads the 95% CI against 0 and the relevance threshold (§6 reading 2): for accuracy read it, not the category, because δ (5 pp) is above the threshold (2 pp). Only the FLORES+ contrasts are tested, so no multiplicity correction; MGSM and IFEval are estimates: this design cannot confirm or rule out an accuracy effect of 2 to 3 pp (§4). Pooled MGSM + IFEval: resampled within benchmark. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Not reviewed by a human.
