# Truncation sensitivity: scores without the pairs that reach the token cap

| Scope | Question | Role | Estimate | 95% CI | 90% CI | SE | n | Relevant | Against threshold | Effect-first | No-first | Category |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mgsm | Q1 | sensitivity | -0.56 pp | [-3.89, +3.33] | [-3.33, +2.22] | +1.82 | 180 | no | cannot tell 0 from 2 pp | no | no | below δ |
| mgsm | Q2 | sensitivity | +0.00 pp | [-3.89, +3.89] | [-3.33, +3.33] | +1.92 | 180 | no | cannot tell 0 from 2 pp | no | no | below δ |
| flores | Q1 | sensitivity | +0.42 chrF++ | [+0.31, +0.53] | [+0.33, +0.51] | +0.06 | 858 | no | above 0, below 1 chrF++ | yes | no (effect below δ) | present |
| flores | Q2 | sensitivity | +0.24 chrF++ | [+0.10, +0.37] | [+0.13, +0.35] | +0.07 | 858 | no | above 0, below 1 chrF++ | yes | no (effect below δ) | present |
| ifeval | Q1 | sensitivity | +0.00 pp | [-1.75, +1.75] | [-1.50, +1.50] | +0.93 | 399 | no | below 2 pp, 0 not excluded | no | no | below δ |
| ifeval | Q2 | sensitivity | -0.25 pp | [-2.26, +1.75] | [-2.01, +1.50] | +1.02 | 399 | no | below 2 pp, 0 not excluded | no | no | below δ |

Sources: results/cp3-dllm-ifeval/items.csv, results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-flores/items.csv, results/cp4-dllm-ifeval/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: Q1 margin_es = score_es(L2R) - score_es(PARD); Q2 = margin_es - margin_en; word breaks are PARD - L2R (positive = PARD worse). Labels: effect-first (used) and no-first (printed); relevant = 95% CI lower bound above the relevance threshold (2 pp, 1 chrF++, none for word breaks); below δ = 90% CI inside ±δ (5 pp, 1 chrF++, 0.25 breaks per 100 words). 'Against threshold' reads the 95% CI against 0 and the relevance threshold (§6 reading 2): for accuracy read it, not the category, because δ (5 pp) is above the threshold (2 pp). Only the FLORES+ contrasts are tested, so no multiplicity correction; MGSM and IFEval are estimates: this design cannot confirm or rule out an accuracy effect of 2 to 3 pp (§4). A pair is removed when any of its L2R or PARD rows, in either language, has truncated true; the excluded count is in the CSV. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Not reviewed by a human.
