# IFEval sensitivity: scores without language-instruction pairs

| Scope | Question | Role | Estimate | 95% CI | 90% CI | SE | n | Relevant | Against threshold | Effect-first | No-first | Category |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ifeval | Q1 | sensitivity | +0.86 pp | [-0.86, +2.81] | [-0.65, +2.38] | +0.93 | 463 | no | cannot tell 0 from 2 pp | no | no | below δ |
| ifeval | Q2 | sensitivity | +0.86 pp | [-1.51, +3.02] | [-1.08, +2.81] | +1.15 | 463 | no | cannot tell 0 from 2 pp | no | no | below δ |
| mgsm+ifeval | Q1 | sensitivity | +0.90 pp | [-0.75, +2.56] | [-0.45, +2.26] | +0.85 | 663 | no | cannot tell 0 from 2 pp | no | no | below δ |
| mgsm+ifeval | Q2 | sensitivity | +1.06 pp | [-0.90, +3.02] | [-0.60, +2.71] | +0.98 | 663 | no | cannot tell 0 from 2 pp | no | no | below δ |

Sources: results/cp3-dllm-ifeval/items.csv, results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-ifeval/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: Q1 margin_es = score_es(L2R) - score_es(PARD); Q2 = margin_es - margin_en; word breaks are PARD - L2R (positive = PARD worse). Labels: effect-first (used) and no-first (printed); relevant = 95% CI lower bound above the relevance threshold (2 pp, 1 chrF++, none for word breaks); below δ = 90% CI inside ±δ (5 pp, 1 chrF++, 0.25 breaks per 100 words). 'Against threshold' reads the 95% CI against 0 and the relevance threshold (§6 reading 2): for accuracy read it, not the category, because δ (5 pp) is above the threshold (2 pp). Only the FLORES+ contrasts are tested, so no multiplicity correction; MGSM and IFEval are estimates: this design cannot confirm or rule out an accuracy effect of 2 to 3 pp (§4). Pairs with ifeval_has_language_instr true removed. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Not reviewed by a human.
