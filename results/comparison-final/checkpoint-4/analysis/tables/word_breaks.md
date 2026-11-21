# Q1 and Q2 on word breaks per 100 words (PARD - L2R)

| Scope | Question | Role | Estimate | 95% CI | 90% CI | SE | n | Relevant | Against threshold | Effect-first | No-first | Category |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mgsm | Q1 | descriptive | +0.156 breaks per 100 words | [+0.087, +0.234] | [+0.097, +0.221] | +0.038 | 200 | n/a | n/a | yes | no (effect below δ) | present |
| mgsm | Q2 | descriptive | +0.144 breaks per 100 words | [+0.071, +0.225] | [+0.082, +0.212] | +0.040 | 200 | n/a | n/a | yes | no (effect below δ) | present |
| flores | Q1 | tested (secondary) | +0.471 breaks per 100 words | [+0.382, +0.565] | [+0.396, +0.550] | +0.046 | 962 | n/a | n/a | yes | yes | present |
| flores | Q2 | tested (secondary) | +0.450 breaks per 100 words | [+0.359, +0.546] | [+0.374, +0.531] | +0.047 | 962 | n/a | n/a | yes | yes | present |
| ifeval | Q1 | descriptive | +0.161 breaks per 100 words | [+0.064, +0.255] | [+0.082, +0.239] | +0.048 | 463 | n/a | n/a | yes | no (effect below δ) | present |
| ifeval | Q2 | descriptive | +0.129 breaks per 100 words | [+0.031, +0.223] | [+0.048, +0.209] | +0.049 | 463 | n/a | n/a | yes | no (effect below δ) | present |

Sources: results/cp3-dllm-ifeval/items.csv, results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-flores/items.csv, results/cp4-dllm-ifeval/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: Q1 margin_es = score_es(L2R) - score_es(PARD); Q2 = margin_es - margin_en; word breaks are PARD - L2R (positive = PARD worse). Labels: effect-first (used) and no-first (printed); relevant = 95% CI lower bound above the relevance threshold (2 pp, 1 chrF++, none for word breaks); below δ = 90% CI inside ±δ (5 pp, 1 chrF++, 0.25 breaks per 100 words). 'Against threshold' reads the 95% CI against 0 and the relevance threshold (§6 reading 2): for accuracy read it, not the category, because δ (5 pp) is above the threshold (2 pp). Only the FLORES+ contrasts are tested, so no multiplicity correction; MGSM and IFEval are estimates: this design cannot confirm or rule out an accuracy effect of 2 to 3 pp (§4). (non_word + splice) / bw_words x 100, pooled, Zipf tau 1.5; IFEval pairs asking for another response language excluded. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Word-break metric unvalidated (table 36 pending): it decides nothing on its own.
Not reviewed by a human.
