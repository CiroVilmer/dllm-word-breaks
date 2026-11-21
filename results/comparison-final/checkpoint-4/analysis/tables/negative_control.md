# Negative control: MGSM PARD replicate (cp4) - PARD (cp3)

| Scope | Question | Role | Estimate | 95% CI | 90% CI | SE | n | Relevant | Against threshold | Effect-first | No-first | Category |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mgsm | replicate - cp3, es | negative control | +0.00 pp | [+0.00, +0.00] | [+0.00, +0.00] | +0.00 | 200 | n/a | n/a | no | no | below δ |
| mgsm | replicate - cp3, en | negative control | +0.00 pp | [+0.00, +0.00] | [+0.00, +0.00] | +0.00 | 200 | n/a | n/a | no | no | below δ |
| mgsm | replicate - cp3, es | negative control | +0.000 breaks per 100 words | [+0.000, +0.000] | [+0.000, +0.000] | +0.000 | 200 | n/a | n/a | no | no | below δ |
| mgsm | replicate - cp3, en | negative control | +0.000 breaks per 100 words | [+0.000, +0.000] | [+0.000, +0.000] | +0.000 | 200 | n/a | n/a | no | no | below δ |

Sources: results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: Replicate minus checkpoint 3, per language, score (pp) and word breaks; no predicted side ('differs' = 95% CI excludes 0). Expected: below δ. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Word-break metric unvalidated (table 36 pending): it decides nothing on its own.
Not reviewed by a human.
