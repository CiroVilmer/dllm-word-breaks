# Checkpoint 4 predictions, written before any run

Rules (preregistration §9):
- Everyone writes their own prediction before seeing anyone else's.
- Results of experiment 1 may be used; no output of a checkpoint 4 run may.
- The commit that adds a prediction must come before the launch commit.
- Afterwards we report, per person, how many true values fell inside their 80% intervals, and the Brier score of the label probabilities. These scores decide nothing.

Quantities: margin = score(L2R) − score(PARD τ = 0.9); interaction = margin_es − margin_en. Accuracy in pp, FLORES+ in corpus chrF++ points. Values: point [80% interval].

## Agent predictions (reviewed and confirmed by Ciro, 2026-11-18)

There were three forecasters, each a general-purpose subagent of the same model family:
- **Literature:** base rates from the papers.
- **Data:** the project's per-item rows.
- **Mechanism:** argued both sides.

None saw #27's prediction nor each other's. All three read the same exploratory analysis (`results/planner-vs-model/existing_data.txt`), so they are not fully independent. For calibration they count as one agent view, not as Ciro's independent prediction.

| # | Quantity | Literature | Data | Mechanism | **Synthesis** |
|---|---|---|---|---|---|
| 1 | L2R accuracy, MGSM es (PARD: 63.5) | 65.5 [56, 74] | 66 [58, 73] | 67 [59, 74] | **66 [57, 74]** |
| 1 | L2R accuracy, MGSM en (PARD: 83.5) | 81 [74, 87] | 80 [73, 86] | 82 [76, 88] | **81 [74, 87]** |
| 2 | margin_es, IFEval (pp) | +2.0 [−2.5, 6.5] | +1.5 [−3, 6] | +2.0 [−1.5, 6] | **+2.0 [−2.5, 6]** |
| 3 | interaction, IFEval (pp) | +1.0 [−4.5, 6.5] | +1.0 [−5, 6] | +1.5 [−3.5, 6.5] | **+1.0 [−4.5, 6.5]** |
| 4 | margin_es, FLORES+ (chrF++) | +0.8 [−0.6, 2.5] | +0.8 [0, 1.8] | +1.0 [0.2, 2.2] | **+0.9 [−0.3, 2.2]** |
| 5 | interaction, FLORES+ (chrF++) | +0.4 [−0.8, 1.6] | +0.5 [−0.3, 1.3] | +0.6 [−0.1, 1.5] | **+0.5 [−0.5, 1.5]** |
| 6 | L2R word breaks per 100 words, es, MGSM (PARD: 0.21) | 0.12 [0.04, 0.30] | 0.10 [0.04, 0.25] | 0.08 [0.03, 0.20] | **0.10 [0.03, 0.25]** |
| 6 | L2R word breaks per 100 words, es, IFEval (PARD: 0.38) | 0.20 [0.07, 0.60] | 0.25 [0.10, 0.45] | 0.18 [0.08, 0.40] | **0.20 [0.08, 0.45]** |

The synthesis implies an MGSM interaction of (66 − 63.5) − (81 − 83.5) = +5.0 pp. It comes mostly from regressing PARD's English 83.5 toward about 81, not from a Spanish gain.

**Label probabilities under the 2-of-3 rule the forecasters were given** (effect / equivalent / reverse / inconclusive):

| Question | Literature | Data | Mechanism | Mean |
|---|---|---|---|---|
| Q1 | 20 / 3 / 3 / 74 | 8 / 10 / 2 / 80 | 22 / 3 / 2 / 73 | 17 / 5 / 2 / 76 |
| Q2 | 7 / 2 / 3 / 88 | 6 / 5 / 2 / 87 | 10 / 2 / 1 / 87 | 8 / 3 / 2 / 87 |

These numbers are why Ciro moved the decision to FLORES+.

**Label probabilities under the final rule (FLORES+ decides; preregistration §5-6).** Derived by the lead agent from the synthesis, not given by the forecasters [hypothesis]:
- The true effect is normal, with the synthesis point as mean and the 80% interval as ±1.28 SD.
- The standard errors are the same-run proxies of preregistration §4: 0.125 (Q1) and 0.141 (Q2) chrF++.
- Labels are effect-first; "relevant" means the 95% CI lower bound is above 1 chrF++.

**Not yet confirmed by Ciro.**

| FLORES+ | relevant | present, not relevant | below δ | reverse | inconclusive |
|---|---|---|---|---|---|
| Q1 margin_es | 36% | 38% | 13% | 12% | ~0% |
| Q2 interaction | 16% | 45% | 23% | 16% | ~0% |

With standard errors this small, every non-significant estimate also lies inside ±δ, so "inconclusive" essentially disappears. The "reverse" mass comes from the width of the synthesis intervals, not from any expectation that L2R loses to PARD.

## Other predictions on record

- **#27**, written by Claude Fable 5.2 for Juan and not human-verified: L2R on MGSM about 70 es and 84 en, so an MGSM interaction of about +6 pp (5 to 7). Confidence 60%.

## Team predictions

Copy this block, fill it in without looking at the others, and commit before the launch.

```
Name:
Date:
1. L2R MGSM es / en (%):
2. margin_es IFEval (pp):
3. interaction IFEval (pp):
4. margin_es FLORES+ (chrF++):
5. interaction FLORES+ (chrF++):
6. (optional) L2R word breaks per 100 words, es, MGSM / IFEval:
FLORES+ labels, Q1 and Q2 (relevant / present / below δ / reverse / inconclusive, summing to 100%):
One sentence of reasoning:
```
