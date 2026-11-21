# Order x parallelism square

| Benchmark | Lang | Cell | Score | n | Word breaks / 100 words | n |
|---|---|---|---|---|---|---|
| mgsm | es | k = 1 | 61.50 pp | 200 | 0.669 | 200 |
| mgsm | es | threshold tau 0.9 | 52.00 pp | 200 | 0.873 | 200 |
| mgsm | es | PARD tau 0.9 | 63.50 pp | 200 | 0.214 | 200 |
| mgsm | es | L2R (threshold-prefix tau 1.0) | 64.50 pp | 200 | 0.058 | 200 |
| mgsm | en | k = 1 | 76.50 pp | 200 | 0.023 | 200 |
| mgsm | en | threshold tau 0.9 | 73.00 pp | 200 | 0.027 | 200 |
| mgsm | en | PARD tau 0.9 | 83.50 pp | 200 | 0.012 | 200 |
| mgsm | en | L2R (threshold-prefix tau 1.0) | 83.00 pp | 200 | 0.000 | 200 |
| flores | es | k = 1 | 45.59 chrF++ | 962 | 2.003 | 962 |
| flores | es | threshold tau 0.9 | 44.97 chrF++ | 962 | 2.459 | 962 |
| flores | es | PARD tau 0.9 | 43.15 chrF++ | 962 | 0.809 | 962 |
| flores | es | L2R (threshold-prefix tau 1.0) | 43.55 chrF++ | 962 | 0.339 | 962 |
| flores | en | k = 1 | 52.84 chrF++ | 962 | 0.136 | 962 |
| flores | en | threshold tau 0.9 | 52.68 chrF++ | 962 | 0.164 | 962 |
| flores | en | PARD tau 0.9 | 52.37 chrF++ | 962 | 0.073 | 962 |
| flores | en | L2R (threshold-prefix tau 1.0) | 52.54 chrF++ | 962 | 0.053 | 962 |
| ifeval | es | k = 1 | 49.69 pp | 491 | 2.736 | 463 |
| ifeval | es | threshold tau 0.9 | 47.86 pp | 491 | 2.865 | 463 |
| ifeval | es | PARD tau 0.9 | 51.73 pp | 491 | 0.380 | 463 |
| ifeval | es | L2R (threshold-prefix tau 1.0) | 52.34 pp | 491 | 0.220 | 463 |
| ifeval | en | k = 1 | 63.95 pp | 491 | 0.167 | 463 |
| ifeval | en | threshold tau 0.9 | 63.95 pp | 491 | 0.174 | 463 |
| ifeval | en | PARD tau 0.9 | 65.38 pp | 491 | 0.105 | 463 |
| ifeval | en | L2R (threshold-prefix tau 1.0) | 65.38 pp | 491 | 0.073 | 463 |

Sources: results/cp1-main-flores/items.csv, results/cp1-main-ifeval/items.csv, results/cp1-main-mgsm/items.csv, results/cp3-dllm-ifeval/items.csv, results/cp3-dllm-mgsm/items.csv, results/cp4-dllm-flores/items.csv, results/cp4-dllm-ifeval/items.csv, results/cp4-dllm-mgsm/items.csv.
Rule: Descriptive. Score: accuracy pp (MGSM, IFEval), corpus chrF++ (FLORES+); word breaks pooled, IFEval response-language exclusion. PARD IFEval cell: cp3-dllm-ifeval (--pard-ifeval cp3, §7 rule). Paired percentile bootstrap over `pair` (es and en drawn together), 10000 resamples, seed 0. Spec: `specs/comparison_experiment/checkpoint-4/preregistration.md`.
Word-break metric unvalidated (table 36 pending): it decides nothing on its own.
Not reviewed by a human.
