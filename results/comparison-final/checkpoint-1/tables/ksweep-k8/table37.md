Table 37: fast-dllm-v2-7b k8-b16 vs k1-b16, rise in word breaks (non_word + splice) per 100 words, Spanish minus English (Q3a.2).

| Scope | Estimate | 90% CI | 95% CI | Pairs | Label | Validation |
|---|---|---|---|---|---|---|
| pooled | -0.53 | [-0.92, -0.12] | [-1.00, -0.03] | 1625 | No (effect below delta) | es: unvalidated, en: unvalidated |
| mgsm | +2.93 | [+1.68, +4.45] | [+1.48, +4.81] | 200 |  | es: unvalidated, en: unvalidated |
| flores | +2.37 | [+1.99, +2.77] | [+1.91, +2.86] | 962 |  | es: unvalidated, en: unvalidated |
| ifeval | -1.51 | [-2.01, -1.00] | [-2.11, -0.91] | 463 |  | es: unvalidated, en: unvalidated |

Zipf tau 1.5; paired bootstrap stratified by benchmark, 10000 resamples, seed 0; margin 1 per 100 words. Only the pooled row is labelled (No first, then Yes, Reverse, Inconclusive); the per-benchmark rows are descriptive. Rows dropped for null broken words: pooled 0, mgsm 0, flores 0, ifeval 0.

IFEval response-language exclusion: 56 item(s) ask for a response language other than their own, 28 pair(s) dropped from the word-break metric. Excluded ids: ifeval-en-0240, ifeval-en-1108, ifeval-en-1154, ifeval-en-1259, ifeval-en-1582, ifeval-en-1739, ifeval-en-2309, ifeval-en-2464, ifeval-en-2596, ifeval-en-2685, ifeval-en-2724, ifeval-en-3063, ifeval-en-3112, ifeval-en-3130, ifeval-en-3191, ifeval-en-3195, ifeval-en-3241, ifeval-en-3305, ifeval-en-3311, ifeval-en-3335, ifeval-en-3494, ifeval-en-3502, ifeval-en-3567, ifeval-en-3623, ifeval-en-3653, ifeval-en-3669, ifeval-en-3682, ifeval-en-3744, ifeval-es-0240, ifeval-es-1108, ifeval-es-1154, ifeval-es-1259, ifeval-es-1582, ifeval-es-1739, ifeval-es-2309, ifeval-es-2464, ifeval-es-2596, ifeval-es-2685, ifeval-es-2724, ifeval-es-3063, ifeval-es-3112, ifeval-es-3130, ifeval-es-3191, ifeval-es-3195, ifeval-es-3241, ifeval-es-3305, ifeval-es-3311, ifeval-es-3335, ifeval-es-3494, ifeval-es-3502, ifeval-es-3567, ifeval-es-3623, ifeval-es-3653, ifeval-es-3669, ifeval-es-3682, ifeval-es-3744.

Repetition (duplicates per 100 words) and loop-sample rate (share of samples whose duplicates are >= 15% of their words), descriptive, no label:

| Scope | Setting | Lang | Samples | Word breaks/100 | Repetition/100 | Loops |
|---|---|---|---|---|---|---|
| pooled | k1-b16 | es | 1625 | 2.36 | 1.33 | 4 (0.2%) |
| pooled | k1-b16 | en | 1625 | 0.14 | 0.10 | 0 (0.0%) |
| pooled | k8-b16 | es | 1609 | 1.91 | 84.30 | 1292 (80.3%) |
| pooled | k8-b16 | en | 1621 | 0.22 | 75.55 | 1256 (77.5%) |
| mgsm | k1-b16 | es | 200 | 0.67 | 0.32 | 0 (0.0%) |
| mgsm | k1-b16 | en | 200 | 0.02 | 0.04 | 0 (0.0%) |
| mgsm | k8-b16 | es | 200 | 4.00 | 59.89 | 123 (61.5%) |
| mgsm | k8-b16 | en | 200 | 0.42 | 38.69 | 59 (29.5%) |
| flores | k1-b16 | es | 962 | 2.00 | 0.32 | 0 (0.0%) |
| flores | k1-b16 | en | 962 | 0.14 | 0.11 | 0 (0.0%) |
| flores | k8-b16 | es | 953 | 4.73 | 63.42 | 816 (85.6%) |
| flores | k8-b16 | en | 962 | 0.49 | 57.45 | 828 (86.1%) |
| ifeval | k1-b16 | es | 463 | 2.74 | 1.70 | 4 (0.9%) |
| ifeval | k1-b16 | en | 463 | 0.17 | 0.12 | 0 (0.0%) |
| ifeval | k8-b16 | es | 456 | 1.20 | 90.24 | 353 (77.4%) |
| ifeval | k8-b16 | en | 459 | 0.14 | 82.76 | 369 (80.4%) |
