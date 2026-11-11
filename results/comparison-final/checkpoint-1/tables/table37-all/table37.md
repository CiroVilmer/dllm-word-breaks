Table 37: fast-dllm-v2-7b k4-b16 vs k1-b16, rise in broken words per 100 words, Spanish minus English (Q3a.2).

| Scope | Estimate | 90% CI | 95% CI | Pairs | Label | Validation |
|---|---|---|---|---|---|---|
| pooled | +13.92 | [+9.98, +17.75] | [+9.24, +18.53] | 1653 | Yes | es: unvalidated, en: unvalidated |
| mgsm | +10.35 | [+4.05, +16.61] | [+2.94, +17.90] | 200 |  | es: unvalidated, en: unvalidated |
| flores | +14.80 | [+12.77, +16.89] | [+12.39, +17.28] | 962 |  | es: unvalidated, en: unvalidated |
| ifeval | +13.84 | [+9.06, +18.57] | [+8.18, +19.43] | 491 |  | es: unvalidated, en: unvalidated |

Zipf tau 1.5; paired bootstrap stratified by benchmark, 10000 resamples, seed 0; margin 1 per 100 words. Only the pooled row is labelled (No first, then Yes, Reverse, Inconclusive); the per-benchmark rows are descriptive. Rows dropped for null broken words: pooled 0, mgsm 0, flores 0, ifeval 0.

Repetition (duplicates per 100 words) and loop-sample rate (share of samples whose duplicates are >= 15% of their words), descriptive, no label:

| Scope | Setting | Lang | Samples | Word breaks/100 | Repetition/100 | Loops |
|---|---|---|---|---|---|---|
| pooled | k1-b16 | es | 1646 | 2.95 | 1.29 | 4 (0.2%) |
| pooled | k1-b16 | en | 1640 | 0.45 | 0.11 | 0 (0.0%) |
| pooled | k4-b16 | es | 1642 | 10.48 | 31.44 | 469 (28.6%) |
| pooled | k4-b16 | en | 1635 | 0.75 | 23.56 | 275 (16.8%) |
| mgsm | k1-b16 | es | 200 | 0.67 | 0.32 | 0 (0.0%) |
| mgsm | k1-b16 | en | 200 | 0.02 | 0.04 | 0 (0.0%) |
| mgsm | k4-b16 | es | 200 | 7.24 | 11.91 | 13 (6.5%) |
| mgsm | k4-b16 | en | 200 | 0.33 | 7.54 | 4 (2.0%) |
| flores | k1-b16 | es | 962 | 2.00 | 0.32 | 0 (0.0%) |
| flores | k1-b16 | en | 962 | 0.14 | 0.11 | 0 (0.0%) |
| flores | k4-b16 | es | 961 | 10.23 | 16.80 | 261 (27.2%) |
| flores | k4-b16 | en | 962 | 0.75 | 9.41 | 124 (12.9%) |
| ifeval | k1-b16 | es | 484 | 3.52 | 1.63 | 4 (0.8%) |
| ifeval | k1-b16 | en | 478 | 0.60 | 0.13 | 0 (0.0%) |
| ifeval | k4-b16 | es | 481 | 10.87 | 35.54 | 195 (40.5%) |
| ifeval | k4-b16 | en | 473 | 0.79 | 27.34 | 147 (31.1%) |
