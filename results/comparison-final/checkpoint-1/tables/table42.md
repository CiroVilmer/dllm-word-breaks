# Table 42: the tau = 0.9 cell, Spanish vs English (checkpoint 1, descriptive)

Fast-dLLM v2 7B, threshold tau = 0.9 x co-reveal, batch 16 (finished rows keep), greedy, main items (MGSM 200, FLORES+ 962, IFEval 491 per language), NVIDIA L4, bf16. k = 1 and k = 4 rows (top-k) are given for reference. Measured; descriptive (no test, no label); not reviewed by a human.

- Word breaks per 100 words: (non_word + splice) / words, detector det2, Zipf tau 1.5, IFEval response-language exclusion applied (28 pairs), so the tau = 0.9 rows are comparable with table 37 (the worker's RESULT.md tau = 0.9 rows are without the exclusion). CI95: percentile bootstrap over items (strata = benchmarks for pooled), 10,000 resamples, seed 0. Unvalidated metric.
- Score: from tables/main/scores.csv (worker; CI95 percentile bootstrap over items). No pooled score (the three metrics differ).
- Tokens per forward: content tokens (before the first stop token) / distinct forwards that revealed a content token (n_content / n_content_fwds summed over items; per language; the same definition as `kept_tokens_per_reveal_fwd` in results/cp1-main-*/summary.csv, which pools both languages and matches). In brackets: content tokens / all forwards up to the one that revealed the last content token, commit forwards included (`tpf_content`). Forwards per output word: (decode + commit forwards) / output words (`nfe_gen_per_word`, prefill excluded). Forward counts are per row in a batch-16 run (counted in the loop, prefill excluded); they can depend on the batch (items.py docstring).

| Scope | Setting | Word breaks/100 es [CI95] | en [CI95] | Score es [CI95] | Score en [CI95] | Tokens/forward es | en | Forwards/word es | en |
|---|---|---|---|---|---|---|---|---|---|
| **MGSM** | **tau = 0.9** | 0.87 [0.71, 1.05] | 0.03 [0.01, 0.05] | 0.520 [0.450, 0.590] | 0.730 [0.665, 0.790] | 1.71 (1.69) | 2.44 (2.41) | 1.27 | 0.81 |
| MGSM | k = 1 | 0.67 [0.51, 0.84] | 0.02 [0.00, 0.05] | 0.615 [0.550, 0.680] | 0.765 [0.705, 0.820] | 1.00 (0.99) | 1.00 (0.99) | 2.20 | 1.99 |
| MGSM | k = 4 | 7.24 [5.92, 8.71] | 0.33 [0.21, 0.48] | 0.120 [0.075, 0.165] | 0.415 [0.345, 0.485] | 3.53 (3.49) | 3.52 (3.47) | 0.92 | 0.62 |
| **FLORES+** | **tau = 0.9** | 2.46 [2.26, 2.66] | 0.16 [0.11, 0.22] | 44.97 [44.10, 45.83] | 52.68 [51.84, 53.51] | 1.18 (1.14) | 1.32 (1.26) | 1.69 | 1.07 |
| FLORES+ | k = 1 | 2.00 [1.82, 2.19] | 0.14 [0.09, 0.19] | 45.59 [44.72, 46.45] | 52.84 [52.01, 53.68] | 1.00 (0.96) | 1.00 (0.95) | 2.00 | 1.45 |
| FLORES+ | k = 4 | 10.23 [9.65, 10.84] | 0.75 [0.63, 0.89] | 30.79 [30.09, 31.49] | 44.53 [43.75, 45.31] | 3.41 (3.24) | 3.39 (3.20) | 0.78 | 0.53 |
| **IFEval** | **tau = 0.9** | 2.87 [2.51, 3.26] | 0.17 [0.11, 0.25] | 0.479 [0.434, 0.523] | 0.640 [0.597, 0.682] | 1.67 (1.66) | 1.57 (1.56) | 1.07 | 0.91 |
| IFEval | k = 1 | 2.74 [2.29, 3.24] | 0.17 [0.10, 0.25] | 0.497 [0.452, 0.542] | 0.640 [0.597, 0.682] | 1.00 (1.00) | 1.00 (1.00) | 1.78 | 1.44 |
| IFEval | k = 4 | 11.00 [9.48, 12.60] | 0.62 [0.40, 0.87] | 0.305 [0.265, 0.346] | 0.424 [0.381, 0.466] | 3.55 (3.53) | 3.54 (3.53) | 0.76 | 0.52 |
| **pooled** | **tau = 0.9** | 2.53 [2.27, 2.82] | 0.15 [0.10, 0.21] | n/a | n/a | 1.59 (1.57) | 1.64 (1.62) | 1.18 | 0.92 |
| pooled | k = 1 | 2.36 [2.03, 2.74] | 0.14 [0.09, 0.20] | n/a | n/a | 1.00 (0.99) | 1.00 (0.99) | 1.86 | 1.52 |
| pooled | k = 4 | 10.57 [9.37, 11.86] | 0.61 [0.44, 0.80] | n/a | n/a | 3.53 (3.50) | 3.52 (3.49) | 0.78 | 0.53 |

Not computed: wall-clock time and FLOP-weighted cost of the tau = 0.9 cell (only forward counts are used here); a paired Spanish-minus-English contrast for tau = 0.9 (no planned test).
