# Derivation checks (written by make_plots.py)

Rows: checkpoint 3 and 2 per-item and per-word rows under dllm-planners/results (cp3-*, cp2-arms-*, cp1-llada-*); checkpoint 1 under dllm-planners-analysis/results (cp1-main-*). Compared with the committed aggregates:

- Cells: 80 rows (benchmark x cell x language) written to plots/data/cells.csv: forwards per output word = sum(nfe_gen) / sum(out_words) and forwards per token = sum(nfe_gen) / sum(n_content) (content tokens: generated tokens before the first stop token) over all items; word breaks with the IFEval exclusion, CI95 percentile bootstrap over the cell's items (10,000 resamples, seed 0, ratio of sums); scores with table37.quality_scores (same bootstrap as scores.csv). LLaDA: no CI. Rebuilt with --cells-only (items rows only): the 27 previous columns of the 80 rows are unchanged (2160 values, 0 differ; tolerance 1e-12); the lines that need the per-word rows are from the last full derive.
- Checkpoint 3 counts (n_samples, n_words, n_non_word, n_splice, n_duplicate) vs results/cp3-*/summary_broken_words_v2.csv, tau 1.5 and 2.0: 52 cells, 0 differ.
- Word breaks / words without the exclusion vs the worker's hand arithmetic in RESULT.md (MGSM, IFEval, their union and Qwen's table, tau 1.5 and 2.0): 80 cells, 0 differ.
- Task scores and CI95 (table37.quality_scores, 10,000, seed 0) vs checkpoint-3/tables/scores.csv, checkpoint-1/tables/main/scores.csv and checkpoint-2/tables/scores.csv: 80 cells, 0 differ.
- Reference cells vs committed tables: checkpoint 1 word breaks with the exclusion (table37_descriptive, ksweep-k2/k8, table42) and forwards per word (plots/data/cost_per_cell.csv); checkpoint 2 arms (plots/data/contrasts.csv value_a, tables/table38.csv forwards per word); LLaDA counts vs results/cp1-llada-*/summary_broken_words_v2.csv: 132 checks, 0 differ.
- Item ids, MGSM: the same 200 ids per language in every Fast-dLLM v2 and Qwen cell (15 cells).
- Item ids, IFEval: the same 491 ids per language in every Fast-dLLM v2 and Qwen cell (15 cells).
- Item ids, FLORES+: the same 962 ids per language in every Fast-dLLM v2 and Qwen cell (6 cells).
- Tokens per reveal forward (n_content / n_content_fwds, both languages) vs kept_tokens_per_reveal_fwd of results/cp3-*/summary.csv: 13 cells, 0 differ (tolerance 1e-4).
- Forwards per token (plot 33's x: sum(nfe_gen) / sum(n_content), decode + commit forwards over content tokens, prefill out) vs the committed tokens per forward: 156 checks, 0 differ. Item sums of n_content / n_content_fwds per cell (both languages) vs kept_tokens_per_reveal_fwd of results/{cp1-main,cp1-llada,cp2-arms,cp3-dllm,cp3-ar}-*/summary.csv (tolerance 1e-4); per language vs checkpoint-1/tables/table42.csv tokens_per_forward and tokens_per_forward_to_last_content (36 values, k = 1, 4 and τ = 0.9; tolerance 1e-4); fwd_per_token in cells.csv recomputed from the items (tolerance 1e-12).
  Relation [measured, descriptive]: 1 / fwd_per_token over tokens per reveal forward (n_content / n_content_fwds), per cell and language: co-reveal 0.958 to 0.998 (24 values); one-per-word 0.989 to 0.998, random-paced 0.989 to 0.998 (k = 2, 4, 8, MGSM and IFEval); no-adjacent-pair 0.995 to 0.998, shifted-boundary 0.996 to 0.998 (k = 2); threshold τ = 0.9 0.972 to 0.996; PARD 0.994 to 0.997; Qwen 1.000 to 1.000. So 1 / fwd_per_token stays within a few percent of the tokens per reveal forward; nfe_gen counts the commit forwards too (their share of nfe_gen is in the table). Co-reveal, 1 / fwd_per_token over k: k = 1 0.958 to 0.997; k = 2 0.894 to 0.938; k = 4 0.828 to 0.884; k = 8 0.719 to 0.793, so the x of k = 2, 4, 8 sits above 1/k (more so as k grows); 1 / fwd_per_token over k x nfe_decode / nfe_gen: 0.918 to 1.030, i.e. the gap to 1/k is about the commit share of the forwards. How the content tokens split between decode and commit forwards was not broken down here.
  | benchmark | cell | fwd per token (es / en) | 1 / fwd per token (es / en) | tokens per reveal forward (es / en) | commit share of nfe_gen (es / en) |
  |---|---|---|---|---|---|
  | MGSM | co-reveal k = 1 | 1.006 / 1.005 | 0.99 / 0.99 | 1.00 / 1.00 | 0.031 / 0.031 |
  | MGSM | co-reveal k = 2 | 0.536 / 0.536 | 1.87 / 1.87 | 1.87 / 1.87 | 0.059 / 0.059 |
  | MGSM | co-reveal k = 4 | 0.285 / 0.286 | 3.51 / 3.50 | 3.53 / 3.52 | 0.114 / 0.111 |
  | MGSM | co-reveal k = 8 | 0.160 / 0.160 | 6.26 / 6.25 | 6.33 / 6.32 | 0.207 / 0.206 |
  | MGSM | one-per-word k = 4 | 0.313 / 0.290 | 3.20 / 3.45 | 3.22 / 3.46 | 0.104 / 0.109 |
  | MGSM | one-per-word k = 8 | 0.175 / 0.165 | 5.72 / 6.08 | 5.78 / 6.15 | 0.189 / 0.200 |
  | MGSM | random-paced k = 4 | 0.318 / 0.290 | 3.15 / 3.45 | 3.16 / 3.46 | 0.102 / 0.110 |
  | MGSM | random-paced k = 8 | 0.207 / 0.164 | 4.84 / 6.09 | 4.89 / 6.16 | 0.160 / 0.201 |
  | MGSM | threshold τ = 0,9 | 0.588 / 0.411 | 1.70 / 2.43 | 1.71 / 2.44 | 0.053 / 0.077 |
  | MGSM | PARD τ = 0,9 | 0.571 / 0.447 | 1.75 / 2.24 | 1.76 / 2.25 | 0.055 / 0.070 |
  | MGSM | Qwen2.5-7B AR | 1.000 / 1.000 | 1.00 / 1.00 | 1.00 / 1.00 | 0.000 / 0.000 |
  | IFEval | co-reveal k = 1 | 1.003 / 1.004 | 1.00 / 1.00 | 1.00 / 1.00 | 0.032 / 0.031 |
  | IFEval | co-reveal k = 2 | 0.533 / 0.534 | 1.88 / 1.87 | 1.88 / 1.88 | 0.060 / 0.060 |
  | IFEval | co-reveal k = 4 | 0.283 / 0.283 | 3.54 / 3.53 | 3.55 / 3.54 | 0.113 / 0.113 |
  | IFEval | co-reveal k = 8 | 0.158 / 0.158 | 6.34 / 6.34 | 6.37 / 6.37 | 0.203 / 0.203 |
  | IFEval | one-per-word k = 4 | 0.312 / 0.300 | 3.21 / 3.33 | 3.21 / 3.34 | 0.103 / 0.106 |
  | IFEval | one-per-word k = 8 | 0.173 / 0.168 | 5.78 / 5.95 | 5.80 / 5.98 | 0.185 / 0.191 |
  | IFEval | random-paced k = 4 | 0.364 / 0.306 | 2.75 / 3.27 | 2.76 / 3.28 | 0.088 / 0.104 |
  | IFEval | random-paced k = 8 | 0.223 / 0.181 | 4.49 / 5.53 | 4.50 / 5.56 | 0.144 / 0.177 |
  | IFEval | threshold τ = 0,9 | 0.602 / 0.639 | 1.66 / 1.57 | 1.67 / 1.57 | 0.053 / 0.050 |
  | IFEval | PARD τ = 0,9 | 0.683 / 0.687 | 1.46 / 1.45 | 1.47 / 1.46 | 0.046 / 0.046 |
  | IFEval | Qwen2.5-7B AR | 1.000 / 1.000 | 1.00 / 1.00 | 1.00 / 1.00 | 0.000 / 0.000 |
  | FLORES+ | co-reveal k = 1 | 1.031 / 1.044 | 0.97 / 0.96 | 1.00 / 1.00 | 0.032 / 0.031 |
  | FLORES+ | co-reveal k = 2 | 0.556 / 0.559 | 1.80 / 1.79 | 1.83 / 1.83 | 0.060 / 0.059 |
  | FLORES+ | co-reveal k = 4 | 0.300 / 0.302 | 3.34 / 3.31 | 3.41 / 3.39 | 0.119 / 0.116 |
  | FLORES+ | co-reveal k = 8 | 0.172 / 0.174 | 5.80 / 5.75 | 6.05 / 5.98 | 0.221 / 0.217 |
  | FLORES+ | threshold τ = 0,9 | 0.867 / 0.778 | 1.15 / 1.29 | 1.18 / 1.32 | 0.038 / 0.042 |
  | FLORES+ | Qwen2.5-7B AR | 1.000 / 1.000 | 1.00 / 1.00 | 1.00 / 1.00 | 0.000 / 0.000 |
- Table 39: tables/table39.{csv,md} from plots/data/cells.csv (Qwen, co-reveal k = 1 and threshold τ = 0.9 rows).
- PARD minus threshold τ = 0.9: 16 rows written to tables/pard_vs_threshold.csv (paired bootstrap over item pairs, 10,000 resamples, seed 0; pooled stratified by benchmark; strict: no item dropped; the cells share their dataset sha256 and prompt condition).
- Word breaks counted from the per-word jsonl rows vs items.csv (IFEval exclusion applied), 8 cells x 2 benchmarks x 2 languages: 32 cells, 0 differ.
- Plot 34 (stacked): 44 rows written to plots/data/breaks_by_bin.csv (MGSM + IFEval multi-token words, IFEval exclusion, tau 1.5, skipped words out).
