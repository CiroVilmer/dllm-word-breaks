# Derivation checks (written by make_plots.py)

Rows: checkpoint 3 and 2 per-item and per-word rows under dllm-planners/results (cp3-*, cp2-arms-*, cp1-llada-*); checkpoint 1 under dllm-planners-analysis/results (cp1-main-*). Compared with the committed aggregates:

- Cells: 80 rows (benchmark x cell x language) written to plots/data/cells.csv: forwards per output word = sum(nfe_gen) / sum(out_words) over all items; word breaks with the IFEval exclusion, CI95 percentile bootstrap over the cell's items (10,000 resamples, seed 0, ratio of sums); scores with table37.quality_scores (same bootstrap as scores.csv). LLaDA: no CI.
- Checkpoint 3 counts (n_samples, n_words, n_non_word, n_splice, n_duplicate) vs results/cp3-*/summary_broken_words_v2.csv, tau 1.5 and 2.0: 52 cells, 0 differ.
- Word breaks / words without the exclusion vs the worker's hand arithmetic in RESULT.md (MGSM, IFEval, their union and Qwen's table, tau 1.5 and 2.0): 80 cells, 0 differ.
- Task scores and CI95 (table37.quality_scores, 10,000, seed 0) vs checkpoint-3/tables/scores.csv, checkpoint-1/tables/main/scores.csv and checkpoint-2/tables/scores.csv: 80 cells, 0 differ.
- Reference cells vs committed tables: checkpoint 1 word breaks with the exclusion (table37_descriptive, ksweep-k2/k8, table42) and forwards per word (plots/data/cost_per_cell.csv); checkpoint 2 arms (plots/data/contrasts.csv value_a, tables/table38.csv forwards per word); LLaDA counts vs results/cp1-llada-*/summary_broken_words_v2.csv: 132 checks, 0 differ.
- Item ids, MGSM: the same 200 ids per language in every Fast-dLLM v2 and Qwen cell (15 cells).
- Item ids, IFEval: the same 491 ids per language in every Fast-dLLM v2 and Qwen cell (15 cells).
- Item ids, FLORES+: the same 962 ids per language in every Fast-dLLM v2 and Qwen cell (6 cells).
- Tokens per reveal forward (n_content / n_content_fwds, both languages) vs kept_tokens_per_reveal_fwd of results/cp3-*/summary.csv: 13 cells, 0 differ (tolerance 1e-4).
- Table 39: tables/table39.{csv,md} from plots/data/cells.csv (Qwen, co-reveal k = 1 and threshold τ = 0.9 rows).
- PARD minus threshold τ = 0.9: 16 rows written to tables/pard_vs_threshold.csv (paired bootstrap over item pairs, 10,000 resamples, seed 0; pooled stratified by benchmark; strict: no item dropped; the cells share their dataset sha256 and prompt condition).
- Word breaks counted from the per-word jsonl rows vs items.csv (IFEval exclusion applied), 8 cells x 2 benchmarks x 2 languages: 32 cells, 0 differ.
- Plot 34 (stacked): 44 rows written to plots/data/breaks_by_bin.csv (MGSM + IFEval multi-token words, IFEval exclusion, tau 1.5, skipped words out).
