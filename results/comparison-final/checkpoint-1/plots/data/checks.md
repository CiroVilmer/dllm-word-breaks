# Derivation checks (written by make_plots.py)

Analysis root: per-item and per-word rows of a CPU rescoring (detector det2) of the checkpoint 1 Fast-dLLM v2 runs. Compared with the worker's committed aggregates:

- IFEval response-language exclusion: 28 pairs (worker: 28).
- Word-break descriptive cells (n_samples, words, word_break, duplicate, loop_samples), k = 1, 2, 4, 8, 4 scopes x 2 languages: 32 cells compared with tables/table37_descriptive.csv and tables/ksweep-k{2,8}/, 0 differ.
- Per-cell counts without exclusion (n_samples, n_words, n_non_word, n_splice, n_duplicate) vs results/cp1-main-*/summary_broken_words_v2.csv at tau 1.5: 30 cells, 0 differ.
- Task scores, 15 settings x 2 languages: compared with tables/main/scores.csv, 0 differ.
- tau = 0.9 word breaks / words without the exclusion vs the worker's hand arithmetic in RESULT.md: 8 cells, 0 differ.
- Tokens per forward (both languages together): n_content / n_content_fwds and n_generated / nfe_decode vs kept_tokens_per_reveal_fwd and generated_tokens_per_decode_nfe of results/cp1-main-*/summary.csv: 15 cells, 0 differ (tolerance 1e-4).
- Word breaks counted from the per-word jsonl rows vs items.csv, per benchmark x setting x language: 30 cells, 0 differ.
- Table 41 pool, k = 4, es: 23958 word breaks (non_word + splice, IFEval exclusion applied); 6 drawn with random.Random(0).sample over the pool sorted by (benchmark, item_id, context, word).
- Table 41 pool, k = 4, en: 1647 word breaks (non_word + splice, IFEval exclusion applied); 6 drawn with random.Random(0).sample over the pool sorted by (benchmark, item_id, context, word).
