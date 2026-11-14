# Derivation checks (written by make_plots.py)

Analysis root: per-item and per-word rows of the four arms (results/cp2-arms-*) and of the co-reveal k = 2 reference (results/cp1-main-*, setting k2-b16). Compared with the committed aggregates:

- Item ids, MGSM: the same 200 ids per language in co-reveal and the four arms (0 differ).
- Item ids, IFEval: the same 491 ids per language in co-reveal and the four arms (0 differ).
- IFEval response-language exclusion: 28 pairs (checkpoint 1: 28).
- Word breaks / words without the exclusion vs the worker's hand arithmetic in RESULT.md (5 settings incl. co-reveal x 2 benchmarks x 2 languages x tau 1.5 and 2.0): 40 cells, 0 differ.
- Arm counts (n_samples, n_words, n_non_word, n_splice, n_duplicate) vs results/cp2-arms-*/summary_broken_words_v2.csv, tau 1.5 and 2.0: 32 cells, 0 differ.
- co-reveal k = 2 with the IFEval exclusion (n_samples, words, word_break, duplicate, loop_samples) vs checkpoint-1/tables/ksweep-k2/table37_descriptive.csv, MGSM and IFEval x 2 languages: 4 cells, 0 differ (IFEval es: 9.57 per 100 words).
- Task scores and their CI95 (table37.quality_scores, 10,000, seed 0) vs checkpoint-2/tables/scores.csv (arms) and checkpoint-1/tables/main/scores.csv (co-reveal k2-b16): 20 cells, 0 differ.
- Tokens per reveal forward (n_content / n_content_fwds, both languages) vs kept_tokens_per_reveal_fwd of results/cp2-arms-*/summary.csv: 8 cells, 0 differ (tolerance 1e-4).
- Plot 32 contrasts: 96 rows written to plots/data/contrasts.csv (paired bootstrap over item pairs, 10,000 resamples, seed 0; pooled stratified by benchmark; strict: no item dropped).
- Table 38: co-reveal has 0 shortfall steps in every cell (checked; 0 by construction).
- Word breaks counted from the per-word jsonl rows vs items.csv (IFEval exclusion applied), per benchmark x setting x language: 20 cells, 0 differ.
- Plot 34, co-reveal, es: 20,311 of 47,700 multi-token words had 2 or more pieces revealed in one forward.
- Plot 34, co-reveal, en: 1,691 of 3,778 multi-token words had 2 or more pieces revealed in one forward.
- Plot 34, one-per-word, es: 115 of 40,806 multi-token words had 2 or more pieces revealed in one forward.
- Plot 34, one-per-word, en: 5 of 3,654 multi-token words had 2 or more pieces revealed in one forward.
- Plot 34, random-paced, es: 13,374 of 43,387 multi-token words had 2 or more pieces revealed in one forward.
- Plot 34, random-paced, en: 1,008 of 3,446 multi-token words had 2 or more pieces revealed in one forward.
- Plot 34, no-adjacent-pair, es: 3,064 of 40,769 multi-token words had 2 or more pieces revealed in one forward.
- Plot 34, no-adjacent-pair, en: 170 of 3,074 multi-token words had 2 or more pieces revealed in one forward.
- Plot 34, shifted-boundary (placebo), es: 16,062 of 48,387 multi-token words had 2 or more pieces revealed in one forward.
- Plot 34, shifted-boundary (placebo), en: 1,155 of 3,566 multi-token words had 2 or more pieces revealed in one forward.
- Table 41 pool, one-per-word k = 2, es: 7,072 word breaks (non_word + splice, IFEval exclusion applied); 6 drawn with random.Random(0).sample over the pool sorted by (benchmark, item_id, context, word).
- Table 41 pool, one-per-word k = 2, en: 505 word breaks (non_word + splice, IFEval exclusion applied); 6 drawn with random.Random(0).sample over the pool sorted by (benchmark, item_id, context, word).
