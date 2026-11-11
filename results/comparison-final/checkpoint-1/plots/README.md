# Checkpoint 1 plots and tables 41-42 (rendered after the run)

The checkpoint 1 worker could not render plots 30, 31 and 34 or tables 41 and 42 (`RESULT.md`: "renderer not built yet (tier B)"). They were rendered afterwards on a laptop, CPU only, from the worker's committed results plus a CPU rescoring of the same Fast-dLLM v2 runs. The worker's `RESULT.md` is unchanged. **No human has reviewed any of this.** The broken-word metric is **unvalidated** (no human labels, table 36 absent).

Setup common to all files [measured]: NVIDIA L4, bf16. Fast-dLLM v2 7B at global batch 16 (finished rows `keep`), greedy, top-k x co-reveal at k = 1, 2, 4, 8 and threshold tau = 0.9, main items (MGSM 200, FLORES+ 962, IFEval 491 pairs). LLaDA-8B-Instruct at batch 1 on a 25% seeded subset (50 MGSM pairs, 240 FLORES+ pairs) at k = 1 and 4. Runs at commit b5d9364 (MGSM k = 1 at 6276f06); results committed at c42e19c. Word breaks = (non_word + splice) per 100 words, detector det2, Zipf tau 1.5, IFEval response-language exclusion (28 pairs) unless stated.

## How to regenerate

```
uv run --no-project --with matplotlib python results/comparison-final/checkpoint-1/plots/make_plots.py results [--analysis-root <worktree with the per-item rows>]
```

Without `--analysis-root` the script redraws the PNGs from the committed CSVs (worker tables, `plots/data/`). With it, it first rebuilds `plots/data/*.csv`, `tables/table41.*` and `tables/table42.*` from `results/cp1-main-*/items.csv` and `results/cp1-main-*/metrics/broken_words@2/*.jsonl` under that root. Those files are not in git; they were made by a CPU rescoring (`bench.py score --metric broken_words@2`, `bench.py rows`) of the same Fast-dLLM v2 runs in `../dllm-planners-analysis`. Bootstraps use numpy with seed 0.

## Checks against the worker's numbers

`data/checks.md` (written by the script) [measured]: every aggregate derived from the rescoring matches the worker's committed values exactly:
- 32 word-break descriptive cells (k = 1, 2, 4, 8 x 4 scopes x 2 languages) vs `tables/table37_descriptive.csv` and `tables/ksweep-k{2,8}/`.
- 30 per-cell counts vs `results/cp1-main-*/summary_broken_words_v2.csv`.
- 30 task scores vs `tables/main/scores.csv`.
- The 8 tau = 0.9 hand-arithmetic rows in `RESULT.md`.
- 15 tokens-per-forward values vs `results/cp1-main-*/summary.csv`.
- Word breaks summed from the per-word rows vs `items.csv` (30 cells).

No number differed. LLaDA has no per-item rows locally, so its values come only from `results/cp1-llada-*/summary_broken_words_v2.csv` and `tables/main/scores.csv`, without intervals.

## Files

| File | What it shows | Data source | Caveats |
|---|---|---|---|
| `plot30-word-breaks-vs-k.png` | Plot 30. Word breaks per 100 words vs k, Spanish vs English, per benchmark and pooled (word-weighted). LLaDA at k = 1 and 4 (MGSM, FLORES+) as hollow diamonds. tau = 0.9 as a star at its realized tokens per forward. | `data/word_breaks_per_cell.csv` (its point estimates equal the worker's descriptive tables); `data/cost_per_cell.csv` for the tau = 0.9 x position; LLaDA from `results/cp1-llada-*/summary_broken_words_v2.csv`. | CI95 = percentile bootstrap over items (pooled: stratified by benchmark), 10,000 resamples. These are descriptive per-cell intervals, not the table 37 paired contrast. LLaDA: different item set (25% subset), batch 1, no interval. **At k = 8 the word-break rate drops** because 77-80% of samples (pooled) are repetition loops: read it together with the next plot. |
| `plot30-repetition-vs-k.png` | Companion to plot 30. Duplicates per 100 words (with word breaks for scale) and the share of loop samples (duplicates ≥ 15% of words) vs k, plus tau = 0.9. | `tables/table37_descriptive.csv`, `tables/ksweep-k{2,8}/table37_descriptive.csv`; tau = 0.9 from `data/word_breaks_per_cell.csv`. | No intervals. That the k = 8 drop in word breaks comes from repeated text replacing broken words is a hypothesis (as in `RESULT.md`). |
| `plot31-score-relative-vs-k.png` | Plot 31. Score / score at k = 1, per benchmark (MGSM exact match, FLORES+ corpus chrF++, IFEval prompt-level strict), Spanish vs English, with tau = 0.9 at its realized tokens per forward and LLaDA k = 4 / k = 1. The k = 1 scores are printed in each panel. | `data/score_relative.csv`; LLaDA from `tables/main/scores.csv`. | Descriptive. CI95 of the ratio: paired bootstrap over items (the same resampled items in both settings), 10,000 resamples. LLaDA: subset, no interval. |
| `plot34-mechanism.png` | Plot 34. Word breaks per 100 multi-token words by the largest number of the word's pieces revealed in the same forward (1, 2, 3+), Spanish vs English, at k = 4, with k = 2 and tau = 0.9 as contrasts. | `data/mechanism.csv`, from the per-word rows (`reveal_fwds`). | Observational: words revealed together also differ in length, position and confidence, so this is not a causal estimate [hypothesis about confounding]. English bins have few words (e.g. 519 at k = 4, 3+), so the intervals are wide. CI95 = bootstrap over samples, 2,000 resamples. At k = 1 every word is in bin 1. |
| `table37-forest.png` | Forest plot of table 37: the Spanish-minus-English rise in word breaks from k = 1 to 4, pooled (decision, label Yes, unvalidated) and per benchmark (descriptive). 95% (thin) and 90% (thick) CIs, margin ±1 shaded. Two pooled sensitivities: Zipf tau 2.0, and the old all-subtype metric without exclusion. | `tables/table37.csv`, `tables/table37-tau2.0/table37.csv`, `tables/table37-all/table37.csv` (worker). | Only the pooled row carries the label. The sensitivities are not the decision. |
| `../tables/table41.md`, `../tables/table41.csv` | Table 41. Six random word breaks per language at k = 4: word, subtype (splice donor), tokens, the forward that revealed each token, and context. Drawn with `random.Random(0).sample` from all k = 4 word breaks (23,958 es, 1,647 en). | Per-word rows (`metrics/broken_words@2/*k4-b16*.jsonl`). | Examples only, not evidence of a rate. Flags are unvalidated. |
| `../tables/table42.md`, `../tables/table42.csv` | Table 42. The tau = 0.9 cell, Spanish vs English, per benchmark and pooled: word breaks per 100 words [CI95], score [CI95], tokens per forward, forwards per output word. k = 1 and k = 4 rows added for reference. | `data/word_breaks_per_cell.csv`, `tables/main/scores.csv`, `data/cost_per_cell.csv`. | Word breaks here **include** the IFEval exclusion, unlike the worker's tau = 0.9 hand rows in `RESULT.md` (which match `data/tau09_no_exclusion.csv`). Tokens per forward = content tokens / distinct forwards that revealed one. Forwards per word = (decode + commit) / output words. Both are per-row counts in a batch-16 run and can depend on the batch. Not computed: wall clock, FLOP-weighted cost, a paired es-en contrast for tau = 0.9, and a pooled score (the three metrics differ). |
| `data/*.csv`, `data/checks.md` | Cell-level aggregates behind the plots and the check log. | As above. | Aggregates only; no item text. |

## Observations (descriptive; not reviewed by a human)

- [measured] tau = 0.9 realizes 1.59 (es) and 1.64 (en) tokens per forward pooled, against 3.53 / 3.52 at k = 4. Its word-break rate (es 2.53 [2.27, 2.82], en 0.15 [0.10, 0.21] per 100 words) is close to k = 1 (es 2.36, en 0.14).
- [measured] At k = 4, Spanish multi-token words with 3 or more pieces revealed in one forward break at 81.4 per 100 [74.5, 87.6]. Words with no co-revealed pieces break at 31.1 [25.7, 36.5]. English: 54.5 [32.5, 83.1] vs 21.4 [10.7, 35.1]. The ordering also holds at k = 2. At tau = 0.9 all bins are about 2.5 to 12 per 100. Why this happens is not established [hypothesis: co-revealing pieces of the same word causes breaks; confounded, see the caveat for plot 34].
