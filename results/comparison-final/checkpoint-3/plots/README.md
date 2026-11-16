# Checkpoint 3 plots 33 and 34, table 39, PARD vs threshold and word breaks vs score (rendered after the run)

The checkpoint 3 worker did not render plot 33, table 39 or the paired contrasts (`RESULT.md`, "Absent cells": "no script (tier B); the humans render them after the checkpoint"). They were rendered afterwards on a laptop, CPU only, from the per-item and per-word rows of the same runs. The worker's `RESULT.md` is unchanged. **No human has reviewed any of this.** The word-break metric is **unvalidated** (no human labels, table 36 absent). Research note: `vault/10-research/investigations/2026-11-15-checkpoint3-plots.md`.

Setup common to all files [measured]: NVIDIA L4, bf16, greedy. Fast-dLLM v2 7B and Qwen2.5-7B-Instruct at global batch 16 (finished rows `keep`); LLaDA-8B-Instruct at batch 1 on a 25% seeded subset. Main items: MGSM 200, IFEval 491 and FLORES+ 962 pairs, Spanish and English.

| Cells | Checkpoint | Machine and commit |
|---|---|---|
| one-per-word and random-paced at k = 4 and 8 (`k4-gopw-b16`, `k4-grp-b16`, `k8-gopw-b16`, `k8-grp-b16`), PARD τ = 0.9 (`ptau0.9-b16`), Qwen2.5-7B (`ar-gen-b16`) | 3 | Franco's VM, c1f400e |
| one-per-word, random-paced, no-adjacent-pair and shifted-boundary at k = 2 | 2 | Franco's VM, bebc986 |
| co-reveal k = 1, 2, 4, 8 and threshold τ = 0.9 (Fast-dLLM v2); LLaDA k = 1 and 4 | 1 | Ciro's VM, b5d9364 (MGSM k = 1 at 6276f06) |

The checkpoint 1 and 2 cells were not rerun. **Token identity across the VMs was not measured** (same GPU model, driver, torch, CUDA and transformers), so part of any difference between a checkpoint 3 cell and a checkpoint 1 reference could come from the machine [hypothesis]. Word breaks = (non_word + splice) per 100 words, detector det2, Zipf τ 1.5 (τ 2.0 as a sensitivity in the PARD table), with the IFEval response-language exclusion (28 pairs); scores on all items. Everything is descriptive: no label, no Holm.

## How to regenerate

```
uv run --with matplotlib python results/comparison-final/checkpoint-3/plots/make_plots.py results [--rows-root <checkout with results/cp3-*, cp2-arms-*, cp1-llada-*> --cp1-root <checkout with results/cp1-main-*>]
```

Without the roots the script redraws the PNGs from `plots/data/`. With them, it first rebuilds `plots/data/*.csv`, `plots/data/checks.md`, `tables/table39.*` and `tables/pard_vs_threshold.*` from these files, none in git:
- `results/cp3-{dllm-mgsm,dllm-ifeval,ar-mgsm,ar-ifeval,ar-flores}/items.csv` and `metrics/broken_words@2/*.jsonl` (this checkpoint, Franco's VM);
- `results/cp2-arms-{mgsm,ifeval}/items.csv` (checkpoint 2);
- `results/cp1-llada-{mgsm,flores}/items.csv` (LLaDA; used for its forwards per word, counted in the loop);
- `results/cp1-main-{mgsm,flores,ifeval}/items.csv` and `metrics/broken_words@2/*.jsonl` (checkpoint 1, the references).

The rendering on 2026-11-15 used `dllm-planners` as `--rows-root` and `dllm-planners-analysis` as `--cp1-root`. Bootstraps use numpy with seed 0. The script reuses `src/dllm_planners/analysis` (`items`, `table37`, `contrasts`).

## Checks against the committed numbers

`data/checks.md` (written by the script) [measured]: every check matched, 0 differences:
- checkpoint 3 counts vs `results/cp3-*/summary_broken_words_v2.csv` at τ 1.5 and 2.0 (52 cells);
- word breaks and words without the exclusion vs the worker's hand arithmetic in `RESULT.md` (MGSM, IFEval, their union and the Qwen table; 80 cells);
- scores and their CI95 vs `checkpoint-3/tables/scores.csv`, `checkpoint-1/tables/main/scores.csv` and `checkpoint-2/tables/scores.csv` (80 cells);
- the reference cells vs the committed checkpoint 1 and 2 tables: word breaks with the exclusion (`table37_descriptive.csv`, `ksweep-k{2,8}/`, `table42.csv`, `checkpoint-2/plots/data/contrasts.csv`), forwards per word (`checkpoint-1/plots/data/cost_per_cell.csv`, `checkpoint-2/tables/table38.csv`) and the LLaDA counts (`results/cp1-llada-*/summary_broken_words_v2.csv`);
- the same item ids in every compared Fast-dLLM v2 and Qwen cell (MGSM 200, IFEval 491, FLORES+ 962 per language);
- tokens per reveal forward vs `results/cp3-*/summary.csv`;
- word breaks counted from the per-word rows vs `items.csv` for the plot 34 cells.

## Files

| File | What it shows | Data source | Caveats |
|---|---|---|---|
| `plot33-frontier.png` | Plot 33. Word breaks per 100 words (top row) and score (bottom row) vs (decode + commit) forwards per output word, one column per benchmark (MGSM, IFEval, FLORES+), Spanish and English in two colours. Curves: co-reveal k = 1, 2, 4, 8; one-per-word and random-paced k = 2, 4, 8. Single points: no-adjacent-pair and shifted-boundary k = 2, threshold τ = 0.9, PARD τ = 0.9, LLaDA k = 1 and 4 (hollow, no CI), Qwen2.5-7B. | `data/cells.csv` | x on a log scale; word breaks on a symmetric-log scale (linear on [0, 0.05]). Forwards per word: sum of `nfe_gen` over sum of `out_words`, all items, prefill out; Qwen counts one forward per generated token; forward counts are per row in a batch-16 run (LLaDA at batch 1). FLORES+ has only the co-reveal sweep, τ = 0.9, LLaDA and Qwen. CI95: percentile bootstrap over the cell's items, 10,000 resamples, seed 0 (word breaks as a ratio of sums; scores as `scores.csv`). |
| `wb-vs-score.png` | Word breaks per 100 words vs score per cell: the checkpoint 3 cells (k = 4, 8, PARD), their checkpoint 1 references (co-reveal k = 4, 8, threshold τ = 0.9, hollow) and Qwen2.5-7B, MGSM and IFEval. | `data/cells.csv` | Symmetric-log x axis. Same CIs as plot 33. Same kind of figure as the compendium's for checkpoints 1 and 2. |
| `plot34-breaks-by-bin.png` | Plot 34 per cell, stacked form: per cell and language, multi-token words (MGSM + IFEval) split by the largest number of their pieces revealed in one forward (1, 2, 3+); each segment is the bin's word breaks per 100 multi-token words of the whole cell, so the segments add up to the cell's rate and are weighted by the bin's size; the number in a segment is the bin's share of words. | `data/breaks_by_bin.csv`, from the per-word rows (`reveal_fwds`) | Observational, not causal: words revealed together also differ in length, position and confidence [hypothesis about confounding, as in checkpoints 1 and 2]. No CI. |
| `../tables/table39.md`, `../tables/table39.csv` | Table 39. Qwen2.5-7B scores [CI95] and word breaks per 100 words [CI95] per benchmark and language, next to Fast-dLLM v2 k = 1 and threshold τ = 0.9 (checkpoint 1). | `data/cells.csv` | Word breaks with the exclusion (the worker's RESULT.md gives Qwen's rates without it). Qwen's word breaks come from an AR model and are what the detector flags without any parallel reveal; whether they are real breaks is unknown without human labels. |
| `../tables/pard_vs_threshold.md`, `../tables/pard_vs_threshold.csv` | PARD minus threshold τ = 0.9: paired contrast over item pairs, word breaks (τ 1.5 and 2.0; MGSM + IFEval stratified by benchmark, and per benchmark) and score in percentage points (per benchmark), Spanish and English. | items rows of both cells | Paired percentile bootstrap, 10,000 resamples, seed 0; the two cells ran on different VMs. No Holm, no label. |
| `data/*.csv`, `data/checks.md` | Cell-level aggregates behind the plots and the check log. | As above. | Aggregates only; no item text. |
