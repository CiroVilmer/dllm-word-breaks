Table 37 (carried over from checkpoint 1, not recomputed here): Spanish minus English rise in word breaks per 100 words from k = 1 to k = 4, pooled = **+7.75**, 95% CI [+6.50, +9.04], label **Yes**, validation status **unvalidated** (no human labels). Checkpoint 3 (descriptive): Spanish word breaks per 100 words on MGSM + IFEval, k = 4: co-reveal 10.51, one-per-word 3.52, random-paced 7.98; PARD 0.93 vs threshold τ = 0.9 3.55.

Checkpoint 3 of the comparison experiment covers three parts: the frontier of `one-per-word` and `random-paced` at k = 4 and 8, PARD, and the Qwen2.5-7B AR anchor. Measured on Franco's GCP L4 VM (NVIDIA L4, driver 580.178.04, 23034 MiB, bf16), branch `cv/exp-comparison-cp3`, commit `c1f400e` (clean in every manifest). One launch, from 2026-11-14T17:40:54Z to about 2026-11-15T09:00Z. GPU jobs took 14.64 L4-hours (see COST.md). Every number below was measured by this worker unless it is marked sourced or hypothesis. **No human has reviewed any of it.** Everything in this checkpoint is descriptive: checkpoint 1's table 37 is the only label.

## Tables

### Setup

- **Model.** Fast-dLLM v2 7B (`fast-dllm-v2-7b`): block 32, sub-block 8, sub-block cache on, greedy, stop at `<|im_end|>`. Batched engine, **batch 16 in every cell**, finished rows `keep`. Masked positions are assigned to words by R3 (`tokenization/predicted_words.py`).
- **Frontier cells:** top-k x `one-per-word` and top-k x `random-paced` (ADR-0014) at k = 4 and k = 8.
- **PARD cell:** count rule `threshold-prefix` x `co-reveal`, **τ = 0.9**. Source: 2607.24306 §5.2, "Following their default configurations, we use τc=0.9 for Fast-dLLM v2 and SDAR". App. D.3 repeats "Fast-dLLM v2 and SDAR use τc=0.9". §5 also states block 32 and "default sub-block inference strategy with sub-block size 8" [fuente: arXiv HTML of 2607.24306, read by this worker through WebFetch, which returned quoted sentences; no human checked them]. The paper does not state the cache setting for Fast-dLLM v2. Here the sub-block cache is on, as in every other cell.
- **AR anchor:** Qwen2.5-7B-Instruct (`qwen2.5-7b-instruct-ar`, revision `a09a3545…`), paired with `fast-dllm-v2-7b` (Fast-dLLM v2's rendered prompt ids, stop `[151645]`). Greedy, HF `generate` with KV cache, static left-padded batches of **16**, bf16 (manifest `dtype: torch.bfloat16`).
- **Items.** All main items, both languages in one file, as in checkpoints 1 and 2:
  - MGSM: 200 pairs, `datasets/mgsm-cot-0shot-v1-main.jsonl` (sha256 `bfc5338b…`), cap 512;
  - IFEval / IFEval_es: 491 pairs, `datasets/ifeval-v1-main.jsonl` (sha256 `b9c31f09…`), cap 1280;
  - FLORES+ (Qwen only): 962 pairs, `datasets/gated/flores-plus-devtest-v1-main.jsonl` (sha256 `8b40adb4…`), cap 128.
  - The sha256s match checkpoints 1 and 2. No `--limit`; no item was cut.
- **Specs:** `configs/experiments/cp3-dllm-{mgsm,ifeval}.yaml` and `cp3-ar-{mgsm,ifeval,flores}.yaml`.
- **Outputs:** `results/cp3-*/` (`report.json`, `summary.csv`, `summary_broken_words_v2.csv`, `items.csv`, `metrics/`). Run directories: `runs/cp3-dllm-{mgsm,ifeval}-fast-dllm-v2-7b-{k4-gopw,k4-grp,k8-gopw,k8-grp,ptau0.9}-b16-s0/` and `runs/cp3-ar-{mgsm,ifeval,flores}-qwen2.5-7b-instruct-ar-ar-gen-b16-s0/`.
- **Not rerun** (as the prompt orders):
  - co-reveal at k = 1, 2, 4, 8 and threshold τ = 0.9: checkpoint 1, `results/cp1-main-{mgsm,ifeval}/`, Ciro's VM;
  - `one-per-word` and `random-paced` at k = 2: checkpoint 2, `results/cp2-arms-{mgsm,ifeval}/`.
  - Their numbers below come from those committed files. Their run directories are not on this VM.

### Word breaks per 100 words (descriptive)

- **Definition.** Word breaks = non_word + splice (spec-final §2.6, detector det2); duplicates are not word breaks. Rate = 100 x (n_non_word + n_splice) / n_words.
- **Arithmetic.** Hand arithmetic on the counts of `summary_broken_words_v2.csv`, as in checkpoints 1 and 2. There is no interval. As a check, every τ 1.5 rate equals `non_word_per_100_words + splice_per_100_words` of the same CSV row, to the third decimal.
- **The rates include the IFEval items that ask for another response language** (no exclusion), so the reference rates here differ from table 37's descriptive rows, which apply the exclusion.
- Zipf threshold 1.5 is primary; 2.0 is the sensitivity. Counts are in parentheses.

MGSM (200 items per language):

| Cell | es, τ 1.5 | en, τ 1.5 | es, τ 2.0 | en, τ 2.0 |
|---|---|---|---|---|
| co-reveal k = 4 (checkpoint 1) | 7.237 (1,519 / 20,988) | 0.335 (80 / 23,901) | — | — |
| one-per-word k = 4 | 1.784 (397 / 22,251) | 0.050 (11 / 22,119) | 2.099 (467) | 0.104 (23) |
| random-paced k = 4 | 5.818 (1,347 / 23,152) | 0.361 (83 / 22,964) | 6.393 (1,480) | 0.392 (90) |
| co-reveal k = 8 (checkpoint 1) | 3.997 (610 / 15,263) | 0.421 (79 / 18,786) | — | — |
| one-per-word k = 8 | 0.873 (172 / 19,702) | 0.202 (41 / 20,298) | 1.000 (197) | 0.222 (45) |
| random-paced k = 8 | 3.797 (611 / 16,092) | 0.701 (141 / 20,117) | 3.983 (641) | 0.711 (143) |
| threshold τ = 0.9 (checkpoint 1) | 0.873 (217 / 24,847) | 0.027 (7 / 26,078) | — | — |
| PARD τ = 0.9 | 0.214 (47 / 21,983) | 0.012 (3 / 24,836) | 0.309 (68) | 0.052 (13) |

IFEval (491 items per language):

| Cell | es, τ 1.5 | en, τ 1.5 | es, τ 2.0 | en, τ 2.0 |
|---|---|---|---|---|
| co-reveal k = 4 (checkpoint 1) | 10.866 (20,605 / 189,624) | 0.794 (1,743 / 219,560) | — | — |
| one-per-word k = 4 | 3.679 (8,643 / 234,917) | 0.201 (444 / 220,395) | 3.854 (9,053) | 0.320 (705) |
| random-paced k = 4 | 8.211 (17,906 / 218,068) | 0.665 (1,477 / 222,117) | 8.576 (18,701) | 0.796 (1,768) |
| co-reveal k = 8 (checkpoint 1) | 1.241 (2,412 / 194,332) | 0.144 (312 / 217,054) | — | — |
| one-per-word k = 8 | 0.750 (1,851 / 246,759) | 0.016 (36 / 222,131) | 0.822 (2,029) | 0.017 (37) |
| random-paced k = 8 | 2.282 (5,511 / 241,466) | 0.184 (420 / 228,283) | 2.376 (5,738) | 0.188 (430) |
| threshold τ = 0.9 (checkpoint 1) | 4.038 (5,442 / 134,780) | 0.652 (847 / 129,932) | — | — |
| PARD τ = 0.9 | 1.059 (1,321 / 124,694) | 0.619 (747 / 120,741) | 1.157 (1,443) | 0.685 (827) |

Checkpoint 1 references at τ 2.0 are left blank: I did not recompute them. They are in the same CSVs.

Union of MGSM and IFEval, τ 1.5 (100 x summed word breaks / summed words; hand arithmetic):

| Cell | es | en |
|---|---|---|
| co-reveal k = 4 (checkpoint 1) | 10.505 (22,124 / 210,612) | 0.749 (1,823 / 243,461) |
| one-per-word k = 4 | 3.515 (9,040 / 257,168) | 0.188 (455 / 242,514) |
| random-paced k = 4 | 7.982 (19,253 / 241,220) | 0.637 (1,560 / 245,081) |
| co-reveal k = 8 (checkpoint 1) | 1.442 (3,022 / 209,595) | 0.166 (391 / 235,840) |
| one-per-word k = 8 | 0.759 (2,023 / 266,461) | 0.032 (77 / 242,429) |
| random-paced k = 8 | 2.377 (6,122 / 257,558) | 0.226 (561 / 248,400) |
| threshold τ = 0.9 (checkpoint 1) | 3.545 (5,659 / 159,627) | 0.547 (854 / 156,010) |
| PARD τ = 0.9 | 0.933 (1,368 / 146,677) | 0.515 (750 / 145,577) |

The k = 2 points of the frontier are checkpoint 2's (RESULT.md of checkpoint 2, union τ 1.5): es co-reveal 9.074, one-per-word 4.703, random-paced 8.053.

### Repetition: duplicates per 100 words (descriptive, τ 1.5, no IFEval exclusion)

`duplicate_per_100_words` of `summary_broken_words_v2.csv`. The loop-sample rate is not given: `table37.py table` leaves arm, PARD and AR cells out.

| Cell | MGSM es | MGSM en | IFEval es | IFEval en |
|---|---|---|---|---|
| co-reveal k = 4 (checkpoint 1) | 11.912 | 7.535 | 35.538 | 27.343 |
| one-per-word k = 4 | 15.469 | 3.685 | 41.556 | 27.332 |
| random-paced k = 4 | 15.359 | 3.810 | 37.868 | 27.139 |
| co-reveal k = 8 (checkpoint 1) | 59.890 | 38.694 | 90.102 | 83.058 |
| one-per-word k = 8 | 62.684 | 37.275 | 87.183 | 85.089 |
| random-paced k = 8 | 53.194 | 39.464 | 85.316 | 81.681 |
| threshold τ = 0.9 (checkpoint 1) | 0.378 | 0.046 | 2.052 | 0.373 |
| PARD τ = 0.9 | 0.118 | 0.056 | 1.446 | 0.137 |

**Reading caution.** At k = 8, every cell has 37 to 90 duplicates per 100 words: most outputs are repetition loops. Repeated words are real words, so the detector does not count them as word breaks. The low k = 8 word-break rates therefore do not mean well-formed text. MGSM scores at k = 8 are at most 0.075 (below).

### Task scores with intervals (descriptive)

- **Source.** `tables/scores.csv` (`table37.py scores` on the five cp3 `items.csv`). MGSM is flexible-extract exact match; IFEval is prompt-level strict; FLORES+ is corpus chrF++.
- **Interval.** Mean over items with a percentile bootstrap CI95 over the cell's items (10,000 resamples, seed 0). These are per-cell intervals, not paired contrasts.
- **References** come from checkpoint 1's `tables/main/scores.csv`.

| Cell | MGSM es | MGSM en | IFEval es | IFEval en |
|---|---|---|---|---|
| co-reveal k = 4 (checkpoint 1) | 0.120 [0.075, 0.165] | 0.415 [0.345, 0.485] | 0.305 [0.265, 0.346] | 0.424 [0.381, 0.466] |
| one-per-word k = 4 | 0.165 [0.115, 0.220] | 0.435 [0.365, 0.505] | 0.289 [0.249, 0.330] | 0.440 [0.397, 0.483] |
| random-paced k = 4 | 0.170 [0.120, 0.225] | 0.425 [0.355, 0.495] | 0.289 [0.251, 0.330] | 0.438 [0.395, 0.483] |
| co-reveal k = 8 (checkpoint 1) | 0.005 [0.000, 0.015] | 0.050 [0.020, 0.080] | 0.193 [0.159, 0.228] | 0.291 [0.253, 0.332] |
| one-per-word k = 8 | 0.010 [0.000, 0.025] | 0.065 [0.035, 0.100] | 0.234 [0.198, 0.273] | 0.299 [0.259, 0.338] |
| random-paced k = 8 | 0.005 [0.000, 0.015] | 0.075 [0.040, 0.110] | 0.226 [0.189, 0.265] | 0.301 [0.263, 0.342] |
| threshold τ = 0.9 (checkpoint 1) | 0.520 [0.450, 0.590] | 0.730 [0.665, 0.790] | 0.479 [0.434, 0.523] | 0.640 [0.597, 0.682] |
| PARD τ = 0.9 | 0.635 [0.565, 0.700] | 0.835 [0.780, 0.885] | 0.517 [0.475, 0.562] | 0.654 [0.611, 0.697] |

### Realized tokens per forward and decode time (descriptive)

- **Tokens per forward** come from `summary.csv`, which pools es and en per cell:
  - `kept_tokens_per_reveal_fwd` = kept tokens / forwards that revealed at least one kept token (realized parallelism);
  - `generated_tokens_per_decode_nfe` = generated tokens / decode NFE (a cost reading).
- **Decode time** = mtime of the run's `samples/` minus mtime of its `manifest.json`.
- Checkpoint 1 times were measured on Ciro's VM (same GPU model, driver, torch and transformers versions), so those ratios cross VMs.

| Cell | MGSM kept tok / reveal fwd | MGSM gen tok / decode NFE | IFEval kept tok / reveal fwd | IFEval gen tok / decode NFE | MGSM decode s | IFEval decode s |
|---|---|---|---|---|---|---|
| co-reveal k = 4 (checkpoint 1) | 3.523 | 3.959 | 3.546 | 3.987 | 719 | 5,419 |
| one-per-word k = 4 | 3.319 | 3.705 | 3.271 | 3.642 | 855 | 7,047 |
| random-paced k = 4 | 3.287 | 3.665 | 2.971 | 3.274 | 922 | 9,547 |
| co-reveal k = 8 (checkpoint 1) | 6.327 | 7.885 | 6.372 | 7.956 | 524 | 3,818 |
| one-per-word k = 8 | 5.945 | 7.300 | 5.889 | 7.216 | 666 | 5,356 |
| random-paced k = 8 | 5.405 | 6.497 | 4.970 | 5.881 | 1,042 | 9,727 |
| threshold τ = 0.9 (checkpoint 1) | 2.004 | 2.134 | 1.624 | 1.708 | 1,369 | 7,565 |
| PARD τ = 0.9 | 1.973 | 2.097 | 1.464 | 1.533 | 1,158 | 6,855 |

- **Shortfall.** Per item, `items.csv` holds `requested_total`, `shortfall_steps` and `shortfall_positions` for every arm row (2,000 MGSM and 4,910 IFEval rows over the five cells). No allowed script sums them per cell (that summary is table 38, tier B). The arms' lower tokens per forward compared with co-reveal at the same k is the realized effect of revealing fewer than k tokens on some steps. That reading is a hypothesis: the shortfall columns were not summed.
- **Decode time and output length.** random-paced took longer than one-per-word at the same k although it realized similar or lower tokens per forward. That it produces longer outputs is a hypothesis: output lengths were not summed.

### Qwen2.5-7B-Instruct AR anchor (the numbers of table 39; descriptive)

Word breaks per 100 words are hand arithmetic from `results/cp3-ar-*/summary_broken_words_v2.csv` (IFEval with no response-language exclusion). Scores are from `tables/scores.csv`.

| Benchmark | es word breaks, τ 1.5 | en word breaks, τ 1.5 | es, τ 2.0 | en, τ 2.0 | dup/100 es | dup/100 en | score es | score en |
|---|---|---|---|---|---|---|---|---|
| MGSM (200 items) | 0.048 (9 / 18,758) | 0.029 (7 / 24,398) | 0.123 (23) | 0.061 (15) | 0.352 | 0.033 | 0.755 [0.695, 0.815] | 0.790 [0.730, 0.845] |
| IFEval (491 items) | 1.146 (962 / 83,940) | 0.611 (577 / 94,454) | 1.315 (1,104) | 0.695 (656) | 0.798 | 0.800 | 0.662 [0.619, 0.703] | 0.741 [0.703, 0.780] |
| FLORES+ (962 items; chrF++) | 0.375 (85 / 22,643) | 0.095 (21 / 22,144) | 0.442 (100) | 0.140 (31) | 0.022 | 0.023 | 50.18 [49.46, 50.89] | 55.12 [54.19, 56.04] |

- **Score definitions.** MGSM is flexible-extract EM; IFEval is prompt-level strict; FLORES+ is corpus chrF++ with a bootstrap CI95 over items. Each score is a per-cell interval.
- **Qwen's word breaks are not zero.** On IFEval es, Qwen's rate (1.15) is about PARD's (1.06). These breaks cannot come from parallel reveal, since Qwen decodes one token per forward. So about 1 per 100 words is what the detector flags on an AR model's Spanish IFEval output. Whether those flags are real non-words, names, code or detector errors is unknown without human labels (table 36 is absent) [hypothesis].
- **Comparisons.** As the prompt says, the dLLM vs AR comparison comes from the literature: these numbers are an anchor, not a contrast.

### What the numbers show (measured, descriptive; n = 200 MGSM and 491 IFEval pairs; no interval on word breaks; no paired contrast)

- **one-per-word, Spanish.** It has the fewest word breaks at every k. The union rate falls from 4.70 (k = 2, checkpoint 2) to 3.52 (k = 4) and 0.76 (k = 8). Co-reveal goes 9.07, 10.51, 1.44 at the same k.
- **random-paced, Spanish.** It sits between the two at k = 4 (7.98). At k = 8 it is above co-reveal (2.38 vs 1.44).
- **English.** Every rate stays below 1 per 100 words.
- **random-paced at k = 8, per benchmark.** It is above co-reveal on IFEval es (2.28 vs 1.24) and slightly below it on MGSM es (3.80 vs 4.00).
- **τ 2.0.** On both benchmarks and in both languages, one-per-word stays below random-paced at k = 4 and 8. The checkpoint 1 references at τ 2.0 were not recomputed here.
- **k = 8 is degenerate in every cell.** There are 37 to 90 duplicates per 100 words. MGSM scores are 0.005 to 0.075. IFEval scores are 0.19 to 0.30, against 0.48 to 0.65 for the threshold rules. The low k = 8 word-break rates go with repetition loops, not with clean text (see the reading caution above).
- **Scores at k = 4.** The arms' CI95 overlap co-reveal's on both benchmarks and in both languages. The point estimates are 0.165 / 0.170 vs 0.120 on MGSM es.
- **PARD vs threshold τ = 0.9:**
  - Spanish word breaks: MGSM 0.21 vs 0.87, IFEval 1.06 vs 4.04, union 0.93 vs 3.55.
  - English: 0.01 vs 0.03 (MGSM) and 0.62 vs 0.65 (IFEval).
  - Scores: every PARD point estimate is higher than threshold's. All four pairs of per-cell CI95s overlap; the narrowest overlap is MGSM en (0.835 [0.780, 0.885] vs 0.730 [0.665, 0.790]). These are not paired intervals.
  - Cost: PARD realized slightly fewer tokens per decode forward (MGSM 2.10 vs 2.13; IFEval 1.53 vs 1.71).
  - PARD's IFEval outputs hold fewer words than threshold's (124,694 vs 134,780 in es).
- **What would change this reading:**
  - paired arm − co-reveal and PARD − threshold intervals (not computed here) that include 0;
  - reference cells whose tokens would differ if rerun on this VM (the reuse was not re-measured);
  - human labels showing that the detector's breaks are not real breaks (table 36 is absent).
- **Hypothesis, not tested:** PARD cuts Spanish breaks because it reveals only a left-contiguous prefix, so the pieces of a word are revealed left to right.

### Table 37 (decision; carried over from checkpoint 1, not recomputed)

From `results/comparison-final/checkpoint-1/tables/table37.md`:

| Scope | Estimate | 90% CI | 95% CI | Pairs | Label | Validation |
|---|---|---|---|---|---|---|
| pooled | +7.75 | [+6.69, +8.84] | [+6.50, +9.04] | 1625 | Yes | es: unvalidated, en: unvalidated |
| mgsm | +6.26 | [+5.13, +7.48] | [+4.95, +7.73] | 200 | | es: unvalidated, en: unvalidated |
| flores | +7.61 | [+7.11, +8.11] | [+7.01, +8.21] | 962 | | es: unvalidated, en: unvalidated |
| ifeval | +7.82 | [+6.48, +9.22] | [+6.26, +9.49] | 463 | | es: unvalidated, en: unvalidated |

No checkpoint 3 cell enters table 37. It could not be re-rendered here: checkpoint 1's `items.csv` files are gitignored and not on this VM.

### Table 36

absent: no human labels (`results/comparison-final/human_labels/` does not exist). Recall: not estimated.

### Tables 35, 40, 43 (final versions unchanged)

No checkpoint 3 job changes them. The final versions are checkpoint 0's: `results/comparison-final/checkpoint-0/tables/35.md`, `table40.md` and `table43.md`.

## Plots

none. Plot 33 (frontier) is absent: no script (tier B); the humans render it after the checkpoint.

## Deviations and choices

1. **Specs.** None existed, so I wrote all five:
   - `configs/experiments/cp3-dllm-{mgsm,ifeval}.yaml` and `cp3-ar-{mgsm,ifeval,flores}.yaml`, each copied from `cp1-main-{mgsm,ifeval,flores}.yaml`: same `-main` dataset (both languages in one file), `max_new_tokens` and `seeds: [0]`;
   - batch 16 (`engine: batched` for Fast-dLLM v2, `engine: hf-generate` for Qwen);
   - cell order inside each Fast-dLLM v2 spec, as the prompt orders: `one-per-word` k4, `random-paced` k4, `one-per-word` k8, `random-paced` k8, PARD;
   - slugs: `k4-gopw-b16`, `k4-grp-b16`, `k8-gopw-b16`, `k8-grp-b16`, `ptau0.9-b16`, `ar-gen-b16`;
   - all five passed `bench.py plan` with "no problems" before the first GPU job.
2. **Batch of every cell: 16.** That covers the 10 Fast-dLLM v2 cells (finished rows `keep`, the bench default; manifest `batch_size: 16`, `finished_rows: keep`) and the 3 Qwen cells (static batches of 16, manifest `batch_size: 16`). The reused reference cells (checkpoints 1 and 2) are also batch 16.
3. **PARD τ.** I used 0.9.
   - Source: 2607.24306 §5.2, "Following their default configurations, we use τc=0.9 for Fast-dLLM v2 and SDAR", and App. D.3. I read them in the arXiv HTML through WebFetch, which returns sentences quoted by a helper model, not the PDF. `fetch_literature.py` takes no arguments and downloads the whole paper list, so I did not run it.
   - The paper does not say whether a KV cache was on for Fast-dLLM v2. The sub-block cache is on here, as in every cell, which may differ from the paper.
   - The scan is over the active sub-block's masked positions (ADR-0014; that the paper scans the sub-block and not the block is a hypothesis recorded there).
4. **References not rerun.** co-reveal k = 4 and 8 and threshold τ = 0.9 come from checkpoint 1 (Ciro's VM); `one-per-word` and `random-paced` at k = 2 come from checkpoint 2.
   - Checked [measured]: the dataset sha256s match; `git diff b5d9364 c1f400e` is empty for `src/dllm_planners/{decoding,models,tokenization,bench}`, `uv.lock` and `configs/models.yaml`.
   - Not checked: that this VM would give the reference cells the same tokens [hypothesis, not measured]; that the canonical batches hold the same items (deterministic given dataset and tokenizer [hypothesis]).
5. **Branch and commit.** I created branch `cv/exp-comparison-cp3` (same initials as the checkpoint 1 and 2 branches) and committed the five specs (`c1f400e`) **before** the first GPU job. All 13 cell manifests record `git_sha c1f400e` with `dirty: false` (checked: no manifest contains `"dirty": true`). No other code changed. No result is committed.
6. **Word-break arithmetic.** It is done by hand on aggregate counts, as the prompt asks, and includes the IFEval response-language items. The union rows are mine. Checkpoint 1's τ 2.0 reference rates are not recomputed (they are in the same CSVs).
7. **Table 39.** The prompt asks for Qwen's scores and word breaks per benchmark and language (table 39), and also says table 39 has no script and must be reported absent. I resolved it this way: the numbers are in the Qwen table above (hand arithmetic plus `tables/scores.csv`), and the rendered table 39 is listed as absent.
8. **Qwen dtype.** The cp3 AR specs have no `dtype` key (the default `auto`, as in the cp1 specs). It resolved to bf16 (manifest `dtype: torch.bfloat16`).
9. **Qwen download.** The `cp3-download-qwen` job (`download_models.py qwen2.5-7b-instruct-ar`, through `job.sh --gpu`) found the snapshot already in the HF cache at the pinned revision (15.24 GB, 14 files) and took 2 s. Checkpoint 2's COST.md said Qwen was not in this VM's cache. That was inferred from tokenizer-test skips; I did not establish why the two disagree.
10. **Tests (CPU only; no GPU test is required in checkpoint 3), all at commit `c1f400e`:**
    - `uv run pytest -q tests/unit/test_threshold_prefix.py tests/integration/test_arms_check_c.py tests/unit/test_bench_spec_ar_engine.py`: 48 passed;
    - `uv run pytest -q tests/unit`: 1432 passed, 26 skipped, 0 failed;
    - `uv run ruff check .`: all checks passed.
    - Skip reasons: the permission checker denied `uv run pytest -q tests/unit -rs`, so I could not print them. Checkpoint 2 listed 27 skips, all tokenizers or snapshots not in the HF cache.
11. **Dependencies added:** none.
12. **Bench report messages.** Each `bench.py run` ended with "not paired: … no_reference". The `broken_words@1` paired report needs a τ = 1.0 reference cell, which this design does not have. This is expected (checkpoints 1 and 2 show the same message).
13. **IFEval scoring messages.** `bench.py rows configs/experiments/cp3-dllm-ifeval.yaml` printed several `ERROR:absl:Unable to detect language for text …` lines on punctuation-only outputs. They come from IFEval's language-detection instruction. The command exited 0 and wrote 4,910 rows. How the scorer counts those instructions was not inspected.
14. **GPU idle time.** The GPU was idle for about 21 min (06:05:01Z to 06:26:09Z), because I ran the IFEval CPU scoring before starting the next GPU job. After that I started each GPU job before scoring the previous one.
15. **Interim RESULT.md.** I wrote interim versions during the run, so that a hard stop would keep the measured numbers. This file replaces them.

## Absent cells

- **Plot 33** (frontier: word breaks and score vs forwards per word): no script (tier B); the humans render it after the checkpoint. Forwards per output word were not computed for the cp3 cells for the same reason.
- **Table 39** (AR anchor) as a rendered table: no script (tier B); the humans render it after the checkpoint. Its numbers are given above.
- **Paired contrasts with intervals** (arm − co-reveal at k = 4 and 8; PARD − threshold τ = 0.9), in word breaks and in score: no script (tier B); the humans render them after the checkpoint.
- **Shortfall per cell** (steps and positions with fewer than k reveals): per-item columns are in `items.csv`, but no allowed script sums them (table 38, tier B).
- **Loop-sample rate** for the arm, PARD and Qwen cells: not computed (`table37.py table` excludes these cells; no script).
- **Table 36:** absent: no human labels. Table 37 validation: "unvalidated" (es and en).
- **Re-render of table 37:** not possible here, because checkpoint 1's `items.csv` files are gitignored and not on this VM. It is carried over unchanged, and no cp3 cell enters it.
- **FLORES+ frontier and FLORES+ PARD:** not part of checkpoint 3 (the prompt names MGSM and IFEval for those cells).

## Failures

- **None** of type model/harness or spec in the experiment. All 6 GPU jobs exited 0. All 13 cells decoded every item: Fast-dLLM v2 2,000 MGSM and 4,910 IFEval samples; Qwen 400 MGSM, 982 IFEval and 1,924 FLORES+ samples. Scoring, aggregation and rows succeeded for all five specs.
- **Not failures:**
  - the `no_reference` messages (Deviations, item 12);
  - the absl language-detection messages (item 13);
  - one Bash call denied by the harness permission list (`pytest ... -rs`, item 10), which did not affect the run.
- **Prompt ambiguity (spec), resolved without GPU cost:** table 39 is asked for as an outcome and also reported absent as tier B (Deviations, item 7).

## Not reviewed by a human

Everything in this folder and in `results/cp3-*/`:
- every rate, score, time, cost and projection above;
- the five specs;
- the PARD τ choice and its source reading;
- the reuse of checkpoint 1's and 2's cells as references.

Every statement marked hypothesis is unverified.
