Table 37 (Fast-dLLM v2, B = 16, Zipf τ 1.5): rise in word breaks per 100 words from k = 1 to k = 4, Spanish minus English, pooled over MGSM, FLORES+ and IFEval = **+7.75**, 95% CI [+6.50, +9.04] (90% CI [+6.69, +8.84]), label **Yes**, validation status **unvalidated** (es and en: no human labels).

Checkpoint 1 of the comparison experiment. Measured on the GCP L4 VM (NVIDIA L4, bf16), branch `cv/exp-comparison-cp1`, on 2026-11-10 from 02:32 to about 23:50 UTC (one launch). That is about 21.3 h of VM time and 20.85 L4-hours of GPU jobs (see COST.md). Every number below was measured by this worker unless it is marked sourced or hypothesis. **No human has reviewed any of it.** Global batch 16 for every Fast-dLLM v2 cell; LLaDA at batch 1.

## Tables

### Pilot rescored with detector det2, and the power recompute redone (CPU, before any GPU job)

`bench.py score --metric broken_words@2 --taus 1.5,2.0`, `aggregate --metric broken_words@2` and `rows` ran on `cp0-pilot-{mgsm,flores,ifeval}.yaml` and `cp0-batch1-mgsm.yaml`. They rewrote `results/cp0-*/summary_broken_words_v2.csv`, `metrics/broken_words@2/` and `items.csv`. Then `table37.py power` (default metric `word_break`) ran: `tables/sde.csv`.

| Quantity (Q3a.2 contrast, B = 16, Zipf τ 1.5, pilot) | Checkpoint 0 (old all-subtype metric, det1) | Now (word breaks = non_word + splice, det2) |
|---|---|---|
| Pilot estimate (not a decision) | 13.21 | 9.13 |
| Bootstrap SE at pilot n | 6.80 | 2.06 |
| SE projected to the main n (MGSM 200, FLORES+ 962, IFEval 491) | 2.35 | 0.733 |
| SDE, m = 1 | 6.57 | **2.05** vs margin 1 |
| SDE, m = 5 (Holm) | 8.02 | 2.51 |
| "No reach" = (z0.95 + z0.90) x SE | 6.87 | 2.15 |
| Pilot pairs | 150 | 147 (3 IFEval pairs excluded: response language) |

Reading [measured arithmetic]: with the decision metric, the SDE at m = 1 (2.05) is still above the margin of 1, so a "No" label stays out of reach at the main n. Realized at the main n: pooled SE 0.653 (`tables/table37.csv`), below the projected 0.733.

Pilot task scores (`tables/scores.csv`, `table37.py scores`, CI95 = percentile bootstrap over items, 10,000 resamples, seed 0; 50 items per cell):

| Benchmark | Setting | es | en |
|---|---|---|---|
| MGSM (exact match) | k = 1 | 0.72 [0.60, 0.84] | 0.78 [0.66, 0.88] |
| MGSM | k = 4 | 0.22 [0.12, 0.34] | 0.40 [0.26, 0.54] |
| MGSM | τ = 0.9 | 0.70 [0.56, 0.82] | 0.78 [0.66, 0.88] |
| FLORES+ (corpus chrF++) | k = 1 | 44.87 [40.85, 48.58] | 54.41 [50.93, 58.15] |
| FLORES+ | k = 4 | 30.15 [27.34, 32.95] | 42.39 [37.61, 46.97] |
| FLORES+ | τ = 0.9 | 44.47 [40.42, 48.17] | 54.22 [50.84, 57.81] |
| IFEval (prompt-level strict) | k = 1 | 0.34 [0.22, 0.48] | 0.52 [0.38, 0.66] |
| IFEval | k = 4 | 0.20 [0.10, 0.32] | 0.46 [0.32, 0.60] |
| IFEval | τ = 0.9 | 0.34 [0.22, 0.48] | 0.50 [0.36, 0.64] |

### Table 37: the decision at k = 4 (`tables/table37.csv`, `tables/table37.md`, `tables/table37_descriptive.csv`, `tables/table37_excluded.csv`)

`uv run python scripts/table37.py table --items results/cp1-main-{mgsm,flores,ifeval}/items.csv --out-dir results/comparison-final/checkpoint-1/tables`, without `--validation` (no human labels). Fast-dLLM v2 7B, top-k x co-reveal, k4-b16 vs k1-b16. Main items only (the 50 pilot pairs per benchmark are held out). Paired bootstrap stratified by benchmark: es and en of an item resampled together, 10,000 resamples, seed 0. Margin 1 word break per 100 words.

| Scope | Estimate | 90% CI | 95% CI | SE | Pairs | Label | Validation |
|---|---|---|---|---|---|---|---|
| **pooled** | **+7.75** | [+6.69, +8.84] | [+6.50, +9.04] | 0.653 | 1625 | **Yes** | es: unvalidated, en: unvalidated |
| MGSM | +6.26 | [+5.13, +7.48] | [+4.95, +7.73] | 0.715 | 200 | (descriptive) | |
| FLORES+ | +7.61 | [+7.11, +8.11] | [+7.01, +8.21] | 0.309 | 962 | (descriptive) | |
| IFEval | +7.82 | [+6.48, +9.22] | [+6.26, +9.49] | 0.827 | 463 | (descriptive) | |

Label rule, applied in order: "No" does not hold, because the 90% CI is not inside ±1. "Yes" holds, because the 95% CI lies entirely above 0. IFEval response-language exclusion: 28 pairs (56 items) ask for a response language other than their own and are left out with their pair. Their ids are in `tables/table37_excluded.csv` and in `table37.md`. Rows dropped for null broken words: 0.

Sensitivities (not the decision):

| Variant | Pooled estimate | 90% CI | 95% CI | Pairs | Output |
|---|---|---|---|---|---|
| Zipf τ 2.0, word breaks | +8.12 | [+7.04, +9.23] | [+6.84, +9.43] | 1625 | `tables/table37-tau2.0/` |
| Old metric, all subtypes pooled (non_word + splice + duplicate + ...), no exclusion, τ 1.5 | +13.92 | [+9.98, +17.75] | [+9.24, +18.53] | 1653 | `tables/table37-all/` |

Word breaks and repetition per cell behind table 37 (`table37_descriptive.csv`; descriptive, no label; τ 1.5; IFEval exclusion applied):

| Scope | k | Word breaks/100, es | Word breaks/100, en | Repetition/100, es | Repetition/100, en | Loop samples, es | Loop samples, en |
|---|---|---|---|---|---|---|---|
| pooled | 1 | 2.36 | 0.14 | 1.33 | 0.10 | 4 (0.2%) | 0 (0.0%) |
| pooled | 4 | 10.57 | 0.61 | 30.41 | 23.18 | 458 (28.3%) | 272 (16.7%) |
| MGSM | 1 | 0.67 | 0.02 | 0.32 | 0.04 | 0 | 0 |
| MGSM | 4 | 7.24 | 0.33 | 11.91 | 7.54 | 13 (6.5%) | 4 (2.0%) |
| FLORES+ | 1 | 2.00 | 0.14 | 0.32 | 0.11 | 0 | 0 |
| FLORES+ | 4 | 10.23 | 0.75 | 16.80 | 9.41 | 261 (27.2%) | 124 (12.9%) |
| IFEval | 1 | 2.74 | 0.17 | 1.70 | 0.12 | 4 (0.9%) | 0 |
| IFEval | 4 | 11.00 | 0.62 | 34.45 | 26.93 | 184 (40.0%) | 144 (31.2%) |

Scores per benchmark at the two table 37 settings: see the score table below (k = 1 and k = 4 rows).

What would refute the label [hypothesis about future evidence]: the 95% CI is far from 0, so sampling noise in these items is not a plausible explanation. The label is unvalidated, though. If table 36 shows that the det2 flags have low precision in Spanish (precision < 0.80 or kappa < 0.60), the status becomes "failed validation" and the label is exploratory. A batch effect is a second open threat: checkpoint 0 measured low token agreement between B = 16 and B = 1 (MGSM pilot, k = 1: 16/100 items identical). Whether the batch biases this contrast is not settled [hypothesis].

### Task scores, Fast-dLLM v2 k sweep and τ = 0.9 (main items, B = 16; descriptive, intervals only)

`tables/main/scores.csv` (`table37.py scores`): MGSM exact match (flexible-extract) and IFEval prompt-level strict are means of 0/1 per item. FLORES+ is corpus chrF++ (outputs stripped of leading whitespace and cut at the first newline). CI95 = percentile bootstrap over the cell's items, 10,000 resamples, seed 0 (per cell, not paired).

| Benchmark (n per language) | Setting | es [CI95] | en [CI95] |
|---|---|---|---|
| MGSM (200) | k = 1 | 0.615 [0.550, 0.680] | 0.765 [0.705, 0.820] |
| MGSM | k = 2 | 0.460 [0.390, 0.530] | 0.670 [0.605, 0.735] |
| MGSM | k = 4 | 0.120 [0.075, 0.165] | 0.415 [0.345, 0.485] |
| MGSM | k = 8 | 0.005 [0.000, 0.015] | 0.050 [0.020, 0.080] |
| MGSM | τ = 0.9 | 0.520 [0.450, 0.590] | 0.730 [0.665, 0.790] |
| FLORES+ (962) | k = 1 | 45.59 [44.72, 46.45] | 52.84 [52.01, 53.68] |
| FLORES+ | k = 2 | 40.37 [39.68, 41.04] | 49.13 [48.31, 49.94] |
| FLORES+ | k = 4 | 30.79 [30.09, 31.49] | 44.53 [43.75, 45.31] |
| FLORES+ | k = 8 | 16.75 [16.14, 17.38] | 27.21 [26.27, 28.19] |
| FLORES+ | τ = 0.9 | 44.97 [44.10, 45.83] | 52.68 [51.84, 53.51] |
| IFEval (491) | k = 1 | 0.497 [0.452, 0.542] | 0.640 [0.597, 0.682] |
| IFEval | k = 2 | 0.446 [0.401, 0.491] | 0.578 [0.534, 0.621] |
| IFEval | k = 4 | 0.306 [0.265, 0.346] | 0.424 [0.381, 0.466] |
| IFEval | k = 8 | 0.194 [0.159, 0.228] | 0.291 [0.253, 0.332] |
| IFEval | τ = 0.9 | 0.479 [0.434, 0.523] | 0.640 [0.597, 0.682] |

### Word breaks per k (descriptive; not plot 30, which is tier B)

The k = 2 and k = 8 rows come from the descriptive output of `table37.py table --k-high 2` and `--k-high 8` (`tables/ksweep-k2/`, `tables/ksweep-k8/`; τ 1.5; IFEval exclusion applied). Those two folders also print a contrast and a "label". **Ignore both**: the only label in the deliverable is table 37's at k = 4. The folders were run only for these per-cell rates.

| Scope | k = 1 es / en | k = 2 es / en | k = 4 es / en | k = 8 es / en |
|---|---|---|---|---|
| Word breaks/100, pooled | 2.36 / 0.14 | 8.66 / 0.43 | 10.57 / 0.61 | 1.91 / 0.22 |
| MGSM | 0.67 / 0.02 | 3.56 / 0.15 | 7.24 / 0.33 | 4.00 / 0.42 |
| FLORES+ | 2.00 / 0.14 | 7.30 / 0.43 | 10.23 / 0.75 | 4.73 / 0.49 |
| IFEval | 2.74 / 0.17 | 9.57 / 0.47 | 11.00 / 0.62 | 1.20 / 0.14 |
| Repetition/100, pooled | 1.33 / 0.10 | 6.02 / 3.06 | 30.41 / 23.18 | 84.30 / 75.55 |
| Loop samples, pooled | 0.2% / 0.0% | 1.7% / 0.6% | 28.3% / 16.7% | 80.3% / 77.5% |

Observed [measured; the mechanism is a hypothesis]: at k = 8, 77 to 80% of samples are loops (duplicates ≥ 15% of words), and word breaks fall below their k = 4 values. The text there is mostly repeated words, which the word-break metric does not count. So the k = 8 word-break rate should not be read as "less breakage" without the repetition column.

τ = 0.9 cell, word breaks per 100 words. This is hand arithmetic (non_word + splice) / words from the `summary_broken_words_v2.csv` counts, τ 1.5, over all items, **without** the IFEval response-language exclusion, so it is not directly comparable with the rows above:

| Benchmark | es | en |
|---|---|---|
| MGSM | 0.87 (217 / 24,847) | 0.03 (7 / 26,078) |
| FLORES+ | 2.46 (577 / 23,469) | 0.16 (41 / 24,939) |
| IFEval | 4.04 (5,442 / 134,780) | 0.65 (847 / 129,932) |
| union of the three | 3.41 (6,236 / 183,096) | 0.49 (895 / 180,949) |

### LLaDA family control (LL-k, batch 1, 25% of the main items; descriptive)

Items: 50 MGSM pairs and 240 FLORES+ pairs, drawn at random with seed 0 from the main pairs; the same pair ids in es and en (`datasets/mgsm-cot-0shot-v1-main-r50s0.meta.json`, `datasets/gated/flores-plus-devtest-v1-main-r240s0.meta.json`). Block = token cap, top-k schedule with steps = cap / k, greedy, EOS-confidence suppression on. Settings: MGSM k = 1 is `steps512` and k = 4 is `steps128`; FLORES+ k = 1 is `steps128` and k = 4 is `steps32`. Word breaks = (non_word + splice) / words from the `summary_broken_words_v2.csv` counts (hand arithmetic, no interval). The all-subtype rate and its CI95 (cluster bootstrap by prompt, 2,000 resamples) come from the same file. Scores come from `tables/main/scores.csv`.

| Benchmark | k | Lang | Words | Word breaks/100 | All subtypes/100 [CI95] | Score [CI95] |
|---|---|---|---|---|---|---|
| MGSM | 1 | es | 7,603 | 0.32 | 0.34 [0.19, 0.51] | 0.40 [0.26, 0.54] |
| MGSM | 1 | en | 7,830 | 0.00 | 0.04 [0.00, 0.10] | 0.62 [0.48, 0.76] |
| MGSM | 4 | es | 7,416 | 2.40 | 2.85 [2.22, 3.52] | 0.28 [0.16, 0.40] |
| MGSM | 4 | en | 7,798 | 0.06 | 0.33 [0.19, 0.51] | 0.64 [0.50, 0.78] |
| FLORES+ | 1 | es | 5,744 | 3.24 | 3.29 [2.81, 3.80] | 47.83 [46.69, 49.00] |
| FLORES+ | 1 | en | 5,738 | 0.10 | 0.14 [0.05, 0.26] | 56.65 [55.35, 57.95] |
| FLORES+ | 4 | es | 6,106 | 7.83 | 14.90 [10.79, 20.00] | 44.00 [42.77, 45.21] |
| FLORES+ | 4 | en | 5,803 | 0.40 | 3.55 [1.45, 7.35] | 55.23 [53.72, 56.70] |

Descriptive comparison with Fast-dLLM v2 (arithmetic, no interval for LLaDA; different item sets, since LLaDA runs on a 25% subset). The k = 1 to k = 4 rise in word breaks, es minus en, is +2.02 for LLaDA vs +6.26 for v2 on MGSM, and +4.30 vs +7.61 on FLORES+. Same sign; LLaDA's rise is smaller on both. LLaDA's MGSM score barely moves from k = 1 to k = 4 (es 0.40 to 0.28, en 0.62 to 0.64), while v2 drops sharply (es 0.615 to 0.120, en 0.765 to 0.415). Whether these gaps are "large differences" is for the humans to judge; no test was run.

### Table 36: validation of the broken-word metric

absent: no human labels (`results/comparison-final/human_labels/` does not exist). Precision, Wilson interval and Cohen's kappa: absent. Recall: not estimated.

### Annotation sheets

No top-up: both checkpoint 0 sheets already hold 100 flagged words (`checkpoint-0/annotation/annotation-{es,en}-SHORTFALL.txt`: missing 0). See Deviations, item 8, for a caveat about which detector drew them.

## Plots

none: plots 30, 31 and 34, which this checkpoint would deliver, are absent with the reason "renderer not built yet (tier B)".

## Deviations and choices

1. **Specs (written by this worker; none existed).**
   - `configs/experiments/cp1-main-{mgsm,flores,ifeval}.yaml`: one spec per benchmark (`max_new_tokens` per spec), on the `-main` datasets. Cells: top-k k = 1, 2, 4, 8 and threshold τ = 0.9, `engine: batched`, `batch: [16]`. Cell order is k = 1 and 4 first, then τ = 0.9, then k = 2 and 8, so that a hard stop loses the least important cells.
   - `configs/experiments/cp1-llada-{mgsm,flores}.yaml`: LLaDA `block_size` = cap (512 or 128), rate `steps_fraction` with values [1, 4]. That is spec-final §2.1's LL-k (top-k schedule, steps = cap / k), the path that checkpoint 0's LLaDA parity test covered (14 passed).
   - All specs passed `bench.py plan` with no problems before running.
2. **Batch of every cell.** Fast-dLLM v2, all 15 main cells: batch 16 (finished rows `keep`, the bench default). LLaDA, all 4 cells: batch 1 (harness loop).
3. **LLaDA subset.**
   - "25% of each benchmark's main items, drawn at random with seed 0" had no tool: `limit` is a round-robin over tags, not a random draw. I added `scripts/build_benchmarks.py subsample`, which takes `random.Random(0).sample` of the sorted pair keys of the `-main` file and keeps both languages of every drawn pair.
   - MGSM: 50 of 200 pairs (sha256 7014c7cd…). FLORES+: 240 of 962 pairs (25% of 962 is 240.5, so 240 as the prompt says; sha256 2800d137…).
   - The FLORES+ subset and its meta live in the gitignored `datasets/gated/`.
4. **EOS-confidence suppression.** On for MGSM (the model default, as the prompt asks). FLORES+ uses the model default, which is also on: `bench.py plan` printed `eos_suppress=on (default)` on both FLORES+ cells, and the regime records `begin_suppress_ids`.
5. **Code changes (small; tests added; `uv run pytest -q tests/unit` and `uv run ruff check .` pass). Dependencies added: none.**
   - (a) `scripts/build_benchmarks.py subsample` plus `data/benchmarks.random_pairs` (item 3).
   - (b) `table37.py scores` now adds corpus chrF++ for FLORES+ and percentile 95% bootstrap intervals per cell. The prompt asks for scores "with intervals only" and no allowed script gave them. The old `score` column is unchanged.
   - (c) `analysis/items.py` accepts the `-main-r<N>s<S>` dataset names (split `main-r<N>s<S>`). It checks them against their own `.meta.json` and checks that their source is the `-main` file whose sha256 the benchmark meta records. Without this, `bench.py rows` refused the LLaDA specs (Failures).
   - Commits on `cv/exp-comparison-cp1`: b5d9364 (a, b, specs and the MGSM subset) and d5a0576 (c). No result is committed.
6. **Provenance.**
   - The MGSM k = 1 cell ran at 6276f06 (the launch commit; 400 rows in `items.csv`). Every other checkpoint 1 cell ran at b5d9364: I committed (a) and (b) while MGSM k = 1 was decoding, and `bench` writes each cell's manifest when the cell opens. The two commits differ only in analysis and dataset code, not in decoding code.
   - Every manifest records `git_dirty: true`. The cause: the required rescoring modified four tracked files (`results/cp0-{pilot-mgsm,pilot-flores,pilot-ifeval,batch1-mgsm}/summary_broken_words_v2.csv`), and results must not be committed.
7. **Pilot rescoring.** Done as the prompt orders, before any GPU job. `tables/scores.csv` and `tables/sde.csv` hold the pilot values. The main-run scores are in `tables/main/scores.csv`.
8. **Annotation sheets drawn with the old detector [flag for the humans].** The checkpoint 0 sheets were drawn from det1 scores. Under det2 the flagged set changes: for example, pilot MGSM en k = 4 broken words went from 5.51 to 1.97 per 100 words. I did not redraw the sheets. The prompt only asks for a top-up when a sheet is short, and redrawing could invalidate labels already in progress. Labels on these sheets therefore measure det1's flags, and table 36 may not validate det2 as it stands. The humans decide.
9. **τ = 0.9 and LLaDA word-break rates** are hand arithmetic on the aggregate counts. No script computes word breaks for non-top-k or LLaDA cells. They carry no interval, and the τ = 0.9 rates include the IFEval response-language items.
10. **Job supervision.** To save budget, a subagent (model `sonnet`) ran the queue of five `job.sh` GPU jobs and the per-spec CPU scoring with exact, listed commands. It started no other job and used no `--rerun`.
11. **Bench report messages.** Each `bench.py run` ended with "not paired: … no_reference" for every cell. The `broken_words@1` paired report wants a τ = 1.0 reference cell, which this design does not have. `results/cp1-*/paired.csv` is therefore not used. This is expected, not a failure.
12. **Items.** No item was cut and `--limit` was never passed: all 200 / 962 / 491 main pairs ran per Fast-dLLM v2 cell, and 50 / 240 pairs per LLaDA cell. `datasets/gated/flores-plus-devtest-v1-main.jsonl` was present throughout.
13. **Tests.** Final `uv run pytest -q tests/unit/ -rs`: 1435 passed, 23 skipped, 0 failed. Every skip is a snapshot or tokenizer that is not in the local HF cache and has no network access from the test run:
   - `test_ar_prompt_parity.py`: qwen3-0.6b-ar, qwen2.5-1.5b-instruct-ar, dream-7b-instruct, fast-dllm-v2-1.5b, llama-3-8b-instruct-ar; 6 skips.
   - `test_dream_tokenizer.py`: 4 skips.
   - `test_piece_table.py`: 1 skip.
   - `test_qwen3_mdlm_remote_code.py`: 1 skip.
   - `test_words_qwen.py`: 11 skips.

   None of these models runs in this checkpoint. `uv run ruff check .`: all checks passed. No GPU test ran in this checkpoint (none was required).

## Absent cells

- Table 36: absent: no human labels (precision, Wilson interval, kappa). Recall: not estimated (the sheet is not designed for it).
- Table 37 validation: "unvalidated" in both languages (no table 36).
- Plots 30, 31 and 34: renderer not built yet (tier B).
- Table 41 (qualitative examples) and table 42 (the τ = 0.9 cell, Spanish vs English, with tokens per forward and forwards per output word): renderer not built yet (tier B). Some τ = 0.9 numbers (scores, word breaks) appear above as descriptive rows, not as table 42.

## Failures

- model/harness (missing piece): there was no tool to draw a seeded random subset of items (the LLaDA control) and no allowed script that gave score intervals. Both were added (Deviations, item 5a and 5b).
- model/harness: `bench.py rows` refused the LLaDA specs. The exact error was "dataset 'mgsm-cot-0shot-v1-main-r50s0' is not a benchmark dataset of data/benchmarks.py (<condition>-v<N>[-pilot|-main|-subN] …)", and the same for `flores-plus-devtest-v1-main-r240s0`. Fixed by Deviations, item 5c; both `rows` then succeeded (200 and 960 rows).
- spec (cost mismatch, not blocking): the LLaDA control cost 7.46 L4-hours, above the checkpoint table's batch-1 ceiling of 5.8 h but within the 99 h cap. LLaDA MGSM at k = 1 took 144.8 s per item.
- Notes, not failures: `bench.py rows` on IFEval printed `ERROR:absl:Unable to detect language for text … due to No features in text.` for outputs made only of punctuation, then exited 0. The `no_reference` messages are covered in Deviations, item 11.

## Not reviewed by a human

Everything in this folder, in `results/cp1-main-{mgsm,flores,ifeval}/`, `results/cp1-llada-{mgsm,flores}/` and the rescored `results/cp0-*/`. That covers table 37 and its label, the sensitivities, the scores, the LLaDA comparison, the power recompute, the cost projections and the three code changes. Every statement marked hypothesis is unverified.
