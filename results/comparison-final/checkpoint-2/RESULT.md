Table 37 (carried over from checkpoint 1, not recomputed here): Spanish minus English rise in word breaks per 100 words from k = 1 to k = 4, pooled = **+7.75**, 95% CI [+6.50, +9.04], label **Yes**, validation status **unvalidated** (no human labels). Checkpoint 2 (E3b arms at k = 2, descriptive): Spanish word breaks per 100 words on MGSM + IFEval, co-reveal 9.07 vs one-per-word 4.70, random-paced 8.05, no-adjacent-pair 5.76, shifted-boundary 9.18.

Checkpoint 2 of the comparison experiment: the E3b grouping arms at k = 2. Measured on Franco's GCP L4 VM (NVIDIA L4, driver 580.178.04, bf16, torch 2.9.1+cu128, transformers 4.57.6, CUDA 12.8), branch `cv/exp-comparison-cp2`, commit `bebc986` (clean), from 2026-11-13T14:47Z to 2026-11-14 about 02:05Z, in one launch. GPU jobs took 10.91 L4-hours (see COST.md). Every number below was measured by this worker unless marked sourced or hypothesis. **No human has reviewed any of it.** Everything in this checkpoint is descriptive: checkpoint 1's table 37 is the only label.

## Tables

### Setup

- Model: Fast-dLLM v2 7B (`fast-dllm-v2-7b`, revision `0661abf5…`). Block 32, sub-block 8, sub-block cache on, greedy, stop at `<|im_end|>`. Batched engine, **batch 16 in every cell**, finished rows `keep`.
- Planner: top-k with k = 2 x grouping arm (ADR-0014, spec-final §6.0). Masked positions are assigned to words by R3 (`tokenization/predicted_words.py`).
- Items: all main items, both languages in one file, as in checkpoint 1. MGSM: 200 pairs, `datasets/mgsm-cot-0shot-v1-main.jsonl`, sha256 `bfc5338b…`, cap 512. IFEval / IFEval_es: 491 pairs, `datasets/ifeval-v1-main.jsonl`, sha256 `b9c31f09…`, cap 1280. The sha256s are the same as in checkpoint 1's reports. No `--limit`; no item cut.
- Specs: `configs/experiments/cp2-arms-mgsm.yaml` and `cp2-arms-ifeval.yaml`. Outputs: `results/cp2-arms-{mgsm,ifeval}/` (`report.json`, `summary.csv`, `summary_broken_words_v2.csv`, `items.csv`, `metrics/`). Run directories: `runs/cp2-arms-{mgsm,ifeval}-fast-dllm-v2-7b-k2-{gopw,grp,gnap,gsb}-b16-s0/`.
- `co-reveal` at k = 2 was **not rerun**. Its numbers come from checkpoint 1's committed files: `results/cp1-main-{mgsm,ifeval}/summary_broken_words_v2.csv` and `summary.csv` (cell `k2-b16`), and `results/comparison-final/checkpoint-1/tables/main/scores.csv`. Its run directories are not on this VM.

### Word breaks per 100 words, per arm and language (descriptive)

Word breaks = non_word + splice (spec-final §2.6, detector det2); duplicates are not word breaks. The rate is 100 x (n_non_word + n_splice) / n_words. This is hand arithmetic on the counts of `summary_broken_words_v2.csv`, as in checkpoint 1 (Deviations, item 9). There is no interval. **The rates include the IFEval items that ask for another response language** (no exclusion), so the IFEval co-reveal rate here (9.81 es) differs from checkpoint 1's table 37 descriptive k = 2 row (9.57, with the exclusion). Zipf threshold 1.5 is primary; 2.0 is the sensitivity. Counts are given in parentheses.

MGSM (200 items per language):

| Arm | es, τ 1.5 | en, τ 1.5 | es, τ 2.0 | en, τ 2.0 |
|---|---|---|---|---|
| co-reveal (checkpoint 1) | 3.559 (803 / 22,562) | 0.148 (36 / 24,320) | 3.825 (863) | 0.173 (42) |
| one-per-word | 1.187 (264 / 22,241) | 0.042 (10 / 23,865) | 1.623 (361) | 0.067 (16) |
| random-paced | 2.318 (515 / 22,221) | 0.096 (23 / 24,050) | 2.502 (556) | 0.121 (29) |
| no-adjacent-pair | 2.231 (511 / 22,904) | 0.062 (15 / 24,249) | 2.681 (614) | 0.111 (27) |
| shifted-boundary (placebo) | 3.324 (749 / 22,534) | 0.146 (35 / 24,028) | 3.626 (817) | 0.171 (41) |

IFEval (491 items per language):

| Arm | es, τ 1.5 | en, τ 1.5 | es, τ 2.0 | en, τ 2.0 |
|---|---|---|---|---|
| co-reveal (checkpoint 1) | 9.812 (16,547 / 168,636) | 0.571 (864 / 151,240) | 10.316 (17,397) | 0.597 (903) |
| one-per-word | 5.172 (8,618 / 166,629) | 0.682 (1,045 / 153,133) | 5.662 (9,435) | 0.722 (1,105) |
| random-paced | 8.847 (14,185 / 160,329) | 0.952 (1,432 / 150,359) | 9.185 (14,727) | 0.971 (1,460) |
| no-adjacent-pair | 6.255 (10,157 / 162,395) | 0.722 (1,083 / 150,008) | 6.548 (10,634) | 0.824 (1,236) |
| shifted-boundary (placebo) | 9.958 (16,941 / 170,125) | 0.909 (1,391 / 153,061) | 10.425 (17,735) | 0.939 (1,438) |

Union of MGSM and IFEval, τ 1.5 (100 x summed word breaks over summed words; hand arithmetic):

| Arm | es | en |
|---|---|---|
| co-reveal (checkpoint 1) | 9.074 (17,350 / 191,198) | 0.513 (900 / 175,560) |
| one-per-word | 4.703 (8,882 / 188,870) | 0.596 (1,055 / 176,998) |
| random-paced | 8.053 (14,700 / 182,550) | 0.834 (1,455 / 174,409) |
| no-adjacent-pair | 5.757 (10,668 / 185,299) | 0.630 (1,098 / 174,257) |
| shifted-boundary (placebo) | 9.182 (17,690 / 192,659) | 0.805 (1,426 / 177,089) |

As a check, each per-benchmark τ 1.5 rate equals `non_word_per_100_words` + `splice_per_100_words` of the same CSV row, to the third decimal.

### Repetition: duplicates per 100 words (descriptive, τ 1.5)

This is `duplicate_per_100_words` of `summary_broken_words_v2.csv` (for co-reveal, 100 x n_duplicate / n_words from checkpoint 1's file), with no IFEval exclusion. The loop-sample rate is not given for the arms, because `table37.py` leaves arm cells out on purpose.

| Arm | MGSM es | MGSM en | IFEval es | IFEval en |
|---|---|---|---|---|
| co-reveal (checkpoint 1) | 1.480 | 0.419 | 7.523 | 3.951 |
| one-per-word | 1.614 | 0.352 | 7.206 | 2.662 |
| random-paced | 1.395 | 0.383 | 7.178 | 3.258 |
| no-adjacent-pair | 1.266 | 0.148 | 5.625 | 2.923 |
| shifted-boundary (placebo) | 3.763 | 0.412 | 7.520 | 2.434 |

### Task scores with intervals (descriptive)

From `tables/scores.csv` (`table37.py scores` on `results/cp2-arms-{mgsm,ifeval}/items.csv`). MGSM is flexible-extract exact match; IFEval is prompt-level strict. Each is the mean over items, with a percentile bootstrap CI95 over the cell's items (10,000 resamples, seed 0). These are per-cell intervals, not paired contrasts. Co-reveal comes from checkpoint 1's `tables/main/scores.csv`.

| Arm | MGSM es | MGSM en | IFEval es | IFEval en |
|---|---|---|---|---|
| co-reveal (checkpoint 1) | 0.460 [0.390, 0.530] | 0.670 [0.605, 0.735] | 0.446 [0.401, 0.491] | 0.578 [0.534, 0.621] |
| one-per-word | 0.505 [0.435, 0.575] | 0.680 [0.615, 0.745] | 0.442 [0.399, 0.487] | 0.587 [0.544, 0.629] |
| random-paced | 0.480 [0.410, 0.550] | 0.670 [0.605, 0.735] | 0.462 [0.418, 0.507] | 0.578 [0.536, 0.621] |
| no-adjacent-pair | 0.460 [0.390, 0.530] | 0.670 [0.605, 0.735] | 0.448 [0.403, 0.493] | 0.578 [0.536, 0.621] |
| shifted-boundary (placebo) | 0.435 [0.365, 0.505] | 0.660 [0.595, 0.725] | 0.446 [0.401, 0.491] | 0.552 [0.507, 0.595] |

### Realized tokens per forward and decode time (descriptive)

Tokens per forward come from `summary.csv`, which pools es and en per cell:
- `kept_tokens_per_reveal_fwd` = kept tokens / distinct forwards that revealed at least one kept token. This is the realized parallelism on the scored text, not a cost.
- `generated_tokens_per_decode_nfe` = generated tokens / decode NFE. This is a cost-per-token reading.

Decode time = mtime of the run's `samples/` minus mtime of its `manifest.json`. Co-reveal times are from checkpoint 1's COST.md. Those were measured on Ciro's VM (same GPU model, driver, torch and transformers versions), so the time ratio crosses VMs.

| Arm | MGSM kept tok / reveal fwd | MGSM gen tok / decode NFE | IFEval kept tok / reveal fwd | IFEval gen tok / decode NFE | MGSM decode s | IFEval decode s | MGSM + IFEval s (x co-reveal) |
|---|---|---|---|---|---|---|---|
| co-reveal (checkpoint 1) | 1.874 | 1.990 | 1.880 | 1.996 | 1,079 | 7,680 | 8,759 (1.00) |
| one-per-word | 1.850 | 1.964 | 1.819 | 1.928 | 1,125 | 8,419 | 9,544 (1.09) |
| random-paced | 1.853 | 1.967 | 1.802 | 1.908 | 1,168 | 8,737 | 9,905 (1.13) |
| no-adjacent-pair | 1.760 | 1.862 | 1.781 | 1.886 | 1,205 | 8,121 | 9,326 (1.06) |
| shifted-boundary (placebo) | 1.859 | 1.973 | 1.810 | 1.918 | 1,140 | 8,977 | 10,117 (1.16) |

Shortfall: per item, `items.csv` holds `requested_total`, `shortfall_steps` and `shortfall_positions` for every arm row (1,600 MGSM rows, 3,928 IFEval rows). No allowed script sums them per cell; that summary is table 38, which is absent (see Absent cells). The lower tokens per forward of the arms (for example no-adjacent-pair 1.760 vs co-reveal 1.874 on MGSM) is the realized effect of revealing fewer than 2 tokens on some steps. That reading is a hypothesis: the shortfall columns were not summed.

### What the numbers show (measured, descriptive; n = 200 MGSM and 491 IFEval pairs; no intervals on word breaks; no paired contrast)

- **Spanish.** one-per-word has the fewest word breaks on both benchmarks: MGSM 1.19 vs co-reveal 3.56, IFEval 5.17 vs 9.81. no-adjacent-pair (2.23; 6.26) and random-paced (2.32; 8.85) fall in between. The shifted-boundary placebo stays close to co-reveal (3.32; 9.96). At τ 2.0, one-per-word is still the lowest and the placebo still close to co-reveal on both benchmarks. On MGSM, random-paced and no-adjacent-pair swap places (2.50 vs 2.68); on IFEval the order is unchanged.
- **English.** Every rate is below 1 per 100 words. On MGSM the arms are at or below co-reveal (0.04 to 0.15 vs 0.15). On IFEval all four arms are above co-reveal (0.68 to 0.95 vs 0.57).
- **Scores.** Every arm's per-cell CI95 contains the co-reveal point estimate of the same benchmark and language.
- **Realized parallelism** stays between 1.76 and 1.86 kept tokens per reveal forward, vs 1.87 to 1.88 for co-reveal.
- **What would change this reading:** paired arm minus co-reveal intervals (plot 32, not computed here) that include 0 for the Spanish one-per-word gap. Separately, co-reveal tokens that would differ if it were rerun on this VM. That reuse was not re-measured (Deviations, item 3).
- **Hypothesis, not tested:** one-per-word cuts Spanish breaks because it stops two pieces of the same predicted word from being revealed in one step. The breaks it leaves (5.17 on IFEval) would then come from R3 assigning predicted pieces to the wrong word, and from breaks that also occur at one token per step (checkpoint 1, k = 1: 2.74 on IFEval es with the exclusion).

### Table 37 (decision; carried over, not recomputed)

From checkpoint 1 (`results/comparison-final/checkpoint-1/tables/table37.md`): pooled +7.75, 90% CI [+6.69, +8.84], 95% CI [+6.50, +9.04], 1625 pairs, label Yes. Validation is "unvalidated" for es and en: `results/comparison-final/human_labels/` does not exist. No checkpoint 2 cell enters table 37.

### Table 36

absent: no human labels. Recall: not estimated.

## Plots

none. Plot 32 (forest plot of each arm minus co-reveal at k = 2) and the plot 34 update are absent: no script for the arm contrasts (tier B); the humans render them after the checkpoint.

## Deviations and choices

1. **Specs** (written by this worker; none existed): `configs/experiments/cp2-arms-mgsm.yaml` and `cp2-arms-ifeval.yaml`. Each is copied from `cp1-main-{mgsm,ifeval}.yaml` with the same dataset, `max_new_tokens`, `seeds: [0]`, `engine: batched` and `batch: [16]`. Four groups, in the prompt's order: `one-per-word`, `random-paced`, `no-adjacent-pair`, `shifted-boundary`, all `{kind: topk, k: [2]}`. Both passed `bench.py plan` with "no problems" before the first GPU job. Slugs: `k2-gopw-b16`, `k2-grp-b16`, `k2-gnap-b16`, `k2-gsb-b16`.
2. **Batch of every cell:** 16 for all 8 arm cells (finished rows `keep`, the bench default). The reused co-reveal k = 2 cells are also batch 16.
3. **Co-reveal reuse and same batches.**
   - The co-reveal k = 2 cells were not rerun, as the prompt orders. Their run directories are on Ciro's VM, not here, so co-reveal enters only through checkpoint 1's committed aggregates and score table.
   - What was checked [measured]:
     - same dataset sha256s as checkpoint 1's reports;
     - `git diff b5d9364 bebc986` is empty for `src/dllm_planners/{decoding,models,tokenization,bench}`, `uv.lock` and `configs/models.yaml`;
     - same GPU model and driver (`launch-env.txt` of checkpoints 1 and 2);
     - same torch, transformers and CUDA versions as the runbook reports for Ciro's VM.
   - Not checked: that the canonical batches hold exactly the same items as in checkpoint 1. Checkpoint 1's `report.json` does not list batches. The bucket rule (prompt length descending, then item id) is deterministic given the dataset and tokenizer, so they are expected to match [hypothesis].
   - Not checked: that this VM would give co-reveal the same tokens [hypothesis, not measured].
4. **Branch and commit.** I created branch `cv/exp-comparison-cp2`, with the same initials as checkpoint 1's branch. I committed the two specs (`bebc986`) **before** the first GPU job, so every cell manifest records the same clean commit (`dirty: false` in all 8). No other code changed. No result is committed.
5. **Word-break arithmetic.** It is hand arithmetic on aggregate counts, as the prompt asks, and includes the IFEval response-language items. The union rows are mine (100 x summed breaks / summed words); no script computes them.
6. **Loop-sample rate.** Not given for the arms, because `table37.py table` excludes arm cells by design. I did not write a script, as the prompt says.
7. **Dependencies added:** none.
8. **Tests.**
   - `uv run pytest -q tests/integration/test_arms_check_c.py`: 18 passed.
   - `uv run pytest -q tests/unit/ -rs`: 1431 passed, 27 skipped, 0 failed. Every skip is a tokenizer or snapshot that is not in this VM's HF cache: `test_ar_prompt_parity.py` (7: qwen3-0.6b-ar x2, qwen2.5-1.5b-instruct-ar, qwen2.5-7b-instruct-ar x2, fast-dllm-v2-1.5b, llama-3-8b-instruct-ar), `test_dream_tokenizer.py` (4), `test_llada_tokenizer.py` (3), `test_piece_table.py` (1), `test_qwen3_mdlm_remote_code.py` (1) and `test_words_qwen.py` (11).
   - Checkpoint 1 had 23 skips. The 4 extra here are the Qwen2.5-7B and LLaDA tokenizers, which were downloaded on Ciro's VM but not on this one.
   - `uv run ruff check .`: all checks passed.
   - No GPU test ran; none is required in checkpoint 2.
9. **Bench report messages.** Each `bench.py run` ended with "not paired: … no_reference" for the four arm cells. The `broken_words@1` paired report needs a τ = 1.0 reference cell, which this design does not have. This is expected (the same as checkpoint 1, item 11).
10. **`bench.py rows` on IFEval** downloaded the NLTK `punkt_tab` data to `~/nltk_data`, which the IFEval scorer needs, then exited 0.

## Absent cells

- Paired arm minus co-reveal contrasts with intervals, in word breaks and in score (plot 32): no script for the arm contrasts (tier B); the humans render them after the checkpoint.
- Table 38 (validity of each arm: realized tokens per forward, steps with a shortfall, extra forwards vs co-reveal): no script for the arm contrasts (tier B); the humans render them after the checkpoint. The per-item shortfall columns are in `results/cp2-arms-{mgsm,ifeval}/items.csv`; tokens per forward are given above.
- Updates of plot 34 (mechanism) and table 41 (qualitative examples) with the arms: no script for the arm contrasts (tier B); the humans render them after the checkpoint.
- Table 36: absent: no human labels. Table 37 validation: "unvalidated" (es and en).
- Loop-sample rate per arm: not computed (`table37.py` excludes arm cells; no script).
- FLORES+ arms: not part of checkpoint 2 (prompt: "No FLORES+").

## Failures

- None of type model/harness or spec in the experiment itself. All 8 cells decoded every item (1,600 MGSM and 3,928 IFEval samples). Both GPU jobs exited 0, and scoring, aggregation and rows succeeded.
- Not failures: the `no_reference` messages (Deviations, item 9). Two of my own Bash calls were denied by the harness permission list: `git checkout -b`, after which I used the allowed `git switch -c`, and an `ls` of the HF cache outside the repo. Neither affected the run.

## Not reviewed by a human

Everything in this folder and in `results/cp2-arms-{mgsm,ifeval}/`: every rate, score, ratio, cost and projection above, the two specs, and the reuse of checkpoint 1's co-reveal cell as the reference. Every statement marked hypothesis is unverified.
