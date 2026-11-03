# Applied changes: Task 2 (`spec-final/results-schema.md`)

Log of phase 2 for Task 2. Only `spec-final/results-schema.md` was edited. Each row is one change as applied; "Item" is the proposal number in `task2-results-schema.md` (P1–P27) or the Ciro decision number in `01-ciro-decisions.md`.

| date | item | change | reason (review ID / proposal #) | approved by |
|---|---|---|---|---|
| 2026-11-02 | P1 | §2 grain sentence rewritten; `row_id` key list made explicit (replaces "key columns 3-40"); serialization rules; `generation_id` defined; uniqueness and rerun rule. Rows 2, 3 and 115 edited. | R1 M2, R2 M9 | Ciro, 2026-11-02 |
| 2026-11-02 | P2 | New column 146 `engine`; row 124 says NFE is loop-counted only; §6 rule: `hf-generate` rows leave NFE, TPF, FLOP and byte columns empty. The code requirement (save output ids in `speed/ar.py`) is recorded in the proposal, not edited here. | R2 M10 | Ciro, 2026-11-02 |
| 2026-11-02 | P3 | Tokens per word = Σ `retok_tokens` / Σ `out_words`, canonical re-tokenization with one rule for every model (row 103, row 102 "multi-token", row 100 "generated tokens, not the fertility count"); §5 cell rule; new columns 150–154 (`tokenizer_id`, `text_source`, `source_row_id`, `out_text`, `retok_tokens`). | R1 M4, R2 M11; Ciro item 13 | Ciro, 2026-11-02 |
| 2026-11-02 | P4 | Cell forwards per word = Σ `nfe_total` / Σ `out_words`, zero-word rows in the numerator; row 131 value empty when no words. | R2 M12 | Ciro, 2026-11-02 |
| 2026-11-02 | P5 | New column 160 `grammar_binary_ok` (ParallelBench binary grammar, p. 20; rule `grammar_matches` = 0 is proposed, Spanish rule set open as OD-87); §5 binary share. | R1 B2 | Ciro, 2026-11-02 |
| 2026-11-02 | P6 | Rows 138–139 redefined (CUDA-event times, loop only); new columns 163 `commit_s`, 164–169 per-phase FLOPs and bytes. | R1 M3 (F2.6) | Ciro, 2026-11-02 |
| 2026-11-02 | P7 | New column 158 `subwindow_nfe` (decode forwards per Fast-dLLM v2 sub-window from `StepRecord.win`; commit forwards excluded). | R1 M3 (F2.7, Q2.5) | Ciro, 2026-11-02 |
| 2026-11-02 | P8 | E0 bullet rewritten: tokenize rows keyed by `tokenizer_id`, `text_source`, `source_row_id`; `out_text` carried for re-tokenized rows. | R1 M3 (T0.1) | Ciro, 2026-11-02 |
| 2026-11-02 | P9 | New column 161 `bw_detail` (pieces, commit forward per piece, subtype, human label joined by the builder). No exception to the one-CSV rule. | R1 M3 (T3b.2) | Ciro, 2026-11-02 |
| 2026-11-02 | P10, D1 | Dream batch-sweep rows: `batch_id` deterministic (row 49); `sample_seed` empty at B > 1 (row 46); `batch_nfe` (157); §2 bullet for Dream sweep rows (`pair_id`, `family = full-canvas`). Needs batched dLLM decoding (WP-D). | D1; advisor 7 | Ciro, 2026-11-02 |
| 2026-11-02 | P11 | Row 22: one pair per row, one row per (generation, pair), with its own cut; new columns 148 `stop_ids`, 149 `prompt_sha256`; `generation_id` shares the generation. The union stop-set run is not applied (deferred, item 22). | advisor 7; OD-17 | Ciro, 2026-11-02 |
| 2026-11-02 | P12 | §3 Dream seeds row: per item, scores averaged over seeds, chrF++ statistics summed (OD-15); §5 rule. Chrf-sum equivalence stays a hypothesis. | R2 minor (Dream seeds) | Ciro, 2026-11-02 |
| 2026-11-02 | P13 | New column 159 `bw_broken_multitoken` (numerator over multi-token words). | R2 minor | Ciro, 2026-11-02 |
| 2026-11-02 | P14 | §5 grammar rate denominator = Σ `out_words`. | R2 minor | Ciro, 2026-11-02 |
| 2026-11-02 | P15 | Row 144 `gpu_kernel_share` = `gpu_kernel_s` / `profile_wall_s`; new column 162 `profile_wall_s`; §5 profiler overhead defined. | R2 minor | Ciro, 2026-11-02 |
| 2026-11-02 | P16, item 12 | Kernel share keeps the decided sum (row 143); new column 175 `gpu_kernel_overlap_s` records sum minus union. Switch to the union only if a profile shows material overlap (not applied). | R2 minor (Q2.6); item 12 | Ciro, 2026-11-02 |
| 2026-11-02 | P17 | Row 12 `split_role` from one frozen seeded list per benchmark; new column 173 `pilot_set_sha256`; §6 rule (OD-69). | R2 minor (pilot set) | Ciro, 2026-11-02 |
| 2026-11-02 | P18, item 23a | New columns 155 `timing_order`, 156 `is_fill`, 170 `gpu_temp_c` (existing name), 171 `gpu_sm_clock_mhz` (existing name), 176 `gpu_mem_clock_mhz`; row 52 `is_warmup` a guard (no warmup row written). | advisor 2; review T4 (DT4) | Ciro, 2026-11-02 |
| 2026-11-02 | P19 | New column 157 `batch_nfe` (batch-level forwards; needs batched decoding). | advisor 5 | Ciro, 2026-11-02 |
| 2026-11-02 | P20, items 19–21 | Row 25 `planner_count_rule`: `ar` removed (AR rows are `top-k`, k = 1); `published-only` for unmapped count rules (EB-Sampler, DUS, PARD, SetCommit); naming clash cited as OD-81. New column 174 `planner_ordering_score` (own column, in the key). | advisor 8; Ciro items 19–21 | Ciro, 2026-11-02 |
| 2026-11-02 | P21 | Rows 138–139 define the prefill and decode times as loop-only; F2.3 AR bars come from loop rows; HF rows give totals. | decisions/02 §1.3 coverage | Ciro, 2026-11-02 |
| 2026-11-02 | P22 | Row 117 renamed `exp_multitoken_words` → `exp_multipiece_words` (committed pieces); §5 exposure denominator. Rename made before the first approval, listed in §1. | own check | Ciro, 2026-11-02 |
| 2026-11-02 | P23 | §5 derived definitions: DT2 secondary contrast; DT3 EOS share; DT5 and DT6 flags (derived, no column, OD-73); DT4 clock flag (OD-72). | review §3.4 (T1–T7, now DT1–DT7) | Ciro, 2026-11-02 |
| 2026-11-02 | P24 | §5: `V2-t0.9-sbc` uses `V2-t0.9`'s tokens per word [hypothesis]. | advisor 4 | Ciro, 2026-11-02 |
| 2026-11-02 | P25 | Row 29 `speed_point` budget labels `budget-1..3`; row 137 `wall_s` on HF rows stated; OOM rows built from the plan (§2); §5 rewritten. | own check | Ciro, 2026-11-02 |
| 2026-11-02 | P26 | Not applied in this file: the Q2.4 words/s uncertainty rule belongs in `preregistration.md` line 65 (Task 1). §5 names only the inputs. | advisor 4; R1 M4 | Ciro, 2026-11-02 |
| 2026-11-02 | P27 | §1: derived files (`sde.csv`, bench summary, paired and report files) are not shell sources. | own check | Ciro, 2026-11-02 |
| 2026-11-02 | item 10 | Dream timing rows carry `seed = 0` only (§2 bullet, §6 rule). The keys already support it: `seed` is in `row_id`, so no column change. | Ciro item 10; OD-34 | Ciro, 2026-11-02 |
| 2026-11-02 | item 11 | Row 14 `in_timing_subsample` extended to the F2.3 forced-length subsample (MGSM-0, if budgeted); no new column. | Ciro item 11; OD-84 | Ciro, 2026-11-02 |
| 2026-11-02 | item 14 | New column 177 `words_pre_eos` (sensitivity only, Q2.4); §5 pre-EOS words/s; primary numerator unchanged. | Ciro item 14; Task 1 DT3 (OD-37) | Ciro, 2026-11-02 |
| 2026-11-02 | item 15 | DT3, DT5, DT6 flags derived by script, no column, no label change (§5). | Ciro item 15; OD-73 | Ciro, 2026-11-02 |
| 2026-11-02 | item 23a | Added: 176 `gpu_mem_clock_mhz`, 177 `words_pre_eos`, 155 `timing_order`, 171 `gpu_sm_clock_mhz`, 170 `gpu_temp_c`. Skipped, with reasons in the reply: `power_state` (no rule or shell uses it), `run_index` (same as `timing_order`), `order_seed` (one per experiment; manifest, identified by `spec_sha256`), EOS share (derived from `out_tokens_content` and `out_tokens_raw`), derived labels and flags (`guard_state`, `regret_label`, `level_label`, `top_ahead`, planning verdict, `variance_source`; OD-93). | Ciro item 23a; DT4; Task 1 DT3, DT4 | Ciro, 2026-11-02 |
| 2026-11-02 | item 12, item 13 | New column 178 `gen_minus_canonical_tokens` (generated minus canonical tokens, quality rows): the diagnostic of the gap. | Ciro item 13; OD-89 | Ciro, 2026-11-02 |
| 2026-11-02 | §4.9 | New subsection with columns 146–178 (Task 2 numbering kept; the deviation below affects two names). | Task 2 §3 | Ciro, 2026-11-02 |

## Deviations from the proposal

- `gpu_mem_clock_mhz` (not Task 1's `mem_clock_mhz`) and `gpu_sm_clock_mhz` (not Task 1's `sm_clock_mhz`). Reason: keep the `gpu_` prefix used by `gpu_temp_c` and by the approved proposal. Tasks 1 and 4 must use these names.
- Row 14 extended instead of a new subsample column (item 11): the membership is a fixed seeded 100-item list per language, the same kind as the existing column.
- Renames made before the first approval (`exp_multipiece_words`) are listed in §1 of the file, not after it.

## Not applied in this file

- Item 22 (deferred): the union stop-set run for `QW-ar`. The `stop_ids` column supports either option.
- P26: the Q2.4 words/s uncertainty rule (`preregistration.md` line 65), which is in another file.
- Item 16: LLaDA's measured tokens per word and their definition belong to `spec.md` and `decisions/`, not to this schema.
- The code requirements (saving output ids and the other `speed/ar.py` fields, CUDA-event timing in `loop.py`, batched dLLM decoding) are recorded in the proposal; no code was edited.
- Shell, `spec.md`, `preregistration.md` and `open-decisions.md` edits are other tasks.

## Checks

- All 23 quoted old blocks of the proposal were replaced; none remains in the file.
- Provisional OD numbers: none. Every `OD-n` in the file is a final number from Task 4 §1.1 (OD-15, 17, 34, 37, 58, 65, 69, 72, 73, 81, 84, 87, 88, 89, 93).
- Design threats are DT1–DT7; the remaining `T…` tokens are shell IDs.
- Row numbers 2–178 are unique; no proposal IDs (P1–P27) remain in the file.
