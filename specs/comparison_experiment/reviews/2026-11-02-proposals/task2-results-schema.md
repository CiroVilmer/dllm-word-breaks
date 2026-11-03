# Task 2 proposal: `results-schema.md` (2026-11-02)

- **Covers:** `spec-final/results-schema.md` (primary). Cross-file effects are listed for `spec-final/shells.md`, `spec.md`, `preregistration.md` and `open-decisions.md`. Code requirements are listed for `src/dllm_planners/speed/ar.py` and `src/dllm_planners/decoding/loop.py`. No code was edited.
- **Review IDs handled:** R1 M2, R2 M9 (P1); R2 M10 (P2); R1 M4, R2 M11 (P3); R2 M12 (P4); R1 B2 (P5); R1 M3 for F2.6, F2.7/Q2.5, T0.1, T3b.2 (P6–P9); D1 (P10); R2 minors (P12–P17); plus my own checks (P11, P18–P27).
- **Status:** nothing here is reviewed by a human. Items marked "needs Ciro" are the only ones that change a decided wording.
- **Method:** I read `reviews/2026-11-02-spec-claude-review.md`, `decisions/02` and `05`, `spec.md` §2.1–2.8 and §3–6, `shells.md`, the code cited below, and ParallelBench (`literature/pdfs/2510.04767-parallelbench-understanding-the-trade-offs-of.pdf`, p. 6 and p. 20).
- **Advisor pass:** the advisor's points are folded in. Where I went against one, I say so in the change (P3).

## 1. Change list

| # | review ID | verdict | priority | needs Ciro? | one-line summary |
|---|---|---|---|---|---|
| P1 | R1 M2, R2 M9 | accept | A | no | `row_id` hashes an explicit key list (batch, seed, run mode, repeat, warmup, forced length, engine, pair, scoring variant); add `generation_id`; define serialization and the uniqueness rule |
| P2 | R2 M10 | accept | A | no | add `engine`; the HF `generate` timing path must save output ids; NFE, TPF and FLOP columns are empty on `hf-generate` rows |
| P3 | R1 M4, R2 M11 | accept, modified | A | no | one tokens-per-word definition (canonical re-tokenization of the cut text, `retok_tokens`); one source per model × language; `text_source` for E0 and cross-tokenizer rows |
| P4 | R2 M12 | accept | A | no | cell forwards per word = Σ NFE / Σ words; zero-word rows stay in the numerator; row value empty when no words |
| P5 | R1 B2 | accept | A | no | add `grammar_binary_ok` (ParallelBench grammar score, p. 20) |
| P6 | R1 M3 (F2.6) | accept | A | no | per-phase FLOP and byte columns; per-phase times from CUDA events; loop timing syncs at every forward, so loop walls are trace-mode only |
| P7 | R1 M3 (F2.7, Q2.5) | accept | A | no | `subwindow_nfe` JSON list built from `StepRecord.win`; commit forwards excluded by stated rule |
| P8 | R1 M3 (T0.1) | accept | A | no | `tokenizer_id`, `text_source`, `source_row_id`, `out_text`; E0 rows keyed by tokenizer |
| P9 | R1 M3 (T3b.2) | accept, no exception | A | no | `bw_detail` JSON per broken word (pieces, commit forward per piece, subtype, human label); the one-CSV rule stays literally true |
| P10 | D1 | accept | A | no | Dream batch-sweep rows: `pair_id` for Dream, deterministic `batch_id`, `sample_seed` empty at B > 1, `batch_nfe` |
| P11 | advisor | accept | A | no | one generation can serve two pairs: one row per (generation, pair), `stop_ids` JSON, `prompt_sha256`; the union-stop option is offered, not chosen |
| P12 | R2 minor (Dream seeds) | accept, modified | B | no | the seed fields exist; add the sum rule for per-item sufficient statistics |
| P13 | R2 minor | accept | A | no | numerator `bw_broken_multitoken` for broken words among multi-token words |
| P14 | R2 minor | accept | A | no | grammar denominator = `out_words`; `spec` §5 currently says "likewise" (scored words) |
| P15 | R2 minor | accept | A | no | GPU-share denominator = `profile_wall_s` on profile rows; batch-level kernel time; profiler overhead defined |
| P16 | R2 minor | accept | A | **yes** | `gpu_kernel_s` as a sum of kernel durations can exceed the wall time if kernels overlap; union is the alternative. The decided wording says "sum" |
| P17 | R2 minor | accept | B | no | pilot set = one seeded list of `parallel_id`s per benchmark, shared by languages and cells; hash in provenance |
| P18 | advisor | accept | A | no | HF-path fields that the code does not produce: `is_fill`, `max_memory_reserved`, `timing_order`, GPU temperature and clock, exclusivity |
| P19 | advisor | accept | A | no | `batch_nfe`: batch-level forwards of a static batch (needs batched dLLM decoding, WP-D) |
| P20 | advisor | accept | A | no | planner columns: AR rows are `top-k` with k = 1 (drop `ar`); unmapped published planners get `published-only`; add `planner_ordering_score` |
| P21 | decisions/02 §1.3 | accept | A | no | F2.3's prefill and decode split has no source under HF `generate`; take it from the loop rows (`engine = our-loop`) |
| P22 | R1 M3 / own | accept | B | no | rename `exp_multitoken_words` to `exp_multipiece_words` (committed pieces), so the exposure denominator is not the fertility definition |
| P23 | R1 minor (T1–T7) | accept | B | no | the design-threat columns exist; add their derived definitions (share of tokens past EOS, cut rule, flags) |
| P24 | advisor | accept | B | no | `V2-t0.9-sbc` has no quality run; its tokens per word borrowed from `V2-t0.9` is a hypothesis |
| P25 | own | accept | B | no | unit and definition fixes: `wall_s` on HF rows, `decode_s` redefined, OOM rows built from the plan, `speed_point` budget labels |
| P26 | advisor | accept | A | no | cross-file: the Q2.4 words/s uncertainty rule belongs in `preregistration.md` (line 65); the schema only defines the inputs |
| P27 | own | accept, clarified | B | no | `sde.csv` and the bench's `summary.csv`, `paired.csv`, `report.json` are derived files, not shell sources |

**Counts:** 27 changes. Priority A: 20. Priority B: 7. Accepted: 25 (P9 and P27 with a stated change of approach). Modified: 2 (P3, P12). Rejected: 0.

**Needs Ciro:** P16 only (the decided wording "sum kernel durations", `spec.md` line 367). Everything else is a schema, code or wording change inside items that are proposed or that the review already flagged.

**Options left for Ciro, not decided here:** the union-stop run for `QW-ar` under OD-17 (P11); the canonical versus committed token basis (P3, a judgment call that differs from the advisor's suggestion; see P3).

---

## 2. The changes

### P1. `row_id`, keys and uniqueness (R1 M2, R2 M9): accept, A, no

**Evidence checked.**
- `results-schema.md:46` hashes "the key columns 3-40", a numeric range. Rows 47–54 (`run_mode`, batch fields, `repeat_idx`, `is_warmup`, `forced_length`) sit outside it, so timing repeats and batch slots collide.
- Row 115 (line 179) says sensitivity rows are "written by re-scoring with this column changed". A changed column in place cannot hold both τ_Z values under one key.
- The §2 grain sentence (line 15) does name batch slot and repeat, but `row_id` (line 46) does not use them.

**Exact edit.**

File: `spec-final/results-schema.md`

```old
**One row per item × model cell (model, planner, speed point) × language × seed × run mode × batch slot × repeat.**
```

```new
**One row per (generation, pair, scoring variant).** A generation is one decoded or timed output. Its key is item × `model_key` × `decoding` × `max_new_tokens` × prompt (`prompt_sha256`) × `speed_point` × planner (count rule, grouping rule, published name, ordering score, params) × `engine` × `run_mode` × `seed` × batch (`batch_id`, `batch_slot`) × repeat (`repeat_idx`, `is_warmup`) × `forced_length`. `pair_id` is set only for E2 contrasts. `scoring_variant` is set only for re-scored sensitivity rows. A pair row shares its generation with the other pair rows of the same generation (P11).

**Keys and `row_id`.** `row_id` = first 16 hex digits of SHA-256 over the UTF-8 string formed by joining these values with U+001F, in this order:

`model_key, decoding, max_new_tokens, engine, prompt_sha256, benchmark_condition, item_id, lang, n_shots, seed, run_mode, speed_point, planner_count_rule, planner_grouping_rule, planner_published_name, planner_ordering_score, planner_params, tokenizer_id, text_source, source_row_id, batch_size, batch_id, batch_slot, repeat_idx, is_warmup, forced_length, pair_id, scoring_variant`

`experiment`, `spec_name`, `spec_sha256`, `run_id`, `git_sha`, `written_at_utc` and every measured value are not in the key. A shared generation (for example `LL-k2` in E2 and E3a-1) therefore has the same `row_id` in every results CSV that uses it.

**Serialization.** Empty string for an empty or non-applicable field; `null` also becomes the empty string. Integers in decimal, booleans as `true` or `false`. JSON values, including `planner_params`, use `json.dumps(obj, sort_keys=True, separators=(",", ":"))`. Free text (`out_text`, `exclusion_reason`) is never in the key.

**`generation_id`** (new column 147) is the same hash over the key list minus `tokenizer_id`, `text_source`, `source_row_id`, `pair_id` and `scoring_variant`. It is empty for `run_mode = tokenize`.

**`batch_id`** (see P10) is deterministic, so a rerun of the same batch gives the same value.

**Uniqueness and re-runs.** The writer refuses a second row with an existing `row_id` unless the two rows are identical. A re-run of an existing generation replaces its rows and writes a line to the run log. Rows of different `scoring_variant` are different rows with the same generation.

Old row 2 (`results-schema.md:46`):

```old
| 2 | `row_id` | str | — | A | sha256 (first 16 hex) of the key columns 3-40 | all |
```

```new
| 2 | `row_id` | str | — | A | first 16 hex of SHA-256 over the key list in §2, serialized as in §2 | all |
```

Old row 3 (`results-schema.md:47`), `experiment` leaves the key:

```old
| 3 | `experiment` | str | — | A | `e0`, `pilot`, `e2`, `e3a`, `e3b` | all |
```

```new
| 3 | `experiment` | str | — | A | `e0`, `pilot`, `e2`, `e3a`, `e3b`; not part of `row_id` (a generation shared by two experiments has one `row_id` in each CSV) | all |
```

Old row 115 (line 179), sensitivity becomes a variant row:

```old
| 115 | `bw_zipf_tau` | float | Zipf | S | τ_Z used (frozen value; sensitivity rows 1.5 and 2.0 are written by re-scoring with this column changed) | sensitivity |
```

```new
| 115 | `bw_zipf_tau` | float | Zipf | S | τ_Z used for this row (frozen value on `scoring_variant = primary`; 1.5 and 2.0 on the variant rows) | sensitivity |
```

New new columns: `generation_id` (147), `scoring_variant` (172) (§4.9, P2 and P11 below).

**Cross-file effects.** Scripts must filter `scoring_variant = primary` (or the variant the shell names) before any aggregate. Every shell reads the primary rows unless it is a τ_Z sensitivity shell. Task 4: `shells.md` footers that say "the CSV it was built from" need no change.

---

### P2. `engine` and the HF `generate` timing path (R2 M10): accept, A, no

**Evidence checked.**
- `src/dllm_planners/speed/ar.py:326-334`: `new_ids = generate(...)` is counted with `count_new_tokens` and then discarded. `per_request` keeps only `repeat`, `request`, `latency_s` and `new_tokens`. No output ids reach the result.
- `speed/ar.py:203-217` (`default_generate`): one `model.generate` call per batch. There is no prefill or decode split, and no NFE counter.
- `speed/ar.py:347`: only `max_memory_allocated` is recorded. `max_memory_reserved` is not.
- `speed/ar.py:220-233` (`speed_env`): no GPU exclusivity field.
- `spec.md` §10 (readiness table, "E2 timing") already lists reserved memory and GPU exclusivity as missing. It does not list output ids.
- `AGENTS.md` (`Research-code conventions`): NFE is counted "in the single decode loop, never by formula".

**Why it matters.** Without ids, the words of the timed output cannot be counted, so seconds per word for the primary AR path has no data. The only remaining word source is a tokens-per-word value from another run (P3). Keeping ids also lets Q2.4 check that conversion on the timed text (P3).

**Exact edit.**

Old row 124 (line 198):

```old
| 124 | `nfe_total` | int | forwards | D | forwards counted in the loop (or by the AR path), all roles | Q2.2, all cost axes |
```

```new
| 124 | `nfe_total` | int | forwards | D | forwards counted in the decode loop, all roles; empty when `engine = hf-generate` (counted only in the loop, never by formula, AGENTS.md) | Q2.2, all cost axes |
```

New column 146, `engine` (§4.9 below): values `our-loop` (dLLM decode loop, AR quality rows, AR loop timing check) and `hf-generate` (AR primary timing).

Rule for §6 (new bullet; §6 has no other change from this proposal):

```new
- `hf-generate` rows leave `nfe_*`, `tpf_*`, `forwards_per_word`, `flops_*` and `bytes_*` empty. Their FLOPs come from the loop row with the same `generation_id`, when one exists.
```

**Code requirements (not edited here).** `speed/ar.py` must keep the per-request output ids (decoded to `out_text` and `retok_tokens` by the builder, which needs the tokenizer), record `max_memory_reserved`, and write the manifest fields the CSV needs (see P18).

**Cross-file effects.** `spec.md` §10 readiness table: add "output ids saved by the timing path (`speed/ar.py:326-334`)". Task 4: `shells.md` T2.2 row "our loop, timing (Q2.7 check)" gets `engine = our-loop`; its HF rows get `engine = hf-generate`.

---

### P3. One tokens-per-word definition and one source per model × language (R1 M4, R2 M11): accept, modified, A, no

**Evidence checked.**
- `spec.md:153`: "Tokens per word (fertility) | output tokens before the first stop / output words".
- `spec.md:260` (Q0.1 method): "Each text is tokenized whole (no special tokens, no chat template)". The same method covers AR outputs, so Q0.1 already uses re-tokenized text. §2.6 and Q0.1 disagree.
- Row 103 (line 167): `out_tokens_content` / `out_words`, which is the generated-token version.
- `spec.md:345` (Q2.4): "from Q0.1 on that model's outputs". Q0.1 covers FLORES references and AR outputs only (`spec.md:255-259`), so dLLM outputs have no defined source.
- `results-schema.md:231`: "from E0 rows of that model and language". No E0 row is keyed by model (`results-schema.md:23`, `model_key` = "the tokenizer's model"), so the pointer is wrong.

**Decision in this proposal.** One definition, the one E0 needs for references: tokens per word = canonical tokens of the cut text under the model's tokenizer (no special tokens) divided by `\p{L}+` words. Generated (committed) tokens stay in `out_tokens_content` for TPF and FLOPs per token; they are not the fertility count.

**Why not the advisor's suggestion (generated tokens).** A FLORES reference has no generated tokens, so E0 needs the canonical count anyway, and T0.1's re-tokenized AR rows need it too. The cost is a possible gap between generated and canonical counts for a model (a non-canonical split). That gap is measured as the diagnostic `out_tokens_content / retok_tokens` per cell, and it enters Q2.4 as a stated caveat, not as a silent bias. This is a judgment call, and the reviewer could disagree; the diagnostic is what would show it.

**One source per model × language (for decisions).** For each model and language the decision source is that model's own trace-mode rows on MGSM-0, status `ok`, with `scoring_variant = primary`. Pooled: Σ `retok_tokens` / Σ `out_words`. This is the same workload as the timed prompts (`spec.md` Q2.4: MGSM-0 prompts). The FLORES references and the other benchmarks' outputs are descriptive rows in T0.1 with their own `text_source`.

**Caveats (hypotheses).**
- `V2-t0.9-sbc` has no quality run (`spec.md:278`). Its value is borrowed from `V2-t0.9`, which assumes the sub-block cache does not change the greedy output. [hypothesis; P24]
- The forced timing output continues past EOS (`spec.md` Q2.4 "forced length"). Its words may differ from content words. The timed text is saved (P2), so the Q2.4 conversion can be checked on it.

**Exact edit.**

Old row 102 (line 166):

```old
| 102 | `multi_token_words` | int | words | S | words covered by ≥ 2 output tokens | Q0.1, exposure denominator |
```

```new
| 102 | `multi_token_words` | int | words | S | words covered by ≥ 2 canonical tokens (tokenization of `out_text` under `tokenizer_id`) | Q0.1, T0.1, broken-word multi-token rate (`bw_scored_multitoken`) |
```

Old row 103 (line 167):

```old
| 103 | `tokens_per_word` | float | tokens/word | S | `out_tokens_content` / `out_words` | Q0.1, Q2.2 decomposition, Q2.4 words/s |
```

```new
| 103 | `tokens_per_word` | float | tokens/word | S | `retok_tokens` / `out_words`; empty when `out_words` = 0; cell value is pooled (§5) | Q0.1 (T0.1), Q2.2 decomposition, Q2.4 words/s (decision source: §5) |
```

New column 154 `retok_tokens` and 153 `out_text` (§4.9). New column 150 `tokenizer_id`, 151 `text_source`, 152 `source_row_id`.

Old row 100 (line 164), clarify that the generated count is not the fertility count:

```old
| 100 | `out_tokens_content` | int | tokens | D | output tokens before the first stop | TPF content, fertility |
```

```new
| 100 | `out_tokens_content` | int | tokens | D | generated (committed) tokens before the first stop; not the fertility count (use `retok_tokens`) | TPF content, FLOPs per token, `nfe_to_last_content` |
```

Old `spec.md:153` (Task 4 applies it):

```old
| Tokens per word (fertility) | output tokens before the first stop / output words | tokens per word |
```

```new
| Tokens per word (fertility) | canonical tokens of the cut output (`retok_tokens`) / `\p{L}+` words; one definition for E0 references and model outputs; pooled over a cell | tokens per word |
```

**Cross-file effects.**
- `spec.md:260` (Q0.1) already describes this. Task 4 adds the statement that dLLM outputs are a part (b) source, and that the decision source is §5 of the schema.
- `spec.md:345` (Q2.4): replace "(from Q0.1 on that model's outputs)" with "(the cell's own MGSM-0 trace outputs, §5 of `results-schema.md`; `V2-t0.9-sbc` uses `V2-t0.9`'s value [hypothesis])".
- `results-schema.md:231` (§5 bullet): the pointer to "E0 rows" is wrong. P25 rewrites it.
- The uncertainty of tokens per word enters Q2.4 through the rule in `preregistration.md:65` (P26).

---

### P4. Forwards per word at cell level (R2 M12): accept, A, no

**Evidence checked.** Row 131 (line 205) defines `forwards_per_word` per row as `nfe_total` / `out_words`. That is undefined when `out_words = 0` (for example a timed or empty output), and a mean of row ratios is biased for the cell.

**Exact edit.**

Old row 131 (line 205):

```old
| 131 | `forwards_per_word` | float | forwards/word | S | `nfe_total` / `out_words` | F3a.3, Q3a.4, Q3a.5, F2.5 |
```

```new
| 131 | `forwards_per_word` | float | forwards/word | S | row value `nfe_total` / `out_words`; empty when `out_words` = 0 or `engine = hf-generate`. The cell value is pooled (§5), never a mean of row values | F3a.3, Q3a.4, Q3a.5, F2.5 |
```

Added to §5 (see P25): cell value = Σ `nfe_total` / Σ `out_words`, where the numerator includes rows with zero words (their forwards are real cost); empty if the denominator is 0.

**Zero-word rows.** Such a row contributes its NFE to the numerator and 0 to the denominator. Dropping it would make the cell look cheaper. Per-item log ratios (Q2.2) use `nfe_total` directly and are unaffected.

**Cross-file effects.** Task 4: `spec.md:152` ("Forwards per output word | NFE / output words") gets "pooled over the cell; see the schema". `spec.md` Q3a.4 and T3a.3 use the same cell values (see P25 for the mean-versus-pooled item).

---

### P5. ParallelBench binary grammar score (R1 B2): accept, A, no

**Evidence checked.**
- `decisions/02` §1.2 (`decisions/02-metrics.md:43`): "ParallelBench's binary score is secondary."
- ParallelBench (`literature/pdfs/2510.04767-...pdf`), p. 20, Appendix C "Evaluation Metrics": "The grammar score, evaluated using the tool from Morris (2025), is 1 for grammatically correct outputs and 0 otherwise." The Morris (2025) reference is `language-tool-python` (bibliography, same PDF). p. 6 (Text Writing) introduces the score.
- `results-schema.md` has no binary column; `grammar_matches` (row 116) is a count.

**What the paper does not say.** Which LanguageTool rule categories make an output ungrammatical. So the rule below is [proposed], not sourced.

**Exact edit.** New column 160 `grammar_binary_ok`, §4.9. Definition: `1` if `grammar_matches` = 0 under the same LanguageTool rule set as row 116 (GRAMMAR and CONFUSED_WORDS), else `0`; empty if `out_words` = 0 (an empty output is not "grammatically correct").

**Hypothesis to check.** On 512-token outputs almost every output will have at least one match, so the binary score may saturate near 0 and separate little [hypothesis]. The per-100-words count (row 116) is the more informative one; the binary score is reported as the paper defines it.

**Cross-file effects.** Task 4: `shells.md` T2.1 footer ("Grammar matches per 100 words go in a companion column group") adds "grammar binary share, within language". Could not check: the exact LanguageTool category ids for Spanish (see §4).

---

### P6. Per-phase FLOPs, bytes and times for F2.6 (R1 M3): accept, A, no

**Evidence checked.**
- `decoding/loop.py:34-43`: `_sync` and `_now` call `torch.cuda.synchronize` at every forward. The per-forward timings in the trace (`cost.t_forward_ms`, `loop.py:65-76`) therefore include host syncs and are trace-mode only. They are not a speed measure, which matches `results-schema.md:216` ("empty in trace rows").
- The decided timing protocol (`decisions/02` §1.3) says "synchronize only at item edges (CUDA events per forward)". Timing mode must use events recorded without host sync.
- Rows 138-139 (lines 217-218): `prefill_s` and `decode_s` exist, but `decode_s` has no commit or canvas definition.
- F2.6 needs per-phase FLOPs and bytes (AR prefill, AR decode, block forward, canvas forward; `shells.md` F2.6). Row 132 and 135 are cell totals only.
- `trace/schema.py:169-197` (`StepRow.role`, `cost`): per-forward role is in the trace, so per-phase sums are a builder job.

**Exact edit.** Replace the timing definitions in rows 138 and 139 and add columns 163–169 (§4.9).

Old row 138 (line 217):

```old
| 138 | `prefill_s` | float | s | P | prefill time (AR and block models; empty for full canvas) | F2.3 |
```

```new
| 138 | `prefill_s` | float | s | P | CUDA-event time of the prefill forwards, our loop only; empty for `hf-generate` (one `generate` call) and for full canvas | F2.3, F2.6 |
```

Old row 139 (line 218):

```old
| 139 | `decode_s` | float | s | P | decode time (AR and block models) | F2.3 |
```

```new
| 139 | `decode_s` | float | s | P | CUDA-event time of the decode forwards (AR decode steps, block forwards, canvas forwards); excludes commit (`commit_s`); our loop only | F2.3, F2.6 |
```

New: `commit_s` (163), `flops_prefill` (164), `flops_step` (165), `flops_commit` (166), `bytes_prefill` (167), `bytes_step` (168), `bytes_commit` (169). The builder checks `flops_total` = sum of the three FLOP columns, and `bytes_total` likewise.

**F2.6 per-phase points.** Achieved FLOP/s per phase = (`flops_*`) / (`*_s`), over timing or profile rows only. Arithmetic intensity per phase = (`flops_*`) / (`bytes_*`).

**Cross-file effects.**
- `spec.md:159` (GPU-kernel share in the table): no change.
- Task 4: `shells.md` F2.6 gets its data columns from these rows.
- The code note (not edited): the timing mode of `decoding/loop.py` must record CUDA events per forward without host sync. That is WP-F in `spec.md` §10.

---

### P7. Sub-window forwards for F2.7 and Q2.5 (R1 M3): accept, A, no

**Evidence checked.**
- `decoding/windows.py:8-48` (`AbsoluteAlignedBlocks`): Fast-dLLM v2 blocks of 32 are split into sub-windows of 8, numbered from left to right.
- `decoding/records.py:14-45` (`StepRecord`): `block` and `win` (start and end) are recorded on every forward.
- `spec.md` Q2.5 method: "using each item's per-sub-block forward counts from `V2-t0.9` traces". No column holds them, so F2.7 cannot be built from the CSV today.

**Exact edit.** New column 158 `subwindow_nfe`, §4.9: a JSON list, in generation order, of the number of decode forwards in each sub-window (8 positions for Fast-dLLM v2). The sub-window ordinal is the list index. Commit forwards are not in this list (they are per block and are in `nfe_commit`). Empty outside block models.

**Stated rule for Q2.5 (the batch simulation).** A row that has stopped contributes 0 forwards to later sub-windows of the batch. This is a method choice; the decided text says only "per-row forwards".

**Cross-file effects.** `spec.md` Q2.5 method [proposed, OD-38]: add "decode forwards per sub-window from `subwindow_nfe`; commit forwards excluded, the rule above". Task 4: F2.7's "Estimated" footer names this column.

---

### P8. E0 rows and T0.1's text sources (R1 M3): accept, A, no

**Evidence checked.** `results-schema.md:23` says E0 rows use `model_key` = "the tokenizer's model", which is ambiguous: four models share Qwen2.5 (Fast-dLLM v2, Dream, Qwen2.5-7B, and Nemotron's tokenizer differs). `shells.md` T0.1 has text sources "FLORES+ devtest refs", "Llama-3 outputs (re-tokenized)" and "Qwen2.5-7B outputs" (rows 17–28). A text that is re-tokenized needs its text in the CSV.

**Exact edit.**

Old row (`results-schema.md:23`):

```old
- E0 rows (FLORES references, no decoding) use `run_mode = tokenize`, `model_key` = the tokenizer's model, and empty decoding columns.
```

```new
- E0 rows (no decoding) use `run_mode = tokenize`, `model_key` empty, `tokenizer_id` set to the tokenizer measured, `text_source` set to `flores-devtest-ref` (a reference) or `reretokenized-output` (another row's `out_text`, named by `source_row_id`), and empty decoding columns. One tokenize row per (text, tokenizer). Shared tokenizers are measured once per text.
```

New columns 150–153 (§4.9): `tokenizer_id`, `text_source`, `source_row_id`, `out_text`.

**Why `out_text` is in the CSV.** T0.1's re-tokenized rows (LLaDA's tokenizer on Llama-3 outputs) need the text. `out_text` also serves the audit and the T7 cut rule (P23). It is free text, so it is outside the key, and it makes the CSV larger; OD-58 (commit policy) must say whether item-level text is committed (P27).

**Cross-file effects.** Task 4: `shells.md` T0.1 gets a "text source" column that reads `text_source`, and the rows "Qwen2.5-7B outputs" and "Llama-3 outputs" are `own-output` rows. The rule "Every table and plot is generated from the results CSV by a script" holds with no exception.

---

### P9. Piece-level detail for T3b.2 (R1 M3): accept, no exception, A, no

**Evidence checked.**
- `trace/schema.py:199-215` (`TokenRow`): `piece`, `reveal_fwd` (forward at which the token was committed), `char_span` and `word_id_true` are in the trace.
- `shells.md` T3b.2 needs piece strings, commit steps and "intended word (annotator)". The last comes from the labelling sheets (`spec.md` §11.3 and `decisions/02` §5), not from any run.
- The decided rule (`decisions/05`, `results-schema.md:9`) is "every table and plot is generated by script from one results CSV". A trace read would break it.

**Choice.** Put the piece-level detail on the row as JSON (no exception, no auxiliary table). The label join is a builder input, like a scorer's input. It does not make T3b.2 read anything else.

**Exact edit.** New column 161 `bw_detail`, §4.9. JSON list, one object per broken word, in text order:

```new
{"start": <int, character offset in out_text>, "word": <str>, "subtype": <"non-word"|"splice"|"duplicate">, "pieces": [<str>, ...], "commit_fwd": [<int>, ...], "same_forward": <bool>, "label": <str or null>}
```

`pieces` are the token strings of the word's committed tokens, `commit_fwd` the forward index of each piece (`reveal_fwd`), and `same_forward` is true when two pieces share a forward. `label` is the human intended word when the word was labelled; the builder joins it from the labelling sheet. Empty when the row has no broken word.

**Size.** Broken words are a small share of words (a few per cent at most in our expectation; hypothesis), so the JSON is small.

**Cross-file effects.** Task 4: `shells.md` T3b.2 reads `bw_detail` and `label`. The selection rule (fixed seed, labelled words only) is unchanged. Labels are needed before T3b.2 can be built, which fits its "illustration" status.

---

### P10. Dream batch-sweep rows (D1): accept, A, no

**Evidence checked.**
- D1 (`reviews/2026-11-02-spec-claude-review.md` §1): Ciro kept Dream's batch sweep. `decisions/04` §7 and `03` §1 are corrected to match.
- The spec still says otherwise: `spec.md:324` "Dream vs Qwen2.5-7B (batch 1 only, no batch sweep)"; the Q2.4 question (`spec.md` ~line 338–341) names two families only. Task 4 must update both.
- Dream's pair is `dream-7b-instruct|qwen2.5-7b-instruct-ar` (`spec.md` Q2.1 cells; `QW-ar@dream`). Its AR partner's timing rows are shared with the Fast-dLLM v2 pair when the prompts are identical (P11).
- `speed/ar.py:240-244` (`_batches`): static batches are built by cycling prompts. Dream's canvas batches need equal prompt length or padding [hypothesis, readiness audit as cited in `spec.md` §10, WP-D].

**What must hold for Dream rows.**
- `family = full-canvas`, `paradigm = full-diffusion`, `model_cell = DR-k2` (or `DR-k4`), `pair_id = dream-7b-instruct|qwen2.5-7b-instruct-ar`, `is_primary_point` true for k = 2 (existing columns, rows 19, 20, 22, 30 of `results-schema.md`).
- `batch_id` is deterministic (P1), so the AR and dLLM rows of one batch can be matched.
- `sample_seed` is empty at B > 1 (below).
- `batch_nfe` (P19) holds the batch's forwards.

**Exact edit.**

Old row 46 (`results-schema.md:90`):

```old
| 46 | `sample_seed` | int | — | D | per-item seed actually used (`result.json` `seed`) | reproducibility |
```

```new
| 46 | `sample_seed` | int | — | D | per-item seed actually used (`result.json` `seed`); empty for batched rows (B > 1), where one generator serves the whole batch and the batch's seed is the cell `seed` (in the manifest) | reproducibility |
```

Old row 49 (`results-schema.md:93`):

```old
| 49 | `batch_id` | str | — | D | id of the static batch this row ran in | Q2.4 |
```

```new
| 49 | `batch_id` | str | — | A | first 16 hex of SHA-256 over the JSON list `[model_key, batch_size, forced_length, [prompt_sha256 of each slot, in slot order]]` (`null` allowed for `forced_length` on quality rows). Deterministic: a rerun of the same batch has the same `batch_id` | Q2.4 |
```

**Pair-id handling.** One row per (generation, pair) (P11), so the Qwen2.5-7B timing rows serve both Fast-dLLM v2 and Dream at each B if the prompts are identical, and two sets of rows with two `prompt_sha256` values if not.

**Cross-file effects.**
- Task 4: `shells.md` F2.2 and T2.2 need a Dream panel or rows (Q2.4 now has three full-canvas and block families: Fast-dLLM v2 vs Qwen, LLaDA vs Llama-3, Dream vs Qwen).
- `spec.md` Q2.4 and Q2.3 text must drop "batch 1 only, no batch sweep" for Dream (D1, already decided).
- Code (not edited): batched dLLM decoding (WP-D, `spec.md` §10). Without it, no dLLM batch row exists. The loop rejects anything but batch 1 (`decoding/loop.py:259`).

---

### P11. One generation, two pairs; prompt identity and stop sets (advisor point 7; D1): accept, A, no

**Evidence checked.**
- `spec.md:63` (Prompt route): `QW-ar` is paired with two stop sets, `[151645]` (Fast-dLLM v2) and `[151645, 151643]` (Dream), and may need one run per pair "unless the two rendered prompt-id sequences are identical" (OD-17).
- Old row 22 (`pair_id`) holds one string, so a shared AR generation cannot name two pairs.
- The cut, and therefore the score, depends on the stop set: a `<|endoftext|>` before `<|im_end|>` cuts the Dream-pair output and not the Fast-dLLM v2 one.

**Exact edit.** Row 22 (`results-schema.md:66`):

Old row 22:

```old
| 22 | `pair_id` | str | — | A | e.g. `fast-dllm-v2-7b|qwen2.5-7b-instruct-ar`; empty outside E2 pairs | Q2.1, Q2.3, Q2.4, Q2.8, Q2.9 |
```

```new
| 22 | `pair_id` | str | — | A | one pair per row; e.g. `fast-dllm-v2-7b|qwen2.5-7b-instruct-ar`, `dream-7b-instruct|qwen2.5-7b-instruct-ar`, `llada-8b-instruct|llama-3-8b-instruct-ar`; empty outside E2 pairs. A generation that serves two pairs has one row per pair, with the same `generation_id` and its own cut (`stop_ids`) | Q2.1, Q2.3, Q2.4, Q2.8, Q2.9 |
```

New columns 147 `generation_id`, 148 `stop_ids`, 149 `prompt_sha256` (§4.9).

**Rule for sums.** Cost sums and batch throughput count each `generation_id` once. Quality contrasts use one row per pair, as their cut differs.

**Option (not chosen; for OD-17).** Generate `QW-ar` once under the union of the two stop sets and cut per pair. Greedy decoding gives the same tokens before the first stop of either set, so the cut outputs are the same as two runs. [hypothesis: holds for batch-1 greedy decoding; a CPU check on the two prompt sets decides it.] The union run is longer, which matters for timing only, and timing uses forced lengths. This is a run-plan choice, so it stays an OD-17 option.

**Cross-file effects.** Task 4: `spec.md:63` (OD-17) adds the `prompt_sha256` check and the `stop_ids` cut; `open-decisions.md` OD-17 gets the union option.

---

### P12. Dream seed fields and the sum rule (R2 minor): accept, modified, B, no

**Evidence checked.** `seed` (45) and `sample_seed` (46) already exist, so the fields are there. What is missing is the rule. The review asked for seed fields "needed to sum sufficient statistics per item over seeds". `spec.md:170` says the item's score is the mean over its two seeds, and the chrF++ statistics are not addressed.

**Exact edit.** Add to §5 (P25): "Dream (`seed` ∈ {0, 1}, one row per seed per item): the item score (MGSM, MMLU-ProX, IFEval) is the mean of its two seed rows. The chrF++ sufficient statistics (`chrf_stats`) of the two seed rows are summed per item before the corpus sum. Seeds are never resampled."

**Hypothesis to check.** Summing statistics over both seeds leaves the chrF++ corpus score unchanged compared with averaging them, because the chrF++ precision and recall are ratios of counts [hypothesis; the sacrebleu 2.6.0 source is not in this repo and must be read before the claim is used].

**Cross-file effects.** The rule itself belongs in `preregistration.md:20` (already says "mean over its two seeds") and `spec.md:170`: add "chrF++ statistics are summed over seeds per item". Task 4 does the wording.

---

### P13. Broken words among multi-token words: numerator (R2 minor): accept, A, no

**Evidence checked.** Row 108 (line 172) has `bw_scored_multitoken` (denominator). The rate "over multi-token words" (`spec.md:142`, `decisions/02` §1.2) needs a numerator of broken words that are multi-token. Splice and duplicate can be single-token words, so `bw_broken` is not the right numerator.

**Exact edit.** New column 159 `bw_broken_multitoken`, §4.9: "broken words (any subtype) whose word is multi-token (`multi_token_words` definition); numerator of the broken-word rate over multi-token words". Derived rate in §5 (P25).

---

### P14. Grammar denominator (R2 minor): accept, A, no

**Evidence checked.** `results-schema.md` §5 (line 228): "grammar per 100 words likewise", which means the scored-word denominator of the broken-word rate. Grammar is not scored per word; `grammar_matches` is counted over the whole cut output.

**Exact edit.** §5 bullet (P25): "Grammar per 100 words (within language) = 100 × Σ `grammar_matches` / Σ `out_words`, over rows with `scoring_variant = primary`, status `ok`." The denominator is the same in both languages, so the contrast is a within-language delta, as decided.

---

### P15. GPU-kernel share: denominator, batch and profiler overhead (R2 minor): accept, A, no

**Evidence checked.**
- Rows 143-144 (lines 222-223): `gpu_kernel_share` = `gpu_kernel_s` / `wall_s`. `wall_s` is empty at B > 1 (batch rows) and is the timing-mode wall, not the profiled one.
- `spec.md:159` and `preregistration.md:72`: "Σ kernel durations / wall time". The profiler adds overhead, so the profiled wall differs from the timing wall.

**Exact edit.**

Old row 144 (line 223):

```old
| 144 | `gpu_kernel_share` | float | fraction | P | `gpu_kernel_s` / `wall_s` | Q2.6, T2.2 |
```

```new
| 144 | `gpu_kernel_share` | float | fraction | P | `gpu_kernel_s` / `profile_wall_s`; profile rows only (never the timing rows' wall) | Q2.6, T2.2 |
```

Old row 143 (line 222):

```old
| 143 | `gpu_kernel_s` | float | s | P | Σ kernel durations from the profiler Chrome trace (profile rows) | Q2.6 |
```

```new
| 143 | `gpu_kernel_s` | float | s | P | kernel time from the profiler Chrome trace over the profiled segment; batch-level (repeated on the batch's rows) at B > 1. Sum versus union: P16 | Q2.6 |
```

New column 162 `profile_wall_s` (§4.9). **Profiler overhead** (derived, §5): `profile_wall_s` / `batch_wall_s` of the timing row with the same `batch_id` (same batch, profiler off). This is the measure to report next to the share.

**Cross-file effects.** Task 4: `spec.md:159`, `:367` (the wording is P16), `:630`, and `preregistration.md:72` change "/ wall time" to "/ profiled wall time". The Q2.6 bar (70%) is not changed.

---

### P16. Sum or union of kernel time (R2 minor, Q2.6): accept, A, **needs Ciro: yes**

**Evidence checked.** `spec.md:367` (Q2.6, "How" [decided]): "sum kernel durations from the exported Chrome trace". `spec.md` Q2.6 also cites a serving paper that warns that a profiler summary can double-count. Kernels on several CUDA streams can overlap in the trace, in which case the sum exceeds the wall time and the share is above 1.

**Option A (keep the decided wording).** Sum durations. Add a check column: `gpu_kernel_overlap_s` = sum minus union. If it is near 0, nothing changes.
**Option B (change the decided wording).** Use the union of kernel intervals (no double count) as the numerator. This changes a decided item, so it needs Ciro.

**Exact edit (for option A, the no-change path).** Add column `gpu_kernel_overlap_s` (float, s, P: sum of kernel durations minus the union over the segment) after 162. Nothing else changes. If the overlap is material, Ciro chooses option B.

**Cross-file effects.** `spec.md:367` and `open-decisions.md`: a new OD item for Ciro's choice.

---

### P17. Pilot set as one seeded list (R2 minor): accept, B, no

**Evidence checked.** `spec.md:81` sets 50 pilot items per benchmark and language, and `spec.md:82` draws the Q2.9 subsample with a fixed seed. Nothing says how the 50 pilot items are drawn, or that es and en get the same ids. `split_role` (row 12) is per row, so nothing prevents an es item and its en twin from having different roles.

**Exact edit.** Row 12 (`results-schema.md:56`):

Old row 12:

```old
| 12 | `split_role` | str | — | A | `pilot`, `main`, `dev` | Q-all (exclusion), SDE recomputation |
```

```new
| 12 | `split_role` | str | — | A | `pilot`, `main`, `dev`; a function of (benchmark, `parallel_id`) only, from one seeded list per benchmark (drawn with a fixed seed, frozen before the pilot with the preregistration, D5). The es and en rows and every cell of an item share the role. The list's SHA-256 is `pilot_set_sha256` (173) | Q-all (exclusion), SDE recomputation |
```

Cross-file: `spec.md:81` (Task 4): add "one seeded list of `parallel_id`s per benchmark, frozen with the preregistration before the pilot (D5)". The seed and the rule are a proposal for Ciro's approval, as the other D5 items are; no new run.

---

### P18. HF-path fields the code does not produce (advisor point 2): accept, A, no

**Evidence checked.**
- `speed/ar.py:203-217`: no per-forward or per-role timing on the HF path.
- `speed/ar.py:240-244`: last batch refilled by cycling the prompts. Those filler rows are real compute but are duplicates of items, so they must not enter item statistics.
- `speed/ar.py:347`: `max_memory_allocated` only.
- `speed/ar.py:220-233`: no GPU exclusivity, no temperature, no clock.
- `spec.md` §7 requires GPU exclusivity (line 540), and review T4 asks for a randomized or interleaved timing order with clock and temperature records.

**Exact edit.** New columns (§4.9): `is_fill` (156), `timing_order` (155), `gpu_temp_c` (170), `gpu_sm_clock_mhz` (171). `gpu_exclusive` (62) and `nvidia_smi_snapshot` (63) already exist; they need a source on the HF path. `peak_mem_reserved_gib` (142) needs `max_memory_reserved` on the HF path.

**Code requirements (not edited here).** `speed/ar.py` marks filler rows, records `max_memory_reserved`, samples temperature and clock at each timed batch, records the timing order, and reports GPU exclusivity. These are the readiness-table items in `spec.md` §10 plus the ones above.

**Cross-file effects.** Task 4: `spec.md` §10 readiness table: add "filler flag, output ids, timing order, per-batch temperature and clock" to the "E2 timing" row.

---

### P19. Batch-level forwards (advisor point 5): accept, A, no

**Evidence checked.** For a threshold model in a static batch, the batch runs each sub-window until its slowest row finishes (the straggler effect in `spec.md` Q2.5, line 355). A row's own `nfe_total` is not what the batch executed, so Q2.4's F2.6 largest-batch points cannot be read from row NFE.

**Exact edit.** New column 157 `batch_nfe` (§4.9): "forwards the static batch executed in the loop, repeated on the batch's rows; equal to `nfe_total` at B = 1; empty for `hf-generate`". Needs batched decoding (P10, WP-D).

---

### P20. Planner columns (advisor point 8): accept, A, no

**Evidence checked.**
- AGENTS.md (`Research-code conventions`): "AR baselines (`paradigm: autoregressive`) are planner `top-k` with k = 1."
- Row 25 (line 69) lists `ar` as a `planner_count_rule` value, which contradicts that.
- Row 25 also lists `eb-sampler`, `dus` and `pard` as count rules. AGENTS.md defines count rules as `top-k`, `threshold`, `factor`; the published names are not count rules, and their mapping is unverified (AGENTS.md; review §3.5 "DUS holds; PARD does not").
- The review (§3.5) flags the `top-k` naming clash with ADR-0001 (harness fixed k versus scheduled). It is for `open-decisions.md`, not for this schema.

**Exact edit.**

Old row 25 (`results-schema.md:69`):

```old
| 25 | `planner_count_rule` | str | — | A | `top-k`, `top-k-schedule`, `top-k-schedule-dream`, `threshold`, `factor`, `eb-sampler`, `dus`, `pard`, `ar` | E3a, E3b |
```

```new
| 25 | `planner_count_rule` | str | — | A | `top-k` (fixed k; AR rows are `top-k` with k = 1 and `paradigm = autoregressive`), `top-k-schedule` and `top-k-schedule-dream` (harness names, LLaDA and Dream; the naming clash is in `open-decisions.md`), `threshold`, `factor`, `published-only` (EB-Sampler, DUS, PARD, SetCommit: identified by `planner_published_name`, count rule not mapped) | E3a, E3b |
```

New column 174 `planner_ordering_score` (`confidence`, `low-confidence`, `entropy`, `random`; empty for AR rows) in §4.9. It is the third axis the review names (`results-schema.md` row 26 is grouping only).

**Cross-file effects.** `spec.md` §2.5 (planner table): the published planners are "unknown" or "yes" for families; the schema does not decide the mapping. `open-decisions.md`: the clash (review §3.5) and the `published-only` value.

---

### P21. F2.3 prefill and decode split (decisions/02 §1.3 coverage): accept, A, no

**Evidence checked.** `shells.md` F2.3 shows "stacked prefill and decode for AR and block models". Rows 138-139 source the split from the timing rows; the HF path cannot give it (P2, `speed/ar.py:203-217`). The loop's per-role times exist (`decoding/loop.py` role per forward) but only with host sync (P6).

**Exact edit.** No column change: `prefill_s` and `decode_s` (P6) are sourced from `engine = our-loop` timing rows. F2.3's AR bars therefore come from the loop's check path, not the HF primary path. The HF path gives total seconds only.

**Cross-file effects.** Task 4: `shells.md` F2.3 footer: "AR prefill and decode from the loop path; HF `generate` gives totals only". Code (not edited): the loop's timing mode per P6.

---

### P22. `exp_multitoken_words` renamed to `exp_multipiece_words` (own check): accept, B, no

**Evidence checked.** Row 117 (line 186) defines `exp_multitoken_words` as "multi-token words in the output". After P3, "multi-token" means canonical tokens. The exposure question (`spec.md` Q3a.3) asks about words whose committed pieces were revealed in the same forward, which needs committed pieces. A word that is one committed token cannot be split, so it is not in the denominator. The denominator must therefore count committed pieces.

**Exact edit.**

Old row 117 (`results-schema.md:186`):

```old
| 117 | `exp_multitoken_words` | int | words | D/S | multi-token words in the output (before first stop), trace mode | Q3a.3 |
```

```new
| 117 | `exp_multipiece_words` | int | words | D/S | words in the output (before first stop) covered by ≥ 2 committed pieces (generation-side tokens, from the trace's `char_span` and `reveal_fwd`), trace mode; not the fertility definition | Q3a.3 (exposure denominator) |
```

Cross-file: `spec.md` Q3a.3 "Definition" ("Spanish multi-token words ... / all Spanish multi-token words") → "multi-piece words (≥ 2 committed pieces)". Task 4 applies it. The exposure value (`exp_cocommitted_words` / `exp_multipiece_words`) is unchanged in form.

---

### P23. Design-threat columns (review §3.4, T1–T7): accept, B, no

**Evidence checked.** Each threat has a column or a derivation already. The rest needs its definition stated:
- **T1** (full canvas: cap-set Q2.3): `out_words` (row 98) and `out_tokens_content` (100) exist. The es−en contrast of tokens per output is a derived quantity.
- **T2** (Q2.2 mixes three factors): `tpf_content` (129) and `retok_tokens`/`out_words` exist; the co-primary contrast of log(1 / content TPF) is derived.
- **T3** (forced length past EOS): share of tokens past EOS = 1 − `out_tokens_content` / `out_tokens_raw` on quality rows; on forced timing rows, the same on the saved output. Derived.
- **T4** (timing order): `timing_order` (P18).
- **T5** (truncation imbalance): `truncated` (79) and `stopped_by` (78) exist; the flag is derived.
- **T6** (MMLU extraction asymmetry): `mmlu_extraction_failed` (89) and `mmlu_symmetric_correct` (88) exist.
- **T7** (FLORES cut after stripping leading whitespace): it is part of the `out_text` cut rule (P25).

**Exact edit.** Derived quantities in §5 (P25). No new column except those already listed.

---

### P24. The cache-on cell has no quality run (advisor point 4): accept, B, no

**Evidence checked.** `spec.md:277` (E2 shared cells) lists `V2-t0.9` for quality and no quality row for `V2-t0.9-sbc`. Q2.4's sub-block-cache comparison (`V2-t0.9-sbc` vs `V2-t0.9`) therefore uses `V2-t0.9`'s tokens per word.

**Exact edit.** In P3's source rule, add: "`V2-t0.9-sbc` uses the value of `V2-t0.9` [hypothesis: the sub-block cache does not change greedy outputs; not measured]." The row's `tokens_per_word_source_cell` is not a column; the §5 rule names the cell used.

---

### P25. Units, definitions and derived quantities (own check): accept, B, no

**Evidence checked.**
- `results-schema.md:228-234` (§5) has the derived bullets. Four are wrong or incomplete: throughput and words/s point to "E0 rows" (P3); "grammar per 100 words likewise" (P14); the cell-level forwards and tokens per word are not stated (P4); the exposure and percentile rules lack their filters.
- Row 136 (line 210, `arith_intensity`) is per row; the cell value must be pooled (Σ flops / Σ bytes).
- `speed/ar.py:337-341`: on OOM `run_speed` sets `oom_at_batch` and returns with `per_request` empty, so the builder must write one `status = oom` row per planned item from the plan.
- `wall_s` (137) on HF rows is the batch-1 `generate` wall including the host-to-device copy (`speed/ar.py:300-301`, the `timing` field). Keep, state it.

**Exact edit.** Replace §5 bullets (old text: `results-schema.md:228-234`, the whole block):

```old
- Broken words per 100 words of a cell = 100 × Σ `bw_broken` / Σ `bw_scored_words` (pooled); grammar per 100 words likewise.
- Corpus chrF++ of a cell = chrF++ from Σ `chrf_stats` over its rows.
- IFEval instruction-level = Σ followed / Σ `ifeval_inst_n`.
- Throughput of a batch = `batch_size` × `forced_length` / `batch_wall_s` (tokens/s); words/s = tokens/s ÷ tokens per word (from E0 rows of that model and language).
- p50 / p95 latency over items.
- Exposure = Σ `exp_cocommitted_words` / Σ `exp_multitoken_words`.
- SDE inputs: per-item contrast SDs from pilot rows (`split_role = pilot`).
```

```new
- Every cell value is computed over rows with `scoring_variant = primary` and `status = ok`, unless the shell names a variant. Sums count each `generation_id` once, except pair contrasts (one row per pair, P11).
- Broken words per 100 words (cell) = 100 × Σ `bw_broken` / Σ `bw_scored_words`. Over multi-token words: 100 × Σ `bw_broken_multitoken` / Σ `bw_scored_multitoken`. Pooled, never a mean of row rates.
- Grammar per 100 words (within language) = 100 × Σ `grammar_matches` / Σ `out_words`. Grammar binary share = mean of `grammar_binary_ok` over rows with `out_words` > 0.
- Tokens per word (cell, decision source) = Σ `retok_tokens` / Σ `out_words` over the model's own MGSM-0 trace rows in that language (P3). Diagnostic: Σ `out_tokens_content` / Σ `retok_tokens`.
- Forwards per output word (cell) = Σ `nfe_total` / Σ `out_words`; zero-word rows stay in the numerator; empty if Σ `out_words` = 0 (P4).
- TPF content (cell) = Σ `out_tokens_content` / Σ `nfe_to_last_content`; TPF raw = Σ `out_tokens_raw` / Σ `nfe_total`.
- FLOPs per word (cell) = Σ `flops_total` / Σ `out_words`; FLOPs per token = Σ `flops_total` / Σ `out_tokens_content`. Arithmetic intensity (cell) = Σ `flops_total` / Σ `bytes_total`.
- Corpus chrF++ of a cell = chrF++ from Σ `chrf_stats` over its rows. Dream (two seed rows per item): per-item statistics are summed over the two seeds before the corpus sum; item scores are means over seeds (P12).
- IFEval instruction-level = Σ followed / Σ `ifeval_inst_n`.
- Batch throughput: for each distinct `batch_id` (one value per batch, from its rows with `is_warmup = false`), tokens/s = `batch_size` × `forced_length` / `batch_wall_s`. Filler slots (`is_fill`) count, because they cost compute. Words/s = tokens/s ÷ tokens per word (decision source above). Words/s is never summed over rows.
- Latency p50 / p95 over items at batch 1, excluding `is_fill` and `is_warmup`.
- Exposure = Σ `exp_cocommitted_words` / Σ `exp_multipiece_words` (P22).
- GPU-kernel share (profile rows) = `gpu_kernel_s` / `profile_wall_s`. Profiler overhead = `profile_wall_s` / `batch_wall_s` of the timing row with the same `batch_id`.
- Achieved FLOP/s per phase = `flops_*` / `*_s` (P6). Arithmetic intensity per phase = `flops_*` / `bytes_*`.
- SDE inputs: per-item contrast SDs from pilot rows (`split_role = pilot`).
- The Q2.4 words/s ratio's uncertainty combines the timing bootstrap with the tokens-per-word bootstrap; the rule is in `preregistration.md` (P26).
```

Also: `speed_point` budget labels. Old row 29 (`results-schema.md:73`):

```old
| 29 | `speed_point` | str | — | A | canonical label: `tau0.9`, `k1`, `k2`, `k4`, `k8`, `ar`, or the E3a-2 budget label | all |
```

```new
| 29 | `speed_point` | str | — | A | canonical label: `tau0.9`, `k1`, `k2`, `k4`, `k8`, `ar`; E3a-2 budget points `budget-1`, `budget-2`, `budget-3` in increasing forwards per word (their parameter values are in `planner_params`) | all |
```

Old row 142 keep. Row 137 keep.

**Cross-file effects.** `spec.md:345` and `:153` (P3). `spec.md` Q3a.4 and T3a.3: "mean forwards per word" → "pooled forwards per word (cell)". That is a cross-file item for Task 4.

---

### P26. Words/s uncertainty rule belongs in preregistration (advisor point 4; R1 M4): accept, A, no

**Evidence checked.** `preregistration.md:65` (Q2.4 outcome): "words/s = B × forced length / wall ÷ tokens per word (Q0.1, that model and language). CI over the 10 measured batches per side (independent samples bootstrap)." That CI ignores the tokens-per-word sampling error, which is the bigger term for a per-word ratio across tokenizers.

**Schema side.** The inputs exist: the timing batches (`batch_wall_s`, one per `batch_id`) and the MGSM-0 items (`retok_tokens`, `out_words`) of each model and language.

**Proposed rule (for `preregistration.md`, not decided here).** log(words/s_AR / words/s_dLLM) = log(tokens/s_AR / tokens/s_dLLM) + log(tpw_dLLM / tpw_AR). Draw three independent bootstrap resamples per iteration: the timing batches of each side and the MGSM-0 items of each model. Compute the log ratio from the draw. Its 2.5 and 97.5 percentiles are the CI. The timing and tokens-per-word resamples are independent (different runs and different items). [proposed]

**Cross-file effects.** `preregistration.md:65` takes this rule (Task 4). `spec.md:346` ("log(words/s_AR / words/s_dLLM) with a 95% CI over the measured runs") points to it.

---

### P27. Derived files and the one-CSV rule (own check): accept, clarified, B, no

**Evidence checked.** `spec.md:247` and `preregistration.md:176` write `results/<exp>/sde.csv`. The bench already writes `summary.csv`, `paired.csv` and `report.json` (`AGENTS.md` commands; `results-schema.md:4`). A reader could take these as second item-level sources.

**Exact edit.** §1 bullet (`results-schema.md:8-9`): add "Derived files (`sde.csv`, and the bench's `summary.csv`, `paired.csv`, `report.json`) are computed from `results.csv` and are not shell sources. Item-level rows are only in `results.csv`."

**Cross-file effects.** Task 4: `spec.md` §4 SDE step 4 and `preregistration.md` §4 name `sde.csv`; say "derived". OD-58 (commit policy) now also covers `out_text` and `bw_detail` (P8, P9), which make the CSV large.

---

## 3. New section: §4.9 (columns 146–175) and the new key list

Insert after §4.8 (the §4.8 table stays; numbers 137–145 unchanged apart from P6 and P15 text). Format as the other tables.

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 146 | `engine` | str | — | A | `our-loop` (dLLM decode loop; AR quality rows; AR loop timing check) or `hf-generate` (AR primary timing, `speed/ar.py` `default_generate`) | all; timing comparisons |
| 147 | `generation_id` | str | — | A | 16 hex, the §2 generation key; empty for `run_mode = tokenize` | sums (count once), P11 |
| 148 | `stop_ids` | json | token ids | A | sorted list of the stop ids used for this row's cut, e.g. `[151645]` or `[151643,151645]` | cut comparability |
| 149 | `prompt_sha256` | str | — | D | SHA-256 of the JSON list of rendered prompt token ids (after the chat template) | prompt route (OD-17), `batch_id` |
| 150 | `tokenizer_id` | str | — | A | tokenizer that produced `retok_tokens`: `qwen2.5`, `llada`, `llama-3`, `nemotron` (registry tokenizer names) | T0.1, tokens per word |
| 151 | `text_source` | str | — | A | `own-output` (this row's cut `out_text`), `flores-devtest-ref` (E0 reference), or `reretokenized-output` (E0: another row's text under `tokenizer_id`) | T0.1 |
| 152 | `source_row_id` | str | — | A | for `reretokenized-output`: the `row_id` whose `out_text` is re-tokenized; else empty | T0.1 |
| 153 | `out_text` | str | text | D/S | the cut output (§2.6 cut rule; FLORES: strip leading whitespace, then cut at the first newline); for timing rows the full forced output, no stop cut; for E0 rows the text tokenized. Free text, never in a key | T0.1, word counts, T3b.2 audit, T7 |
| 154 | `retok_tokens` | int | tokens | S | canonical tokens of `out_text` under `tokenizer_id`, no special tokens, no chat template | tokens per word (the one definition), Q2.4 conversion |
| 155 | `timing_order` | int | — | P | position of this timed batch in the randomized or interleaved timing schedule | T4 |
| 156 | `is_fill` | bool | — | P | filler row that repeats prompts from the start to complete the last static batch (`speed/ar.py:240-244`); counted in batch throughput, excluded from item statistics | Q2.4, p50/p95 |
| 157 | `batch_nfe` | int | forwards | D | forwards the static batch ran in the loop; repeated on the batch's rows; equals `nfe_total` at B = 1; empty for `hf-generate` | Q2.4, F2.6 (largest B) |
| 158 | `subwindow_nfe` | json | forwards | D | list in generation order of the decode forwards per Fast-dLLM v2 sub-window (`StepRecord.win`, `decoding/windows.py:8-48`); commit forwards excluded; empty outside block models | Q2.5 (F2.7) |
| 159 | `bw_broken_multitoken` | int | words | S | broken words (any subtype) whose word is multi-token | broken-word rate over multi-token words (numerator) |
| 160 | `grammar_binary_ok` | int | 0/1 | S | 1 if `grammar_matches` = 0 (same rule set); 0 otherwise; empty if `out_words` = 0 | ParallelBench grammar, secondary |
| 161 | `bw_detail` | json | — | S | list per broken word: `start` (char offset in `out_text`), `word`, `subtype`, `pieces` (token strings), `commit_fwd` (forward of each piece, `reveal_fwd`), `same_forward` (bool), `label` (human intended word, joined by the builder; null if unlabelled) | T3b.2 |
| 162 | `profile_wall_s` | float | s | P | wall time of the profiled segment with the profiler on; batch-level at B > 1 | gpu share, profiler overhead |
| 163 | `commit_s` | float | s | P | CUDA-event time of the commit forwards (block models); our loop only | F2.6 |
| 164 | `flops_prefill` | float | FLOP | S | Σ analytic FLOPs of prefill forwards | F2.6 |
| 165 | `flops_step` | float | FLOP | S | Σ analytic FLOPs of decode forwards (AR decode steps, block forwards, canvas forwards) | F2.6 |
| 166 | `flops_commit` | float | FLOP | S | Σ analytic FLOPs of commit forwards | F2.6 |
| 167 | `bytes_prefill` | float | bytes | S | analytic bytes of prefill forwards | F2.6 |
| 168 | `bytes_step` | float | bytes | S | analytic bytes of decode forwards | F2.6 |
| 169 | `bytes_commit` | float | bytes | S | analytic bytes of commit forwards | F2.6 |
| 170 | `gpu_temp_c` | float | °C | P | GPU temperature at the start of the timed batch (`nvidia-smi`) | T4 |
| 171 | `gpu_sm_clock_mhz` | float | MHz | P | SM clock at the start of the timed batch | T4 |
| 172 | `scoring_variant` | str | — | S | `primary`, `zipf-1.5`, `zipf-2.0` (re-scored sensitivity rows); key | sensitivity |
| 173 | `pilot_set_sha256` | str | — | A | SHA-256 of the frozen seeded pilot list (P17) | provenance, `split_role` |
| 174 | `planner_ordering_score` | str | — | A | `confidence`, `low-confidence`, `entropy`, `random`; empty for AR rows | E3a, E3b (third axis) |
| 175 | `gpu_kernel_overlap_s` | float | s | P | sum of kernel durations minus their union over the profiled segment (P16, option A) | Q2.6 (check) |

Note: §3 pairing table row "Dream seeds" changes to: `| Dream seeds | parallel_id, lang, model_cell | seed (per item: scores averaged over seeds; chrF++ statistics summed; P12) |`.

Old pairing row (quote for verification):

```old
| Dream seeds | `parallel_id`, `lang`, `model_cell` | `seed` (averaged before contrasts) |
```

```new
| Dream seeds | `parallel_id`, `lang`, `model_cell` | `seed` (per item: scores averaged over the two seeds; chrF++ statistics summed; P12) |
```

Also the `chat_template`, etc unchanged.

**Note on numbering.** New columns continue at 146 (not renumbered). The proposed final order (for Task 4) is the order of this table after §4.8; the `gpu_kernel_overlap_s` is 175 because it depends on P16.

---

## 4. Final column names (for Task 4 and the other tasks)

Names are fixed by this proposal once approved. Changed or new names are marked (R) and (N).

- **Identity and keys:** `schema_version`, `row_id`, `experiment`, `spec_name`, `spec_sha256`, `run_id`, `cell_id`, `benchmark`, `benchmark_condition`, `item_id`, `parallel_id`, `split_role`, `in_q29_subsample`, `in_timing_subsample`, `lang`, `src_lang`, `model_key`, `model_hf_id`, `paradigm`, `family`, `model_cell`, `pair_id`, `pair_type`, `pair_role`, `planner_count_rule`, `planner_grouping_rule`, `planner_published_name`, `planner_params`, `speed_point`, `is_primary_point`, `k_tokens_per_step`, `tau`, `block_size`, `sub_block_size`, `sub_block_cache`, `eos_suppress`, `max_new_tokens`, `n_shots`, `chat_template`, `prompt_route`, `decoding`, `temperature`, `top_p`, `top_k_sampling`, `seed`, `sample_seed`, `run_mode`, `batch_size`, `batch_id` (R), `batch_slot`, `repeat_idx`, `is_warmup`, `forced_length`, `prompt_len_bucket`.
- **Added identity (N):** `engine`, `generation_id`, `stop_ids`, `prompt_sha256`, `tokenizer_id`, `text_source`, `source_row_id`, `scoring_variant`, `planner_ordering_score`, `pilot_set_sha256`, `timing_order`, `is_fill`, `batch_nfe`.
- **Provenance:** `git_sha`, `git_dirty`, `model_revision`, `dataset_hf_id`, `dataset_revision`, `dataset_sha256`, `gpu_name`, `gpu_exclusive`, `nvidia_smi_snapshot`, `driver_version`, `cuda_version`, `dtype`, `attn_impl`, `python_version`, `torch_version`, `transformers_version`, `scorer_versions`, `metric_versions`, `manifest_path`, `trace_path`, `written_at_utc`.
- **Status:** `status`, `exclusion_reason`, `stopped_by`, `truncated`, `bw_metric_valid`.
- **Quality:** `score_primary`, `gold_answer`, `extracted_answer`, `mgsm_flexible_correct`, `mgsm_strict_correct`, `mgsm_extraction_failed`, `mmlu_lmeval_correct`, `mmlu_symmetric_correct`, `mmlu_extraction_failed`, `ifeval_prompt_strict`, `ifeval_prompt_loose`, `ifeval_inst_n`, `ifeval_inst_strict_followed`, `ifeval_inst_loose_followed`, `chrf_stats`, `ifeval_has_language_instr`, `ifeval_has_length_instr`.
- **Language and form:** `out_words`, `out_chars`, `out_text` (N), `out_tokens_content`, `out_tokens_raw`, `retok_tokens` (N), `multi_token_words`, `tokens_per_word`, `lang_fid_lines_eligible`, `lang_fid_lines_pass`, `lang_fid_response_pass`, `bw_scored_words`, `bw_scored_multitoken`, `bw_broken`, `bw_broken_multitoken` (N), `bw_nonword`, `bw_splice`, `bw_duplicate`, `bw_truncation_sublabel`, `bw_foreign`, `bw_zipf_tau`, `grammar_matches`, `grammar_binary_ok` (N), `bw_detail` (N).
- **Exposure and planner validity:** `exp_multipiece_words` (R, was `exp_multitoken_words`), `exp_cocommitted_words`, `exp_cross_edge_words`, `steps_total`, `shortfall_steps`, `shortfall_positions`.
- **Cost:** `prompt_tokens`, `nfe_total`, `nfe_prefill`, `nfe_decode`, `nfe_commit`, `nfe_to_last_content`, `tpf_content`, `tpf_raw`, `forwards_per_word`, `flops_total`, `flops_per_out_token`, `flops_per_word`, `bytes_total`, `arith_intensity`, `subwindow_nfe` (N), `flops_prefill`, `flops_step`, `flops_commit`, `bytes_prefill`, `bytes_step`, `bytes_commit` (N).
- **Timing and memory:** `wall_s`, `prefill_s` (R, definition), `decode_s` (R, definition), `commit_s` (N), `batch_wall_s`, `peak_mem_allocated_gib`, `peak_mem_reserved_gib`, `gpu_kernel_s` (R, definition), `gpu_kernel_share` (R, denominator), `profile_wall_s` (N), `gpu_kernel_overlap_s` (N, if option A), `gpu_temp_c` (N), `gpu_sm_clock_mhz` (N), `timing_valid`.

**Derived, not stored:** `broken words per 100 words`, `grammar per 100 words`, `tokens per word (cell)`, `forwards per word (cell)`, `TPF (cell)`, `FLOPs per word (cell)`, `throughput`, `words/s`, `p50`, `p95`, `exposure`, `profiler overhead`, `achieved FLOP/s per phase`, `shortfall rate`, `truncation share past EOS`.

**Removed:** `exp_multitoken_words` (renamed).

---

## 5. Cross-file effects (summary for Tasks 3 and 4)

- `spec-final/shells.md`:
  - T0.1: text-source column reads `text_source`; the AR rows are `own-output`; re-tokenized rows read `source_row_id`.
  - T2.1: add "grammar binary share" to the companion columns (P5).
  - F2.2 and T2.2: add a Dream panel or rows (P10, D1); `engine` shown.
  - F2.3: AR prefill and decode from loop rows; HF totals only (P21).
  - F2.6: per-phase columns (P6).
  - F2.7: `subwindow_nfe` (P7).
  - T3a.2: exposure uses `exp_multipiece_words` (P22).
  - T3b.2: `bw_detail` and `label` (P9).
  - T3a.3 and F3a.3: "mean forwards per word" → pooled (P4, P25).
- `spec-final/spec.md`:
  - §2.6 Tokens per word row (line 153) and forwards per word row (line 152) (P3, P4).
  - Q2.3 (line 324): remove "batch 1 only, no batch sweep" for Dream (D1, P10).
  - Q2.4 (line ~338–346): add Dream; the words/s source (P3); the uncertainty rule (P26).
  - Q2.5 method (line ~355–363): `subwindow_nfe` rule (P7).
  - Q2.6 (line 367): "sum" wording (P16, **needs Ciro**); the denominator (P15).
  - Q3a.3 (line ~444): exposure wording (P22).
  - §10 readiness table: output ids, filler flag, reserved memory, timing order and clocks, per-phase CUDA events, batched decoding (WP-D) (P2, P6, P18, P10).
  - Line 630: GPU share denominator (P15).
- `spec-final/preregistration.md`:
  - line 20: Dream seed sum rule (P12).
  - line 65: words/s uncertainty rule (P26).
  - line 72: GPU share denominator (P15).
  - line 176 and §4: `sde.csv` described as derived (P27).
  - pilot selection rule (P17), frozen before the pilot (D5).
- `spec-final/open-decisions.md` (new IDs from OD-68; Task 4 assigns):
  - kernel sum or union (P16, Ciro);
  - tokens per word: canonical versus generated tokens, with the diagnostic (P3);
  - pilot list draw and freeze (P17);
  - union stop-set option under OD-17 (P11);
  - OD-58 extended to `out_text` and `bw_detail` size (P8, P9, P27);
  - `top-k` naming clash and `published-only` (P20).
- Code, not edited here:
  - `src/dllm_planners/speed/ar.py`: keep output ids (326–334); filler flag (240–244); `max_memory_reserved` (347); temperature, clock, exclusivity; OOM rows built from the plan.
  - `src/dllm_planners/decoding/loop.py`: CUDA events per forward without host sync for timing mode (34–43); batched decoding (259).
  - The CSV builder: `bw_detail` (label join), `subwindow_nfe`, phase sums, `retok_tokens` (tokenizer), E0 rows, dedupe on `generation_id`.

---

## 6. Could not check

- **ParallelBench's rule set.** The paper says "the tool from Morris (2025)" and gives no LanguageTool rule categories (p. 20). The `grammar_binary_ok` rule is [proposed]. The Spanish LanguageTool category ids were not checked; they need a run of `language-tool-python` on the pilot outputs.
- **Kernel overlap in the L4 trace.** Whether kernels on several streams overlap in our loop is unknown until a profile is read. P16 depends on it.
- **sacrebleu 2.6.0 chrF++ and sums over seeds.** The scale-invariance claim (P12) is a hypothesis; the library source is not in this repo.
- **Greedy outputs under a union stop set (P11).** Argued from the decoding rule, not run. A CPU check on the two prompt sets is needed.
- **Canonical versus generated tokens per model (P3).** The gap `Σ out_tokens_content / Σ retok_tokens` is unknown for each dLLM. It is the diagnostic that would show whether the canonical definition biases words/s.
- **Forced timed text versus content text (P3).** Whether the words per token of the forced continuation past EOS match the content text is unknown.
- **`win` equals the sub-block for every block (P7).** Read in `decoding/windows.py`; not checked against a real trace.
- **Output-id memory on the HF path (P2).** Keeping ids for 512-token batches is an estimate, not measured.
- **Full `shells.md` row by row.** Only the rows named in P-items were checked, as the brief asked.
- **Sign-off.** Nothing here is reviewed by a human. The schema is a shared contract (`AGENTS.md`, H12 in `spec.md` §13).
