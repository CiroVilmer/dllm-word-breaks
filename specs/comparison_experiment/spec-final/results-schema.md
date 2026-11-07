# Results schema: the one results CSV (issue #14)

> - **Status:** applied on 2026-11-02 after Ciro's approval of Task 2's proposal (`reviews/2026-11-02-proposals/task2-results-schema.md`; log in `reviews/2026-11-02-proposals/applied/task2.md`). It is a shared contract: per `AGENTS.md` a human must review and approve it before any code depends on it (human step H12 in `spec.md` §13; OD-65 stays open).
> - **Frozen commit read:** `ea75b8c7b0a9411c96e9d6d0853003cb93a051b0`. At that commit the harness writes `results/<exp>/summary.csv`, `paired.csv` and `report.json`, and no single results CSV (reported by the readiness audit §7, agent, unverified; `ARCHITECTURE.md` lists `aggregate.py`, `paired.py`, `report.py` [sourced]).

## 1. What this file fixes

- **One CSV per experiment spec**, `results/<exp>/results.csv` [proposed path], with exactly the columns below, in this order, written by every run (pilot, E0, E2 quality and timing, E3a, E3b).
- **Every table and plot in `shells.md` is generated from this CSV by a script** (one script per shell, reading only `results.csv` files), never by hand and never from the traces directly [decided: issue #14 and `decisions/05`: "generate every item by script from one results CSV with fixed columns that every run writes"]. Traces (`runs/<run_id>/`) remain the source the CSV is built from.
- **Derived files** (`sde.csv`, and the bench's `summary.csv`, `paired.csv` and `report.json`) are computed from `results.csv`. No shell reads them, and item-level rows exist only in `results.csv`.
- **Columns are append-only.** A new column may be added at the end with a schema-version bump; an existing column is never renamed or redefined (the same rule as the trace schema, `ARCHITECTURE.md`).
- `schema_version` starts at `results/1`.
- Renamed or redefined before the first approval (not after it): `exp_multitoken_words` is renamed `exp_multipiece_words`; `prefill_s`, `decode_s` and `gpu_kernel_s` keep their names with new definitions; `gpu_kernel_share` uses `profile_wall_s`.

## 2. Grain

**One row per (generation, pair, scoring variant).** A generation is one decoded or timed output. Its key is item × `model_key` × `decoding` × `max_new_tokens` × prompt (`prompt_sha256`) × `speed_point` × planner (count rule, grouping rule, published name, ordering score, params) × `engine` × `run_mode` × `seed` × batch (`batch_id`, `batch_slot`) × repeat (`repeat_idx`, `is_warmup`) × `forced_length`. `pair_id` is set only for E2 contrasts. `scoring_variant` is set only for re-scored sensitivity rows. A generation that serves two pairs has one row per pair (`pair_id`).

**Key and `row_id`.** `row_id` is the first 16 hex digits of SHA-256 over the UTF-8 string formed by joining these values with U+001F, in this order: `model_key, decoding, max_new_tokens, engine, prompt_sha256, benchmark_condition, item_id, lang, n_shots, seed, run_mode, speed_point, planner_count_rule, planner_grouping_rule, planner_published_name, planner_ordering_score, planner_params, tokenizer_id, text_source, source_row_id, batch_size, batch_id, batch_slot, repeat_idx, is_warmup, forced_length, pair_id, scoring_variant`. `experiment`, `spec_name`, `spec_sha256`, `run_id`, `git_sha`, `written_at_utc` and every measured value are not in the key, so a generation shared by two experiments has one `row_id` in each CSV that uses it.

**Serialization.** An empty or not-applicable field is the empty string, and `null` is also written as the empty string. Integers are decimal and booleans are `true` or `false`. JSON values, including `planner_params`, are written with `json.dumps(obj, sort_keys=True, separators=(",", ":"))`. Free text (`out_text`, `exclusion_reason`) is never part of a key.

**`generation_id`** is the same hash over the same list without `tokenizer_id`, `text_source`, `source_row_id`, `pair_id` and `scoring_variant`. It is empty for `run_mode = tokenize`.

**`batch_id`** is the first 16 hex digits of SHA-256 over the JSON list `[model_key, batch_size, forced_length, [prompt_sha256 of each slot, in slot order]]` (`null` allowed for `forced_length` on quality rows). A rerun of the same batch has the same `batch_id`.

**Uniqueness and reruns.** The writer refuses a second row with an existing `row_id` unless the two rows are identical. A rerun of an existing generation replaces its rows and is logged.

- For quality runs (batch 1, trace mode, one pass) this reduces to the grain issue #14 suggests: one row per item × model × speed point × language × seed.
- Timing and batch runs need two more keys, because the same item is measured more than once and, in a batch, shares a wall time with other items:
  - `run_mode` (`trace`, `timing`, `profile`), so quality rows and timing rows of the same item never mix;
  - `batch_id` and `repeat_idx`, so a static batch of B items gives B rows that share `batch_wall_s`, and throughput is computed by grouping on `batch_id`.
- Why not a separate batch-level table: issue #14 asks for one CSV, and item-level rows keep the pairing ids on every measurement. The cost is that batch-level fields repeat on B rows; scripts must aggregate by `batch_id`, never sum `batch_wall_s` over rows.
- OOM points: a batch size that runs out of memory writes one row per planned item with `status = oom` and empty outputs, so the OOM batch is in the CSV. The rows are built from the plan, because `speed/ar.py` returns no per-request data on OOM.
- E0 rows (no decoding) use `run_mode = tokenize`, `model_key` empty, `tokenizer_id` set to the tokenizer measured, `text_source` set to `flores-devtest-ref` (a reference) or `reretokenized-output` (another row's `out_text`, named by `source_row_id`), and empty decoding columns. One tokenize row per (text, tokenizer). Shared tokenizers are measured once per text.
- **Dream timing rows** (`run_mode` `timing` or `profile`) carry `seed = 0` only [decided: OD-34; full diffusion fixes the forwards per item by design, so one seed is taken for wall-clock time, a hypothesis]. The key already separates seeds, so a seed-1 timing row cannot collide with it, and the writer refuses a Dream timing row with `seed` other than 0.
- **Dream batch-sweep rows** [D1, decided by Ciro 2026-11-02]: `family = full-canvas`, `pair_id = dream-7b-instruct|qwen2.5-7b-instruct-ar`, a deterministic `batch_id`, `sample_seed` empty at B > 1, and `batch_nfe` for the batch's forwards. They need batched dLLM decoding (`spec.md` §10, WP-D).

## 3. Pairing keys

A contrast pairs rows that agree on every key except the factor being contrasted:

| Contrast | Rows must agree on | Rows differ on |
|---|---|---|
| es vs en (all DiD questions) | `parallel_id`, `benchmark_condition`, `model_cell`, `seed`, `run_mode` | `lang` |
| dLLM vs AR (Q2.1, Q2.3, Q2.8, Q2.9) | `parallel_id`, `lang`, `benchmark_condition`, `pair_id`, `run_mode` | `pair_role` |
| k or planner vs reference (E3a, E3b) | `parallel_id`, `lang`, `benchmark_condition`, `model_key`, `seed` | `planner_*`, `speed_point` |
| 0-shot vs 8-shot (Q2.9) | `parallel_id`, `lang`, `model_cell` | `n_shots` |
| Dream seeds | `parallel_id`, `lang`, `model_cell` | `seed` (per item: scores averaged over the two seeds; chrF++ statistics summed; OD-15) |

## 4. Columns

Types: `str`, `int`, `float`, `bool`, `json` (a JSON string). Empty = not applicable. "Stage" says which step fills the column: **D** decode (from the run), **S** score (CPU scoring step), **P** profile/timing step, **A** added by the CSV builder from the manifest or registry.

### 4.1 Identity and condition

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 1 | `schema_version` | str | — | A | `results/1` | all |
| 2 | `row_id` | str | — | A | first 16 hex of SHA-256 over the key list in §2, serialized as in §2 | all |
| 3 | `experiment` | str | — | A | `e0`, `pilot`, `e2`, `e3a`, `e3b`; not part of `row_id` (a generation shared by two experiments has one `row_id` in each CSV) | all |
| 4 | `spec_name` | str | — | A | experiment spec `name` (`configs/experiments/<exp>.yaml`) | all |
| 5 | `spec_sha256` | str | — | A | sha256 of the spec file | provenance |
| 6 | `run_id` | str | — | A | run directory id under `runs/` | provenance |
| 7 | `cell_id` | str | — | A | bench `cell_id` (12 hex, `bench/spec.py`) | provenance |
| 8 | `benchmark` | str | — | A | `mgsm`, `mmlu_prox_lite`, `ifeval`, `flores_plus` | all |
| 9 | `benchmark_condition` | str | — | A | `mgsm_0shot`, `mgsm_8shot`, `mmlu_0shot_cot`, `ifeval_0shot`, `flores_devtest`, `flores_refs` (E0) | all |
| 10 | `item_id` | str | — | A | the dataset item id in this language | all |
| 11 | `parallel_id` | str | — | A | id shared by the es and en versions of the item: MGSM row index, MMLU-ProX `question_id`, IFEval `key`, FLORES sentence `id` | every pairing |
| 12 | `split_role` | str | — | A | `pilot`, `main`, `dev`; a function of (benchmark, `parallel_id`) only, from one seeded list per benchmark (drawn with a fixed seed, frozen before the pilot with the preregistration, D5). The es and en rows and every cell of an item share the role. The list's SHA-256 is `pilot_set_sha256` (173) | Q-all (exclusion), SDE recomputation |
| 13 | `in_q29_subsample` | bool | — | A | item is in the fixed 100-item Q2.9 subsample | Q2.9 |
| 14 | `in_timing_subsample` | bool | — | A | item is in a fixed 100-item timing subsample per language, drawn with a fixed seed: MMLU-ProX and IFEval (descriptive x-values, F2.1), and MGSM-0 for the F2.3 forced-length timing if it is budgeted (OD-84) | Q2.3 (descriptive), F2.1, F2.3 |
| 15 | `lang` | str | — | A | output language, `es` or `en` (FLORES: the target language) | all |
| 16 | `src_lang` | str | — | A | input language; differs from `lang` only for FLORES | FLORES contrasts |
| 17 | `model_key` | str | — | A | registry key, e.g. `llada-8b-instruct` | all |
| 18 | `model_hf_id` | str | — | A | HF repo id | provenance |
| 19 | `paradigm` | str | — | A | `full-diffusion`, `block-diffusion`, `autoregressive` | stratification |
| 20 | `family` | str | — | A | `block`, `full-canvas`, `ar` | E3b stratification |
| 21 | `model_cell` | str | — | A | cell name from `spec.md` §2.1, e.g. `LL-k2`, `V2-t0.9-sbc`, `QW-ar@dream` | all |
| 22 | `pair_id` | str | — | A | one pair per row; e.g. `fast-dllm-v2-7b|qwen2.5-7b-instruct-ar`, `dream-7b-instruct|qwen2.5-7b-instruct-ar`, `llada-8b-instruct|llama-3-8b-instruct-ar`; empty outside E2 pairs. A generation that serves two pairs has one row per pair, with the same `generation_id` and its own cut (`stop_ids`) | Q2.1, Q2.3, Q2.4, Q2.8, Q2.9 |
| 23 | `pair_type` | str | — | A | `same-model-conversion`, `size-match`, `same-base`, `same-weights` | Q2.1, Q2.8 |
| 24 | `pair_role` | str | — | A | `dllm` or `ar` | dLLM-AR contrasts |
| 25 | `planner_count_rule` | str | — | A | `top-k` (fixed k; AR rows are `top-k` with k = 1 and `paradigm = autoregressive`), `top-k-schedule` and `top-k-schedule-dream` (harness names, LLaDA and Dream; the naming clash is OD-81 in `open-decisions.md`), `threshold`, `factor`, `published-only` (EB-Sampler, DUS, PARD, SetCommit: identified by `planner_published_name`, count rule not mapped) | E3a, E3b |
| 26 | `planner_grouping_rule` | str | — | A | `co-reveal`, `one-per-word`, `word-serial`, `word-gated`, `random-paced`, or the agreed names of the two controls | E3b |
| 27 | `planner_published_name` | str | — | A | `EB-Sampler`, `DUS`, `PARD`, `SetCommit`, ... or empty | E3a-2 |
| 28 | `planner_params` | json | — | A | the planner's `describe()` parameters (τ, k, factor, γ, dilation, ...) | E3a-2 |
| 29 | `speed_point` | str | — | A | canonical label: `tau0.9`, `k1`, `k2`, `k4`, `k8`, `ar`; E3a-2 budget points `budget-1`, `budget-2`, `budget-3` in increasing forwards per word (their parameter values are in `planner_params`) | all |
| 30 | `is_primary_point` | bool | — | A | the decided primary point of that dLLM | Q2.1, Q2.3, Q2.4, Q2.9 |
| 31 | `k_tokens_per_step` | int | tokens | A | k for fixed-count rules; empty otherwise | E3a-1, E3b |
| 32 | `tau` | float | — | A | threshold τ; empty otherwise | Q2.2, E3a-2 |
| 33 | `block_size` | int | tokens | A | block length (= cap for pure diffusion) | provenance |
| 34 | `sub_block_size` | int | tokens | A | 8 for Fast-dLLM v2; empty otherwise | provenance |
| 35 | `sub_block_cache` | bool | — | A | Fast-dLLM v2 sub-block cache on | Q2.4 |
| 36 | `eos_suppress` | bool | — | A | LLaDA EOS-confidence suppression on | provenance |
| 37 | `max_new_tokens` | int | tokens | A | token cap (identical in es and en) | all |
| 38 | `n_shots` | int | — | A | 0 or 8 | Q2.9 |
| 39 | `chat_template` | bool | — | A | chat template applied | provenance |
| 40 | `prompt_route` | str | — | A | `own`, `dllm-ids`, `own-template` | comparability |
| 41 | `decoding` | str | — | A | `greedy` or `sampled` | comparability |
| 42 | `temperature` | float | — | A | sampling temperature (0 for greedy) | provenance |
| 43 | `top_p` | float | — | A | nucleus mass; empty for greedy | provenance |
| 44 | `top_k_sampling` | int | — | A | sampler top-k (Dream 50); empty for greedy | provenance |
| 45 | `seed` | int | — | A | cell seed | Dream seeds |
| 46 | `sample_seed` | int | — | D | per-item seed actually used (`result.json` `seed`); empty for batched rows (B > 1), where one generator serves the whole batch and the batch's seed is the cell `seed` (in the manifest) | reproducibility |
| 47 | `run_mode` | str | — | A | `trace`, `timing`, `profile`, `tokenize` | separates quality and timing rows |
| 48 | `batch_size` | int | items | A | B | Q2.4, Q2.9 |
| 49 | `batch_id` | str | — | A | first 16 hex of SHA-256 over the JSON list `[model_key, batch_size, forced_length, [prompt_sha256 of each slot, in slot order]]` (`null` allowed for `forced_length` on quality rows). Deterministic: a rerun of the same batch has the same `batch_id` | Q2.4 |
| 50 | `batch_slot` | int | — | D | position of the item in its batch | Q2.4 |
| 51 | `repeat_idx` | int | — | D | measured repeat index (0-based) | Q2.4, timing |
| 52 | `is_warmup` | bool | — | D | warmup run, never in statistics. `speed/ar.py` records no warmup, so the CSV writes none; the column is a guard | timing |
| 53 | `forced_length` | int | tokens | A | forced output length in batch sweeps; empty otherwise | Q2.4 |
| 54 | `prompt_len_bucket` | str | — | A | prompt-length bucket label of the batch | Q2.4 |

### 4.2 Provenance

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 55 | `git_sha` | str | — | A | commit the run started from (manifest) | provenance |
| 56 | `git_dirty` | bool | — | A | dirty flag at run start | provenance |
| 57 | `model_revision` | str | — | A | HF revision SHA loaded | provenance |
| 58 | `dataset_hf_id` | str | — | A | HF dataset repo | provenance |
| 59 | `dataset_revision` | str | — | A | HF dataset revision SHA (`spec.md` §8.3) | provenance |
| 60 | `dataset_sha256` | str | — | A | sha256 of the converted JSONL | provenance |
| 61 | `gpu_name` | str | — | A | e.g. `NVIDIA L4` | comparability |
| 62 | `gpu_exclusive` | bool | — | A | no other process on the GPU during the run | timing validity |
| 63 | `nvidia_smi_snapshot` | json | — | A | one snapshot at run start (memory, utilization, processes) | timing validity |
| 64 | `driver_version` | str | — | A | NVIDIA driver | provenance |
| 65 | `cuda_version` | str | — | A | CUDA runtime | provenance |
| 66 | `dtype` | str | — | A | `bfloat16` expected | comparability |
| 67 | `attn_impl` | str | — | A | `sdpa` expected | comparability |
| 68 | `python_version` | str | — | A | — | provenance |
| 69 | `torch_version` | str | — | A | — | provenance |
| 70 | `transformers_version` | str | — | A | — | provenance |
| 71 | `scorer_versions` | json | — | S | lm-eval, sacrebleu (and chrF++ signature), spaCy + model, spylls + dictionary ids, wordfreq, fastText model sha256, language-tool-python + LanguageTool versions | provenance |
| 72 | `metric_versions` | json | — | S | e.g. `{"broken_words": "broken_words@2", "lang_fid": "lcb@1"}` | provenance |
| 73 | `manifest_path` | str | — | A | `runs/<run_id>/manifest.json` | provenance |
| 74 | `trace_path` | str | — | A | `runs/<run_id>/samples/<sid>/` | provenance |
| 75 | `written_at_utc` | str | ISO 8601 | A | when the row was written | provenance |

### 4.3 Status and validity

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 76 | `status` | str | — | D/S | `ok`, `oom`, `decode_error`, `invalid_mask_left`, `excluded_context`, `excluded_pilot` | exclusions (`preregistration.md` §5) |
| 77 | `exclusion_reason` | str | — | S | free text for any exclusion | exclusions |
| 78 | `stopped_by` | str | — | D | `stop_token` or `length` (harness semantics) | truncation |
| 79 | `truncated` | bool | — | S | cap reached with no stop token (block, AR) or no stop token in the canvas (full canvas) | all (reported), sensitivity |
| 80 | `bw_metric_valid` | bool | — | S | the broken-word validation gate passed for this language and metric version | Q3a.2, Q3b.1-Q3b.3 |

### 4.4 Quality

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 81 | `score_primary` | float | 0/1 or chrF++ points | S | the benchmark's primary item score: MGSM `flexible-extract` EM; MMLU-ProX lm-eval regex; IFEval prompt-level strict; FLORES sentence chrF++ (display only; decisions use corpus chrF++ from col. 95) | Q2.1, Q2.8, Q3a.1, Q3a.4, Q3a.5, Q3b.1 guard, Q2.9 secondary |
| 82 | `gold_answer` | str | — | S | gold answer (MGSM integer, MMLU letter) | audit |
| 83 | `extracted_answer` | str | — | S | answer extracted by the primary filter | audit |
| 84 | `mgsm_flexible_correct` | int | 0/1 | S | `flexible-extract` exact match | MGSM |
| 85 | `mgsm_strict_correct` | int | 0/1 | S | `strict-match` exact match | MGSM secondary |
| 86 | `mgsm_extraction_failed` | bool | — | S | no number found by `flexible-extract` | validity |
| 87 | `mmlu_lmeval_correct` | int | 0/1 | S | lm-eval regex accuracy | Q2.1 |
| 88 | `mmlu_symmetric_correct` | int | 0/1 | S | symmetric case-insensitive regex | Q2.1 secondary |
| 89 | `mmlu_extraction_failed` | bool | — | S | lm-eval regex found no letter | validity |
| 90 | `ifeval_prompt_strict` | int | 0/1 | S | all instructions followed, strict | IFEval |
| 91 | `ifeval_prompt_loose` | int | 0/1 | S | all followed, loose | secondary |
| 92 | `ifeval_inst_n` | int | instructions | S | number of instructions in the prompt | instruction-level ratio |
| 93 | `ifeval_inst_strict_followed` | int | instructions | S | followed, strict | instruction-level ratio |
| 94 | `ifeval_inst_loose_followed` | int | instructions | S | followed, loose | secondary |
| 95 | `chrf_stats` | json | counts | S | sacrebleu per-sentence sufficient statistics for chrF++ (character n-gram 1-6 and word n-gram 1-2: hypothesis, reference and match counts) | corpus chrF++ on resamples (Q2.1, Q2.8, Q3a.1, Q3a.4, Q3a.5, Q3b.1 guard) |
| 96 | `ifeval_has_language_instr` | bool | — | A | prompt has a `language:*` instruction | IFEval es-en sensitivity |
| 97 | `ifeval_has_length_instr` | bool | — | A | prompt has a `length_constraints:*` instruction | IFEval es-en sensitivity |

### 4.5 Language and form

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 98 | `out_words` | int | words | S | `\p{L}+` words in the cut output | per-word normalization everywhere |
| 99 | `out_chars` | int | characters | S | characters in the cut output | per-character checks |
| 100 | `out_tokens_content` | int | tokens | D | generated (committed) tokens before the first stop; not the fertility count (use `retok_tokens`) | TPF content, FLOPs per token, `nfe_to_last_content` |
| 101 | `out_tokens_raw` | int | tokens | D | all committed generation tokens (full canvas includes the tail after EOS) | TPF raw |
| 102 | `multi_token_words` | int | words | S | words covered by ≥ 2 canonical tokens (tokenization of `out_text` under `tokenizer_id`) | Q0.1, T0.1, broken-word multi-token rate (`bw_scored_multitoken`) |
| 103 | `tokens_per_word` | float | tokens/word | S | `retok_tokens` / `out_words`; empty when `out_words` = 0; cell value is pooled (§5); one rule for every model (OD-89, decided: canonical) | Q0.1 (T0.1), Q2.2 decomposition, Q2.4 words/s (decision source: §5) |
| 104 | `lang_fid_lines_eligible` | int | lines | S | lines with ≥ 5 words after stripping numbers, operators, LaTeX | language fidelity |
| 105 | `lang_fid_lines_pass` | int | lines | S | eligible lines identified as `lang` with score ≥ 0.3 (fastText `lid.176`) | language fidelity |
| 106 | `lang_fid_response_pass` | bool | — | S | every eligible line passes | language fidelity, T2.1 |
| 107 | `bw_scored_words` | int | words | S | words scored for broken words after the exclusions | BW denominator |
| 108 | `bw_scored_multitoken` | int | words | S | scored multi-token words | BW over multi-token words |
| 109 | `bw_broken` | int | words | S | broken words (non-word + splice + duplicate) | Q3a.2, Q3b.1-Q3b.3, T2.1 |
| 110 | `bw_nonword` | int | words | S | non-word subtype | F3a.2 |
| 111 | `bw_splice` | int | words | S | splice subtype | F3a.2 |
| 112 | `bw_duplicate` | int | words | S | duplicate subtype | F3a.2 |
| 113 | `bw_truncation_sublabel` | int | words | S | non-words labelled "truncation" | diagnostics |
| 114 | `bw_foreign` | int | words | S | words in the other language's lexicon (not broken) | diagnostics |
| 115 | `bw_zipf_tau` | float | Zipf | S | τ_Z used for this row (frozen value on `scoring_variant = primary`; 1.5 and 2.0 on the variant rows) | sensitivity |
| 116 | `grammar_matches` | int | matches | S | LanguageTool GRAMMAR + CONFUSED_WORDS matches | T2.1 (secondary) |

### 4.6 Exposure and planner validity

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 117 | `exp_multipiece_words` | int | words | D/S | words in the output (before first stop) covered by ≥ 2 committed pieces (generation-side tokens, from the trace's `char_span` and `reveal_fwd`), trace mode; not the fertility definition | Q3a.3 (exposure denominator) |
| 118 | `exp_cocommitted_words` | int | words | D/S | of those, words with ≥ 2 pieces committed in the same forward | Q3a.3, T3a.2 |
| 119 | `exp_cross_edge_words` | int | words | D/S | of those, words whose pieces cross a block or sub-block edge | T3a.2 |
| 120 | `steps_total` | int | steps | D | decode steps | E3b validity |
| 121 | `shortfall_steps` | int | steps | D | steps with fewer than k eligible positions | T3b.1 |
| 122 | `shortfall_positions` | int | positions | D | Σ (k − revealed) over shortfall steps | T3b.1 |

### 4.7 Cost

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 123 | `prompt_tokens` | int | tokens | D | prompt length after the chat template | cost model, Q2.9 |
| 124 | `nfe_total` | int | forwards | D | forwards counted in the decode loop, all roles; empty when `engine = hf-generate` (counted only in the loop, never by formula, AGENTS.md) | Q2.2, all cost axes |
| 125 | `nfe_prefill` | int | forwards | D | prefill forwards | decomposition |
| 126 | `nfe_decode` | int | forwards | D | decode forwards | decomposition |
| 127 | `nfe_commit` | int | forwards | D | commit forwards (Fast-dLLM v2 per block) | decomposition |
| 128 | `nfe_to_last_content` | int | forwards | D | forwards up to the one that committed the last content token | TPF content |
| 129 | `tpf_content` | float | tokens/forward | S | `out_tokens_content` / `nfe_to_last_content` | T3a.2, T3b.1 |
| 130 | `tpf_raw` | float | tokens/forward | S | `out_tokens_raw` / `nfe_total` | T3a.2, T3b.1 |
| 131 | `forwards_per_word` | float | forwards/word | S | row value `nfe_total` / `out_words`; empty when `out_words` = 0 or `engine = hf-generate`. The cell value is pooled (§5), never a mean of row values | F3a.3, Q3a.4, Q3a.5, F2.5 |
| 132 | `flops_total` | float | FLOP | S | Σ analytic per-forward FLOPs (formula in `spec.md` §2.6) | T2.2, F2.6 |
| 133 | `flops_per_out_token` | float | FLOP/token | S | `flops_total` / `out_tokens_content` | T2.2 |
| 134 | `flops_per_word` | float | FLOP/word | S | `flops_total` / `out_words` | Q2.3, T2.2 |
| 135 | `bytes_total` | float | bytes | S | Σ analytic bytes moved per forward (weights + KV read/write + activations) | F2.6 |
| 136 | `arith_intensity` | float | FLOP/byte | S | `flops_total` / `bytes_total` (per-phase values are aggregated by the F2.6 script from the traces' roles) | F2.6 |

### 4.8 Timing and memory (timing and profile rows only)

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 137 | `wall_s` | float | s | P | item latency at batch 1 (timing mode; empty in trace rows, whose `wall_s` is not a speed measure; on `hf-generate` rows the wall of one batch-1 `generate` call, including the host-to-device copy of the ids) | Q2.3, Q2.9, T2.2, F2.1 |
| 138 | `prefill_s` | float | s | P | CUDA-event time of the prefill forwards, our loop only; empty for `hf-generate` (one `generate` call) and for full canvas | F2.3, F2.6 |
| 139 | `decode_s` | float | s | P | CUDA-event time of the decode forwards (AR decode steps, block forwards, canvas forwards); excludes commit (`commit_s`); our loop only | F2.3, F2.6 |
| 140 | `batch_wall_s` | float | s | P | wall time of the whole static batch (same value on the batch's rows) | Q2.4 |
| 141 | `peak_mem_allocated_gib` | float | GiB | P | `torch.cuda.max_memory_allocated` over the run segment | T2.2 |
| 142 | `peak_mem_reserved_gib` | float | GiB | P | `torch.cuda.max_memory_reserved` | T2.2 |
| 143 | `gpu_kernel_s` | float | s | P | kernel time from the profiler Chrome trace over the profiled segment; batch-level (repeated on the batch's rows) at B > 1. Sum of kernel durations, as decided (Q2.6); the overlap (sum minus union) is in `gpu_kernel_overlap_s` (OD-88, option A) | Q2.6 |
| 144 | `gpu_kernel_share` | float | fraction | P | `gpu_kernel_s` / `profile_wall_s`; profile rows only (never the timing rows' wall) | Q2.6, T2.2 |
| 145 | `timing_valid` | bool | — | P | timing mode, exclusive GPU, not warmup, invariance test passed for this harness version | every speed result |


### 4.9 Columns added or changed on 2026-11-02 (approved by Ciro)

Stage, type and unit as in §4. Rows 146–178 are new. The changed rows of §4.1, §4.7 and §4.8 are edited in place (rows 2, 3, 12, 14, 22, 25, 29, 46, 49, 52, 100, 102, 103, 115, 117, 124, 131, 138, 139, 143, 144).

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 146 | `engine` | str | — | A | `our-loop` (dLLM decode loop; AR quality rows; AR loop timing check) or `hf-generate` (AR primary timing, `speed/ar.py` `default_generate`) | all; timing comparisons |
| 147 | `generation_id` | str | — | A | 16 hex, the §2 generation key; empty for `run_mode = tokenize` | sums (count once) |
| 148 | `stop_ids` | json | token ids | A | sorted list of the stop ids used for this row's cut, e.g. `[151645]` or `[151643,151645]` | cut comparability |
| 149 | `prompt_sha256` | str | — | D | SHA-256 of the JSON list of rendered prompt token ids (after the chat template) | prompt route (OD-17), `batch_id` |
| 150 | `tokenizer_id` | str | — | A | tokenizer that produced `retok_tokens`: `qwen2.5`, `llada`, `llama-3`, `nemotron` (registry tokenizer names) | T0.1, tokens per word |
| 151 | `text_source` | str | — | A | `own-output` (this row's cut `out_text`), `flores-devtest-ref` (E0 reference), or `reretokenized-output` (E0: another row's text under `tokenizer_id`) | T0.1 |
| 152 | `source_row_id` | str | — | A | for `reretokenized-output`: the `row_id` whose `out_text` is re-tokenized; else empty | T0.1 |
| 153 | `out_text` | str | text | D/S | the cut output (§2.6 cut rule; FLORES: strip leading whitespace, then cut at the first newline); for timing rows the full forced output, no stop cut; for E0 rows the text tokenized. Free text, never in a key | T0.1, word counts, T3b.2 audit, DT7 |
| 154 | `retok_tokens` | int | tokens | S | canonical tokens of `out_text` under `tokenizer_id`, no special tokens, no chat template | tokens per word (the one definition), Q2.4 conversion |
| 155 | `timing_order` | int | — | P | position of this timed batch in the randomized or interleaved timing schedule | DT4 |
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
| 170 | `gpu_temp_c` | float | °C | P | GPU temperature at the start of the timed batch (`nvidia-smi`) | DT4 |
| 171 | `gpu_sm_clock_mhz` | float | MHz | P | SM clock at the start of the timed batch | DT4 |
| 172 | `scoring_variant` | str | — | S | `primary`, `zipf-1.5`, `zipf-2.0` (re-scored sensitivity rows); key | sensitivity |
| 173 | `pilot_set_sha256` | str | — | A | SHA-256 of the frozen seeded pilot list | provenance, `split_role` |
| 174 | `planner_ordering_score` | str | — | A | `confidence`, `low-confidence`, `entropy`, `random`; empty for AR rows | E3a, E3b (third axis) |
| 175 | `gpu_kernel_overlap_s` | float | s | P | sum of kernel durations minus their union over the profiled segment (OD-88, option A) | Q2.6 (check) |
| 176 | `gpu_mem_clock_mhz` | float | MHz | P | memory clock at the start of the timed batch (`nvidia-smi`); the DT4 record next to `gpu_sm_clock_mhz` | DT4 |
| 177 | `words_pre_eos` | int | words | S | words of `out_text` decoded from the generated tokens before the first stop token; equals `out_words` on quality rows | Q2.4 pre-EOS sensitivity (OD-37, DT3) |
| 178 | `gen_minus_canonical_tokens` | int | tokens | S | `out_tokens_content` − `retok_tokens` on quality rows (trace mode, batch 1); empty otherwise. The diagnostic of the gap between generated and canonical tokens | tokens-per-word diagnostic (OD-89) |

## 5. Derived quantities (computed by scripts, not stored)

- Every cell value uses rows with `scoring_variant = primary` and `status = ok`, unless the shell names a variant. Sums count each `generation_id` once, except pair contrasts, which take one row per pair.
- Broken words per 100 words (cell) = 100 × Σ `bw_broken` / Σ `bw_scored_words`. Over multi-token words: 100 × Σ `bw_broken_multitoken` / Σ `bw_scored_multitoken`. Pooled, never a mean of row rates.
- Grammar per 100 words (within language) = 100 × Σ `grammar_matches` / Σ `out_words`. Grammar binary share = mean of `grammar_binary_ok` over rows with `out_words` > 0 (rule set checked under OD-87).
- Tokens per word (cell, one rule for every model, OD-89 decided as canonical) = Σ `retok_tokens` / Σ `out_words`, over the model's own MGSM-0 trace-mode rows in that language. This cell value is the decision source for words/s. Diagnostics: Σ `gen_minus_canonical_tokens` / Σ `retok_tokens`, and Σ `out_tokens_content` / Σ `retok_tokens`. `V2-t0.9-sbc` has no quality run and uses the value of `V2-t0.9` [hypothesis: the sub-block cache does not change greedy outputs; not measured].
- Forwards per output word (cell) = Σ `nfe_total` / Σ `out_words`. Zero-word rows stay in the numerator, since their forwards are real cost; empty if Σ `out_words` = 0.
- TPF content (cell) = Σ `out_tokens_content` / Σ `nfe_to_last_content`; TPF raw = Σ `out_tokens_raw` / Σ `nfe_total`.
- FLOPs per word (cell) = Σ `flops_total` / Σ `out_words`; FLOPs per token = Σ `flops_total` / Σ `out_tokens_content`; arithmetic intensity (cell) = Σ `flops_total` / Σ `bytes_total`. Per phase: Σ `flops_*` / Σ `*_s` and Σ `flops_*` / Σ `bytes_*` over timing or profile rows.
- Secondary contrast for DT2 (Q2.2, no label): per item, log(1 / `tpf_content`), es minus en.
- Corpus chrF++ of a cell = chrF++ from Σ `chrf_stats` over its rows. Dream: the two seed rows of an item have their statistics summed per item before the corpus sum, and item scores (MGSM, MMLU-ProX, IFEval) are means over the two seeds. Seeds are not resampled [OD-15, decided].
- IFEval instruction-level = Σ followed / Σ `ifeval_inst_n`.
- Batch throughput: for each distinct `batch_id` (rows with `is_warmup` false, one value per batch), tokens/s = `batch_size` × `forced_length` / `batch_wall_s`; words/s = tokens/s ÷ tokens per word (cell). Filler slots (`is_fill`) count, since they cost compute. Words/s is never summed over rows.
- Q2.4 words/s before EOS (sensitivity, no label, OD-37 with DT3): Σ `words_pre_eos` over the batch's rows ÷ `batch_wall_s`, reported beside the primary.
- EOS share (DT3) = 1 − Σ `out_tokens_content` / Σ `out_tokens_raw` per cell and language. The flag "EOS-imbalanced" (the Spanish and English shares differ by 5 pp or more) is computed by the script and changes no label.
- Latency p50 / p95 over items at batch 1, excluding `is_fill` and `is_warmup`.
- Exposure = Σ `exp_cocommitted_words` / Σ `exp_multipiece_words`.
- GPU-kernel share (profile rows) = `gpu_kernel_s` / `profile_wall_s`. Kernel overlap = Σ `gpu_kernel_overlap_s` / Σ `gpu_kernel_s` (OD-88, option A). Profiler overhead = `profile_wall_s` / `batch_wall_s` of the timing row with the same `batch_id`.
- DT4 clock flag: a timed run whose `gpu_sm_clock_mhz` is below 95% of the session maximum is flagged, not excluded, and the count is reported [OD-72].
- The 5 pp flags DT5 (truncation imbalance) and DT6 (extraction asymmetry) are computed by the script from `truncated` and the extraction-miss columns [OD-73]. No flag is a column, and none changes a label (OD-93).
- SDE inputs: per-item contrast SDs from pilot rows (`split_role = pilot`).

## 6. Rules for writers

- A run writes its rows only after its scoring step; a partial run writes no rows (the bench already refuses to overwrite committed results with fewer cells, `AGENTS.md` `bench.py report`).
- Free text never goes into key columns. JSON columns use sorted keys.
- The writer refuses a second row with an existing `row_id` unless the rows are identical. Re-scoring writes rows with another `scoring_variant` and changes no other column of them.
- `hf-generate` rows leave `nfe_*`, `tpf_*`, `forwards_per_word`, `flops_*` and `bytes_*` empty, since NFE is counted only in the loop (AGENTS.md). Their FLOPs come from the loop row with the same `generation_id`, when one exists.
- Timing rows: `out_text` is the full forced output, with no stop cut. `out_tokens_content` is the count of generated tokens before the first stop token, taken from the saved ids; `out_tokens_raw` is the forced length. The EOS share is therefore 1 − content / raw.
- Filler rows (`is_fill`) are real compute: they count in batch throughput and are excluded from item statistics.
- `retok_tokens` is computed for every row with the same rule for every model: `out_text` re-tokenized with `tokenizer_id`, no special tokens, no chat template (OD-89, decided).
- Pilot items: `split_role` is a function of (benchmark, `parallel_id`) from one frozen seeded list (`pilot_set_sha256`), so the es and en versions and every cell of an item share the role (OD-69).
- `results.csv` is small enough to commit only for aggregates; whether item-level rows are committed or kept under `runs/` (gitignored) is a human decision (OD-58 in `open-decisions.md`), because `AGENTS.md` forbids committing large data.
