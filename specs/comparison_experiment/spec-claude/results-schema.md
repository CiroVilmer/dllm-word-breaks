# Results schema: the one results CSV (issue #14)

> - **Status:** proposed column list. **It is a shared contract:** per `AGENTS.md` ("a shared contract ... gets one human review"), a human must review and approve it before any code depends on it (human step H12 in `spec.md` §13). No human has reviewed it.
> - **Frozen commit read:** `ea75b8c7b0a9411c96e9d6d0853003cb93a051b0`. At that commit the harness writes `results/<exp>/summary.csv`, `paired.csv` and `report.json`, and no single results CSV (reported by the readiness audit §7, agent, unverified; `ARCHITECTURE.md` lists `aggregate.py`, `paired.py`, `report.py` [sourced]).

## 1. What this file fixes

- **One CSV per experiment spec**, `results/<exp>/results.csv` [proposed path], with exactly the columns below, in this order, written by every run (pilot, E0, E2 quality and timing, E3a, E3b).
- **Every table and plot in `shells.md` is generated from this CSV by a script** (one script per shell, reading only `results.csv` files), never by hand and never from the traces directly [decided: issue #14 and `decisions/05`: "generate every item by script from one results CSV with fixed columns that every run writes"]. Traces (`runs/<run_id>/`) remain the source the CSV is built from.
- **Columns are append-only.** A new column may be added at the end with a schema-version bump; an existing column is never renamed or redefined (the same rule as the trace schema, `ARCHITECTURE.md`).
- `schema_version` starts at `results/1`.

## 2. Grain

**One row per item × model cell (model, planner, speed point) × language × seed × run mode × batch slot × repeat.**

- For quality runs (batch 1, trace mode, one pass) this reduces to the grain issue #14 suggests: one row per item × model × speed point × language × seed.
- Timing and batch runs need two more keys, because the same item is measured more than once and, in a batch, shares a wall time with other items:
  - `run_mode` (`trace`, `timing`, `profile`), so quality rows and timing rows of the same item never mix;
  - `batch_id` and `repeat_idx`, so a static batch of B items gives B rows that share `batch_wall_s`, and throughput is computed by grouping on `batch_id`.
- Why not a separate batch-level table: issue #14 asks for one CSV, and item-level rows keep the pairing ids on every measurement. The cost is that batch-level fields repeat on B rows; scripts must aggregate by `batch_id`, never sum `batch_wall_s` over rows.
- OOM points: a batch size that runs out of memory writes one row per planned item with `status = oom` and empty outputs, so the OOM batch is in the CSV.
- E0 rows (FLORES references, no decoding) use `run_mode = tokenize`, `model_key` = the tokenizer's model, and empty decoding columns.

## 3. Pairing keys

A contrast pairs rows that agree on every key except the factor being contrasted:

| Contrast | Rows must agree on | Rows differ on |
|---|---|---|
| es vs en (all DiD questions) | `parallel_id`, `benchmark_condition`, `model_cell`, `seed`, `run_mode` | `lang` |
| dLLM vs AR (Q2.1, Q2.3, Q2.8, Q2.9) | `parallel_id`, `lang`, `benchmark_condition`, `pair_id`, `run_mode` | `pair_role` |
| k or planner vs reference (E3a, E3b) | `parallel_id`, `lang`, `benchmark_condition`, `model_key`, `seed` | `planner_*`, `speed_point` |
| 0-shot vs 8-shot (Q2.9) | `parallel_id`, `lang`, `model_cell` | `n_shots` |
| Dream seeds | `parallel_id`, `lang`, `model_cell` | `seed` (averaged before contrasts) |

## 4. Columns

Types: `str`, `int`, `float`, `bool`, `json` (a JSON string). Empty = not applicable. "Stage" says which step fills the column: **D** decode (from the run), **S** score (CPU scoring step), **P** profile/timing step, **A** added by the CSV builder from the manifest or registry.

### 4.1 Identity and condition

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 1 | `schema_version` | str | — | A | `results/1` | all |
| 2 | `row_id` | str | — | A | sha256 (first 16 hex) of the key columns 3-40 | all |
| 3 | `experiment` | str | — | A | `e0`, `pilot`, `e2`, `e3a`, `e3b` | all |
| 4 | `spec_name` | str | — | A | experiment spec `name` (`configs/experiments/<exp>.yaml`) | all |
| 5 | `spec_sha256` | str | — | A | sha256 of the spec file | provenance |
| 6 | `run_id` | str | — | A | run directory id under `runs/` | provenance |
| 7 | `cell_id` | str | — | A | bench `cell_id` (12 hex, `bench/spec.py`) | provenance |
| 8 | `benchmark` | str | — | A | `mgsm`, `mmlu_prox_lite`, `ifeval`, `flores_plus` | all |
| 9 | `benchmark_condition` | str | — | A | `mgsm_0shot`, `mgsm_8shot`, `mmlu_0shot_cot`, `ifeval_0shot`, `flores_devtest`, `flores_refs` (E0) | all |
| 10 | `item_id` | str | — | A | the dataset item id in this language | all |
| 11 | `parallel_id` | str | — | A | id shared by the es and en versions of the item: MGSM row index, MMLU-ProX `question_id`, IFEval `key`, FLORES sentence `id` | every pairing |
| 12 | `split_role` | str | — | A | `pilot`, `main`, `dev` | Q-all (exclusion), SDE recomputation |
| 13 | `in_q29_subsample` | bool | — | A | item is in the fixed 100-item Q2.9 subsample | Q2.9 |
| 14 | `in_timing_subsample` | bool | — | A | item is in a fixed 100-item timing subsample (MMLU-ProX, IFEval) | Q2.3 (descriptive), F2.1 |
| 15 | `lang` | str | — | A | output language, `es` or `en` (FLORES: the target language) | all |
| 16 | `src_lang` | str | — | A | input language; differs from `lang` only for FLORES | FLORES contrasts |
| 17 | `model_key` | str | — | A | registry key, e.g. `llada-8b-instruct` | all |
| 18 | `model_hf_id` | str | — | A | HF repo id | provenance |
| 19 | `paradigm` | str | — | A | `full-diffusion`, `block-diffusion`, `autoregressive` | stratification |
| 20 | `family` | str | — | A | `block`, `full-canvas`, `ar` | E3b stratification |
| 21 | `model_cell` | str | — | A | cell name from `spec.md` §2.1, e.g. `LL-k2`, `V2-t0.9-sbc`, `QW-ar@dream` | all |
| 22 | `pair_id` | str | — | A | e.g. `fast-dllm-v2-7b|qwen2.5-7b-instruct-ar`; empty outside E2 pairs | Q2.1, Q2.3, Q2.4, Q2.8, Q2.9 |
| 23 | `pair_type` | str | — | A | `same-model-conversion`, `size-match`, `same-base`, `same-weights` | Q2.1, Q2.8 |
| 24 | `pair_role` | str | — | A | `dllm` or `ar` | dLLM-AR contrasts |
| 25 | `planner_count_rule` | str | — | A | `top-k`, `top-k-schedule`, `top-k-schedule-dream`, `threshold`, `factor`, `eb-sampler`, `dus`, `pard`, `ar` | E3a, E3b |
| 26 | `planner_grouping_rule` | str | — | A | `co-reveal`, `one-per-word`, `word-serial`, `word-gated`, `random-paced`, or the agreed names of the two controls | E3b |
| 27 | `planner_published_name` | str | — | A | `EB-Sampler`, `DUS`, `PARD`, `SetCommit`, ... or empty | E3a-2 |
| 28 | `planner_params` | json | — | A | the planner's `describe()` parameters (τ, k, factor, γ, dilation, ...) | E3a-2 |
| 29 | `speed_point` | str | — | A | canonical label: `tau0.9`, `k1`, `k2`, `k4`, `k8`, `ar`, or the E3a-2 budget label | all |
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
| 46 | `sample_seed` | int | — | D | per-item seed actually used (`result.json` `seed`) | reproducibility |
| 47 | `run_mode` | str | — | A | `trace`, `timing`, `profile`, `tokenize` | separates quality and timing rows |
| 48 | `batch_size` | int | items | A | B | Q2.4, Q2.9 |
| 49 | `batch_id` | str | — | D | id of the static batch this row ran in | Q2.4 |
| 50 | `batch_slot` | int | — | D | position of the item in its batch | Q2.4 |
| 51 | `repeat_idx` | int | — | D | measured repeat index (0-based) | Q2.4, timing |
| 52 | `is_warmup` | bool | — | D | warmup run (never in statistics) | timing |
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
| 100 | `out_tokens_content` | int | tokens | D | output tokens before the first stop | TPF content, fertility |
| 101 | `out_tokens_raw` | int | tokens | D | all committed generation tokens (full canvas includes the tail after EOS) | TPF raw |
| 102 | `multi_token_words` | int | words | S | words covered by ≥ 2 output tokens | Q0.1, exposure denominator |
| 103 | `tokens_per_word` | float | tokens/word | S | `out_tokens_content` / `out_words` | Q0.1, Q2.2 decomposition, Q2.4 words/s |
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
| 115 | `bw_zipf_tau` | float | Zipf | S | τ_Z used (frozen value; sensitivity rows 1.5 and 2.0 are written by re-scoring with this column changed) | sensitivity |
| 116 | `grammar_matches` | int | matches | S | LanguageTool GRAMMAR + CONFUSED_WORDS matches | T2.1 (secondary) |

### 4.6 Exposure and planner validity

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 117 | `exp_multitoken_words` | int | words | D/S | multi-token words in the output (before first stop), trace mode | Q3a.3 |
| 118 | `exp_cocommitted_words` | int | words | D/S | of those, words with ≥ 2 pieces committed in the same forward | Q3a.3, T3a.2 |
| 119 | `exp_cross_edge_words` | int | words | D/S | of those, words whose pieces cross a block or sub-block edge | T3a.2 |
| 120 | `steps_total` | int | steps | D | decode steps | E3b validity |
| 121 | `shortfall_steps` | int | steps | D | steps with fewer than k eligible positions | T3b.1 |
| 122 | `shortfall_positions` | int | positions | D | Σ (k − revealed) over shortfall steps | T3b.1 |

### 4.7 Cost

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 123 | `prompt_tokens` | int | tokens | D | prompt length after the chat template | cost model, Q2.9 |
| 124 | `nfe_total` | int | forwards | D | forwards counted in the loop (or by the AR path), all roles | Q2.2, all cost axes |
| 125 | `nfe_prefill` | int | forwards | D | prefill forwards | decomposition |
| 126 | `nfe_decode` | int | forwards | D | decode forwards | decomposition |
| 127 | `nfe_commit` | int | forwards | D | commit forwards (Fast-dLLM v2 per block) | decomposition |
| 128 | `nfe_to_last_content` | int | forwards | D | forwards up to the one that committed the last content token | TPF content |
| 129 | `tpf_content` | float | tokens/forward | S | `out_tokens_content` / `nfe_to_last_content` | T3a.2, T3b.1 |
| 130 | `tpf_raw` | float | tokens/forward | S | `out_tokens_raw` / `nfe_total` | T3a.2, T3b.1 |
| 131 | `forwards_per_word` | float | forwards/word | S | `nfe_total` / `out_words` | F3a.3, Q3a.4, Q3a.5, F2.5 |
| 132 | `flops_total` | float | FLOP | S | Σ analytic per-forward FLOPs (formula in `spec.md` §2.6) | T2.2, F2.6 |
| 133 | `flops_per_out_token` | float | FLOP/token | S | `flops_total` / `out_tokens_content` | T2.2 |
| 134 | `flops_per_word` | float | FLOP/word | S | `flops_total` / `out_words` | Q2.3, T2.2 |
| 135 | `bytes_total` | float | bytes | S | Σ analytic bytes moved per forward (weights + KV read/write + activations) | F2.6 |
| 136 | `arith_intensity` | float | FLOP/byte | S | `flops_total` / `bytes_total` (per-phase values are aggregated by the F2.6 script from the traces' roles) | F2.6 |

### 4.8 Timing and memory (timing and profile rows only)

| # | Column | Type | Unit | Stage | Definition | Feeds |
|---|---|---|---|---|---|---|
| 137 | `wall_s` | float | s | P | item latency at batch 1 (timing mode; empty in trace rows, whose `wall_s` is not a speed measure) | Q2.3, Q2.9, T2.2, F2.1 |
| 138 | `prefill_s` | float | s | P | prefill time (AR and block models; empty for full canvas) | F2.3 |
| 139 | `decode_s` | float | s | P | decode time (AR and block models) | F2.3 |
| 140 | `batch_wall_s` | float | s | P | wall time of the whole static batch (same value on the batch's rows) | Q2.4 |
| 141 | `peak_mem_allocated_gib` | float | GiB | P | `torch.cuda.max_memory_allocated` over the run segment | T2.2 |
| 142 | `peak_mem_reserved_gib` | float | GiB | P | `torch.cuda.max_memory_reserved` | T2.2 |
| 143 | `gpu_kernel_s` | float | s | P | Σ kernel durations from the profiler Chrome trace (profile rows) | Q2.6 |
| 144 | `gpu_kernel_share` | float | fraction | P | `gpu_kernel_s` / `wall_s` | Q2.6, T2.2 |
| 145 | `timing_valid` | bool | — | P | timing mode, exclusive GPU, not warmup, invariance test passed for this harness version | every speed result |

## 5. Derived quantities (computed by scripts, not stored)

- Broken words per 100 words of a cell = 100 × Σ `bw_broken` / Σ `bw_scored_words` (pooled); grammar per 100 words likewise.
- Corpus chrF++ of a cell = chrF++ from Σ `chrf_stats` over its rows.
- IFEval instruction-level = Σ followed / Σ `ifeval_inst_n`.
- Throughput of a batch = `batch_size` × `forced_length` / `batch_wall_s` (tokens/s); words/s = tokens/s ÷ tokens per word (from E0 rows of that model and language).
- p50 / p95 latency over items.
- Exposure = Σ `exp_cocommitted_words` / Σ `exp_multitoken_words`.
- SDE inputs: per-item contrast SDs from pilot rows (`split_role = pilot`).

## 6. Rules for writers

- A run writes its rows only after its scoring step; a partial run writes no rows (the bench already refuses to overwrite committed results with fewer cells, `AGENTS.md` `bench.py report`).
- Free text never goes into key columns. JSON columns use sorted keys.
- `results.csv` is small enough to commit only for aggregates; whether item-level rows are committed or kept under `runs/` (gitignored) is a human decision (OD-58 in `open-decisions.md`), because `AGENTS.md` forbids committing large data.
