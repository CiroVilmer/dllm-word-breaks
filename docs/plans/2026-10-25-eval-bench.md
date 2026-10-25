# Evaluation bench and H-001 metrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run a prompt dataset through a grid of models × planners × seeds with the existing harness (one model load per model, resumable), then score broken words offline, so that H-001 can be measured first on the small models and then on all five.

**Architecture:** A thin layer over the harness. Datasets are JSONL files. An experiment YAML expands into cells. `scripts/bench.py` validates every cell before any model loads, runs one directory per cell under `runs/` with one sample per prompt, and resumes by sample. Offline scorers read the traces and write small aggregates to `results/<experiment>/`.

**Tech Stack:** Python 3.11, torch, transformers, pyyaml; new deps approved by Ciro on 2026-10-25: `pyspellchecker` (MIT) and `wordfreq` (Apache-2.0).

**Spec:** `vault/10-research/investigations/2026-10-25-eval-bench-design.md` (bench) and `vault/10-research/investigations/2026-10-25-h001-test-design.md` (design, metrics), with Ciro's decisions recorded in both.

## Global Constraints

- Plain YAML plus dataclasses, no Hydra; flat-file runs under `runs/` (AGENTS.md).
- Each model keeps its proposed decoding. Every grid has one reference cell with one token per step, plus co-revealing cells:
  - Fast-dLLM v2 uses `threshold` τ ∈ {1.0, 0.9, 0.7}; 1.0 is the reference.
  - Qwen3, LLaDA and Dream use their official schedule with `steps` ∈ {max_new, max_new/2, max_new/4}.
- Dream runs the authors' recipe (`entropy`, T 0.1, top-p 0.9) with seeds {0, 1}, plus a greedy `maskgit_plus` check on 10 prompts.
- Use `max_new_tokens = 256`.
- The trace schema stays `trace/0`, append-only. New manifest fields are optional and go in a PR with human review, because they are a shared contract.
- Score only the generated text before the first stop token.
- The metric definitions and the H-001 refutation rule are written in the hypothesis note before the pilot data is looked at.
- Agents never download weights larger than 2 GB nor run `-m gpu` tests. Ciro runs GPU work: the small models on his laptop (RTX 4050, 6 GB) and the large ones on the L4.

## Review Focus

1. Resume after a crash in the middle of a sample. Leftover directories are cleaned and only the missing samples decode; the result equals an uninterrupted run (`test_resume_after_crash_matches_clean_run`).
2. A changed dataset or config must never mix into an existing run directory (`test_cell_id_mismatch_refuses`).
3. Invalid cells fail before any model loads: LLaDA uneven steps, Dream over 2048 tokens, Fast-dLLM v2 `max_new` not a multiple of 32 (`test_plan_rejects_invalid_cells_before_loading`).
4. A word containing a stop token or a special token is not counted as broken, and text after the stop is ignored (`test_scorer_ignores_text_after_stop`).
5. Proper nouns, numbers and words with attached punctuation ("¿Cómo", "París,") are not flagged as out-of-dictionary (`test_oov_normalises_punctuation_and_skips_names_numbers`).

---

### Task 1: Model profiles in the package

**Files:** Create `src/dllm_planners/runs/{__init__,profiles,config}.py`. Modify `scripts/run.py` so it becomes a thin CLI over them. Tests in `tests/unit/test_run_config.py`; the existing `tests/integration/test_run_cli*.py` must pass unchanged.

**Interfaces:**
- Produces: `RunConfig` (frozen dataclass) with these fields:
  - `model`, `planner` (`"threshold" | "topk"`), `tau`, `k`, `steps`, `block_size`;
  - `max_new_tokens`, `chat`, `seed`, `dtype`;
  - `alg`, `temperature`, `top_p`, `no_eos_suppress`.
- Produces: `validate_config(cfg) -> list[str]`, which returns problems (empty means valid) with the same messages as today's `parser.error`.
- Produces: `PROFILES`, `build_planner_for(cfg)`, `build_windows_for(cfg)`, `encode_prompt(...)`, `make_manifest(cfg, profile, entry, adapter, tokenizer, planner, ids, *, dataset=None, experiment=None)`.

Steps:
- [ ] Write a failing test, `test_validate_config_matches_cli_errors`: same invalid inputs, same messages.
- [ ] Move the code.
- [ ] `run.py` builds a `RunConfig` from argparse and calls `validate_config`.
- [ ] All CLI tests pass; `uv run ruff check .` is clean.
- [ ] Commit: `refactor: move model profiles and run validation into the package`.

### Task 2: Datasets

**Files:**
- Create `src/dllm_planners/data/{schema,io}.py`.
- Create `datasets/es-handwritten-v1.jsonl`: 50 prompts drafted by the agent, `status: draft` in its README until the team reviews it.
- Create `datasets/README.md`.
- Tests in `tests/unit/test_datasets.py`.

**Interfaces:**
- Produces: `DatasetItem(id, lang, text, chat=True, system=None, reference=None, answer=None, tags=(), source, license, author)`.
- Produces: `read_dataset(path) -> tuple[list[DatasetItem], str]`, returning the items and the sha256 of the canonical bytes.
- Validation: unique ids matching `[A-Za-z0-9_-]{1,64}`, non-empty `text`.

Prompt rules (from the design note), fixed before any output is seen:
- one or two sentences asking for prose of about 150-250 words;
- 8-9 topics with 5-6 prompts each: science, health, sport, history, technology, law, geography, cooking;
- no numbers, code, lists or translations;
- tags record the topic and the author.

Steps:
- [ ] Write failing tests: `test_duplicate_id_rejected`, `test_id_with_dot_rejected`, `test_sha_stable_under_resave`.
- [ ] Implement.
- [ ] Write the prompts.
- [ ] Tests pass.
- [ ] Commit: `feat(data): dataset schema and the hand-written Spanish prompt draft`.

### Task 3: Run writer and manifest fields (PR)

**Files:**
- Modify `src/dllm_planners/runner.py`: split it into `decode_one(...) -> (DecodeResult, dict)` and `RunWriter`.
- Modify `src/dllm_planners/trace/{schema,manifest}.py`: optional `experiment: {name, cell_id, spec_sha}` and `dataset.sha256`.
- Regenerate `web/openapi.json` and the web types.
- Tests in `tests/integration/test_run_writer.py`.

**Interfaces:**
- Produces: `RunWriter.open(run_dir, manifest)`. It is idempotent: it writes the manifest if the directory is new, and raises if the existing `experiment.cell_id` differs.
- Produces: `RunWriter.has_sample(sid) -> bool`, which is true iff `samples/<sid>/result.json` exists.
- Produces: `RunWriter.write_sample(sid, steps, result)`. It writes `samples/<sid>.tmp/` and then renames it; on open, leftover `.tmp` directories and sample directories without `result.json` are removed.
- `run_and_write` keeps its signature and behaviour.

Steps:
- [ ] Write failing tests: `test_cell_id_mismatch_refuses`, `test_partial_sample_is_cleaned`, `test_has_sample_only_after_result`.
- [ ] Implement.
- [ ] Run the drift tests and `pnpm --dir web check:types`.
- [ ] Commit, then open the PR.

### Task 4: Bench runner

**Files:**
- Create `src/dllm_planners/bench/{spec,plan,execute}.py`.
- Create `scripts/bench.py` with the subcommands `plan | run | status | score`.
- Create `configs/experiments/h001-smoke.yaml` (the small models, 10 prompts) and `configs/experiments/h001-pilot.yaml` (all five models, all prompts).
- Tests in `tests/integration/test_bench.py`, with the fake adapter injected through a loader hook.

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces: `load_spec(path) -> ExperimentSpec`.
- Produces: `expand(spec) -> list[Cell]`. A `Cell` holds `model`, `RunConfig` minus the seed, `seed`, `cell_id` and `run_id = f"{exp}-{model}-{slug}-s{seed}"`.
- Produces: `plan(spec) -> Plan`, which carries the validation problems, the remaining samples and the estimated hours from `wall_s` of previous results (median per model and setting, falling back to the constants in the design note).
- Produces: `run(spec, *, only_model=None, max_hours=None, limit=None, loader=None)`. Cells are grouped by (model, loader kwargs); each group loads once and is freed afterwards. The seed per sample is `hash(cell.seed, item.id)`, and `torch.manual_seed` is set before each decode.
- YAML `rate` kinds:
  - `{kind: threshold, tau: [...]}` for Fast-dLLM v2;
  - `{kind: steps_fraction, values: [1, 2, 4]}`, meaning `steps = max_new / v`, for the schedule models;
  - per-cell `sampling` and `seeds`.

Steps:
- [ ] Write failing tests: `test_plan_rejects_invalid_cells_before_loading`, `test_resume_after_crash_matches_clean_run`, `test_one_load_per_model_group`, `test_seed_per_item_order_independent`, `test_limit_and_max_hours_stop_cleanly`.
- [ ] Implement.
- [ ] Commit.

### Task 5: Broken-word scorer

**Files:**
- Create `src/dllm_planners/metrics/{base,words,broken_words}.py`.
- Create `src/dllm_planners/analysis/aggregate.py`.
- Add the deps to `pyproject.toml`.
- Tests in `tests/unit/test_broken_words.py` and `tests/integration/test_score.py`.

**Interfaces:**
- Produces: per sample, the multi-token words of the text before the stop token, each with these fields:
  - `pieces` (count);
  - `co_revealed`: ≥ 2 of its pieces share a reveal `fwd`;
  - `oov`: after normalisation (strip punctuation, lowercase) the word is absent from `pyspellchecker` es and has `wordfreq` Zipf < 1.5; capitalised words not at sentence start are skipped as proper nouns, and tokens with digits are skipped;
  - `min_conf` (the minimum probability of its pieces);
  - `position` and `zipf`.
- Produces: adjacent word pairs with `dup` (equal after normalisation) and `dup_co_revealed` (both copies revealed in the same `fwd`).
- Rows go to `results/<exp>/metrics/<run_id>.jsonl` (gitignored). Each row carries `scorer: "broken_words@1"`.
- Produces: `aggregate(exp) -> results/<exp>/summary.csv` with these columns:
  - model, setting, seed;
  - multi-token words, OOV rate split by co-revealed / not, duplicate rate split the same way, combined rate, realized tokens per step;
  - 95% CIs from a bootstrap clustered by prompt (2,000 resamples, seeded).
- Produces: `export_annotation(exp, n_flagged, n_random) -> results/<exp>/annotation.csv`, a stratified sample blinded to condition.
- Word mapping uses `tokenization.words.WordMap.from_token_ids` with each run's tokenizer. The tokenizer is loaded the way the API does it: tokenizer only, from the HF cache.

Steps:
- [ ] Write failing tests on hand-built traces: `test_co_revealed_requires_same_fwd`, `test_oov_normalises_punctuation_and_skips_names_numbers`, `test_dup_detects_equipo_equipo`, `test_scorer_ignores_text_after_stop`, `test_bootstrap_clusters_by_prompt`.
- [ ] Synthetic recall check, `test_injected_misspellings_are_flagged`: corrupt N known Spanish words, expect ≥ 90% flagged.
- [ ] Implement; `bench.py score` calls it.
- [ ] Commit.

### Task 6: Validation on the small models (Ciro, local or L4)

- [ ] Ciro runs `bench.py run configs/experiments/h001-smoke.yaml` with Qwen3-0.6B MDLM and Fast-dLLM v2 1.5B, 10 prompts, every setting. He downloads the 1.5B (~3 GB) himself.
- [ ] Agent runs `score` and `aggregate`, checks the sanity checks below, and writes the annotation CSV.
- [ ] Sanity checks:
  - the reference cells (τ = 1.0, steps = max_new) have no co-revealed words;
  - realized tokens per step rises with lower τ or fewer steps;
  - the out-of-dictionary rate on the reference cells (the false-positive floor) is reported.
- [ ] Ciro and the team annotate about 150-200 words. Report the metric's precision and recall and Cohen's κ if two annotators label the words.
- [ ] Fix the metric if it does not hold up (re-score only, no GPU), bump the scorer version, and record everything in the session log.

### Task 7: H-001 preregistration (vault)

- [ ] Before the pilot, write in `vault/20-hypotheses/H-001-co-reveal-broken-words.md`:
  - the two rates and their exposures;
  - the combined rate;
  - the primary contrast per model (risk difference of the OOV rate, co-revealed minus not, at the co-revealing settings, with a 95% clustered bootstrap CI);
  - the adjusted analysis (logistic regression with `min_conf`, pieces, Zipf and position, clustered by prompt);
  - the support and refutation rule Ciro chooses;
  - the exclusions.
