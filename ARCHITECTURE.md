# Architecture

> **Status:** the harness core is implemented (single decode loop, adapter protocol, `top-k`, `top-k-schedule` and `threshold` count rules with the `co-reveal` grouping rule, trace v0, Fast-dLLM v2 adapter without block cache (1.5B and 7B, which share the remote code), Qwen3-0.6B MDLM adapter (CPU oracle plus GPU parity, 38 of 38 cases equal in tokens and NFE on an RTX 2060, fp16, reported in the README and `vault/60-logs/2026-10-20-ciro-qwen3-mdlm-gpu-parity.md`; not yet reviewed by a human), LLaDA-8B-Instruct through the same generic MDLM adapter (`models/mdlm.py`; CPU oracle against the dLLM sampler), Dream-7B-Instruct (`models/dream.py`, with sampling and the `top-k-schedule-dream` count rule; CPU oracles, GPU parity 14 of 14 on an L4 in bf16, run by Ciro), `scripts/run.py`), the trace schema and presentation fields (`trace/schema.py`, `trace/pieces.py`) and the read-only trace API (`api/`, stage 1 of ADR-0012). The viewer pages in `web/` (runs list, single run viewer with a sample selector, comparator) and the Benchmarks pages (experiments list, experiment view, prompt view) are built, pending human review. `DecodeState.rng`, `StepView.score` and empty decode steps exist for samplers that need them (Dream). Everything else below (other adapters, other grouping rules, snapshot/restore, cache modes, metrics, analysis) is still planned intent. Design note: `vault/10-research/investigations/2026-10-19-harness-design.md`; plan: `docs/plans/2026-10-19-harness-core.md`.

## Problem and scope

Masked diffusion LMs (LLaDA, Dream, Fast-dLLM) reveal several positions per denoising step, each drawn from an independent marginal, not the joint. According to `main_idea.pdf` (p. 1, citing Wen et al. 2026; not checked against that paper), the error is the correlation among positions revealed together: a reported claim, not measured by us. In high-fertility languages (Spanish) one word spans several tokens; that pieces of one word are the most correlated case is a hypothesis (same source) that Stage 1 is meant to measure.

This repo provides one decoding harness to (1) observe how models and planners reveal tokens in Spanish vs English, and (2) compare planners at matched real compute. Inference only, one 24 GB GPU.

A **planner** = count rule (how many per step) x grouping rule (how pieces of one word are treated). Names per ADR-0001.

## Codemap

`src/dllm_planners/`
- `models/`: one adapter per model family (Fast-dLLM v2 in `fast_dllm_v2.py`; the generic MDLM adapter in `mdlm.py`, used by Qwen3-0.6B MDLM and LLaDA through their loaders `qwen3_mdlm.py` and `llada.py`; Dream in `dream.py`; a fake one for tests) plus the registry. Owns mask/stop ids, forward call, attention/cache internals, pinned HF revision. The loader returns the adapter together with its tokenizer.
- `decoding/`: the single generation loop, `DecodeState`, window policies (`windows.py`: which positions are candidates and which are fed to the model), stop policy, NFE counter. No cache modes yet: the adapter owns its cache (Fast-dLLM v2: prefix-only).
- `decoding/planners/`: pure selection policies (count rules, grouping rules, their composition).
- `runs/`: run setup shared by `scripts/run.py` and the bench: per-model profiles (`profiles.py`: loader, windows, stop, regime, model checks) and `RunConfig` with its validation, defaults and the planner, windows, prompt ids and manifest built from it (`config.py`).
- `tokenization/`: token to word mapping, fertility measurement, Spanish/English word segmentation.
- `trace/`: trace v0 writer/reader (`io.py`), run manifest and run ids, `result.json` builder (`sample.py`), pydantic models of the shape (`schema.py`, the source of the API types), presentation fields filled by both the writer and the API (`pieces.py`). `runner.py` ties decode and trace together.
- `data/`: prompt and benchmark loaders.
- `bench/`: experiment specs (`configs/experiments/<exp>.yaml`) expanded into grid cells with a `cell_id` (`spec.py`), validation of every cell and an hours estimate before any model loads (`plan.py`), and the resumable runner: one model load per group of cells, per-sample seeds, `--limit` and `--max-hours` (`execute.py`). Front end: `scripts/bench.py plan | run | status | score | aggregate | report | export-annotation`. `finalize` (end of `run`, and `report`) scores then aggregates; it never deletes `report.json`: when it fails or refuses (a run of another cell, or runs here covering fewer scored cells or samples than the existing `report.json`, unless `--allow-shrink`) it writes `results/<exp>/finalize_failed.json`, and the API shows that as stale.
- `metrics/`: built: the broken-word scorer for H-001 (`broken_words.py`, `words.py`; provisional definitions: OOV multi-token words via pyspellchecker es + wordfreq, adjacent duplicates, split by co-reveal exposure), reading only `result.json`, rows to `results/<exp>/metrics/<run_id>.jsonl` (`base.py`, gitignored). Planned: other quality metrics, NFE/FLOP/wall-clock accounting, co-reveal cost diagnostics.
- `analysis/`: aggregation and plotting from traces; reads `runs/` and `results/`, never runs models. Built: `aggregate.py` (`results/<exp>/summary.csv` with prompt-clustered bootstrap CIs, and a blinded annotation sheet) and `paired.py` (`results/<exp>/paired.csv`: each cell against its group's one-token-per-step reference (threshold tau 1.0, or a schedule with steps == max_new_tokens; for Dream that is only the lowest-parallelism cell, not exactly one token per step), prompt by prompt, paired bootstrap CIs) and `report.py` (`results/<exp>/report.json`, `report_version: 1`: experiment, provenance, cells, summary and paired rows, per-sample rates, rate definitions and the provisional label; `bench.py run` writes it after decoding unless `--no-report`, `bench.py report` rebuilds it). Plotting is planned.
- `api/` (ADR-0012): local-only FastAPI app for the trace viewer, launched by `scripts/serve.py`. Stage 1 (built) is read-only over `runs/`, and, per ADR-0013 (proposed), over `results/`, `configs/experiments/` and `datasets/` too (`--results-dir`, `--configs-dir`, `--datasets-dir`; paths contained in each root, experiment names validated like run ids): `routes.py` (GET routes under `/api/`), `service.py` (runs, groups, sample bundles with the run's `sample_ids`, comparisons), `bench.py` (experiments list, experiment report from `report.json` with a staleness check against the current spec, the prompts of an experiment and one prompt across every cell with the scorer's word rows), `summary.py` (derived metrics, computed on read), `paths.py` (id and experiment-name validation, and containment of the run, sample and results directories), `models.py` (response models), `openapi.py` (writes `web/openapi.json`, run by `scripts/export_openapi.py`). Traces written before the presentation fields are refilled by `tokenizers.py`, which loads only the tokenizer at the trace's revision (no weights), from the HF cache; it goes online only when a file is missing from the cache. Stage 2 (planned) runs decodes through the same harness as the CLI, one resident model, GPU jobs serialized.

Top level
- `configs/`: YAML run configs; `configs/experiments/`: bench experiment specs (grids of models x rates x seeds). `datasets/`: prompt sets read by the bench (`datasets/README.md`). `scripts/`: thin CLI entry points. `tests/`: pytest (unit, integration, oracle, gpu; see `tests/README.md`).
- `notebooks/`: exploration only; nothing imports from here.
- `runs/`: per-run output, gitignored. `results/`: small committed aggregates.
- `web/`: Next.js app, trace viewer; talks to the local API in `src/dllm_planners/api/` (ADR-0012, supersedes ADR-0009). Shell, API client, pure trace logic, the viewer pages (runs list, single run viewer, comparator) and the Benchmarks pages (`/benchmarks`, `/benchmarks/[exp]`, `/benchmarks/[exp]/prompts/[sampleId]`) are built, pending human review. The Benchmarks pages only display what Python computed (rates, CIs, paired differences, word flags), all labelled provisional.
- `paper/`: write-up sources. `vault/`: Obsidian vault, project knowledge (Spanish).

## Core data flow of a decoding run

1. `scripts/run.py` parses arguments into a `RunConfig` and validates it (`runs/`), seeds, loads the adapter and tokenizer, tokenizes the prompt (optionally with the chat template) and builds the manifest and a unique run id.
2. `runner.run_and_write` refuses an existing run directory, then calls `decode_one` (which calls `decode`). The bench path instead opens one run directory per grid cell with `runner.RunWriter` (manifest carries an `experiment` block; reopening checks its `cell_id` and drops partial samples) and writes each sample to `samples/<sid>.tmp/` before renaming it to `samples/<sid>/`.
3. The loop starts from the prompt only. For block models (Fast-dLLM v2) there are no preallocated generation slots: per block, the window policy opens the block lazily (extends the canvas with masks) and yields its windows; full-diffusion models (`SingleWindow` or `GenerationBlocks`, Qwen3 MDLM and LLaDA) preallocate all `max_new_tokens` masks in one window and feed the whole canvas every step. The adapter prefills, then per window: forward pass (counted) -> `StepView` -> `Planner.select` returns positions -> the loop reveals them -> a `StepRecord` is appended. The adapter may force reveals itself (prefill/commit argmax, recorded as `forced:*`).
4. Stop: a `StopPolicy` ends the run once a stop token has no masked position before it; otherwise the run ends when no masks remain (`stopped_by` = `stop_token` or `length`). With `early_exit=False` (Qwen3 MDLM and LLaDA, like the official samplers) the loop never exits early; the output is cut after the first stop token and `stopped_by = "stop_token"` only says that one was generated.
5. `build_result` and `write_sample` write `manifest.json`, `steps.jsonl` and `result.json` under `runs/<run_id>/`.

Counterfactuals (planned, not implemented): `state.snapshot()` before a step, run the branches (reveal together vs serialize), `restore()` for each.

Details of what was built and why: `docs/plans/2026-10-19-harness-core.md`.

## Invariants

- One loop owns the forward pass, the cache and the NFE counter. Nothing else calls the model.
- `Planner.select(state)` is a pure policy: it never calls the model and never mutates state; it returns a subset of masked positions, empty only for count rules that declare `allows_empty_steps` (the `Selection` carries that flag; the loop rejects any other empty selection at once, and an empty step's forward is still counted, as in the official sampler). `threshold` refuses a model-specific `StepView.score`: it compares probabilities.
- All planners are identical when forced to one token per step.
- Planners never see model internals; adapters never see planners.
- (Planned, not implemented.) `snapshot()`/`restore()` capture everything affecting the future, including RNG state; restored runs are bit-equivalent.
- Mask ids and special tokens differ per model: verified per adapter, never assumed.
- HF models are pinned by revision SHA.
- Trace schema is versioned and append-only.
- No training code anywhere in the package. No user-facing serving: the only server is a local-only research API (127.0.0.1, no auth), allowed per ADR-0012.

## Extension points

- **Add a model adapter**: implement the adapter interface in `models/` (tokenize, forward, mask id, cache hooks), pin the revision, add a parity test against the reference implementation.
- **Add a planner**: a planner is a count rule composed with a grouping rule in `decoding/planners/`. Add a new rule (not a new if/elif in the loop), register it by name, add contract tests and the one-token-per-step identity test.

## Cross-cutting concerns

- **Determinism**: the CLI sets the seeds once at run start. The bench seeds every sample right before its decode (`random`, `torch`, CUDA) with a seed derived from the cell seed and the item id (`sample_seed` in `bench/execute.py`, recorded in `result.json` as `seed`; `manifest.sampling.seed` holds the cell seed), so the RNG state a sample starts from does not depend on item order or resuming. That the output is then identical on a real model on GPU is a hypothesis (kernel numerics are not controlled). `DecodeState.rng` is the generator a sampling adapter draws from; `None` (the default) is the device's global generator, which is what the official samplers use, so parity tests seed it with `torch.manual_seed` before each run. Greedy adapters use no RNG.
- **Compute accounting**: report NFE, and when a KV cache is used also FLOP-weighted and wall-clock cost, because partial forwards are not equal to full ones. How to weight them fairly is an open question.
- **Memory (24 GB)**: weights in bf16, batch size and sequence length bounded by config; large models loaded one at a time; the GPU is shared.
- **Trace schema**: every row carries a schema version; changes add fields, never reinterpret old ones.

## Non-goals

No training or fine-tuning. No user-facing serving or hosted API: a local-only research API (127.0.0.1, no auth) is allowed per ADR-0012. No hosted experiment tracker.
