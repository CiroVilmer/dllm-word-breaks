# Architecture

> **Status:** the harness core is implemented (single decode loop, adapter protocol, `top-k` and `threshold` count rules with the `co-reveal` grouping rule, trace v0, Fast-dLLM v2 adapter without block cache, `scripts/run.py`). Everything else below (other adapters, other grouping rules, snapshot/restore, cache modes, metrics, analysis) is still planned intent. Design note: `vault/10-research/investigations/2026-10-19-harness-design.md`; plan: `docs/plans/2026-10-19-harness-core.md`.

## Problem and scope

Masked diffusion LMs (LLaDA, Dream, Fast-dLLM) reveal several positions per denoising step, each drawn from an independent marginal, not the joint. According to `main_idea.pdf` (p. 1, citing Wen et al. 2026; not checked against that paper), the error is the correlation among positions revealed together: a reported claim, not measured by us. In high-fertility languages (Spanish) one word spans several tokens; that pieces of one word are the most correlated case is a hypothesis (same source) that Stage 1 is meant to measure.

This repo provides one decoding harness to (1) observe how models and planners reveal tokens in Spanish vs English, and (2) compare planners at matched real compute. Inference only, one 24 GB GPU.

A **planner** = count rule (how many per step) x grouping rule (how pieces of one word are treated). Names per ADR-0001.

## Codemap

`src/dllm_planners/`
- `models/`: one adapter per model family. Owns tokenizer, mask id, forward call, attention/cache internals, pinned HF revision.
- `decoding/`: the single generation loop, `DecodeState`, block schedule, cache modes, NFE counter.
- `decoding/planners/`: pure selection policies (count rules, grouping rules, their composition).
- `tokenization/`: token to word mapping, fertility measurement, Spanish/English word segmentation.
- `trace/`: per-step trace writer and versioned schema, run manifest.
- `data/`: prompt and benchmark loaders.
- `metrics/`: quality metrics, NFE/FLOP/wall-clock accounting, co-reveal cost diagnostics.
- `analysis/`: aggregation and plotting from traces; reads `runs/` and `results/`, never runs models.

Top level
- `configs/`: YAML run configs. `scripts/`: thin CLI entry points. `tests/`: pytest.
- `notebooks/`: exploration only; nothing imports from here.
- `runs/`: per-run output, gitignored. `results/`: small committed aggregates.
- `web/`: Next.js static-export app, trace visualizer and future project site; reads trace files (planned; scaffold only, ADR-0009).
- `paper/`: write-up sources. `vault/`: Obsidian vault, project knowledge (Spanish).

## Core data flow of a decoding run

1. Config + seed load; manifest written (git SHA, model revision, versions).
2. Adapter tokenizes the prompt and builds the initial `DecodeState` (all generation slots masked).
3. Loop, per step: adapter forward pass (counted) -> logits/confidences -> `Planner.select(state)` returns positions -> loop commits tokens -> trace row appended.
4. Block boundary or cache refresh as the cache mode dictates.
5. Stop when no masked positions remain; write final text, trace, NFE and cost totals.

Counterfactuals: `state.snapshot()` before a step, run the branches (reveal together vs serialize), `restore()` for each.

## Invariants

- One loop owns the forward pass, the cache and the NFE counter. Nothing else calls the model.
- `Planner.select(state)` is a pure policy: it never calls the model and never mutates state; it returns a non-empty subset of masked positions.
- All planners are identical when forced to one token per step.
- Planners never see model internals; adapters never see planners.
- `snapshot()`/`restore()` capture everything affecting the future, including RNG state; restored runs are bit-equivalent.
- Mask ids and special tokens differ per model: verified per adapter, never assumed.
- HF models are pinned by revision SHA.
- Trace schema is versioned and append-only.
- No training, no serving code anywhere in the package.

## Extension points

- **Add a model adapter**: implement the adapter interface in `models/` (tokenize, forward, mask id, cache hooks), pin the revision, add a parity test against the reference implementation.
- **Add a planner**: a planner is a count rule composed with a grouping rule in `decoding/planners/`. Add a new rule (not a new if/elif in the loop), register it by name, add contract tests and the one-token-per-step identity test.

## Cross-cutting concerns

- **Determinism**: seeds set once at run start; one explicit RNG object lives in `DecodeState`; no global random calls.
- **Compute accounting**: report NFE, and when a KV cache is used also FLOP-weighted and wall-clock cost, because partial forwards are not equal to full ones. How to weight them fairly is an open question.
- **Memory (24 GB)**: weights in bf16, batch size and sequence length bounded by config; large models loaded one at a time; the GPU is shared.
- **Trace schema**: every row carries a schema version; changes add fields, never reinterpret old ones.

## Non-goals

No training or fine-tuning. No serving or API layer. No hosted experiment tracker.
