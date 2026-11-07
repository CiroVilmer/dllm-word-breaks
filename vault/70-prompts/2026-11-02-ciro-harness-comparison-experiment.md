---
type: prompt
status: consumed
created: 2026-11-02
updated: 2026-11-03
author: ciro
written_by: claude-code
tags: [prompt, harness, experiment-spec, issue-14, issue-12, timing, batching, planners, benchmarks, metrics]
stage: both
log: "[[2026-11-02-ciro-comparison-experiment-spec]]"
consumed_by: "[[2026-11-02-ciro-harness-wave1]]"
related: ["[[2026-11-02-harness-readiness-audit]]", "[[2026-11-02-comparison-metrics]]", "[[2026-11-02-comparison-models]]", "[[2026-10-31-harness-cost-metrics-audit]]", "[[2026-11-02-ciro-comparison-spec-plan]]"]
---

# 2026-11-02 Harness para el experimento de comparación

> Prompt de arranque. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Corre en paralelo con la sesión del plan ([[2026-11-02-ciro-comparison-spec-plan]]). Revisado por un subagente independiente el 2026-11-02; sus correcciones están aplicadas. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Get the harness ready to run and measure everything the comparison experiment plans: dLLMs vs AR models, and decoding planners, in Spanish vs English, measuring quality, speed and cost on a Google Cloud L4. "Ready" means two things:
- every planned cell can be run;
- every planned metric is computed and written so that numbers are fairly comparable across models and languages. Issue #14 requires the same hardware, batch size, seed, prompt template and step budget within each comparison, plus per-word measurement and one results CSV.

### Current state

- **Check your inputs first.** Run `git log` and confirm that `specs/comparison_experiment/decisions/` (all five files), `vault/10-research/investigations/2026-11-02-harness-readiness-audit.md` and this prompt are committed on `main`. If they are not, stop and ask Ciro.
- **The plan** is in `specs/comparison_experiment/decisions/01-05`.
  - Only items marked **[decided]** are fixed.
  - For [proposed], [pending] or [agent's call] items: build behind a config switch, or ask Ciro before relying on them.
- **A read-only audit** (2026-11-02, commit `9f7305f`, not human-reviewed) is in [[2026-11-02-harness-readiness-audit]].
  - Its substance was spot-checked and holds. Several line numbers are wrong (`planner.py`, `grouping.py`, `data/io.py`); treat them as approximate.
  - Re-verify each claim in the code before relying on it.
- **What already works:** one decode loop with NFE counted inside it; the Fast-dLLM v2, LLaDA, Dream and AR adapters; `steps_fraction` rates for LLaDA and Dream; the AR speed script.
- **What is missing or partial** (from the audit and its review):
  - Benchmark loaders and quality scorers for MGSM (0-shot and 8-shot native CoT), IFEval/IFEval_es, MMLU-ProX-Lite and FLORES+. The converters must render exactly the prompts lm-eval renders if scoring uses the lm-eval replay. Also needed:
    - fixed subsamples for full-canvas models: MMLU-ProX if needed, and the 100-item Q2.9 subsample;
    - a held-out pilot split;
    - es/en item ids aligned for pairing.
  - A `topk` rate kind for Fast-dLLM v2 and Nemotron (LLaDA and Dream already have `steps_fraction`), and per-cell LLaDA EOS-confidence suppression.
  - Grouping rules other than `co-reveal`, which need word membership of masked candidates. Also:
    - count rules factor, EB-Sampler and random order;
    - published controls DUS, PARD (static leftmost-k) and SetCommit (selection only);
    - the shortfall rule (reveal fewer, report it).
  - A timing mode without per-forward sync, for the dLLM **and** for the AR through our loop. Also:
    - the prefill/decode split;
    - batched dLLM decoding with static batches and forced output length;
    - a batch sweep up to OOM;
    - peak memory (allocated and reserved) for dLLMs;
    - GPU-kernel share via `torch.profiler`;
    - a Fast-dLLM v2 sub-block cache on/off mode (Q2.4);
    - a straggler estimate from batch-1 traces (Q2.5).
  - Analytic FLOPs and bytes per forward (architecture dims in the manifest), tokens per forward on content tokens, exposure and block-edge crossings.
  - E0 / Q0.1: fertility per tokenizer × language. `tokenization/` lists it as planned.
  - Broken words for English and the splice/foreign classes (`broken_words@2`, added next to `@1`). Also:
    - language fidelity (fastText `lid.176`);
    - LanguageTool;
    - English validation sheets, plus stratified recall and kappa.
  - Statistics: a 10k bootstrap, dLLM−AR and es−en pairing, corpus chrF++, Holm and equivalence decisions.
  - The single results CSV and plot scripts.
  - A record that the prompt template is identical within each comparison. The Qwen pairs use `dllm-ids` and Llama uses `own-template`, so record the difference.
  - Per-item context and truncation checks: Dream at 8-shot; truncation per language at the shared cap.
  - `bench.py plan` hour estimates for the new cells.
  - The Nemotron-Labs-Diffusion adapter and its same-weights AR pair.
- **Decisions only Ciro can take** (raise them, do not choose them):
  - *(Resolved 2026-11-02: Ciro removed the `ARCHITECTURE.md` rule that forbade pairing a dLLM cell with an AR cell.)* `analysis/paired.py` still pairs each cell with a one-token-per-step reference that E2 no longer has. The dLLM−AR and es−en pairing should go in a new module; the H-001 path stays as is.
  - Whether AR quality outputs come from HF `generate` (today it saves no outputs) or from our loop.
  - Names for grouping rules that are not in ADR-0001 (provisional), such as no-adjacent-pair and the shifted-boundary placebo.
- **Parallel session.** It writes the experiment spec from the same decisions: [[2026-11-02-ciro-comparison-spec-plan]]. Its `results-schema.md` will eventually define the CSV columns. **Do not wait for it:**
  - build the per-item row emitter behind a versioned column list, drafted from `05-plots-and-tables.md` and `02-metrics.md`;
  - show it to Ciro, then reconcile when the spec lands.

  Do not edit `specs/comparison_experiment/` from this session.

### Next steps

1. **Read first** (below), then re-check the audit's main claims in the code.
2. **Agree the scope and order of this session with Ciro.** He wants to be consulted before each task starts.
   - The audit's suggested order is its own hypothesis, not checked. It is:
     - first independent packages: WP-E bench spec additions, WP-F timing mode, WP-G dataset converters, WP-I language metrics, and WP-J analytic FLOPs on the fields that already exist (`q_tokens`, `n_ctx`, `n_logit_pos`);
     - then the shared-contract PRs.
   - WP-E and WP-F change a public interface (the bench spec format, `decode()`), so ask first.
   - New planners are pure policies: test them on CPU against a stub. Only the Nemotron adapter needs the GPU gate.
3. **For each package:**
   - follow the `research-first` skill and write the investigation note before code;
   - plan, then implement test-first;
   - get a review;
   - run `uv run pytest` and `uv run ruff check .`;
   - update `ARCHITECTURE.md`, `tests/README.md` and the runbook where they change.

   New planners need their paper read for the exact rule first.
4. **Keep a running list** of what is done, what is blocked and why, and what needs a human: GPU tests, downloads, FLORES+ gated access, decisions.

### Constraints

- **Follow `AGENTS.md`:**
  - research first;
  - claims and evidence;
  - NFE counted in the loop;
  - every run writes a manifest;
  - planner naming per ADR-0001;
  - no AI co-author trailers;
  - never create an ADR on your own.
- **PR (one human review):**
  - planner interface (WP-A);
  - trace schema (WP-B);
  - model registry (WP-C);
  - batched loop (WP-D);
  - scoring module (WP-H);
  - results CSV columns (WP-L).
- **Ask first:** any change to `decode()`, the bench spec format or `RunConfig`; any new dependency beyond the approved ones.
- **Approved dependencies** (Ciro, 2026-11-02): lm-eval 0.4.13, sacrebleu 2.6.0, spaCy + `es_core_news_sm`, spylls + Hunspell dictionaries, fastText + `lid.176`, and language-tool-python (Java 17).
- **Do not break:**
  - the CPU oracle and parity tests, and the GPU parity tests;
  - `configs/experiments/h001-smoke.yaml` and `h001-pilot.yaml`: their `cell_id`s must not change, so new `RunConfig` fields go in `OMIT_WHEN_DEFAULT`;
  - `results/h001-*`;
  - `broken_words@1`.
- **Models.**
  - Experiment cells use only the large models: Fast-dLLM v2 7B, LLaDA-8B-Instruct, Dream-7B-Instruct and Nemotron-Labs-Diffusion-8B (gated), with Qwen2.5-7B-Instruct, Llama-3-8B-Instruct and Nemotron's AR mode as baselines. Ciro removed the small models from the experiment plan.
  - The small models stay in the registry and the tests (ADR-0008, proposed). Do not remove them or their configs. They may be used only for local code tests, never for experiment results.
- **GPU.**
  - No GPU jobs and no model downloads over 2 GB without asking.
  - GPU tests are run by a human: on the L4, or on the 4090 after asking. Only experiment measurements must be on the L4.
  - The team's L4 budget is about 260–280 hours in total [hypothesis: credit arithmetic], so size any smoke-test request against it.
- **Ownership.**
  - This session owns `configs/experiments/` for the new experiment and the code under `src/`, `scripts/` and `tests/`.
  - Edits to shared vault maps, such as `vault/50-maps/open-questions.md`, go through Ciro.
- **Git.**
  - Work in a separate worktree (`git worktree add ../dllm-planners-harness main`), never in the clone the spec session uses.
  - Use one branch per package (`cv/feat-...` and so on), and do not edit files another open branch is changing.
  - Commit and push only when Ciro asks; "ff a main" means fast-forward `main`.
- **Language.** Reply to Ciro in Spanish. Code, comments, commits and repo docs in English; vault note content in Spanish.

### Read first

1. `AGENTS.md`, `ARCHITECTURE.md`, `tests/README.md`.
2. `specs/comparison_experiment/decisions/01-05`:
   - `03-models.md` §2 and §4: decoding per model;
   - `04-benchmarks.md`: protocol per benchmark, including §7 short vs long prompt and §8;
   - `02-metrics.md`: metric definitions;
   - `05-plots-and-tables.md`: what the results must feed.
3. [[2026-11-02-harness-readiness-audit]], [[2026-11-02-comparison-metrics]] (efficiency formulas, scorer details, broken-word design), [[2026-11-02-comparison-models]], [[2026-10-31-harness-cost-metrics-audit]].
4. `vault/55-runbooks/runbook-gcp-l4.md`. It is stale; the audit lists what to update.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`). If work is left, write a new handoff prompt.
