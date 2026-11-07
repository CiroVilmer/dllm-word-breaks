---
type: prompt
status: consumed
created: 2026-11-03
updated: 2026-11-03
author: ciro
written_by: claude-code
tags: [prompt, harness, experiment-spec, issue-14, issue-12, results-csv, exposure, fertility, timing, planners]
stage: both
log: "[[2026-11-02-ciro-harness-wave1]]"
consumed_by: "[[2026-11-06-ciro-harness-gaps-final-spec]]"
related: ["[[2026-11-02-ciro-harness-wave1]]", "[[2026-11-02-ciro-harness-comparison-experiment]]", "[[2026-11-02-harness-readiness-audit]]"]
---

# 2026-11-03 Harness para el experimento de comparación: segunda tanda

> **Reemplazado** el 2026-11-06 por [[2026-11-06-ciro-harness-gaps-final-spec]] (el plan cambió con el issue #22); no se consumió como tal.
>
> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Continue getting the harness ready for the comparison experiment of issue #14 (dLLMs vs AR models and decoding planners, Spanish vs English, quality, speed and cost on a Google Cloud L4). The reviewed spec is `specs/comparison_experiment/spec-final/` (on `main`); its §10 lists the harness work each experiment needs. Build the next packages in that order, each reviewed, and keep the open PRs moving.

### Current state

- **On `main`** (`d4fe4f4` and later): bench rate kind `topk` and per-group `eos_suppress`; analytic FLOPs/bytes/arithmetic intensity per forward from traces (`speed/cost.py`, `speed/arch.py`); the AR quality-output research note. The spec session then merged `spec-final` (`c647795`).
- **Open PRs, all waiting for Ciro's review** (nothing reviewed by a human yet):
  - **#17** `cv/feat-scoring-datasets-metrics`: lm-eval 0.4.13 replay scoring (incl. IFEval_es), benchmark datasets (MGSM 0/8-shot, IFEval/IFEval_es, MMLU-ProX-Lite, FLORES+ kept local in `datasets/gated/`), `broken_words@2` (es + en), `analysis/contrasts.py`, numpy at runtime, `AGENTS.md` lines.
  - **#19** `cv/feat-results-rows-language` (base #17): per-item rows `items/0` (111 columns) and `bench.py rows`, FLORES+ chrF++ with the first-newline cut, an end-to-end CPU test, `language_fidelity@1` (LCB + fastText lid.176) and `grammar@1` (LanguageTool 6.8, never run: no Java on the laptop).
  - **#21** `cv/feat-ar-generate-quality` (base #17): AR quality outputs through HF `generate` (`engine: hf-generate`, any batch list, replay through `decode()`), derived Dream-pair cells, `scripts/ar_gate.py compare`, 8 gate specs, OOM recorded per cell.
- **#19 and #21 both edit the same lines of `tests/README.md` and `ARCHITECTURE.md`**: whichever merges second needs a docs rebase.
- **Session log update not yet on `main`:** branch `cv/docs-harness-log` (local, in the worktree `../dllm-planners-harness`) holds the updated log and this prompt. Ask Ciro before fast-forwarding it.
- **Known gaps** (from the reviews and `spec-final` §10):
  - `items/0` was reconciled against the one-shot draft `spec-claude/results-schema.md`, not against `spec-final/results-schema.md`.
  - The fidelity and grammar columns of `items.csv` are still null placeholders.
  - No exposure metrics yet (co-commit within a forward, block / sub-block edge crossing) for E3a-1.
  - No E0 fertility measurement.
  - No timing mode or batched decoding for dLLMs.
  - No new planners and no Nemotron adapter.
  - No plot/table scripts.
  - The L4 runbook is stale.

### Branch and files

- Start from `main` after `git pull`. Work in a separate git worktree per package (`git worktree add ../<dir> -b cv/<type>-<slug> <base>`); never in the clone another session uses. Packages that need #17's code (dependency group `scoring`, datasets, scoring, contrasts) branch from `cv/feat-scoring-datasets-metrics` (or from `main` once #17 merges).
- A permission rule blocks copying `.env` into new worktrees: HF files already in the cache work; gated downloads (FLORES+) must run where `.env` exists.

### Done so far

- Seven packages in the first wave and four in the second, each with a research note before code, TDD, an independent review by a second agent, then fixes. See the session log `[[2026-11-02-ciro-harness-wave1]]` for every decision, finding and SHA.

### Next steps

1. **Ask Ciro what to start**, then agree the order; he wants to be consulted before each task starts. Raise the pending decisions listed in the log's "Próximos pasos", for example:
   - the AR gate margin (proposed 0.03);
   - whether `items.csv` is committed (OD-58);
   - the inline `$…$` rule in fidelity;
   - the wordfreq rescue rule of `broken_words@2`;
   - whether the pilot is held out.
2. **Reconcile `items/0` with `spec-final/results-schema.md`** on the #19 branch: a mapping table, renamed and redefined columns, bump the version only if needed. Wire the fidelity and grammar columns into the rows.
3. **Exposure metrics for E3a-1** (`spec-final` §10): share of multi-token words whose pieces were committed in the same forward, and share crossing a block or sub-block edge, per language. Also the start-of-word markers per vocabulary for LLaDA and Nemotron, verified, not assumed.
4. **E0: fertility per tokenizer x language** on the FLORES+ devtest references and AR outputs, with the word definition (OD-24). Franco's old branch `fs/exp-fertility` is not to be used (Ciro).
5. **Timing mode (WP-F)** and **batched dLLM decoding (WP-D)**. They change `decode()`: ask first. WP-F is a timing mode without per-forward sync with an invariance test, plus prefill/decode split, peak memory (allocated and reserved), the `torch.profiler` GPU share and the Fast-dLLM v2 sub-block cache on/off.
6. **Planner interface PR (WP-A)** and the new planners (factor, EB-Sampler, DUS, PARD, random-order top-k, the E3b grouping rules and controls `no-adjacent-pair` / `one-per-word-shifted`), each with its paper read first.
7. **Nemotron adapter (WP-C)**, behind its human-run GPU gate.
8. **Plot/table scripts (WP-L)** from the rows; the L4 runbook update (WP-M).

### Constraints

- **Follow `AGENTS.md`:**
  - research first;
  - claims labelled measured / sourced / hypothesis;
  - NFE counted in the loop;
  - manifests;
  - planner naming per ADR-0001;
  - no AI co-author trailers;
  - never create an ADR on your own;
  - `AGENTS.md` changes only via PR.
- **Ask first:** any change to `decode()`, the bench spec format or `RunConfig`; any new dependency; downloads over 2 GB; any GPU job (only experiment measurements must be on the L4; GPU tests are human-run).
- **Do not break:**
  - the h001 cell ids;
  - `results/h001-*`;
  - `broken_words@1`;
  - the CPU oracle and parity tests.
- **Models:** large models only for experiment results; the small models stay in the registry for code tests.
- **Git:**
  - Commit locally on package branches.
  - Push, merge and fast-forward only when Ciro asks.
  - Shared contracts (planner interface, trace schema, model registry, results CSV, scoring) go by PR.
- **Ownership:** do not edit `specs/comparison_experiment/` (the spec session owns it) or shared vault maps (`vault/50-maps/`). Hand that text to Ciro.
- **Language:** reply to Ciro in Spanish; code, commits and PRs in English; vault notes in Spanish.

### Read first

- `AGENTS.md`, `ARCHITECTURE.md`, `tests/README.md`.
- `specs/comparison_experiment/spec-final/spec.md` (§10, §11) and `spec-final/results-schema.md`.
- Session log: `[[2026-11-02-ciro-harness-wave1]]`.
- Research notes, all in the PR branches until they merge:
  - `2026-11-02-lm-eval-replay`
  - `2026-11-02-benchmark-datasets`
  - `2026-11-02-broken-words-v2`
  - `2026-11-02-contrast-statistics`
  - `2026-11-02-results-rows`
  - `2026-11-02-language-fidelity-grammar`
  - `2026-11-02-ar-generate-quality-path`
- On `main`: `[[2026-11-02-analytic-forward-cost]]`, `[[2026-11-02-bench-topk-eos-suppress]]`, `[[2026-11-02-harness-readiness-audit]]`.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`). If work is left, write a new handoff prompt.
