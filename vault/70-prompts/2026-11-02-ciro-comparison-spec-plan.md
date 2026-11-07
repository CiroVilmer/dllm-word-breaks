---
type: prompt
status: consumed
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [prompt, experiment-spec, issue-14, issue-12, issue-13, preregistration]
stage: both
log: "[[2026-11-02-ciro-comparison-experiment-spec]]"
consumed_by: "[[2026-11-02-ciro-comparison-spec-one-shot]]"
related: ["[[2026-10-31-experiment-spec-research]]", "[[2026-11-02-comparison-metrics]]", "[[2026-11-02-comparison-models]]", "[[2026-11-02-harness-readiness-audit]]", "[[2026-11-02-ciro-harness-comparison-experiment]]"]
---

# 2026-11-02 Spec del experimento de comparación (issue #14): sesión del plan

> Prompt de arranque. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Corre en paralelo con la sesión del harness ([[2026-11-02-ciro-harness-comparison-experiment]]). Revisado por un subagente independiente el 2026-11-02; sus correcciones están aplicadas. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Produce the measurement spec of the comparison experiment that GitHub issue #14 asks for, from the decisions recorded with Ciro between 2026-10-31 and 2026-11-02. The experiment compares masked diffusion LLMs (dLLMs) with AR models, and decoding planners with each other, in Spanish vs English, on quality, speed and cost. The spec must let every experiment decide its question one way or the other, with everything fixed before any run.

### Current state

- **The decisions are recorded in `specs/comparison_experiment/decisions/01-05`:**
  - experiments and questions;
  - metrics;
  - models and decoding;
  - benchmarks;
  - plots and tables.
- **How to read them:**
  - Items marked **[decided]** are fixed.
  - Many items are still [proposed], [pending] or [agent's call]. Treat them as defaults and ask Ciro before relying on them.
  - A consistency pass on 2026-11-02 resolved the known conflicts; items labelled "consistency fix" record which statement won. Re-check for conflicts anyway.
- **The deliverable is already defined.** `specs/comparison_experiment/prompt.md` lists the seven files of the spec: `spec.md`, `preregistration.md`, `results-schema.md`, `shells.md`, `deviation-log.md`, `paper-numbers-check.md`, `open-decisions.md`. It says what each must contain and gives the evidence rules.
- **Issue #14 asks for a specific process.** Its comments are in `specs/comparison_experiment/inputs/issue-14.md`. An orchestrator prepares the context; then a subagent writes the spec in one shot with `claude -p`, with a pinned model and an agent config, and its trace is kept. A failed run is a valid result: rule out our side, then stop rather than iterate the prompt. A Codex run with the same prompt is optional.
- **That process is already implemented** in `specs/comparison_experiment/run.sh`, `agent.json` and `run-codex.sh`.
  - Both scripts refuse a dirty working tree, and inject the frozen commit SHA and the output folder into the prompt.
  - Ciro decided the Claude run uses his normal Claude Code configuration. The prompt tells the agent which outside instructions do not apply.
  - A dry run on 2026-11-02 failed on our side only: an `ANTHROPIC_API_KEY` without credit, set in the shell, took precedence over the login.
- **Not human-reviewed yet:** the research notes behind the decisions, and the prompt itself.
- **A parallel session works on the harness** ([[2026-11-02-ciro-harness-comparison-experiment]]), from the gap list in [[2026-11-02-harness-readiness-audit]]. It owns `src/`, `scripts/`, `configs/` and `tests/`; do not edit them here. If the spec needs something from the harness, write it as a requirement or a precondition.

### Branch and files

- Start from `main` after `git pull`, on a branch such as `cv/docs-comparison-spec`.
- If the harness session uses the same folder, work in a separate git worktree.
- This session owns `specs/comparison_experiment/`.
- Outputs:
  - `spec-claude/`: the Claude one-shot run;
  - `spec-codex/`: the Codex run, if Juan runs it;
  - `spec-final/`: any interactive revision.

### Done so far

The orchestrator session of 2026-10-31 to 2026-11-02 left:
- the decision files, the issue texts and the question drafts with their two reviews;
- the prompt, `agent.json` and the run scripts;
- the research notes listed under "Read first".

All of this is on `main`.

### Next steps

1. **Read first** (below). Then talk to Ciro before producing anything.
2. **Agree with Ciro how the spec gets written.** Present the options without assuming:
   - **(a)** Review `prompt.md` with him. Commit any change, then run `run.sh` from a plain terminal and review the outputs together.
   - **(b)** Write the spec interactively in this session.
   - **(c)** A combination: run (a), then revise the result interactively.

   Juan's deliverables 1 and 2, the committed prompt with its agent config and the one-shot trace, exist only if the one-shot runs. Option (b) alone does not deviate from them: it leaves them missing. Say so to Ciro.
3. **After a one-shot run:**
   - check the trace for keys and personal data, and copy it next to `run.json`;
   - record the frozen SHA in `specs/comparison_experiment/README.md`;
   - never edit `spec-claude/` or `spec-codex/`; interactive revisions go in `spec-final/`, each change logged in its `deviation-log.md`;
   - do not edit the prompt and rerun until it passes.
4. **Check the spec.** Whatever writes it, it must cover every item of the "Done when" list in `prompt.md` §5, and every requirement in issues #12, #13 and #14 and their comments.
   - `results-schema.md` defines the results CSV columns. That is a shared contract: it needs a human review (PR), not a fast-forward.

### Constraints

- **Follow `AGENTS.md`:**
  - claims and evidence: measured / sourced / hypothesis;
  - planner naming per ADR-0001;
  - no AI co-author trailers;
  - never create an ADR on your own;
  - do not edit accepted ADRs or other people's conclusions.
- **Decided items.** Do not change a [decided] item without Ciro's explicit approval. If you disagree with one, say why and let him decide.
- **No GPU work.** No GPU jobs and no model downloads in this session.
- **Git.** Commit and push only when Ciro asks. "ff a main" means fast-forward `main`, except for shared contracts.
- **Language.** Reply to Ciro in Spanish. Repo documents in English; vault note content in Spanish.

### Read first

1. `specs/comparison_experiment/README.md` and `prompt.md`.
2. `specs/comparison_experiment/decisions/01-05`.
3. `specs/comparison_experiment/inputs/issue-12.md`, `issue-13.md` and `issue-14.md` (bodies and comments).
4. The research notes:
   - [[2026-10-31-experiment-spec-research]]
   - [[2026-11-02-comparison-metrics]]
   - [[2026-11-02-comparison-models]]
   - [[2026-11-02-harness-readiness-audit]]
5. `AGENTS.md`, `ARCHITECTURE.md`, `vault/20-hypotheses/H-001-co-reveal-broken-words.md`.
6. History only: `specs/comparison_experiment/drafts/`. It holds ideas that were removed later: E1, reference-cell runs in E2, Llama-3.1, SDAR, the small models.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
