---
type: prompt
status: consumed
created: 2026-12-02
updated: 2026-12-03
author: ciro
written_by: claude-code
tags: [prompt, nemotron, fine-tuning, lora, implementation, subagent-driven-development]
stage: 2
log: "[[2026-12-02-ciro-nemotron-finetune-design]]"
consumed_by: "[[2026-12-03-ciro-nemotron-finetune-implementation]]"
related: ["[[2026-12-01-nemotron-spanish-finetune-design]]", "[[2026-12-01-nemotron-spanish-finetune-research]]", "[[ADR-0016-training-in-scope]]"]
---

# 2026-12-02 Implementar el fine-tuning de Nemotron 3B en español (desarrollo por subagentes)

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Implement the approved plan `docs/plans/2026-12-02-nemotron-spanish-finetune.md`, Tasks 1-12, with the `superpowers:subagent-driven-development` skill. Start it directly: the design is approved and reviewed, so there is no brainstorming and no re-planning.

The plan builds:
- a LoRA adapter for Nemotron-Labs-Diffusion-3B that is active only in bidirectional forwards;
- a Spanish self-distillation data pipeline;
- the M1 (standard NLD diffusion loss) and M2 (PARD-aligned prefix distillation) training code;
- diagnostics, result tables, evaluation specs and the `ft-es` worker.

This session writes and tests code on CPU only. The GPU stages S1-S6 at the end of the plan are human-run and out of scope.

### Current state

- **Design** (Spanish, approved by Ciro): `vault/10-research/investigations/2026-12-01-nemotron-spanish-finetune-design.md`. It was reviewed by a builder subagent and three times by Codex.
- **Plan** (English): `docs/plans/2026-12-02-nemotron-spanish-finetune.md`. It was revised after the Codex reviews; its Global Constraints and Review Focus encode the fixes.
- **Not started:** no code exists yet for any task.
- **Not installed:** `peft`. Ciro approved adding it, and Task 1 runs `uv add peft`.

### Branch and files

- **Starting branch.** The design, plan and vault notes are committed on `cv/docs-nemotron-finetune-design`. That branch is local, not pushed, and was built on `cv/docs-nemotron-runs-wrapup`, which is also not on `main`.
  - First ask Ciro whether those two docs branches have been merged to `main`.
  - If they have: `git pull` on `main`, then `git switch -c cv/feat-ft-es`.
  - If not: `git switch -c cv/feat-ft-es cv/docs-nemotron-finetune-design`.
- **Files:** the plan lists exact files per task. The main new ones are:
  - `src/dllm_planners/models/nemotron_lora.py`
  - `src/dllm_planners/training/`
  - `scripts/ft_data.py`, `ft_train.py`, `ft_diagnostics.py`, `ft_report.py`
  - `configs/experiments/ft-es-*.yaml`
  - `specs/ft_es_experiment/`

  Shared contracts modified: `configs/models.yaml`, `bench/spec.py` cell identity, `models/nemotron.py` (`diffusion_mode`, `block_view`), and the worker's `experiments.sh` and `job.sh`.

### Done so far

- Research, design, ADR-0016 (proposed) and the plan.
- Two code maps of the repo were used to write the plan: the paths and line numbers in it were checked on 2026-12-02. Re-check a line number before editing near it.

### Next steps

1. Read `AGENTS.md`, `ARCHITECTURE.md`, the plan (all of it), and the design's sections 3-6 and 9.
2. Set up the branch as above.
3. Invoke `superpowers:subagent-driven-development` with the plan. For each task:
   - one implementer subagent;
   - one reviewer subagent, using the general-purpose agent and not `Explore`;
   - a fix subagent if needed.

   Name them per the router rules: "Implement Task N: <name>", "Review Task N: <name>", "Fix Task N: <name>". Keep the task order:
   - Tasks 5, 6 and 7 depend on each other;
   - Task 2 depends on 1;
   - Task 11 depends on 1, 2, 9 and 10.
4. Subagents run only their task's targeted tests (`uv run pytest <file> -v`). After Task 12, the lead runs the full suite once: `uv run pytest`, `uv run ruff check .` and `uv run ruff format --check .`.
5. Run the `codex-review` skill on the finished branch, then open one PR (shared contracts change), with the research note and the design linked in the PR description. Ciro or a teammate reviews it.
6. End with `session-wrapup`.

### Constraints

- Follow `AGENTS.md`:
  - research-first is already satisfied by the linked notes;
  - label claims;
  - no AI co-author trailers;
  - do not edit accepted ADRs or other people's conclusions.
- **No GPU jobs and no model downloads.** GPU tests are written and collected only (`-m gpu`). The tiny-model oracle tests use the NLD remote code already in the local HF cache (`tests/support/tiny_remote.py`). They skip if it is missing: report that, do not download.
- **CPU is shared.** Never run two full suites or builds at once, and do not raise worker limits.
- **Dependencies:** only `peft` is approved. Ask before adding anything else.
- **Hold the plan's invariants:**
  - the adapter is on only in bidirectional forwards, with a force-off override;
  - no stock gradient checkpointing;
  - the student canvas masks every slot after the first EOS;
  - losses are reduced over the whole optimizer update;
  - the adapter fingerprint is part of the cell identity;
  - δ = 0.05 as a proportion;
  - MGSM-es and MGSM-en specs are separate.

  If a step looks wrong against the code, stop and ask Ciro rather than improvising.
- Never commit adapters, training data, `runs/` or audit keys.

### Read first

- Plan: `docs/plans/2026-12-02-nemotron-spanish-finetune.md`
- Vault notes:
  - `[[2026-12-01-nemotron-spanish-finetune-design]]`
  - `[[2026-12-01-nemotron-spanish-finetune-research]]`
  - `[[ADR-0016-training-in-scope]]`
  - `[[nemotron-labs-diffusion-paper]]`
- Origin session log: `[[2026-12-02-ciro-nemotron-finetune-design]]`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
