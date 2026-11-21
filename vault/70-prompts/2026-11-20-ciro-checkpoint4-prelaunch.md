---
type: prompt
status: open
created: 2026-11-20
updated: 2026-11-20
author: ciro
written_by: claude-code
tags: [prompt, issue-27, checkpoint-4, planner-vs-model, preregistration, prelaunch]
stage: 2
log: "[[2026-11-20-ciro-checkpoint4-audit]]"
consumed_by: ""
related: ["[[2026-11-20-audit-checkpoint4]]", "[[2026-11-18-planner-vs-model-test]]"]
---

# 2026-11-20 Checkpoint 4: cerrar lo pendiente antes del lanzamiento

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

Project: dllm-planners. Talk to me (Ciro) in Spanish. Written 2026-11-20.

### Goal

Finish the follow-ups of the independent audit of checkpoint 4 (GitHub issue #27, planner vs model) of 2026-11-20. None of them blocks the launch: the preregistration's "Before launch" list (§10) has only "Human approval of the launch" left.

### Current state

- Checkpoint 4 has not run. Check first: if `results/comparison-final/checkpoint-4/` exists on any branch, tell me before going on.
- The audit is written and the design was revised before any data: the preregistration no longer maps a result to a direction (§6), and the analysis script prints four readings instead.
- All of it went into PR #28 (`cv/feat-checkpoint4-worker`), which I asked to merge into `main` on 2026-11-20: check with `git log origin/main`. The launch itself has its own prompt, `vault/70-prompts/2026-11-20-ciro-checkpoint4-launch.md`.
- Not reviewed by a human: the audit and its recomputation. §6 was written by the auditor; I dropped a separate confirmation step for it.

### Branch and files

- Branch: a new one from `main` (run `git pull` first).
- Files:
  - `specs/comparison_experiment/checkpoint-4/preregistration.md` (§2 to §6, §8, §10, §11, new §13) and `predictions.md`;
  - `specs/comparison_experiment/worker/prompt-final.md`, section "Checkpoint 4" (two short paragraphs added);
  - `src/dllm_planners/analysis/checkpoint4.py`, `scripts/checkpoint4.py`, `tests/unit/test_checkpoint4.py`;
  - `results/planner-vs-model/audit_recompute.py` and `.txt`;
  - `literature/` (arXiv 2611.20693 added);
  - `vault/10-research/investigations/2026-11-20-audit-checkpoint4.md`.

### Done so far

- Audit report with eleven findings (H1 to H11), a verdict per question, literature and open questions.
- Ciro's decisions of 2026-11-20: H1 to H5 and H9 to H11 adopted; H6, H7 and H8 not adopted. They are listed in the preregistration §13. Do not propose H6 to H8 again without new evidence.
- Preregistration, worker section, analysis code and tests changed accordingly. `uv run pytest` and `uv run ruff check .` results are in the session log.

### Next steps

1. **§8, the mechanism analysis, after the run.** It is exploratory (my decision, 2026-11-20), so nothing has to be fixed before launch. After the run, write its code, token identity between L2R and PARD included; my outline (first divergence) and Franco's (word breaks when pieces of one word are co-revealed, with a τ dose-response, in `fs/docs-planner-broken-words-spec`) are both allowed. Report whatever it finds as exploratory.
2. **Issue #27.** My comment there links to `bae136d` and its "What the result decides" section is superseded by §6. Draft the update and ask me before posting anything on GitHub.
3. **Paper draft (on `main`, `paper/`).** Tell me what to pass on to the authors: cite arXiv 2611.20693 in related work, and do not call L2R a ceiling. Do not edit `paper/` yourself.
4. Optional: a paper note for 2611.20693 in `vault/10-research/papers/` with the `paper-researcher` agent. On this laptop that agent cannot open PDFs: extract the text first (see "Constraints").

### Constraints

- Follow `AGENTS.md`. No AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- No GPU and no model weights on this laptop. Launching checkpoint 4 is a human decision.
- Do not comment on GitHub issues, and do not edit `results/comparison-final/`, without asking me.
- The worker spec carries no reasons for its rules unless they help the worker.
- PDFs: the Read tool cannot render them here (no `pdftoppm`). `pymupdf` works from the system Python: extract page-marked text from `literature/pdfs/` (main checkout only, gitignored) and cite section and page from that.

### Read first

- Vault notes: `[[2026-11-20-audit-checkpoint4]]`, `[[2026-11-18-planner-vs-model-test]]`, `[[open-questions]]` (section "Checkpoint 4, auditoría").
- `specs/comparison_experiment/checkpoint-4/preregistration.md`, §6 and §13.
- Origin session log: `[[2026-11-20-ciro-checkpoint4-audit]]`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
