---
type: prompt
status: open
created: 2026-11-20
updated: 2026-11-20
author: ciro
written_by: claude-code
tags: [prompt, walkthrough, experiment-1, comparison-experiment, report]
stage: both
log: "[[2026-11-12-ciro-checkpoint2-prep]]"
consumed_by: ""
related: ["[[project-overview]]", "[[H-001-co-reveal-broken-words]]", "[[2026-11-10-comparison-checkpoints-0-1]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# 2026-11-20 Walkthrough del TP y del experimento 1

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` (anchored at the commit that adds this prompt); written 2026-11-20.
Uncommitted at handoff: none of ours. Another session may be working in the main checkout on branch `cv/feat-checkpoint4-worker` (checkpoint 4, issue #27): do not switch branches there; work in your own worktree from `origin/main`. Vault: `vault/` in the repo. Talk to me (Ciro) in Spanish.

## Goal
Write a walkthrough document that tells the project (the TP) as a whole and its first experiment (the comparison experiment, checkpoints 0–3): what we study and why, what experiment 1 tried to test and its questions, how it was run, and what came out. I will tell you what it must contain and in what form; first, understand the project and the sources, then ask me.
Done when: we agreed on contents and format, the document exists in the repo where I decide, every number in it comes from a cited file, and I approved it.

## Start here, before any edit
1. Mark this prompt `status: consumed`, `consumed_by` = your session log.
2. Check drift: `git fetch`, `git log --oneline -10 origin/main`, `git branch -r`, `git worktree list`, `git status`. If someone already started a walkthrough, or checkpoint 4 results are already on `main`, tell me before writing.
3. Load with the Skill tool: `stop-slop` (when drafting prose), `session-wrapup` (at the end).
4. Read, in this order:
   - `vault/50-maps/project-overview.md`, `README.md` (Descripción general, Plan) and `vault/50-maps/stage-1-investigation.md`, `vault/50-maps/stage-2-efficient-planners.md`: what the TP is.
   - `vault/20-hypotheses/H-001-co-reveal-broken-words.md`: the hypothesis behind experiment 1.
   - `specs/comparison_experiment/worker/prompt-final.md`: the plan of record; per-checkpoint content in "Checkpoint 0" and "Checkpoints 1–3", metric in "Decision and statistics", plot/table numbering in "Plots and tables". `specs/comparison_experiment/spec-final/preregistration.md` for the formal questions (e.g. Q3a.2, Q3b.1).
   - `vault/40-decisions/ADR-0001-planner-naming.md` and `ADR-0014-e3b-arms-and-pard.md`: planner vocabulary (count rule × grouping rule), E3b arms, PARD.
   - `reports/experiment_1/experimento-1-resultados.pdf` (26 pages, Spanish, results by checkpoint without analysis) and `reports/experiment_1/numbers.md` (every table/figure with its source file).
   - Per checkpoint: `results/comparison-final/checkpoint-{0,1,2,3}/RESULT.md`, `COST.md`, `plots/` (PNG + README), `tables/`.
   - Context of decisions: `vault/30-experiments/2026-11-10-comparison-checkpoints-0-1.md`, `vault/60-logs/2026-11-06-ciro-final-worker-spec.md`, `2026-11-12-ciro-checkpoint2-prep.md`, `2026-11-14-franco-checkpoint2-results.md`; `vault/50-maps/open-questions.md`.
5. Confirm the [VERIFIED] items below on `origin/main`.

## State
- [VERIFIED] Experiment 1 = Fast-dLLM v2 7B (L4, bf16, batch 16), Spanish vs English, MGSM / FLORES+ / IFEval. Checkpoint 0: machine checks, latency smoke vs Qwen2.5-7B, pilot and power. 1: k sweep (top-k × co-reveal, k = 1–8), threshold τ = 0.9, LLaDA control; table 37 is the only labelled decision. 2: E3b grouping arms at k = 2 (one-per-word, random-paced, no-adjacent-pair, shifted-boundary placebo). 3: one-per-word and random-paced at k = 4, 8; PARD τ = 0.9 vs threshold τ = 0.9; Qwen2.5-7B AR anchor. Source: `prompt-final.md`.
- [VERIFIED] All four checkpoints have `DONE` on `main`; `HUMAN_APPROVED` is committed for checkpoints 1 and 2 (0's was created on the VM only; 3's approval commit is on branch `cv/feat-checkpoint4-worker`, not on `main`).
- [VERIFIED] Raw data (runs, items.csv, per-word rows) is not in git; it is in the HF dataset linked in `README.md`, section "Datos crudos del experimento 1".
- [VERIFIED] Nothing in the results was reviewed by a human beyond checkpoint approvals; the word-break metric has no human validation (table 36 absent).
- [INFERENCE] The figures already rendered (`results/.../plots/*.png`, `reports/experiment_1/figures/`) can be reused; the report's generator (`reports/experiment_1/build_pdf.py`) shows how they were built.
- Untested: anything about checkpoint 4 (issue #27, planner vs model); it is in preparation on another branch and has no results.

## Decisions and dead ends
- None for the walkthrough: contents, audience, length, language and format are mine to give you.
- The results compendium deliberately has no analysis; the walkthrough is a different document.

## Next steps
1. Read the sources above; then give me, in Spanish, a short summary of what you understood (the TP, H-001, each checkpoint's question and setup) so I can correct it.
2. Ask me what the walkthrough must contain; propose an outline only after my answer.
3. Draft on a branch `cv/docs-tp-walkthrough` in your own worktree; cite the source file of every number and figure; label measured / sourced / hypothesis as `AGENTS.md` requires.

## Constraints
- Follow `AGENTS.md`. Do not touch `specs/comparison_experiment/worker/`, `results/`, or the checkpoint 4 branch. No GPU jobs.
- Ask me before: choosing the format or location, merging to `main`, adding any interpretation that is not already in a source note.
````
