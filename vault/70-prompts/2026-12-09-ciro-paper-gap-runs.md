---
type: prompt
status: consumed
created: 2026-12-09
updated: 2026-12-09
author: ciro
written_by: claude-code
tags: [prompt, paper, acl, gpu, runs, validation, annotation]
stage: both
log: ""
consumed_by: "[[2026-12-09-ciro-paper-gap-runs-launch]]"
related: ["[[2026-12-09-paper-contribution-plan]]", "[[runbook-gcp-l4]]", "[[open-questions]]", "[[2026-12-09-ciro-paper-contribution-plan]]"]
---

# 2026-12-09 Paper: preparar las corridas que cierran los huecos

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`. La sesión que lo escribió sigue abierta (discute la estructura del paper) y todavía no tiene log: `log` se completa en su wrap-up.

## Prompt

```
Project: dllm-planners. Repo `dllm-planners`, branch `main` (in sync with its upstream),
anchored at commit `31c51e4`; written 2026-12-09.
Uncommitted at handoff: `note21.md`, `specs/comparison_experiment/draft-checkpoints/`,
`vault/.obsidian/graph.json` (not this work); `vault/10-research/investigations/2026-12-09-paper-contribution-plan.md`,
`vault/70-prompts/2026-12-09-ciro-paper-contribution-plan.md` and this note
`vault/70-prompts/2026-12-09-ciro-paper-gap-runs.md` (another open session is still editing the
first two: do not touch them). Vault: `vault/` in the repo. Talk to me in Spanish.

## Goal
Prepare, ready to launch on the L4 VMs, the GPU and CPU jobs that close gaps H1-H7 of the paper
plan (section 7 of the plan note). Done when: every new spec passes
`uv run python scripts/bench.py plan <spec> --check-prompts`, a run-plan note in
`vault/30-experiments/` lists each job with its command, VM, cost projection, order and stop
rule, the analysis of every new cell is written down before launch, and I have approved the launch.

## Start here, before any edit
1. Set this note's `status: consumed`, bump `updated`; fill `consumed_by` at wrap-up.
2. Check drift: `git fetch`, `git log --oneline 31c51e4..HEAD`, `git log --oneline 31c51e4..origin/main`,
   `git status`, `git worktree list`. If anything moved that this header does not announce, stop
   and tell me.
3. Load with the Skill tool: `research-first` (note format), `session-wrapup` (at the end).
4. Read: `vault/10-research/investigations/2026-12-09-paper-contribution-plan.md` (sections 1, 6, 7);
   `vault/55-runbooks/runbook-gcp-l4.md`; `specs/comparison_experiment/checkpoint-4/preregistration.md`;
   `specs/ft_es_experiment/preregistration.md`; `results/comparison-final/checkpoint-4/RESULT.md`
   ("Failures": the cross-VM issue); `vault/50-maps/open-questions.md` (ft-es and Nemotron sections).
5. Run `uv run python scripts/bench.py plan configs/experiments/ft-es-c3-tau.yaml --check-prompts`.

## State
- [VERIFIED] Gap list and priorities: plan note, section 7. I chose framing A and approved GPU
  for H2, H3, H4.
- [VERIFIED] No human labels exist (`results/comparison-final/human_labels/` is absent); the
  checkpoint 0 annotation sheets were drawn with the old detector (checkpoint-1 RESULT.md, item 8).
- [VERIFIED] `results/ft-es/checkpoint-2/` has `DONE` but no `HUMAN_APPROVED`; the ft-es
  launcher refuses checkpoint 3 without it.
- [VERIFIED] `bench.py plan configs/experiments/ft-es-c3-tau.yaml` on my laptop (without
  `--check-prompts`): 9 cells, 3 model loads, 1800 samples, "no problems", estimate 1.11 h from
  fallback constants. `datasets/mgsm11-cot-0shot-v1-main.jsonl` exists.
  `scripts/annotation_sheet.py --help` and `scripts/extractor_eval.py export --help` start.
- [SECONDARY] Checkpoint 1 cells (co-reveal k = 1, 2, 4, 8, threshold) ran on my VM
  `dllm-research-l4`; checkpoints 2-4 and ft-es ran on Franco's `fs-l4`; the ft-es adapters are
  on `fs-l4` under `~/dllm-ft-es/artifacts` (session logs, not re-checked).
- Untested: the step-5 command with `--check-prompts`, and on the VM; `scripts/annotation_sheet.py`
  and `scripts/extractor_eval.py` on the current run directories;
  whether `mgsm11` items plan cleanly for `fast-dllm-v2-7b`.

## Decisions and dead ends
- Decided: these runs feed the paper, so each gets its analysis fixed before launch (same rule
  as the checkpoint preregistrations): reviewers will read them as confirmatory.
- Decided: no change to decoding code. New cells reuse existing planners and engines.
- Rejected: reusing checkpoint 4's replicate as cross-VM evidence: both runs were on `fs-l4`.

## Next steps
1. H2 (GPU, about 1-1.5 L4-h): Fast-dLLM v2 7B, MGSM main, co-reveal top-k k = 1 and k = 2 and
   threshold tau 0.9, batch 16, on `fs-l4`, so the order x parallelism square and the grouping
   arms share one machine with L2R, PARD and the arms. Then compare with checkpoint 1's cells.
2. H3 (GPU, cap 2.5 L4-h): ft-es checkpoint 3 as preregistered. Open, mine: write `HUMAN_APPROVED`,
   and whether it runs with merged weights and compaction (open-questions, ft-es section).
3. H4 (GPU, about 1-2 L4-h each): top-k k = 1 and k = 4 on MGSM in de, fr, ru. Approved on
   Nemotron-Labs-Diffusion-3B (also needs k = 1 in es and en). Proposed, ask me: the same on
   Fast-dLLM v2 7B, the model of table 37. Word-break dictionaries: `scripts/fetch_dictionaries.py`.
4. H1 (CPU): redraw the blinded annotation sheets with detector det2 (`scripts/annotation_sheet.py`),
   150 rows per language plus the second-labeller file. Keys never leave the VM or get committed.
5. H5 (CPU): blinded sheet for the MGSM `final_answer` extractor (`scripts/extractor_eval.py export`)
   over Fast-dLLM v2, Qwen and Nemotron cells, non-Latin scripts included.
6. H6 (CPU): re-score FLORES+ of experiment 1 with the translation extractor. It is a spec
   change: propose it, I decide.
7. `bench.py rows` for every spec the paper uses, and bring the `items.csv` files back.
8. H7 (GPU, about 2 L4-h, not approved yet): a second seed on the key MGSM cells. Cost it and ask.

## Constraints
- Follow `AGENTS.md`, `CLAUDE.md` and agent memory (VM rules live there).
- Do not open `paper/` nor `vault/10-research/investigations/2026-11-20-acl-paper-skeleton.md`.
- Ask me before: launching any GPU job, starting a VM, creating `HUMAN_APPROVED`, changing a
  scorer, adding H7, choosing the model for H4.
```
