---
type: prompt
status: open
created: 2026-12-09
updated: 2026-12-10
author: ciro
written_by: claude-code
tags: [prompt, paper, analysis, cpu, flores, rows, annotation]
stage: both
log: "[[2026-12-09-ciro-paper-gap-runs-launch]]"
consumed_by: ""
related: ["[[2026-12-09-paper-gap-runs-plan]]", "[[2026-12-09-paper-gap-runs]]", "[[2026-12-09-paper-contribution-plan]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# 2026-12-10 Paper: lo que queda de los huecos después de la corrida

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`. La corrida de GPU y sus análisis preregistrados ya se hicieron (2026-12-10); esto es lo que queda.

## Prompt

```
Project: dllm-planners. Repo `dllm-planners`. The paper-gap work sits on branch
`cv/exp-paper-gap-results` (commits up to `98e6cbd` and a vault commit after it, not pushed), on top of
`cv/docs-paper-gap-runs-wrapup` (`f55770e`), on top of `main` (`f881851`). Vault: `vault/` in the repo.
Talk to me in Spanish. Uncommitted files of another session may exist (`note21.md`, paper-plan,
paper-outline and paper-writing notes and prompts): do not touch them.

## Goal
Finish the CPU-side gap work and close the branch: H6 (FLORES+ translation extractor as a secondary
score), the `items.csv` regeneration of the paper's specs, and the merge of the results branch. Then
discuss H5 and H7 with me. Done when those are committed, the branch is merged (I approve), and a log
is written.

## Start here
1. Set this note's `status: consumed`, bump `updated`; fill `consumed_by` at wrap-up.
2. `git fetch`; `git status`; `git log --oneline -8 cv/exp-paper-gap-results`. Report anything unexpected.
3. Read `results/paper-gaps/RESULT.md`, `results/ft-es/checkpoint-3/RESULT.md`,
   `vault/30-experiments/2026-12-09-paper-gap-runs-plan.md` ("Trabajo de CPU" and "Resultados"),
   `specs/paper_gaps/preregistration.md` §6.
4. Load `research-first` before writing new analysis code, `session-wrapup` at the end.

## State (2026-12-10)
- [VERIFIED] Every GPU run finished. 5 of 5 cross-VM replicates were token-identical. The ft-es
  checkpoint 3 report and the H4 analysis (`scripts/gap_h4.py`, test reproducing table 37's MGSM row)
  are done. Run directories are on the laptop under `runs/`; the checkpoint 1 runs are in the sibling
  checkout `../dllm-planners-analysis/runs/`.
- [VERIFIED] VM `cv-l4` (project `dllm-planners-baltasar`, us-central1-c) is STOPPED; its 150 GB disk
  still bills. Ask me before deleting it.
- [VERIFIED] Billing is disabled on the projects of `dllm-research-l4` and `fs-l4`.
- No human has reviewed any result.

## Next steps
1. H6 (approved by me: secondary column): add `scoring/flores_extract.py` as a third score in
   `results/comparison-final/checkpoint-4/analysis/flores_rescore.py` (checkpoints 1, 3, 4; official cut
   stays primary), recompute its contrasts, write the outputs next to the existing ones. CPU, laptop.
2. `items.csv` regeneration (plan C4), so experiment 1 gets `mgsm_final_answer`:
   - first back up each `results/<exp>/items.csv`;
   - cp2-cp4, nemo, ft-es: `bench.py rows <spec>`;
   - cp1-main: copy the det2 metric rows from `../dllm-planners-analysis/results/cp1-main-*/metrics/`,
     then `bench.py rows <spec> --runs-dir ../dllm-planners-analysis/runs`;
   - check that the word-break totals and scores equal the old files.
3. Open points to raise with me:
   - H5 (extractor sheet) and H7 (dedicated run or not);
   - Russian on Fast-dLLM v2 at k = 1: 36/200 answers with no scored word, said to be English, not
     checked by a tool;
   - which reference to report for the word-mix share;
   - deleting `cv-l4`.
4. Merge `cv/exp-paper-gap-results` (and the wrap-up branch) to `main` after my OK: `git pull --rebase`,
   targeted tests (`tests/unit/test_gap_h4.py`, `test_table37.py`, `test_ft_es_specs.py`), push.

## Constraints
- Follow `AGENTS.md`, `CLAUDE.md` and agent memory. No GPU and no VM without asking me.
- Readings come from `specs/paper_gaps/preregistration.md`; anything else is exploratory and labelled so.
- Do not open `paper/` nor `vault/10-research/investigations/2026-11-20-acl-paper-skeleton.md`.
```
