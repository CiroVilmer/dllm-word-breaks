---
type: prompt
status: open
created: 2026-12-09
updated: 2026-12-09
author: ciro
written_by: claude-code
tags: [prompt, paper, gpu, runs, analysis, replicate]
stage: both
log: "[[2026-12-09-ciro-paper-gap-runs-launch]]"
consumed_by: ""
related: ["[[2026-12-09-paper-gap-runs-plan]]", "[[2026-12-09-paper-gap-runs]]", "[[2026-12-09-paper-contribution-plan]]", "[[runbook-gcp-l4]]"]
---

# 2026-12-09 Paper: traer y analizar las corridas de los huecos

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

```
Project: dllm-planners. Repo `dllm-planners`, branch `main` at `f881851` or later (the vault wrap-up
of 2026-12-09 may sit on `cv/docs-paper-gap-runs-wrapup`). Vault: `vault/` in the repo. Talk to me in
Spanish. Uncommitted files of another session may exist (`note21.md`, paper-plan and paper-outline
notes and prompts): do not touch them.

## Goal
Bring back the paper-gap GPU runs from the VM `cv-l4`, run the analyses that
`specs/paper_gaps/preregistration.md` fixed before launch, and report them without new claims beyond it.
Done when: the replicate comparisons (H2, H3) and the H4 analysis exist under `results/paper-gaps/`,
ft-es checkpoint 3 has its `ft_report.py` tables and a RESULT.md, the VM is stopped or deleted with my
OK, and a session log is written.

## Start here
1. Set this note's `status: consumed`, bump `updated`; fill `consumed_by` at wrap-up.
2. `git fetch`; `git log --oneline f881851..origin/main`; `git status`. Report anything unexpected.
3. Read: `vault/30-experiments/2026-12-09-paper-gap-runs-plan.md`, `specs/paper_gaps/preregistration.md`
   (all of it: the readings are fixed there), `vault/60-logs/2026-12-09-ciro-paper-gap-runs-launch.md`.
4. Load skills `research-first` (only if you write new analysis code) and `session-wrapup` (at the end).

## State (2026-12-09)
- [VERIFIED] VM `cv-l4`: project `dllm-planners-baltasar` (Baltasar agreed), zone `us-central1-c`,
  g2-standard-8 Standard, max run duration 12 h with STOP, SSH user `cirov`. Repo at `~/dllm-planners`.
  Launched 2026-12-09T18:59:18Z: `specs/paper_gaps/run_gpu.sh` in tmux session `gaps`, log
  `~/dllm-planners/results/paper-gaps/RUNLOG.md` and `~/gaps-run.out`, specs in this order:
  gap-h2-mgsm (1.0 h cap), gap-h3-ftes-rep (0.8), ft-es-c3-tau (3.0), gap-h4-nemo-mgsm5 (2.5),
  gap-h4-v2-mgsm5 (3.0). With GAPS_SHUTDOWN=1 it writes `results/paper-gaps/GPU_DONE` and stops the VM.
- [VERIFIED] Billing is disabled on `dllm-planners` (Ciro) and `dllms-planners-franco` (`fs-l4`): the old
  VMs and their disks are unreachable. L4 Standard capacity was scarce (14 zones exhausted, then
  us-central1-c after ~15 min of retries).
- [UNVERIFIED] Whether the run finished: check RUNLOG for `GPU_DONE` or a `STOP:` line.
- New VM differs from the old ones: driver 580.196.07 (old 580.178.04), image v20261208; torch 2.9.1+cu128
  and transformers 4.57.6 unchanged.

## Next steps
1. Get the files. The VM is probably TERMINATED (auto-stop). Starting it needs a free L4 again. An
   untested alternative: with the VM stopped, `gcloud compute instances set-machine-type cv-l4 --machine-type
   e2-standard-4` (no GPU), start, copy, stop, and set it back to g2-standard-8 only if more GPU work is
   needed. Ask me before starting the VM. Copy with tar + `gcloud compute scp` (runbook Part D):
   `runs/gap-*`, `runs/ft-es-c3-tau-*`, `results/gap-*`, `results/ft-es-c3-tau`, `results/paper-gaps`.
2. Replicates (preregistration §2 and §4), on the laptop with `scripts/batch_agreement.py --replicate`:
   k = 2 vs `../dllm-planners-analysis/runs/cp1-main-mgsm-fast-dllm-v2-7b-k2-b16-s0`; PARD vs
   `runs/cp4-dllm-mgsm-fast-dllm-v2-7b-ptau0.9-b16-s0`; M0/M1/M2 τ 0.9 vs the
   `runs/ft-es-c1-mgsm-es-nemotron-labs-diffusion-3b{,-ft-m1,-ft-m2}-ptau0.9-b32-s0` cells. Apply the fixed
   readings and the τ = 0.9 rule.
3. ft-es checkpoint 3 (preregistration §4): `scripts/ft_report.py --items <τ 0.9 rows per the rule>
   results/ft-es-c3-tau/items.csv --runs-dir runs --out-dir results/ft-es/checkpoint-3/tables/report-<UTC>`,
   then a RESULT.md under the worker prompt's "must not say" rules (`specs/ft_es_experiment/worker/prompt.md`).
4. H4 (preregistration §3): first generalize table 37's code to (L, en) with Holm and add the test that
   reproduces the MGSM row of table 37 (+6.26 [+4.95, +7.73]) on `results/cp1-main-mgsm/items.csv`;
   only then read the H4 numbers. Also the word-mix decomposition (prototype in
   `specs/paper_gaps/evidence/h4_word_mix/decompose.py`) and the es/en replicates of §3.5.
5. CPU jobs of the plan: C3 (H6, `flores_extract` column) and C4 (`rows` regeneration). H1 is labelling.
6. Stop or delete `cv-l4` when nothing else needs it (ask me first; its disk bills while stopped).

## Constraints
- Follow `AGENTS.md`, `CLAUDE.md` and agent memory. Ask before starting a VM or any GPU job.
- Readings and labels come from the preregistration; anything else is exploratory and labelled so.
- H5 and H7 are open for discussion with me: do not start them.
- Do not open `paper/` nor `vault/10-research/investigations/2026-11-20-acl-paper-skeleton.md`.
```
