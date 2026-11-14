---
type: prompt
status: consumed
created: 2026-11-13
updated: 2026-11-14
author: franco
written_by: claude-code
tags: [prompt, comparison-experiment, checkpoint-2, l4, gcp]
stage: 2
log: "[[2026-11-13-franco-vm-setup]]"
consumed_by: "[[2026-11-14-franco-checkpoint2-results]]"
related: ["[[runbook-gcp-l4]]", "[[2026-11-12-ciro-checkpoint2-prep]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# 2026-11-13 Seguir y traer el checkpoint 2 desde la VM de Franco

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Follow checkpoint 2 of the comparison experiment, which the autonomous worker runs on Franco's L4 VM `fs-l4`, and, once it is `DONE` (or the VM has stopped), bring its results to the laptop so that Ciro and Franco can review them. You do not create `HUMAN_APPROVED` and you do not launch or relaunch the worker without asking. Talk to the human (Franco) in Spanish.

### Current state

- [VERIFIED 2026-11-13] VM `fs-l4`, project `dllms-planners-franco`, us-central1-a, g2-standard-8, 1 L4, STANDARD, image `common-cu129-ubuntu-2404-nvidia-580-v20261019`, driver 580.178.04. VM user `franco`, repo `~/dllm-planners`. `--max-run-duration=41h` STOP since the start at 2026-11-13T14:37Z, so it stops by itself at the latest ~2026-11-15T07:37Z.
- [VERIFIED] Worker launched by Franco at 2026-11-13T14:47:05Z from commit `67c9159` (`dirty: false`), tmux session `worker`; first job `cp2-arms-mgsm`. The worker commits on its local branch `cv/exp-comparison-cp2` on the VM (no push: the VM has no git credentials).
- [VERIFIED] `~/autostop.sh` runs in tmux session `autostop` (log `~/autostop.log`): it shuts the VM down once `checkpoint-2/RUNLOG.md` ends in `LAUNCH END`, no job is RUNNING and the run.sh lock is gone. A real shutdown by it was never tested.
- Unknown: how long checkpoint 2 takes; whether the worker finishes or stops on budget (USD 80) or on the 41 h cap.

### Branch and files

- Laptop: `git pull` on `main`; work on a new branch `fs/exp-checkpoint2-results` (or as AGENTS.md says).
- On the VM, read only: `results/comparison-final/checkpoint-2/` (`RUNLOG.md`, `PROGRESS.md`, `launch-env.txt`, `jobs/`, `DONE`, `RESULT.md`, `tables/`), `results/cp2-arms-mgsm/`, `results/cp2-arms-ifeval/`, `runs/worker/20261113T144705Z-ckpt-2/`.

### Done so far

- VM set up and checked (parity 15/15, batch v2 2/2), Ciro confirmed it; see the origin log.

### Next steps

1. Laptop: `gcloud compute instances describe fs-l4 --zone us-central1-a --format="value(status)"`. If the `gcloud` token expired, the human runs the login (in WSL the browser does not open: use `--no-launch-browser` in a separate terminal).
2. If RUNNING: `gcloud compute ssh fs-l4 --zone us-central1-a --command 'cd ~/dllm-planners && bash specs/comparison_experiment/worker/job.sh status && tail -n 5 results/comparison-final/checkpoint-2/PROGRESS.md && tail -n 3 ~/autostop.log'`. Report; do not interfere with the worker.
3. If TERMINATED without `DONE`: find out why (budget, 41 h cap, crash) from `RUNLOG.md`, `stderr.log` and the session trace; ask Franco before starting the VM again (runbook E2 before every start: stop, `set-scheduling --max-run-duration=<h> --instance-termination-action=STOP`, start; retry on stockout) and before relaunching `run.sh` (a human runs it).
4. When `DONE`: bring the results back as in runbook E5 (bundle `67c9159..cv/exp-comparison-cp2` and a tar of `runs/worker`; the VM must be started to copy, ask first), fetch the branch on the laptop, run `uv run pytest -q` and `uv run ruff check .`, and summarise for Ciro and Franco what the worker reports and its deviations. Then stop the VM.
5. Note the VM hours used in your session log.

### Constraints

- Follow `AGENTS.md`. No AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- Ask Franco before: starting/stopping/resizing the VM, GPU commands, relaunching the worker, downloads over 2 GB.
- Never create `HUMAN_APPROVED`; never print or copy the secrets (`~/dllm-planners/.env`, `~/.config/dllm-worker/anthropic.env`).
- Do not edit `prompt-final.md`, `settings.json`, `run.sh` or `job.sh` (Ciro's).
- `pkill -f <pattern>` over `gcloud compute ssh --command` kills your own SSH shell when the pattern is in the command line: use a `[x]yz` pattern or a pid.

### Read first

- `vault/55-runbooks/runbook-gcp-l4.md` Part E (E2, E4, E5, E6).
- `specs/comparison_experiment/worker/prompt-final.md`, section "Checkpoint 2".
- Origin session log: `[[2026-11-13-franco-vm-setup]]`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
