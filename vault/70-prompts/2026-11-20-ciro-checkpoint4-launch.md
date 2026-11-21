---
type: prompt
status: consumed
created: 2026-11-20
updated: 2026-11-21
author: ciro
written_by: claude-code
tags: [prompt, comparison-experiment, checkpoint-4, issue-27, l4, gcp, launch, monitoring]
stage: 2
log: "[[2026-11-20-ciro-checkpoint4-audit]]"
consumed_by: "[[2026-11-21-ciro-checkpoint4-run]]"
related: ["[[runbook-gcp-l4]]", "[[2026-11-20-audit-checkpoint4]]", "[[2026-11-13-franco-vm-setup]]", "[[2026-11-14-franco-checkpoint2-results]]", "[[2026-11-20-ciro-checkpoint4-prelaunch]]"]
---

# 2026-11-20 Lanzar el checkpoint 4 en la VM `fs-l4` y seguirlo cada 30 minutos

> Prompt de arranque para una sesión de Claude Code de Ciro, en su laptop y con su `gcloud`. La sesión levanta la VM de Franco, la deja en `main`, lanza el worker y lo sigue con un chequeo cada 30 minutos. El cuerpo (desde "Prompt") va en inglés y está listo para pegar. Es más largo que lo habitual porque lleva el procedimiento de lanzamiento. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` (pull first), anchored at the commit that adds this prompt; written 2026-11-20.
Uncommitted at handoff: none that matters. Vault: `vault/` in the repo. Talk to me (Ciro) in Spanish.

## Goal
Run checkpoint 4 of the comparison experiment (issue #27) with the autonomous worker on Franco's L4 VM `fs-l4`, and watch it every 30 minutes until it ends.
Done when: `results/comparison-final/checkpoint-4/DONE` exists on the VM, the VM is TERMINATED, the worker's branch and the per-item rows are on the laptop, and the session log has the VM hours.

## Start here, before any edit
1. Mark this prompt `status: consumed`, `consumed_by` = your session log.
2. Check drift: `git pull`, `git log --oneline -5`, `git status`, `git worktree list`. Confirm that `specs/comparison_experiment/checkpoint-4/preregistration.md` has a section 13, that `results/comparison-final/checkpoint-3/HUMAN_APPROVED` and `DONE` exist and that `results/comparison-final/checkpoint-4/` does not. If not, stop and tell me.
3. Load with the Skill tool: `loop` (the 30-minute check), `session-wrapup` (at the end).
4. Read:
   - `vault/55-runbooks/runbook-gcp-l4.md`, Part E (E2 time cap, E3 launch and what to watch, E5 bringing results back, E6 auto-stop) and its Windows pitfalls.
   - `specs/comparison_experiment/worker/run.sh`: what the launcher checks.
   - `specs/comparison_experiment/worker/prompt-final.md`, section "Checkpoint 4": what the worker will do (read only).
   - `vault/60-logs/2026-11-13-franco-vm-setup.md` and `vault/60-logs/2026-11-14-franco-checkpoint2-results.md`: how this VM was set up, followed and emptied.
5. Run `uv run pytest -q tests/unit/test_worker_scripts.py tests/unit/test_checkpoint4.py tests/unit/test_threshold_prefix.py`.

## State
- [VERIFIED 2026-11-20] The checkpoint 4 design, worker section and analysis are on `main` (PR #28). I approved the launch.
- [VERIFIED, from the repo] Checkpoint 3 ran on `fs-l4` (project `dllms-planners-franco`, zone us-central1-a, g2-standard-8, one L4), VM user `franco`, repo `~/dllm-planners`, from commit `3c525c4`, claude 2.1.319, `WORKER_MAX_BUDGET_USD=80`. `uv.lock` has not changed since `3c525c4`.
- [VERIFIED, from the logs] My Google account has instance-admin and OS Login roles there: I enter as my own user and work as `sudo -iu franco`. The VM has no git credentials; its `origin` is a bundle. `~/autostop.sh` exists (runbook E6).
- [INFERENCE] The worker writes the three `cp4-dllm-*` specs itself: none is in `configs/experiments/`.
- Projected GPU time [hypothesis, preregistration §7]: MGSM about 0.85 h, FLORES+ about 1 h, IFEval about 3.2 h, plus about 1.9 h if PARD is rerun on IFEval. Cap: 20 L4-hours.
- Untested: the VM's current state (my `gcloud` had no active account on 2026-11-20); whether the key in `~/.config/dllm-worker/anthropic.env` is still valid; whether checkpoint 3's run directories are still under `runs/` (the worker needs them for the replicate comparison); free disk; launching `run.sh` over `gcloud compute ssh` instead of by hand.

## Decisions and dead ends
- Decided: Franco's VM, not mine, because checkpoint 3's PARD cells and run directories are there and the replicate is compared with them (preregistration §7).
- Decided: you launch `run.sh` this time (until now a human did). It refuses to run inside Claude Code, so start it on the VM in a detached tmux session over SSH.
- Rejected: git credentials on the VM, because the worker must not push. Spot, because it can be preempted mid-checkpoint.

## Next steps
1. I run `! gcloud auth login`. Then `gcloud compute instances describe fs-l4 --project dllms-planners-franco --zone us-central1-a` (status, scheduling).
2. Show me the plan in three lines and wait for my go-ahead before the first `start`: it bills Franco's credits, and I confirm the key with him.
3. Runbook E2 before the start: `set-scheduling --max-run-duration=22h --instance-termination-action=STOP`, then `start`; on an L4 stockout, retry in a loop.
4. Bring the VM to `main`: on the laptop `git bundle create cp4.bundle 3c525c4..main`; copy it with `gcloud compute scp` (it lands in my user's home); as `franco`, with a clean tree, `git fetch <bundle> main:main` and `git switch main`. `git rev-parse HEAD` must equal the laptop's. If git refuses because of local files, stop and tell me. Then `uv sync --locked`.
5. Checks on the VM, as `franco`: `nvidia-smi`; at least 40 GB free; `datasets/gated/flores-plus-devtest-v1*.jsonl`; `.cache/hunspell/`; `grep -c '^ANTHROPIC_API_KEY=' ~/.config/dllm-worker/anthropic.env` is 1 (never print it; if the key must change, I type it myself over SSH); the checkpoint 3 PARD MGSM run directory exists; `claude --version`; the step-5 tests above. Tell me anything that differs from checkpoint 3's `launch-env.txt`.
6. Launch, as `franco`: `tmux new -d -s worker 'cd ~/dllm-planners && WORKER_MAX_BUDGET_USD=80 bash specs/comparison_experiment/worker/run.sh'`, then `tmux new -d -s autostop 'AUTOSTOP_CHECKPOINT=4 bash ~/autostop.sh > ~/autostop.log 2>&1'`. Confirm `checkpoint-4/launch-env.txt` says `checkpoint: 4` and the commit, and that the first job starts.
7. Write a read-only `~/cp4-check.sh` on the VM, outside the repo: UTC time, `job.sh status`, the last lines of `PROGRESS.md` and `RUNLOG.md` of checkpoint 4, `bench.py status` of the spec of the running job, GPU utilisation, the age of the newest `runs/worker/*/session.jsonl`, the tail of `~/autostop.log`.
8. With the `loop` skill, every 30 minutes: the VM status from the laptop, then `~/cp4-check.sh`. Tell me one line per check. Healthy means:
   - the ticker wrote to `PROGRESS.md` in the last 20 minutes;
   - a job is RUNNING and its done samples grew since the last check, or no job is running and `session.jsonl` changed in the last 20 minutes;
   - no job is FAILED or LOST.
   Raise it to me, without touching the VM, if: samples do not grow in two checks in a row; a job is FAILED or LOST; the ticker is silent; the VM is TERMINATED without `DONE`; the worker reports that the L2R check failed; or 12 hours have passed.
9. When `DONE` exists, or the VM stopped: end the loop. Bring back (runbook E5; ask before starting the VM again) the worker's branch as a bundle, `results/cp4-dllm-*/items.csv` and `runs/worker` as a tar, and tell me the size of the checkpoint 4 run directories before copying them. On the laptop: fetch the branch, `uv run pytest -q`, `uv run ruff check .`, and summarise what RESULT.md reports and its deviations. Leave the VM stopped.

## Constraints
- Follow `AGENTS.md`. Never run model weights on the laptop.
- The loop lives in this session: it stops if the laptop sleeps. The VM's guards are the 22 h cap and the auto-stop.
- Ask me before: starting or stopping the VM, relaunching the worker, changing the key, downloads over 2 GB, anything that kills a process on the VM.
- Do not edit `prompt-final.md`, `settings.json`, `run.sh` or `job.sh`. Do not interfere with the worker while it runs.
- Do not run `scripts/checkpoint4.py` or draw conclusions from the results: that is a later, human-run step (preregistration §6: no result picks the direction).
- `pkill -f <pattern>` over `gcloud compute ssh --command` kills your own SSH shell when the pattern is in the command line: use a `[x]yz` pattern or a pid. On Windows, `gcloud compute ssh` does not pass stdin, and `gcloud compute scp` needs full paths and `--strict-host-key-checking=no`.
````
