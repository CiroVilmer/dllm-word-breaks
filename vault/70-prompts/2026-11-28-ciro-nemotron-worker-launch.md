---
type: prompt
status: consumed
created: 2026-11-28
updated: 2026-12-01
author: ciro
written_by: claude-code
tags: [prompt, nemotron, worker, vm, launch, monitoring]
stage: 2
log: "[[2026-11-28-ciro-nemotron-smoke-run]]"
consumed_by: "[[2026-12-01-ciro-nemotron-runs-and-reports]]"
related: ["[[2026-11-28-nemotron-smoke]]", "[[2026-11-26-nemotron-language-curve-design]]", "[[runbook-gcp-l4]]", "[[2026-11-21-ciro-checkpoint4-run]]", "[[2026-11-28-ciro-nemotron-launch-prep]]"]
---

# 2026-11-28 Nemotron: preparar la VM, lanzar el worker del experimento A y seguirlo

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Prepare the L4 VM `fs-l4`, have Ciro launch the autonomous worker for checkpoint 1 of the Nemotron experiment (experiment A: Nemotron-Labs-Diffusion-3B, es/en, MGSM + FLORES+), and monitor it every ~30 minutes until it ends; then bring the results to the laptop and stop the VM. Talk to Ciro in Spanish.

### Current state (2026-11-28)

- Branch `cv/feat-nemotron-experiment`, PR #37 (https://github.com/CiroVilmer/dllm-planners/pull/37) open against `main`. All decisions are taken and written: batching `padded`, B = 32 for every cell; MGSM primary scorer `final_answer` (`mgsm_final_correct`), flexible-extract secondary; FLORES+ 128 new tokens; caps 5.5 L4-hours (checkpoint 1) and 8.5 (checkpoint 2); preregistration `specs/nemotron_experiment/preregistration.md` frozen; worker prompt `specs/nemotron_experiment/worker/prompt.md` has no HUMAN-FILL left; specs `configs/experiments/nemo-*.yaml` approved.
- The worker prompt was reviewed twice by Codex; the critical findings are fixed. Known, parked items (not blocking, see the session log `vault/60-logs/2026-11-28-ciro-nemotron-smoke-run.md`, "Pendientes"): resume-time L2R recheck, provenance-override scope, retry/OOM terminal cases, `L2R_DECISION.md` content check, resume cost of partial batches, the batch-forwards label, VM uptime accounting, the cross-check float tolerance. Watch for these while monitoring.
- `job.sh` now holds a VM-wide GPU reservation (`$HOME/.dllm_worker_gpu.lock`) for each GPU job's lifetime; `job.sh stop <name>` exists.
- Smoke results: `results/nemotron/smoke/report.md`, write-up `vault/30-experiments/2026-11-28-nemotron-smoke.md` (measured: AR ~1.67 and PARD ~2.43 s per MGSM sample at B = 32; the full A is estimated at ~2.2 L4-hours [hypothesis]).
- VM `fs-l4` (project `dllms-planners-franco`, zone `us-central1-a`, user `franco`; Ciro's own billing account is closed): TERMINATED, `max-run-duration` currently 30 min. Its `~/dllm-planners` is on `cv/exp-comparison-cp4` (add67c9) with untracked checkpoint-4 result files; two extra worktrees from the smoke exist (`~/dllm-nemotron`, `~/dllm-t10`); the 3B weights, FLORES+ (gated) and Qwen/FDv2 weights are in the HF cache; secrets: `~/dllm-planners/.env` (HF_TOKEN) and `~/.config/dllm-worker/anthropic.env` (ANTHROPIC_API_KEY), both 600.

### Steps

1. **Code to run.** Ask Ciro whether PR #37 is merged. If yes, the VM runs `main`; if not, ask whether to launch from `cv/feat-nemotron-experiment` (he chose to open the PR; the review is his). Run `git fetch` locally first.
2. **Human approval file.** `results/nemotron/smoke/HUMAN_APPROVED` must exist in the commit the VM runs; only Ciro writes it (e.g. `! echo "approved by Ciro <date>" > results/nemotron/smoke/HUMAN_APPROVED`, then commit and push it). Never write it yourself.
3. **VM up.** `gcloud compute instances set-scheduling fs-l4 --project dllms-planners-franco --zone us-central1-a --max-run-duration=8h --instance-termination-action=STOP` (checkpoint 1 cap 5.5 h + margin; ask Ciro if he wants another value), then `gcloud compute instances start ...` in a retry loop (stockouts are common: the last start took 65 tries at 30 s). SSH: `gcloud compute ssh fs-l4 --project dllms-planners-franco --zone us-central1-a`, then `sudo -iu franco`. Check `nvidia-smi` shows no process (one GPU job per VM).
4. **One checkout.** Remove the smoke worktrees: `cd ~/dllm-planners && git worktree remove --force ~/dllm-nemotron && git worktree remove --force ~/dllm-t10 && git worktree prune` (their results are already committed on the branch). Bring `~/dllm-planners` to the chosen commit by `git bundle` (the VM has no git credentials; procedure in `vault/55-runbooks/runbook-gcp-l4.md`, Parte C step 4, and `vault/60-logs/2026-11-21-ciro-checkpoint4-run.md`). The untracked checkpoint-4 files block the checkout: verify they are byte-identical to the tracked blobs (`git hash-object` vs `git ls-tree`), back them up to a tgz, remove them, then switch — ask Ciro before deleting anything that differs. Then `uv sync --locked`, `uv run python scripts/fetch_dictionaries.py` (all languages), `uv run python scripts/build_benchmarks.py build mgsm11-cot-0shot --check`, and confirm `datasets/gated/flores-plus-devtest-v1-main.jsonl` exists.
5. **Preflight (CPU, on the VM):** `uv run python scripts/bench.py plan configs/experiments/nemo-a-mgsm.yaml --check-prompts` and the same for `nemo-a-flores.yaml`; `uv run pytest tests/unit/test_worker_scripts.py -q` (Linux has real `flock`: the GPU-lock tests run on that path for the first time). Check the autostop script (`~/autostop.sh`, used in checkpoint 4 with `AUTOSTOP_CHECKPOINT`) supports the Nemotron root (`WORKER_EXPERIMENT=nemotron`, results under `results/nemotron/`); if it does not, tell Ciro and agree on a stop plan (the max-run-duration is the backstop).
6. **Launch (Ciro runs it or explicitly asks you to).** In tmux: `WORKER_EXPERIMENT=nemotron WORKER_MAX_BUDGET_USD=<Ciro's choice> bash specs/comparison_experiment/worker/run.sh 2>&1 | tee -a ~/nemo-cp1-run.out` (the checkpoint-4 run used `WORKER_MAX_BUDGET_USD=80`; the worker API cost of checkpoint 4 was 16.28 USD). Confirm `results/nemotron/checkpoint-1/launch-env.txt` shows checkpoint 1, the right commit and `dirty: false`.
7. **Monitor every ~30 min** (a cron or loop in this session; read-only on the VM): `results/nemotron/checkpoint-1/RUNLOG.md` (START/END per job, LAUNCH END), `PROGRESS.md`, `bash specs/comparison_experiment/worker/job.sh status`, `nvidia-smi`, elapsed L4-hours vs the 5.5 cap, and the worker's tmux pane. Report briefly to Ciro; intervene only if something is clearly broken (a job stuck with the GPU idle, the VM about to hit max-run-duration with work unfinished) and ask him first. Never edit the specs, the prompt, the preregistration or any human file while the worker runs.
8. **When checkpoint 1 ends** (`DONE` or a stop without it): copy back the worker's branch (bundle) and `results/nemotron/checkpoint-1/` plus `results/nemo-a-*/` (tgz; verify sha256), stop the VM, and commit the results on a branch (`cv/exp-nemotron-cp1`). Summarize RESULT.md and COST.md for Ciro with the measured numbers, and list what he must do next: review and write `results/nemotron/checkpoint-1/HUMAN_APPROVED`, read the T6 L2R-gate rows (MGSM, PARD vs L2R, es and en) and write `results/nemotron/checkpoint-1/L2R_DECISION.md` with exactly one line `l2r: run` or `l2r: skip` (plus the two estimates with intervals, as a record), then relaunch for checkpoint 2 (experiment B). Do not write those human files yourself.

### Constraints

- AGENTS.md: label every claim measured / sourced / hypothesis; no AI co-author trailers; ask before GPU jobs and before downloads > 2 GB; never write `HUMAN_APPROVED` or `L2R_DECISION.md`; one GPU job per VM; stop the VM when not in use (the credits are Franco's).
- Do not change the frozen specs, prompt or preregistration; if the worker reports a spec failure, bring it to Ciro.
- Session end: run the `session-wrapup` skill.

### Read first

`vault/60-logs/2026-11-28-ciro-nemotron-smoke-run.md`, `vault/30-experiments/2026-11-28-nemotron-smoke.md`, `specs/nemotron_experiment/worker/prompt.md`, `vault/55-runbooks/runbook-gcp-l4.md`, `vault/60-logs/2026-11-21-ciro-checkpoint4-run.md`.
