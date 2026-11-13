---
type: prompt
status: consumed
created: 2026-11-12
updated: 2026-11-13
author: ciro
written_by: claude-code
tags: [prompt, comparison-experiment, checkpoint-2, l4, gcp, vm-setup]
stage: both
log: "[[2026-11-12-ciro-checkpoint2-prep]]"
consumed_by: "[[2026-11-13-franco-vm-setup]]"
related: ["[[runbook-gcp-l4]]", "[[2026-11-09-vm-prelaunch-checks]]", "[[2026-11-10-comparison-checkpoints-0-1]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# 2026-11-12 Preparar la VM L4 de Franco para el checkpoint 2

> Prompt de relevo para una sesión de Claude Code de Franco, en su laptop y con su `gcloud`. Franco ya creó la VM igual a la de Ciro; falta todo lo de adentro. El cuerpo (desde "Prompt") va en inglés y está listo para pegar. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`. Es más largo que lo habitual porque lleva la lista de setup completa.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` (pull first), anchored at the commit that adds this prompt; written 2026-11-12 by Ciro's session for Franco's session (Franco's laptop, Franco's `gcloud`).
Uncommitted at handoff: none on `main`. Vault: `vault/` in the repo. Talk to me (Franco) in Spanish.

## Goal
Set up, from zero, the L4 VM that Franco already created in his GCP project (configured like Ciro's; nothing installed on it yet) so that the comparison-experiment worker can run checkpoint 2 there exactly as it ran on Ciro's VM, and give Ciro SSH access so he can review it. You do not launch the worker: a human does, with the commands you leave.
Done when: the VM is stopped and holds the repo at this commit; every item of step 8 passes, with its evidence in your session log; Ciro has logged in over SSH and confirmed the setup; the log has the launch commands.

## Start here, before any edit
1. Mark this prompt `status: consumed`, `consumed_by` = your session log.
2. Check drift: `git pull`, `git log --oneline -5`, `git status`, `git worktree list`. Confirm that `results/comparison-final/checkpoint-1/HUMAN_APPROVED` exists and that `specs/comparison_experiment/worker/prompt-final.md` says "the grouping arms (E3b) at k = 2". If not, stop and tell me.
3. Load with the Skill tool: `session-wrapup` (at the end).
4. Read:
   - `vault/55-runbooks/runbook-gcp-l4.md`: Parts B, C and E are the procedure (Windows pitfalls included).
   - `vault/30-experiments/2026-11-09-vm-prelaunch-checks.md`: how Ciro's VM was prepared, and its pitfalls.
   - `specs/comparison_experiment/worker/run.sh`: what the launcher checks before it starts.
   - `results/comparison-final/checkpoint-1/launch-env.txt`: Ciro's VM, the one to mirror.
   - `specs/comparison_experiment/worker/prompt-final.md`, section "Checkpoint 2": what the worker will run (read only).
5. On the laptop: `uv run pytest -q` and `uv run ruff check .` (3080 passed, 0 failed on Ciro's laptop on 2026-11-12).

## State
- [VERIFIED] Checkpoints 0 and 1 have `DONE` on main. Ciro approved checkpoint 1 on 2026-11-12; its `HUMAN_APPROVED` is committed, so a fresh checkout is newer than its last `LAUNCH END` (what run.sh compares).
- [VERIFIED] Ciro's VM (`launch-env.txt` of checkpoint 1): NVIDIA L4, driver 580.178.04, claude 2.1.319, claude-opus-5-5 at xhigh, budget USD 80. From the runbook: g2-standard-8, image `common-cu129-ubuntu-2404-nvidia-580`, 150 GB pd-balanced, torch 2.9.1+cu128, transformers 4.57.6.
- [VERIFIED] A draft spec with the four arms at k = 2 passes `bench.py plan` (Ciro's laptop).
- Untested: all of this on a new VM; `git clone` from a full bundle; pinning the claude CLI version; the auto-stop script; the IAM roles for Ciro.

## Decisions and dead ends
- Checkpoint 2 runs on Franco's VM because Ciro's credits are low (Ciro, 2026-11-12).
- Mirror Ciro's VM, because checkpoint 1's `co-reveal` k = 2 cell is reused as the reference of the arms (Ciro: same GPU and components, no rerun). Any difference in GPU, driver, CUDA, torch or `uv.lock` could change tokens: in checkpoint 0, batch 16 vs batch 1 changed most of them.
- Rejected: Spot, because it can be preempted mid-checkpoint. Git credentials on the VM, because the worker must not push. A second HF cache, because `HF_HOME=~/hf-home` wasted 45 GB on Ciro's VM: use only `~/.cache/huggingface` (this supersedes runbook Part C, step 5).

## Next steps
1. Laptop: Franco runs `! gcloud auth login`; set the project; check that the quotas `GPUs (all regions)` and `NVIDIA L4 GPUs` (us-central1) are at least 1.
2. The VM already exists (Franco created it like Ciro's). Check it with `gcloud compute instances describe` and `gcloud compute disks describe` (`sourceImage`): g2-standard-8, 1 L4, STANDARD, `onHostMaintenance: TERMINATE`, us-central1, a 150 GB pd-balanced disk from the image above. Record what you find, and tell Ciro if anything differs. Before each start (ask first: it bills Franco's credits), set `--max-run-duration` to a few hours with STOP while you set it up (runbook E2); on an L4 stockout, retry the start in a loop.
3. Inside the VM (runbook Part C): `nvidia-smi`, uv, the repo from a full bundle of this commit (`git clone`), `uv sync --locked`, `git config user.name/email` (the worker cannot run it), tmux.
4. Secrets: a human types them outside Claude, never in this chat. `HF_TOKEN` (Franco's, with `openlanguagedata/flores_plus` access) in `~/dllm-planners/.env`; `ANTHROPIC_API_KEY` (Ciro's) in `~/.config/dllm-worker/anthropic.env`; both chmod 600. Check them with `grep -c`, never print them.
5. Data: `build_benchmarks.py build flores-plus-devtest` (the launcher refuses to start without it), `fetch_dictionaries.py`; and, asking first (~15 GB), `download_models.py fast-dllm-v2-7b`.
6. Claude CLI at Ciro's version (2.1.319) if the installer allows it; otherwise record the version and tell Ciro.
7. Checks, asking before each GPU command: `uv run pytest -q`; `check_env.py --forward fast-dllm-v2-7b`; `env DLLM_PARITY_MODEL=fast-dllm-v2-7b uv run pytest -m gpu tests/gpu/test_parity_gpu.py -rA` (15 passed on Ciro's VM); `uv run pytest -m gpu tests/gpu/test_batch_v2_gpu.py -rA` (2 passed). Record image, driver, CUDA, torch and transformers. If anything differs from Ciro's VM, tell Ciro before any launch.
8. Launch checklist (what run.sh checks): `HUMAN_APPROVED` present, at least 40 GB free, `datasets/gated/flores-plus-devtest-v1*.jsonl`, `.cache/hunspell/`, the key file, `claude`, `nvidia-smi`, `uv`.
9. Auto-stop: write `~/autostop.sh`. It stops the VM (`sudo shutdown -h now`) once the last line of `results/comparison-final/checkpoint-2/RUNLOG.md` is a `LAUNCH END` and `job.sh status` shows no job RUNNING. Test it in a dry-run mode on a fake RUNLOG, then document it in runbook Part E (Ciro's VM had one; it was never written down).
10. Access for Ciro (ask Franco): grant Ciro's Google account (he gives it to you; never write it in the repo) the IAM roles that `gcloud compute ssh` needs on this project. Check them in the GCP docs; expected: Compute Instance Admin (v1) and Service Account User, plus Compute OS Admin Login if OS Login is on. Ciro logs in from his laptop, reads the repo with `sudo -iu <Franco's VM user>` and confirms. He can write the key file himself this way.
11. Stop the VM. Write in the log: the VM hours you used, and the launch commands. On the laptop, runbook E2 (stop; `set-scheduling --max-run-duration=41h --instance-termination-action=STOP`; start). On the VM, in tmux: `cd ~/dllm-planners && WORKER_MAX_BUDGET_USD=80 bash specs/comparison_experiment/worker/run.sh`, and `bash ~/autostop.sh` in a second window.

## Constraints
- Follow `AGENTS.md`. Never run model weights on the laptop.
- Ask Franco before: starting, resizing or recreating the VM; downloads over 2 GB; GPU commands; IAM changes.
- Do not edit `prompt-final.md`, `settings.json`, `run.sh` or `job.sh` (Ciro's; propose changes to him). Do not launch the worker. Leave the VM stopped.
````
