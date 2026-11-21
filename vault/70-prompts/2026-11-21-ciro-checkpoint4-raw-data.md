---
type: prompt
status: consumed
created: 2026-11-21
updated: 2026-11-21
author: ciro
written_by: claude-code
tags: [prompt, comparison-experiment, checkpoint-4, issue-27, l4, gcp, download]
stage: 2
log: "[[2026-11-21-ciro-checkpoint4-run]]"
consumed_by: "[[2026-11-21-ciro-checkpoint4-run]]"
related: ["[[runbook-gcp-l4]]", "[[2026-11-20-ciro-checkpoint4-launch]]"]
---

# 2026-11-21 Traer los datos crudos del checkpoint 4 desde `fs-l4` cuando vuelva el billing

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` (pull first). Vault: `vault/` in the repo. Talk to me (Ciro) in Spanish.

### Goal
Bring the checkpoint 4 raw data from Franco's L4 VM `fs-l4` to the laptop, then leave the VM stopped. Done when the five run dirs and the three `metrics/` folders are on the laptop with matching sha256, and `fs-l4` is TERMINATED.

### Current state
- [VERIFIED 2026-11-21] Checkpoint 4 finished on `fs-l4`: `DONE`, 3 jobs exit 0, `LAUNCH END exit=0` at 07:06:14Z. The worker branch, RESULT.md, COST.md, tables, report/summary files and the three `items.csv` are already on the laptop (session log `vault/60-logs/2026-11-21-ciro-checkpoint4-run.md`).
- [VERIFIED ~12:45Z 2026-11-21] Project `dllms-planners-franco` has `billingEnabled: false`: `gcloud compute instances describe|ssh|scp` fail with "This API method requires billing to be enabled". The VM was RUNNING at 12:33Z (second start, 2 h STOP cap); its state since then is unknown.
- Still only on the VM disk, as user `franco`, repo `~/dllm-planners`:
  - `runs/cp4-dllm-mgsm-fast-dllm-v2-7b-ptau1.0-b16-s0` (145 MB), `...-mgsm-...-ptau0.9-...` (92 MB), `...-flores-...-ptau1.0-...` (153 MB), `...-flores-...-ptau0.9-...` (134 MB), `...-ifeval-...-ptau1.0-...` (584 MB): 1.1 GB total;
  - `results/cp4-dllm-{mgsm,flores,ifeval}/metrics/`: 1.2 GB total (gitignored, regenerable from runs/ with `bench.py score`).
- Untested: what GCP does to the disk of a project without billing, and how fast.

### Branch and files
- Branch: none needed for the download. Data lands in the repo root (`runs/` and `results/*/metrics/` are gitignored); do not commit them.

### Next steps
1. Ask me whether Franco re-enabled billing. Check: `gcloud billing projects describe dllms-planners-franco --format="value(billingEnabled)"` must be True. If not, stop.
2. `gcloud compute instances describe fs-l4 --project dllms-planners-franco --zone us-central1-a --format="value(status,lastStartTimestamp,lastStopTimestamp)"`. Record the stop time of the 12:33Z start in the session log (it closes that start's VM hours).
3. Ask me before `start`. Runbook E2 first: `set-scheduling --max-run-duration=2h --instance-termination-action=STOP`, then `start` in a retry loop (L4 stockouts are common in us-central1-a).
4. On the VM, as `franco` (enter as your own user and use `sudo -iu franco`; use absolute paths, an unquoted `~` in `--command` expands to your own home): `tar czf` the five run dirs and, separately, the three `metrics/` folders into `/home/franco/cp4-download/`; `sha256sum` both; `sudo mv` them to your home and `chown` them to you.
5. One `gcloud compute scp` per file (Windows: full paths, `--strict-host-key-checking=no`). Check the sha256 on the laptop, then `tar xzf <file> --skip-old-files` in the repo root.
6. Stop the VM (`gcloud compute instances stop fs-l4 ...`) and confirm TERMINATED.

### Constraints
- Follow `AGENTS.md`. No AI co-author trailers. Never run model weights on the laptop.
- Ask me before starting or stopping the VM and before deleting anything on it. Do not relaunch the worker. Do not run `scripts/checkpoint4.py` or draw conclusions from the results.

### Read first
- `vault/55-runbooks/runbook-gcp-l4.md`, Part E (E2, E5) and "Si algo falla".
- Origin session log: `vault/60-logs/2026-11-21-ciro-checkpoint4-run.md`.

### When you finish
Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
````
