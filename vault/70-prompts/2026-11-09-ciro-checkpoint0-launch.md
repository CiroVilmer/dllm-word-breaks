---
type: prompt
status: consumed
created: 2026-11-09
updated: 2026-11-10
author: ciro
written_by: claude-code
tags: [prompt, checkpoint-0, vm, launch, worker]
stage: both
log: "[[2026-11-08-ciro-launch-readiness]]"
consumed_by: "[[2026-11-06-ciro-final-worker-spec]]"
related: ["[[2026-11-08-launch-readiness]]", "[[2026-11-09-vm-prelaunch-checks]]", "[[runbook-gcp-l4]]"]
---

# 2026-11-09 Últimos chequeos en la L4 y lanzamiento del checkpoint 0

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` at `a08d041` plus the session-log commit; NOT pushed to origin at handoff (check `git log origin/main..main`). Vault: `vault/`. Talk to me in Spanish.

### Goal
Finish the short L4 checks (launch prompt steps 5-7), then launch checkpoint 0 of `specs/comparison_experiment/worker/prompt-final.md` with the worker launcher.

### Current state
- Tier A of the launch-readiness prompt is built, reviewed and on `main` (plan `docs/plans/2026-11-08-launch-readiness.md`; research `vault/10-research/investigations/2026-11-08-launch-readiness.md`; log `vault/60-logs/2026-11-08-ciro-launch-readiness.md`).
- L4 steps 1-4 passed on 2026-11-09 (`vault/30-experiments/2026-11-09-vm-prelaunch-checks.md`, measured, not reviewed). A short batch test showed Fast-dLLM v2 agrees with batch 1 on 2/16 items at B = 8 and 16 (Qwen 8/16); check (d) is reported, not gating (Ciro).
- The VM `dllm-research-l4` (us-central1-a) is stopped. Its repo is at `38ebf38`; the repo is private and the VM has no git credentials: update it with `git bundle create main.bundle 38ebf38..main` + `gcloud compute scp main.bundle cvilmer@dllm-research-l4:/home/cvilmer/main.bundle --zone us-central1-a --strict-host-key-checking=no`, then on the VM `git fetch ~/main.bundle main:refs/remotes/bundle/main && git merge --ff-only bundle/main`. On Windows, stdin does not pass through `gcloud compute ssh` (plink): put values inside `--command`. `uv` is in `~/.local/bin`. The VM `.env` has `HF_TOKEN`; FLORES+ is built; Hunspell dictionaries fetched; weights of the three models cached.

### Next steps
1. Ask me before pushing `main` to origin.
2. Ask me once for the VM block; set `gcloud compute instances set-scheduling dllm-research-l4 --zone us-central1-a --max-run-duration=1h --instance-termination-action=STOP` before starting it, and stop it when done.
3. Steps 5-7 (short, in tmux, logging command / exit / wall / peak memory): memory check at batch 16 for both models (`speed_dllm.py`/`speed_ar.py --memory-check --dataset datasets/ifeval-v1.jsonl --spec configs/experiments/cp0-pilot-ifeval.yaml`) and `smoke_ratio.py memory`; a tiny smoke (~16 MGSM items, tau 0.9, B = 1 and 16, cache on and `--no-block-cache`) + `batch_agreement.py --intersect`; a 4-item `bench.py run --limit 4` of one cell per pilot spec, then `bench.py score --metric broken_words@2` and `bench.py rows`, then `table37.py power` on those rows as a dry run. Also `bench.py plan configs/experiments/cp0-pilot-flores.yaml` on the VM (FLORES ids not pinned yet). Record results in the VM note, labelled [medido].
4. Before the real launch: put `ANTHROPIC_API_KEY` in the VM `.env` (I do it), install/verify the `claude` CLI on the VM, run `df -h` (launcher needs >= 40 GB free), set `--max-run-duration` to the checkpoint-0 cap (16 h) + 10 %, then I run `bash specs/comparison_experiment/worker/run.sh` inside tmux (runbook Part E).
5. Classify every failure as harness or spec; fix on CPU on a branch; re-test only what failed.

### Constraints
- GPU only on the VM, only after my approval of the block. Never run speed/check_env/bench run locally: the laptop has CUDA and starts downloading weights.
- Ask before: pushing, merging to main, editing prompt-final.md, new dependencies.
- Tier B is out of scope (plots 30-34, tables 38/39/41/42, matplotlib, reference_kind for k = 1, --max-hours VM clock, bench plan batch-aware costs).
- Controller rulings awaiting my review are listed in the session log under "Fallos del controlador".
````
