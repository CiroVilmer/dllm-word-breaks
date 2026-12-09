---
type: prompt
status: consumed
created: 2026-12-03
updated: 2026-12-05
author: ciro
written_by: claude-code
tags: [prompt, nemotron, fine-tuning, lora, s2, s3, gpu, l4, vm]
stage: 2
log: "[[2026-12-03-ciro-ft-es-s1-run]]"
consumed_by: "[[2026-12-05-ciro-ft-es-data-training-eval]]"
related: ["[[2026-12-03-ft-es-smoke]]", "[[2026-12-01-nemotron-spanish-finetune-design]]", "[[ADR-0016-training-in-scope]]", "[[open-questions]]", "[[runbook-gcp-l4]]"]
---

# 2026-12-03 ft-es: datos completos y entrenamiento de M1 y M2 en la VM de Franco

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Train the two Spanish LoRA adapters of Nemotron-Labs-Diffusion-3B (M1, standard loss; M2, PARD-aligned loss) on Franco's L4 VM. In order:
1. generate the full training data with the model's AR mode;
2. filter it and export the extractor audit sheet;
3. after the human steps (audit labels, data freeze, predictions), train M1 and then M2;
4. verify the trained adapters before the evaluation worker (S4).

A human runs every GPU job: ask Ciro before each one.

### Current state

- **S1 is done** ([[2026-12-03-ft-es-smoke]], not reviewed by a human). `main` is at `d48f2bc` or later.
- **Decided by Ciro on 2026-12-03:**
  - generation cap 512 (`configs/experiments/ft-es-gen.yaml` unchanged);
  - GSM8K-es alignment `ordered`;
  - math answers in English stay rejected; the `not_spanish` rule stays strict; `not_spanish_unidentified` stays;
  - **LR 5e-5**, gradient clip 1.0 (default), micro-batch 4;
  - X4's partial-block delta is judged in fp32 at 1e-2, bf16 recorded unjudged.
- **Measured at S1:** micro-batch 4 fits (peak 11.4 GiB); 20.4 s per update; resume is bit-identical.
- **Projected** [hypothesis: pilot rates applied to the full set]:
  - full generation ~5.7 h;
  - ~7,300 train / ~390 val examples after the filter;
  - H ≈ 687 updates per arm;
  - training ~4.3 h per arm, ~8.6 h for both.
- **X4 in fp32** is committed in `tests/gpu/test_ft_adapter_gpu.py` but has NOT run on a GPU.
- **Open decisions** (ask Ciro at the start if still open):
  - the VM's `max-run-duration` (now 10 h; proposed 18 h; it can only be changed while the VM is stopped);
  - whether to build a scorer for the pre-training audit sheet (no command compares a labelled `sheet.csv` with `key.csv` yet), or count it by hand;
  - which audit error rate would block the data freeze (the design sets none);
  - Codex recheck item: should a NaN in the bf16 partial-block check fail X4? It does now;
  - ADR-0016 is still `proposed`.

### VM access (Windows laptop, PowerShell)

- **Start and connect:**
  - `gcloud compute instances start fs-l4 --zone us-central1-a --project dllms-planners-franco`. L4 stockouts are common: retry, since S1 needed 29 attempts.
  - `gcloud compute ssh fs-l4 --zone us-central1-a --project dllms-planners-franco --strict-host-key-checking=no --command "sudo -iu franco bash /tmp/<script>.sh"`.
- **Passing commands:** put each multi-line command in a script, copy it with `gcloud compute scp <file> fs-l4:/tmp/`, run `sed -i 's/\r$//'` on it, then run it as `franco`. PowerShell eats `$var` and nested quotes inside `--command`.
- **Paths:** use absolute paths (`/home/franco/...`). With `sudo -iu franco bash ~/x.sh`, the `~` expands to the caller's home.
- **Watchers:** in PowerShell use `-cmatch`, not `-match`, which is case-insensitive.
- **Code:** worktree `~/dllm-ft-es` on branch `cv/exp-ft-es-s1`, at `54c6cba`. Update it with a git bundle from the laptop: `git bundle create main.bundle main`, copy it, then in `~/dllm-planners` run `git fetch <bundle> main:refs/remotes/bundle/main-ftes` and in `~/dllm-ft-es` run `git merge --ff-only refs/remotes/bundle/main-ftes`. Do not touch Franco's checkout `~/dllm-planners`.
- **Long jobs:** run them in tmux, with logs in `~/ftes-logs/`. The S1 chain scripts are in `results/ft-es/smoke/scripts/`.
- **Already in the worktree:** `.env` (HF token), linked `.cache` (LID, dictionaries) and the benchmark datasets. `uv sync` has been done (peft 0.22.0).

### Branch and files

- Branch: new `cv/exp-ft-es-data` from `main` (run `git pull` first).
- **Inputs on Ciro's laptop only (gitignored):** `datasets/ft-es/prompts-v1.jsonl` (11,587 items; file sha256 `056a603e232ab02f12fa7a2867c2f63b991f6ec58a65913505d47e885b815362`; ordered alignment, seed 0, built at `edd7b39` with the same prompt code as `main`) and `prompts-v1.counts.json`. Copy both to the VM and check the hash.
- Specs: `configs/experiments/ft-es-gen.yaml`.
- Scripts: `scripts/bench.py`, `scripts/ft_data.py`, `scripts/ft_train.py`.
- Tests: `tests/gpu/test_ft_adapter_gpu.py`.
- Write:
  - `vault/30-experiments/<date>-ft-es-data.md`;
  - `vault/30-experiments/<date>-ft-es-training.md`;
  - light artifacts in `results/ft-es/` (no training rows, no adapters).

### Done so far

- S1: pilot data, GPU tests (6/7, the X4 failure diagnosed as bf16 noise), memory and throughput, resume, LR rule, 960-token probe.
- Codex cross-review, with its fixes; merged to `main` (`d48f2bc`).

### Next steps

1. **CPU prep on the VM.**
   - Update the worktree to `main` and copy `prompts-v1.jsonl`.
   - Run `uv run python scripts/bench.py plan configs/experiments/ft-es-gen.yaml --check-prompts`.
   - Run `ft_data.py audit` once on the pilot run (`runs/ft-es-gen-pilot-nemotron-labs-diffusion-3b-ar-ar-b32-s0`), as a first real-data check of the command.
2. **Full generation (GPU, ~5.7 h, ask first):** `uv run python scripts/bench.py run configs/experiments/ft-es-gen.yaml --no-report`. It resumes per sample if cut.
3. **Filter (CPU):** `uv run python scripts/ft_data.py filter --run runs/ft-es-gen-nemotron-labs-diffusion-3b-ar-ar-b32-s0 --dataset datasets/ft-es/prompts-v1.jsonl --tag v1`.
   - Report counts by source and reason, and compare them with the pilot rates.
   - Check that both splits survive.
4. **Audit export (CPU):** `uv run python scripts/ft_data.py audit --run <same run> --dataset datasets/ft-es/prompts-v1.jsonl --out-dir datasets/ft-es/audit-v1 --key-dir datasets/ft-es/audit-v1-key`.
   - Give `sheet.csv` to a human.
   - Never share or commit `key.csv`.
5. **Human steps before training:**
   - the audit is labelled and scored;
   - the data is frozen (record the sha256 of `train-v1.jsonl` and `val-v1.jsonl` in the vault);
   - Ciro and Juan write their predictions in `specs/ft_es_experiment/preregistration.md` §7.
   - Do not train before these.
6. **Training M1 (GPU, ~4.3 h, ask first):** `uv run python scripts/ft_train.py --arm m1 --data datasets/ft-es/train-v1.jsonl --out artifacts/ft-es/m1 --lr 5e-5 --micro-batch 4`.
   - If it stops (exit 3), continue with the same arguments plus `--resume`.
   - Exit 4 means a non-finite loss or gradient: stop and report.
7. **Training M2 (GPU, ~4.3 h, ask first):** the same command with `--arm m2 --out artifacts/ft-es/m2`. The two arms do not fit together on the L4, so run them one after the other.
8. **Before S4:**
   - Run `uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py -v -s` (the new X4, random adapter).
   - Compute the adapter fingerprints (`models/nemotron_lora.py` `adapter_fingerprint`) and fill `configs/models.yaml` and preregistration §2.
   - Run `bench.py plan` on every ft-es spec.
   - Ciro writes `results/ft-es/smoke/HUMAN_APPROVED` after his review.
9. **Notes and artifacts:**
   - Write the data and training notes (Spanish, evidence-labelled, "not reviewed by a human").
   - Bring light artifacts to `results/ft-es/` (strip `dataset.prompt_ids` from run manifests).
   - Stop the VM when done, unless Ciro says otherwise.

### Constraints

- Follow `AGENTS.md`:
  - no AI co-author trailers;
  - do not edit accepted ADRs or other people's conclusions;
  - label every claim measured, sourced or hypothesis.
- **GPU work is human-run:** ask before each job. The VM belongs to Franco's project, so keep his checkout intact.
- **Never commit:** `datasets/ft-es/`, `artifacts/ft-es/`, `runs/`, audit keys, or run manifests with `prompt_ids`.
- **Dependencies:** only those already in `uv.lock`.
- **Tests:** run the pytest suite from Git Bash (the Bash tool), not PowerShell. From PowerShell, `bash` resolves to WSL and 66 worker-script tests fail on CRLF. The full suite with `-n 4` takes ~30 min; never use `-n auto`.
- **Do not reopen settled decisions** (LR, cap, alignment, filters) without Ciro.

### Read first

- Vault notes:
  - `[[2026-12-03-ft-es-smoke]]` (S1 results, decisions, cost);
  - `[[2026-12-01-nemotron-spanish-finetune-design]]` (§4 data and audit, §5 training, §9 stages);
  - `[[open-questions]]` (section "Fine-tuning de Nemotron 3B en español");
  - `[[runbook-gcp-l4]]`.
- Plan: `docs/plans/2026-12-02-nemotron-spanish-finetune.md`, "Stages after the code".
- Origin session log: `[[2026-12-03-ciro-ft-es-s1-run]]`.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
