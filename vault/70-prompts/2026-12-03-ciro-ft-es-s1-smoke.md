---
type: prompt
status: consumed
created: 2026-12-03
updated: 2026-12-03
author: ciro
written_by: claude-code
tags: [prompt, nemotron, fine-tuning, lora, s1, smoke, gpu]
stage: 2
log: "[[2026-12-03-ciro-nemotron-finetune-implementation]]"
consumed_by: "[[2026-12-03-ciro-ft-es-s1-run]]"
related: ["[[2026-12-01-nemotron-spanish-finetune-design]]", "[[ADR-0016-training-in-scope]]", "[[open-questions]]"]
---

# 2026-12-03 S1 del fine-tuning ft-es: smoke con datos piloto (GPU)

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Run stage S1 of the ft-es experiment: the first GPU contact of the LoRA fine-tuning code for Nemotron-Labs-Diffusion-3B (NLD) in Spanish. S1 does these things:
- generates and filters the pilot data;
- runs the GPU acceptance tests;
- measures memory and throughput;
- proves resume on GPU;
- applies the fixed LR rule.

Then write the smoke note. A human runs every GPU job; ask before each one.

### Current state

- **Code.** The full implementation is on `main`, merged from PR #38 (https://github.com/CiroVilmer/dllm-planners/pull/38) on 2026-12-03 at Ciro's request, without a second reviewer and before any GPU run. Expect S1 to surface bugs: fix them on a branch.
- **Tests.** CPU tests pass: full suite at `a2dff00`, 3973 passed, 49 skipped, 3 xfailed. Nothing has run on GPU or on real weights.
- **ADR-0016** (training in scope) is still `proposed`.
- **Pilot prompts.** They exist locally on Ciro's laptop only, in `datasets/ft-es/prompts-pilot-v1.jsonl` (1,200 train + 100 val; gitignored). On another machine, regenerate them with `uv run python scripts/ft_data.py prompts --out datasets/ft-es/prompts-pilot-v1.jsonl --pilot` (CPU; it downloads small public datasets and needs an HF token with FLORES+ access in `.env`).
- **Decided by Ciro on 2026-12-03, before S1:**
  - gradient clipping at L2 norm 1.0 by default (`--max-grad-norm`, `--no-grad-clip`), with the pre-clip `grad_norm` and `grad_clipped` logged per update (on `main`);
  - `weight_decay` = 0.0 accepted;
  - update 1 at lr 0 under HF's warmup convention accepted.
- **Machine (Ciro, 2026-12-03):** S1 runs on Franco's VM, not the lab 4090 or the L4. Its GPU and software are not recorded in the vault: check them first (step 1).

### Branch and files

- Branch: `main` (PR #38 merged on 2026-12-03). Run `git pull` first, then work on a new branch such as `cv/exp-ft-es-s1` for the smoke note and any fix.
- Read:
  - `README.md` / `README.en.md`, the ft-es section (S1-S6 commands and prerequisites);
  - `docs/plans/2026-12-02-nemotron-spanish-finetune.md`, section "Stages after the code", S1;
  - `ARCHITECTURE.md` (training invariants).
- Scripts:
  - `scripts/ft_data.py` (`prompts|filter|audit`);
  - `scripts/ft_train.py`;
  - `scripts/bench.py`;
  - `tests/gpu/test_ft_adapter_gpu.py`;
  - `tests/gpu/test_ft_losses_gpu.py`.
- Specs: `configs/experiments/ft-es-gen-pilot.yaml`.
- Write: `vault/30-experiments/<date>-ft-es-smoke.md`.

### Done so far

- All 12 plan tasks, a final whole-branch review, and a Codex cross-model review, with the findings fixed.
- Session log: `[[2026-12-03-ciro-nemotron-finetune-implementation]]`. It lists every decision made during implementation and the flags for Ciro.

### Next steps

1. **Machine setup on Franco's VM.** Coordinate with Franco: it is his machine, so ask before every GPU job and do not disturb his work.
   - Run `nvidia-smi` and record the GPU model, total and free VRAM, driver and CUDA version. The training estimate is ~11-14 GB peak at micro-batch 4 [hypothesis: session arithmetic]; with less free memory, plan on `--micro-batch 2` or 1. If the GPU has under ~16 GB, stop and ask Ciro.
   - Record the OS, Python, torch and transformers versions, and whether jobs can be cut (sessions, preemption). If the VM can be preempted, use `--stop-at` and `--resume` as at the lab.
   - `uv sync`;
   - HF cache on `/scratch` at the lab;
   - `.env` with an HF token;
   - `uv run python scripts/fetch_lid.py`;
   - NLD weights at the pinned revision: `uv run python scripts/download_models.py nemotron-labs-diffusion-3b` (7.76 GB, ask first);
   - record the CUDA and torch versions.
2. **Pilot generation (GPU, about 0.6 h on an L4 [hypothesis]):** `uv run python scripts/bench.py run configs/experiments/ft-es-gen-pilot.yaml --no-report`.
3. **Filter (CPU):** `uv run python scripts/ft_data.py filter --run <run_dir> --dataset datasets/ft-es/prompts-pilot-v1.jsonl --tag pilot-v1`.
   - Check that both the train and val splits survive.
   - Report the counts by source and reason, including `not_spanish_unidentified`; Ciro decides whether that rule stays.
   - If fewer than 800 train examples survive, top up from disjoint train groups (plan S1).
4. **GPU acceptance tests:** `uv run pytest -m gpu tests/gpu/test_ft_adapter_gpu.py tests/gpu/test_ft_losses_gpu.py`.
   - Default random adapter. Do NOT set `FT_RECORD` to a path under `results/ft-es/checkpoint-1/`.
   - Record every measured delta: the tolerances 1e-2, 2.5 and 0.1, and the teacher-index thresholds 0.9 / +0.5, are uncalibrated guesses. Propose calibrated values.
5. **Memory and throughput smoke:** `uv run python scripts/ft_train.py --arm m1|m2 --data datasets/ft-es/train-pilot-v1.jsonl --out artifacts/ft-es/smoke-<arm> --max-steps N --micro-batch 4`.
   - Lower `--micro-batch` on out-of-memory.
   - Record peak memory through backward and the optimizer step, and tokens/s per arm.
   - Use a fresh `--out` per micro-batch attempt, because resume refuses a changed `micro_batch`.
   - If micro-batch 1 runs out of memory, stop: cache-preserving recomputation is a new task.
6. **Resume smoke:** kill a run off the save cadence, mid-accumulation, then resume with `--resume`. Compare against an uninterrupted run with the same `--max-steps`. On GPU in bf16, expect possible small drift; report it.
7. **LR rule (plan S1.5):**
   - H = ⌈3 × retained / 32⌉, and record the realized exposure.
   - Run both arms with `--max-steps H --lr 1e-4`.
   - A `nonfinite` result stops at once.
   - If either arm reports `diverged`, rerun both at 5e-5, once. If that also fails, stop and ask Ciro.
8. **Cost:** recompute it from the measured tokens/s against the USD 35 budget (design §10).
9. **Smoke note:** write `vault/30-experiments/<date>-ft-es-smoke.md` (Spanish, evidence-labelled, "not reviewed by a human").

### Constraints

- Follow `AGENTS.md`:
  - no AI co-author trailers;
  - do not edit accepted ADRs or other people's conclusions;
  - label every claim measured, sourced or hypothesis.
- **GPU work is human-run.** Ask before each job and before any download larger than 2 GB. The lab GPU is shared; launch only if enough memory is free. At the lab use tmux and `--stop-at 06:45` on weekdays: sessions are cut at 07:00, SIGHUP is not handled, and a second Ctrl-C is swallowed.
- **Never commit** adapters (`artifacts/`), training data (`datasets/ft-es/`), `runs/` or audit keys.
- **Dependencies:** only those already in `uv.lock`. Ask before adding any. `pytest-xdist` is installed: use `-n N`, never `-n auto`, on a shared CPU.
- **Scope:** do not start S2 (the full generation) or S3 (training) in this session. They need Ciro's decisions:
  - the data freeze, including the GSM8K-es alignment mode (`ordered` vs `strict`);
  - predictions written and frozen.

### Read first

- Vault notes:
  - `[[2026-12-01-nemotron-spanish-finetune-design]]` (§5, §6.1, §9 S1);
  - `[[open-questions]]` (section "Fine-tuning de Nemotron 3B en español");
  - `[[ADR-0016-training-in-scope]]`.
- Origin session log: `[[2026-12-03-ciro-nemotron-finetune-implementation]]`.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
