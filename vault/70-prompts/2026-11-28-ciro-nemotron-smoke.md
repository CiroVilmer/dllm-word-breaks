---
type: prompt
status: consumed
created: 2026-11-28
updated: 2026-11-28
author: ciro
written_by: claude-code
tags: [prompt, nemotron, implementation, smoke, vm, overnight]
stage: 2
log: "[[2026-11-28-ciro-nemotron-experiment-build]]"
consumed_by: "[[2026-11-28-ciro-nemotron-smoke-run]]"
related: ["[[2026-11-26-nemotron-language-curve-design]]", "[[2026-11-25-nemotron-next-steps]]"]
---

# 2026-11-28 Nemotron: terminar la implementación y correr el smoke en la VM (sesión nocturna)

> Prompt de relevo para una sesión larga y sin supervisión. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

````markdown
Project: dllm-planners (UDESA NLP, unmasking planners of diffusion LLMs, Spanish vs English). Talk to Ciro in Spanish. Written 2026-11-28. You will run overnight without supervision.

## Goal
Finish implementing the approved Nemotron experiment up to, and including, the GPU smoke and the pre-experiment checks on the L4 VM. Do NOT launch the experiment itself (worker checkpoints 1-2).

## Authorizations (Ciro, 2026-11-28) — exactly these, nothing more
- Push the branch `cv/feat-nemotron-experiment` to origin (no merge to main, no PR).
- Download `nvidia/Nemotron-Labs-Diffusion-3B` @ 0d51902da1f8869f83413ce642fab402fa5641e0 (7.76 GB) on the VM.
- Run on the L4 VM, over SSH, the Nemotron GPU parity, padding and saturation smoke (Task 10; about 1-2 L4-hours), and fix what fails.
- NOT authorized: opening a PR, merging to main, launching the worker or experiments A/B, any other GPU job. If you need one of these, write it down for Ciro and stop that branch of work.

## Where
- Implement on this laptop (Windows, repo `C:/Users/cirov/OneDrive/Documentos/GitHub/dllm-planners`).
- Use SSH for the VM: `vault/55-runbooks/runbook-gcp-l4.md`, plus `vault/60-logs/2026-11-13-franco-vm-setup.md` and `vault/60-logs/2026-11-21-ciro-checkpoint4-run.md`.
- Before any GPU job, check nothing else is using the GPU. Franco has an open GPU-validation handoff: `vault/70-prompts/2026-11-26-franco-engineering-gpu-validation.md`. One GPU job at a time.
- Check progress periodically (Monitor / ScheduleWakeup) and fix failures.

## Start here
1. Mark this prompt consumed (`consumed_by` = your session log). Then run `git fetch`, `git status`, `git log --oneline origin/main..cv/feat-nemotron-experiment` and `git worktree list`.
2. Read, in order:
   - the design `vault/10-research/investigations/2026-11-26-nemotron-language-curve-design.md` (v4, approved; binding);
   - the plan `docs/plans/2026-11-27-nemotron-experiment.md`;
   - the SDD ledger `.superpowers/sdd/2026-11-27-nemotron-experiment/progress.md` (local, git-ignored). It holds every ruling, completed task, and minor carried to Tasks 5/10/11b.
   - the log `vault/60-logs/2026-11-28-ciro-nemotron-experiment-build.md`.
3. Load `superpowers:subagent-driven-development` and read its `references/resuming.md`, then continue the ledger. AGENTS.md rules apply: claims labelled, no AI attribution in commits, targeted tests while iterating and one full suite at the end.

## State (verified 2026-11-28)
- Branch `cv/feat-nemotron-experiment` @ 269b1e0 (not pushed), 30 commits over origin/main 94a3317.
- Merged and reviewed: Tasks 1, 2, 3, 6, 7, 8, 9, 11a, 12.
- Task 4 (left-padded batched decoding, `models/nemotron_batch.py`, `models/nemotron_attention.py`):
  - Reviewed, no padding leak. Fix round 1 done in commit 5971023 on branch `worktree-agent-a6852d1a83c73df3a` (worktree `.claude/worktrees/agent-a6852d1a83c73df3a`).
  - The scoped re-review is NOT done yet. Its package is `.superpowers/sdd/2026-11-27-nemotron-experiment/review-63e7bd0..5971023.diff`, with findings:
    1. the AR profile accepted word groupings;
    2. view-building code duplicated from the B=1 adapters.
  - Dispatch the re-review (`re-review-prompt.md`), then merge that branch.
- Worktree conventions (ledger rulings):
  - Agent worktrees branch from origin/main, so each implementer first runs `git merge --ff-only cv/feat-nemotron-experiment`.
  - Tests in worktrees run with the main venv and the worktree src first: `PYTHONPATH="<worktree>/src" "<repo>/.venv/Scripts/python.exe" -m pytest <paths>`. Never `uv run` inside a worktree.
  - The lead merges each reviewed task with `--no-ff`.
- Facts:
  - The model loads and generates on transformers 4.57.6 (CPU, tiny random weights); real weights are untested.
  - `PAD_ID = 0` (`<unk>`).
  - The real-config llama-4 attention scale is 1 below 16384 positions.

## Next (in order)
1. Task 4: re-review, then merge.
2. Task 5 (bench, run-config and speed integration). Carried items in the ledger:
   - wire the batched engine for both Nemotron keys;
   - lift Task 4's guards (`validate_nemotron` refusing `--engine batched`; `serving.is_batched_model` and `speed_dllm` limited to `fast-dllm-v2*`; AR loop-only);
   - explicit profile flags for PARD and word groupings instead of the `batch_loader` implication;
   - `record_steps=False` timing must record 0.0, like `decode_batch`;
   - unify the AR `spec.name`;
   - make `speed_ar.py` refuse or route the Nemotron AR key;
   - a KV policy and an arch parser for `model_type: nemotron_labs_diffusion`;
   - a `FALLBACK_S_PER_SAMPLE` entry.
3. Task 11b: write `configs/experiments/nemo-a-mgsm.yaml`, `nemo-a-flores.yaml`, `nemo-b-mgsm11.yaml` and `nemo-b-mgsm11-l2r.yaml` following the rules in `specs/nemotron_experiment/worker/prompt.md`, and pass `uv run python scripts/bench.py plan <spec> --check-prompts` for each. Also make the prompt's extractor a HUMAN-FILL. Leave the batch size as HUMAN-FILL until the smoke decides it.
4. Task 10: write `tests/gpu/test_nemotron_gpu.py` and `scripts/nemotron_smoke.py` (with a `--stub` CPU mode), and get them reviewed.
5. Lead checks:
   - re-score one experiment-1 cell with `broken_words@2` into a scratch dir and diff it against the committed summary (es/en must be identical);
   - run `uv run python scripts/token_cost.py --out-dir results/nemotron/token_cost`;
   - run the full `uv run pytest` and `uv run ruff check .` once;
   - run the final whole-branch review (`references/final-review.md`) and fix its findings.
6. Push the branch. On the VM: pull, `uv sync`, download the 3B weights, run `uv run pytest -m gpu tests/gpu/test_nemotron_gpu.py`, then `uv run python scripts/nemotron_smoke.py --out-dir results/nemotron/smoke`.
   - The smoke covers: parity at B=1, artificial padding, padded vs bucketed at the same B against B=1, quality at large B vs B=1 on about 100 MGSM items per language, memory and seconds per sample at B in {16, 32, 64}, padded vs bucketed wall clock, and saturation.
   - Fix what fails and re-run.
   - If Qwen2.5-7B weights are already on the VM, also re-run `tests/gpu/test_parity_ar_gpu.py`: the ARAdapter refactor was only checked on CPU.
7. Commit the smoke results and a `vault/30-experiments/` note. Propose the batching mode and B in the design and preregistration, leaving them for Ciro to approve. Do NOT write `results/nemotron/smoke/HUMAN_APPROVED` yourself.
8. Docs:
   - `ARCHITECTURE.md` (the Nemotron adapter, the batched path, the registry change);
   - `AGENTS.md` commands (new scripts, `WORKER_EXPERIMENT=nemotron`, fetch_dictionaries languages);
   - a model note `vault/10-research/models/nemotron-labs-diffusion-3b.md`.
9. Finish with `session-wrapup`: a log and a handoff for what Ciro must do.

## Waiting on Ciro (do not do these yourself)
- Label `runs/extractor-eval/2026-11-27/sheet.csv` (120 rows; see INSTRUCTIONS.txt; key.csv un-blinds), then run `scripts/extractor_eval.py score`.
- Fill the HUMAN-FILL / TO-CONFIRM fields in `specs/nemotron_experiment/worker/prompt.md` and `preregistration.md` (proposed caps: 6 and 8 L4-hours; extractor; batching).
- Write `results/nemotron/smoke/HUMAN_APPROVED`.
- Approve opening the PR: the registry contract change needs one human review.

## Constraints
- Experiment 1 behaviour must not change: Fast-dLLM v2 paths, es/en word-break counts, dataset hashes, the exp-1 worker defaults.
- Never edit an accepted ADR. Never force-push. Never commit runs/, weights or secrets.
````
