---
type: prompt
status: consumed
created: 2026-12-05
updated: 2026-12-06
author: ciro
written_by: claude-code
tags: [prompt, ft-es, lora, peft, speed, timing, codex, stage-2]
stage: 2
log: "[[2026-12-05-ciro-ft-es-data-training-eval]]"
consumed_by: "[[2026-12-06-ciro-ft-es-speed-options]]"
related: ["[[2026-12-05-ft-es-lora-forward-cost]]", "[[2026-12-05-ft-es-eval]]", "[[2026-12-04-ft-es-training]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# 2026-12-05 ft-es: qué opciones valen la pena para que el modelo con adapter sea más rápido

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

Project: dllm-planners. Repo `dllm-planners`, branch `main` (in sync with `origin/main`), anchored at commit `0132a30`; written 2026-12-05. Expect 1 later commit: `docs(vault)` session wrap-up (the log, this prompt, `vault/30-experiments/2026-12-05-ft-es-eval.md`, the consumed previous prompt, open questions, map, runbook). Uncommitted at handoff: `note21.md`, `specs/comparison_experiment/draft-checkpoints/`, `vault/.obsidian/graph.json` (not this work; leave them). Vault: `vault/` in the repo. Old agent worktrees under `.claude/worktrees/` hold other work, not this. Talk to me in Spanish.

### Goal

Decide, with evidence and a Codex discussion, which ways to make the fine-tuned model (M2's LoRA) faster in wall clock are worth testing, and write a ranked, costed measurement plan. Done when: `vault/10-research/investigations/<date>-ft-es-speed-plan.md` exists with the ranked options (expected effect, risk, cost, how to measure), a minimal L4 measurement plan (variants × batch sizes, L4-hours, USD), Codex's critique and how you resolved it, and I have approved or edited the plan. No GPU before that.

### Start here, before any edit

1. Set this note's `status: consumed` and bump `updated`; fill `consumed_by` with your session log at wrap-up.
2. Check drift: `git fetch`, `git log --oneline 0132a30..HEAD`, `git log --oneline 0132a30..origin/main`, `git status`, `git worktree list`. If anything moved beyond the wrap-up commit announced above, stop and tell me.
3. Load with the Skill tool: `research-first` (procedure and the investigation note); `delegating-web-research` (external sources: PEFT merging, fused LoRA kernels, torch.compile with LoRA, bf16 merge precision); `codex-review` (Codex's critique of the plan: commit the note on a branch, review it with `--note` asking to challenge the ranking); `session-wrapup` at the end.
4. Read: `vault/10-research/investigations/2026-12-05-ft-es-lora-forward-cost.md` (diagnosis and six options); `reports/experiment_3_ft_es/checkpoint_1/` section 7 of the PDF and `data/lora_cost*.csv`, `data/time_decomposition.csv`; `results/ft-es/checkpoint-1/RESULT.md` (Timing, D2) and `tables/timing/timing.csv`; `vault/30-experiments/2026-12-05-ft-es-eval.md`; `src/dllm_planners/models/nemotron_lora.py`, `models/nemotron.py` (`diffusion_mode`) and `scripts/ft_diagnostics.py` (`timing`).
5. Run `uv run --no-project --with reportlab --with pillow --with pypdf python reports/experiment_3_ft_es/checkpoint_1/check_numbers.py` and confirm it passes.

### State

- [VERIFIED] Checkpoint 1 (MGSM-es): tokens per forward M0 2.269 / M1 2.738 / M2 3.078, accuracy 83.5 / 84.0 / 84.0 %, seconds per sample 2.22 / 2.67 / 2.73 (one timing run, B = 32 only) — `results/ft-es/checkpoint-1/`.
- [VERIFIED] The adapter is 364 float32 tensors, 49.4 M params, r 32 on q, k, v, o, gate, up, down of 26 layers — safetensors header of `artifacts/ft-es/m2/ckpt-p100/` (gitignored, on the laptop and the VM).
- [VERIFIED] PEFT 0.22.0 loads adapters in fp32 by default (`peft_model.py` L489) and runs the unmerged path in `tuners/lora/layer.py` L1177-1218.
- [VERIFIED] VM `fs-l4` is stopped; kernel 7.0.0-1017-gcp pinned and held, booted with driver 580.178.04 on 2026-12-05.
- [INFERENCE] Memory traffic of PEFT's intermediate tensors (~31 GB per forward at B = 32) explains most of the ~37 % per-forward cost; padding dilutes the NFE savings (batch forwards −9 % vs −22 % per row). About 12 USD of credit is left (Ciro's 17 minus the checkpoints).
- Untested: every option; timing at B = 1 or small B; a profiler breakdown.

### Decisions and dead ends

- Decided: M1 stays as the control; the adapters are fixed (no retraining without me) — see the log.
- Decided: kernel 1017 and driver 580.178.04 for every L4 run, so numbers stay comparable with training and the evaluation.
- Rejected: moving to driver 580.196.07 — it would change the driver between training and the new measurements.

### Next steps

1. Quantify each option from existing data first: decode vs commit forwards per batch from `runs/ft-es-c1-*` traces, the padding share, D1 commit lengths.
2. Optional, on the laptop GPU: a layer-level microbenchmark of the variants (fp32 vs bf16 adapter, fused addmm, merged weights) at the real tensor sizes. It only guides the plan; L4 numbers decide.
3. Write the plan note and get Codex's critique.
4. Present it to me with the GPU cost.

### Constraints

- Ask me before any VM or GPU job, any retraining, or any change to the preregistered comparison's protocol.
- On any blocker with the VM running, stop the VM first, then ask.
- The VM worktree `~/dllm-ft-es` (branch `cv/ftes-eval`, `b297fe8`) holds the worker's uncommitted outputs; never touch Franco's checkout `~/dllm-planners`.
