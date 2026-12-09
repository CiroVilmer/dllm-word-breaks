---
type: prompt
status: consumed
created: 2026-12-06
updated: 2026-12-06
author: ciro
written_by: claude-code
tags: [prompt, ft-es, lora, speed, timing, l4, stage-2]
stage: 2
log: "[[2026-12-06-ciro-ft-es-speed-options]]"
consumed_by: "[[2026-12-06-ciro-ft-es-speed-options]]"
related: ["[[2026-12-05-ft-es-speed-plan]]", "[[2026-12-05-ft-es-lora-forward-cost]]", "[[runbook-gcp-l4]]", "[[open-questions]]"]
---

# 2026-12-06 ft-es: fase 1 del plan de velocidad (microbenchmark en la L4)

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

Project: dllm-planners. Talk to me (Ciro) in Spanish. Vault: `vault/` in the repo.

### Goal

Run phase 1 of the approved ft-es speed plan on the L4 — the forward microbenchmark `scripts/fwd_bench.py` — and present its tables so I can pick which LoRA variant(s) go to phase 2. Done when the outputs are copied back, the plan note has a "Fase 1: resultados" section with the numbers labelled `[medido]`, the VM is stopped, and I have chosen. No phase 2 run in this session unless I say so.

### Current state

- Plan approved by me on 2026-12-05: `vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md` (options, three phases, cost ~3.4 L4-h in two VM sessions, ~2.5-3.7 USD [hypothesis]). Acceptance limits are chosen by me AFTER seeing the data: do not set or apply thresholds.
- Phase 0 code is done and committed on branch `cv/perf-ft-es-speed` (NOT pushed, NOT merged — I said not to merge yet):
  - `set_lora_impl` / `lora_impl` / `LORA_IMPLS` in `src/dllm_planners/models/nemotron_lora.py`: `peft-fp32` (default, today), `peft-bf16`, `fused-bf16`, `merged-bf16`.
  - `decode_rows="all"|"active"` (active-row compaction) and an `on_denoise` observer in `src/dllm_planners/models/nemotron_batch.py`.
  - `scripts/ft_diagnostics.py timing --config ...` for phase 2.
  - `scripts/fwd_bench.py` (logic in `src/dllm_planners/analysis/fwd_bench.py`) for phase 1.
- Verified only on CPU with the tiny real-code model. Full suite: 4169 passed, 1 failed (a Windows symlink-privilege test in `tests/integration/test_api_sessions.py`, unrelated). Nothing has run on a GPU. No human reviewed the code; same-model subagent reviews only, and no Codex review of the code yet.
- VM `fs-l4`: stopped. Kernel 7.0.0-1017-gcp pinned and held, driver 580.178.04: keep both for every L4 run. On the VM, `~/dllm-ft-es` (branch `cv/ftes-eval`, `b297fe8`) holds the worker's uncommitted outputs, the adapters (`artifacts/ft-es/`) and the checkpoint 1 runs (`runs/ft-es-c1-*`): do not modify it. Never touch Franco's checkout `~/dllm-planners`.

### Branch and files

- Branch: `cv/perf-ft-es-speed`. Run `git pull` on main first and check the branch is still where the log says (`git log --oneline main..cv/perf-ft-es-speed`).
- Phase 1 command (from the plan; check `--help` first):
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python scripts/fwd_bench.py --spec configs/experiments/ft-es-c1-mgsm-es.yaml --model nemotron-labs-diffusion-3b-ft-m2 --base-model nemotron-labs-diffusion-3b --batch-sizes 1,2,4,8,16,32 --ctx 150,450 --warmup 10 --repeats 50 --fidelity-every 4 --fidelity-max 40 --profile --reference-run <the checkpoint 1 M2 run dir> --out results/ft-es/speed/fwd-bench`
- Outputs: `timing.csv`, `decisions.csv`, `decisions_summary.csv`, `compaction.csv`, `compaction_summary.csv`, `profile_*.txt`, `manifest.json`.

### Next steps

1. Optional before GPU (ask me): `codex-review` of the branch code, since the plan's code has had no cross-model review.
2. Ask me for OK before any VM or GPU job, and before pushing the branch.
3. With my OK: push the branch; start `fs-l4` (runbook: `vault/55-runbooks/runbook-gcp-l4.md`); confirm kernel 1017 and driver 580.178.04; make a NEW worktree of the repo for this branch (e.g. `~/dllm-speed`, `git worktree add` from `~/dllm-ft-es`'s repo), `uv sync`, and give it read access to `artifacts/ft-es/` and the checkpoint 1 runs, e.g. by symlinks to `~/dllm-ft-es/...` [hypothesis: check how the registry resolves the adapter path and that the fingerprint check passes]. Check the dataset `datasets/mgsm-cot-0shot-v1-main.jsonl` is present.
4. Smoke first: `fwd_bench.py --device cuda` with `--batch-sizes 1,32 --ctx 450 --repeats 5 --fidelity-max 4` to confirm it runs and fits in memory (expected peak ~16-17 GiB with `merged-bf16` [hypothesis]); then the full phase 1 command (~35-50 min [hypothesis]).
5. Copy the outputs back, stop the VM. On any blocker with the VM running: stop the VM first, then ask me.
6. Read the outputs. Report time per forward per impl and B (median and IQR, both rounds side by side), compaction vs slice per B, PARD-decision agreement per impl (with the near-τ and margin columns), `row-alone-same-cache` (NOT the B = 1 decode drift), the `--reference-run` match, memory peaks and the profiler's top kernels. Add "Fase 1: resultados" to the plan note with `[medido]` labels and n. No thresholds. Ask me which variant(s) go to phase 2.
7. Before phase 2 (a later session): write the phase 3 reader (timing JSONL → accuracy with the existing `final_answer` extractor, tokens per forward, NFE, output identity per config and pass).

### Constraints

- Follow `AGENTS.md`: label every claim measured / sourced / hypothesis, flag what no human has reviewed, no AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- Ask before any VM/GPU job, pushing, merging, retraining or changing the preregistered comparison's protocol. The preregistered comparison stays `peft-fp32`, `keep`, B = 32.
- Do not merge `cv/perf-ft-es-speed`; it edits AGENTS.md, which goes in via PR only.
- Leave the uncommitted `note21.md`, `specs/comparison_experiment/draft-checkpoints/` and `vault/.obsidian/graph.json` alone.

### Read first

- Vault notes: `[[2026-12-05-ft-es-speed-plan]]` (plan, "Fase 1", Codex critique), `[[2026-12-05-ft-es-lora-forward-cost]]`, `[[runbook-gcp-l4]]`.
- Origin session log: `[[2026-12-06-ciro-ft-es-speed-options]]`.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
