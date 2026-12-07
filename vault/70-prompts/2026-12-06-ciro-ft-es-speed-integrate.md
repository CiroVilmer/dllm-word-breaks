---
type: prompt
status: consumed
created: 2026-12-06
updated: 2026-12-07
author: ciro
written_by: claude-code
tags: [prompt, ft-es, lora, speed, codex, pr, stage-2]
stage: 2
log: "[[2026-12-06-ciro-ft-es-speed-options]]"
consumed_by: "[[2026-12-06-ciro-ft-es-speed-options]]"
related: ["[[2026-12-05-ft-es-speed-plan]]", "[[open-questions]]"]
---

# 2026-12-06 ft-es: integrar el trabajo de velocidad (Codex, PR, decisiones)

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

Project: dllm-planners. Talk to me (Ciro) in Spanish — every message, including short status updates.

### Goal

Get branch `cv/perf-ft-es-speed` ready to integrate. Before opening any PR, run the cross-model review (`codex-review` skill) on its code and fix what holds up. Then open the PR, because the branch edits AGENTS.md, which goes in only via PR. Record my decisions on how the speed results are used. Done when Codex's findings are resolved, the PR is open (I review it), and the plan note records the decisions.

### Current state

- Plan, measurements and report are done and committed on `cv/perf-ft-es-speed` (not pushed, not merged):
  - plan and results: `vault/10-research/investigations/2026-12-05-ft-es-speed-plan.md` ("Fase 1: resultados", "Fase 2: resultados");
  - report: `reports/experiment_3_ft_es/speed_options/ft-es-velocidad.pdf` (18 pages, Spanish; `check_numbers.py` passes);
  - result tables: `results/ft-es/speed/`.
- Headline [measured, not reviewed by a human]: M2's time relative to M0 under the same policy.

| | B = 32 `keep` | B = 32 compaction | B = 1 |
|---|---|---|---|
| merged weights | 0.86 | 0.85 | 0.79 |
| PEFT fp32 (today) | 1.24 | 1.11 | 1.48 |

  - Accuracy, tokens per forward and NFE are unchanged within the noise of n = 200.
- Code on the branch (CPU-tested; same-model subagent reviews only; never Codex-reviewed):
  - `models/nemotron_lora.py`: `set_lora_impl`;
  - `models/nemotron_batch.py`: `decode_rows`, `on_denoise`;
  - `scripts/ft_diagnostics.py` timing `--config`;
  - `scripts/fwd_bench.py` with `analysis/fwd_bench.py`;
  - `scripts/speed_report.py` with `analysis/speed_report.py`;
  - plus tests, AGENTS.md and README lines.
- Full suite at the last code change: 4169 passed, 1 failed (`tests/integration/test_api_sessions.py` symlink test, a Windows privilege issue unrelated to the branch).
- VM `fs-l4` is stopped; its run cap is back to 12,600 s. A copy of the branch is in `/home/franco/dllm-speed` on the VM.

### Branch and files

- Branch: `cv/perf-ft-es-speed`. `git pull` main first, then rebase or merge main into the branch if main moved. Re-run the full suite once afterwards, from Git Bash.
- Leave alone: `note21.md`, `specs/comparison_experiment/draft-checkpoints/`, `vault/.obsidian/graph.json`.

### Next steps

1. Ask me which decisions I've made:
   - do reported method times use merged weights and compaction, besides the preregistered protocol;
   - are they adopted for checkpoint 3 (that changes the timing protocol versus checkpoints 1 and 2);
   - does the report need changes.

   Record them in the plan note ("Decisiones de Ciro").
2. Run the `codex-review` skill on the branch (base `main`). Triage the findings and fix the real ones with tests.
3. Ask me before pushing. Then push and open the PR, with the research note linked and the "not reviewed by a human" list in the description.
4. Do not merge: I review the PR.

### Constraints

- Follow `AGENTS.md`: label every claim as measured, sourced or hypothesis; no AI co-author trailers.
- Ask before any VM/GPU job, any download over 2 GB, pushing, or changing the preregistered comparison.
- Never run the GPU scripts (`ft_diagnostics.py timing`, `fwd_bench.py`) on the laptop to "validate": the laptop has a GPU and they will start downloading the 3B weights. Validate with `CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1`, or with the CPU tests.

### Read first

- Vault notes: `[[2026-12-05-ft-es-speed-plan]]`, `[[open-questions]]`.
- Origin session log: `[[2026-12-06-ciro-ft-es-speed-options]]`.

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
