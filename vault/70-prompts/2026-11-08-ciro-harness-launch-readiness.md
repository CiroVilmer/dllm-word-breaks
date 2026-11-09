---
type: prompt
status: open
created: 2026-11-08
updated: 2026-11-08
author: ciro
written_by: claude-code
tags: [prompt, harness, experiment-spec, issue-22, launch-readiness, statistics, output-contract]
stage: both
log: "[[2026-11-07-ciro-harness-gaps]]"
consumed_by: ""
related: ["[[2026-11-07-harness-gaps-final-spec]]", "[[2026-11-07-batched-dllm-decoding]]", "[[2026-11-08-e3b-arms-pard-word-rule]]", "[[ADR-0014-e3b-arms-and-pard]]"]
---

# 2026-11-08 Dejar el harness listo para lanzar el spec final

> Prompt de arranque. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`. El log de la sesión que lo originó (`2026-11-07-ciro-harness-gaps`) todavía no está escrito.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` (in sync with origin/main), anchored at commit `9d95c35`; written 2026-11-08.
Uncommitted at handoff: `note21.md` (not ours), `specs/comparison_experiment/draft-checkpoints/`, `vault/.obsidian/graph.json`. Vault: `vault/` in the repo. Talk to me in Spanish.

## Goal
Build everything still missing to launch `specs/comparison_experiment/worker/prompt-final.md` on the L4, working as autonomously as possible.
Done when:
- a research note and a plan exist and every plan task is merged to `main`;
- `uv run pytest -q` and `uv run ruff check .` pass;
- `uv run python scripts/bench.py plan <spec>` validates every new experiment spec;
- a final review traces every gap below to code, a test, or a decision of mine.

## Start here, before any edit
1. Set this note to `status: consumed` and `consumed_by` = your session log.
2. Check drift: `git fetch`, `git log --oneline 9d95c35..origin/main`, `git status`, `git worktree list`. If `main` moved beyond the single commit that adds this prompt, or a worktree holds uncommitted work on these gaps, stop and tell me.
3. Load with the Skill tool:
   - `research-first` before the plan;
   - `superpowers:dispatching-parallel-agents` for the research;
   - `superpowers:writing-plans` for the plan;
   - `superpowers:subagent-driven-development` to execute, parallel worktrees allowed;
   - `session-wrapup` at the end.
4. Read:
   - `specs/comparison_experiment/worker/prompt-final.md` (the target);
   - `vault/10-research/investigations/2026-11-07-harness-gaps-final-spec.md` (the gap table);
   - `vault/10-research/investigations/2026-11-07-batched-dllm-decoding.md` and `vault/10-research/investigations/2026-11-08-e3b-arms-pard-word-rule.md` (decisions already taken);
   - `vault/40-decisions/ADR-0014-e3b-arms-and-pard.md`;
   - `ARCHITECTURE.md`.
5. Run `uv run pytest -q` and confirm the state below.

## State
Already built: the batched Fast-dLLM v2 decoder (PR #23), and the E3b arms, PARD, the R3 word rule and the `\p{L}+` output word (fast-forwarded into `9d95c35`).

[VERIFIED, by grep or a file read on `9d95c35`] Still missing:
1. No `configs/experiments/*.yaml` for checkpoints 0-3: pilot, k sweep, τ = 0.9, LLaDA control, E3b arms, frontier, PARD, AR anchor. Only the h001 and ar-gate specs exist.
2. Statistics and data (T2):
   - `BOOT_SEED = 12345` at `analysis/contrasts.py:63`; the spec asks for seed 0.
   - `decide()` checks Yes/Reverse before No (`contrasts.py:823`).
   - No per-benchmark strata and no pooled MGSM+FLORES+IFEval contrast.
   - No SDE power-recompute driver.
   - No LLaDA 25 % subsample.
   - FLORES cuts at the newline before stripping (`scoring/flores.py:51-52`).
   - No second-labeller column in the annotation sheet.
3. No `tokenization/fertility.py` (table 35).
4. No table 30-43 or plot 30-34 renderers. No `RESULT.md`/`COST.md`/`PROGRESS.md`/`RUNLOG.md`/`DONE` writers, and no `HUMAN_APPROVED` gate. matplotlib is not a dependency.

[INFERENCE, from the gap note and reviews, verify]:
- `items/0` is not fully reconciled with `spec-final/results-schema.md` (e.g. `out_text`, `retok_tokens`).
- FLOPs and bytes are null for batched cells (no sub-block-cache cost model).
- The L4 runbook is stale.
- `language_fidelity@1` and `grammar@1` still count `\S+` words.
- The viewer has no label for `forced_leftmost`.

Untested: anything on GPU; the load time of the tokenizer piece table.

## Decisions and dead ends
- Decided: global batch 16 or 8, `finished_rows=keep`, natural stop for the smoke ratio; cost per word = (decode + commit) forwards per word, prefill reported apart. Source: the batching note.
- Decided: definitions of the arms, PARD and R3. Source: ADR-0014.
- Rejected: SetCommit for now (my call, 2026-11-08).
- Rejected: forced length in the smoke ratio, because it is not neutral for a threshold dLLM.

## Next steps
1. Research first, in parallel read-only subagents, one per gap area above. For each item: what the spec and decisions ask (cite lines), what exists, how others did it (lm-eval, sacrebleu, scipy, statsmodels, matplotlib docs), and a proposal. Write `vault/10-research/investigations/2026-11-XX-launch-readiness.md`.
2. Collect every decision that is mine and ask me all of them at once, then proceed without stopping. Known ones:
   - matplotlib as a dependency;
   - lm-eval `until` in MGSM;
   - IFEval keys 1122/1129;
   - `n_full` for the SDE;
   - FLORES strip-before-cut;
   - `broken_words@2` letters inside URL/LaTeX;
   - sign-off of the ADR-0014 rulings marked pending;
   - E3b k (waiting on Juan): keep it a parameter.
3. Write the plan. Experiment specs and the T2 fixes come first, because they block checkpoint 0. Every task's tests check the spec's values verbatim.
4. Execute it subagent-driven, with a review per task, parallel waves in separate worktrees, and a final whole-branch review that checks the result against `prompt-final.md` section by section. Fast-forward `main` only after asking me.
5. List what only a human can do on the L4 (`tests/gpu/test_batch_v2_gpu.py`, the `--memory-check` runs, piece-table load time).

## Constraints
- No GPU jobs, no weight downloads, no edits to accepted ADRs.
- Ask me before: new dependencies, pushing or merging to `main`, any decision listed in step 2.
````
