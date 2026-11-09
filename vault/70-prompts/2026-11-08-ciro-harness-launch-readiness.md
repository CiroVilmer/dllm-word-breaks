---
type: prompt
status: consumed
created: 2026-11-08
updated: 2026-11-08
author: ciro
written_by: claude-code
tags: [prompt, harness, experiment-spec, issue-22, launch-readiness, statistics, output-contract, launcher]
stage: both
log: "[[2026-11-07-ciro-harness-gaps]]"
consumed_by: "[[2026-11-08-ciro-launch-readiness]]"
related: ["[[2026-11-07-harness-gaps-final-spec]]", "[[2026-11-07-batched-dllm-decoding]]", "[[2026-11-08-e3b-arms-pard-word-rule]]", "[[ADR-0014-e3b-arms-and-pard]]", "[[2026-11-06-ciro-final-worker-spec]]"]
---

# 2026-11-08 Dejar el harness listo para lanzar el spec final

> Prompt de arranque. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`. El log de la sesión que lo originó (`2026-11-07-ciro-harness-gaps`) todavía no está escrito.
> Revisado el 2026-11-08 en la sesión `2026-11-06-ciro-final-worker-spec`. Tres subagentes de solo lectura verificaron el estado en `742526d`. Se agregaron el launcher, las ediciones a `prompt-final.md`, los bloqueos del smoke y la separación entre lo que bloquea el checkpoint 0 y lo que bloquea checkpoints posteriores. Ninguna de sus conclusiones tuvo revisión humana.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` (in sync with origin/main), anchored at commit `742526d`; written 2026-11-08.
Uncommitted at handoff: `note21.md` (not ours), `specs/comparison_experiment/draft-checkpoints/`, `vault/.obsidian/graph.json`. Vault: `vault/` in the repo. Talk to me in Spanish.

## Goal
Make checkpoint 0 of `specs/comparison_experiment/worker/prompt-final.md` launchable on the L4, then close the checkpoint 1 blockers. Work as autonomously as possible.

Done when:
- a research note and a plan exist, and every tier-A task (below) is merged to `main`;
- `uv run pytest -q` and `uv run ruff check .` pass;
- `uv run python scripts/bench.py plan <spec>` validates every checkpoint-0 spec;
- `prompt-final.md` matches the code, with my approval;
- a final review traces every gap below to code, a test, or a decision of mine;
- the short VM checks (below) pass on the L4, or each failure is classified and fixed.

## Start here, before any edit
1. Set this note to `status: consumed` and `consumed_by` = your session log.
2. Check drift: `git fetch`, `git log --oneline 742526d..origin/main`, `git status`, `git worktree list`. If `main` moved beyond commits that only touch `vault/`, or a worktree holds uncommitted work on these gaps, stop and tell me.
3. Load with the Skill tool:
   - `research-first`;
   - `superpowers:writing-plans`;
   - `superpowers:subagent-driven-development` (parallel worktrees allowed);
   - `session-wrapup`.
4. Read:
   - `specs/comparison_experiment/worker/prompt-final.md` (the target);
   - `vault/10-research/investigations/2026-11-07-harness-gaps-final-spec.md`;
   - `vault/10-research/investigations/2026-11-07-batched-dllm-decoding.md`;
   - `vault/10-research/investigations/2026-11-08-e3b-arms-pard-word-rule.md`;
   - `vault/40-decisions/ADR-0014-e3b-arms-and-pard.md`;
   - `ARCHITECTURE.md`;
   - `.claude/settings.json`;
   - `specs/comparison_experiment/run.sh`.
5. Run `uv run pytest -q`. On 2026-11-08 it gave 2772 passed, 16 skipped, 88 deselected, 3 xfailed.

## State (checked on `742526d` by three read-only subagents; no human review)
Built:
- the batched Fast-dLLM v2 decoder (PR #23);
- the arms, PARD (`threshold-prefix`) and the R3 word rule;
- `speed_dllm.py` / `speed_ar.py --memory-check`;
- `batch_agreement.py` and `word_rule_agreement.py`;
- the scorers (MGSM, FLORES+ chrF++, IFEval / IFEval_es);
- `broken_words@2` (Hunspell via spylls, τ 1.5 / 2.0);
- `analysis/validation.py` (Wilson interval, kappa);
- checks (a), (b) and (c) on CPU stubs.

**Tier A — blocks checkpoint 0**
1. Worker launcher: there is none.
   - `.claude/settings.json` allows no `uv run python *`, `git commit` or `nvidia-smi`, so under `claude -p` every bench, speed and `check_env` command is denied.
   - Build `specs/comparison_experiment/worker/run.sh` plus its agent config: pinned model; explicit Bash allowlist; push denied; long jobs detached (tmux/nohup); a RUNLOG/PROGRESS wrapper (start, end, exit code, 15-min heartbeat).
2. Checkpoint-0 experiment specs. None exist; only h001 and ar-gate.
   - Pilot: k = 1, k = 4 and τ = 0.9 at B = 16, on MGSM, FLORES+ and IFEval.
   - Memory-check spec over the full IFEval.
3. Smoke gaps:
   - no per-language selection; batches mix es and en;
   - `speed_ar` always climbs the 1, 2, 4… ladder, so it cannot run only B = 8 and 16;
   - no ratio or literature-range writer;
   - forwards per word: the spec says per-row active forwards, the code says decode + commit (my 2026-11-07 ruling).
4. Check (d) as specified fails: 50 vs 48 items are refused, with no intersect option. "First differing step" exists only for batched run dirs.
5. Statistics:
   - `BOOT_SEED = 12345` (`analysis/contrasts.py:63`); the spec says 0;
   - no strata;
   - no pooled MGSM+FLORES+IFEval contrast driver;
   - `smallest_detectable_effect` (`:932`) has no caller and scales with a single √ (needs per-stratum scaling);
   - `broken_words@2` ignores the FLORES newline cut (`analysis/items.py:41-42`).
6. Table 35: there is no `tokenization/fertility.py`. Reuse candidate: `origin/fs/exp-fertility`, adapted to FLORES+, `\p{L}+` and qwen2.5.
7. Annotation sheet: no second-labeller column, no 50 + 50 subset, no merge across the three benchmark specs, no shortfall line.
8. `prompt-final.md` edits (ask me):
   - forwards-per-word definition;
   - keep/drop and the drop sensitivity row;
   - check (a) also needs the planner-vs-vectorized GPU test;
   - check (d) item sets;
   - fill every `<path>`;
   - line 23 still names `is_predicted_word_start` (old rule), not R3;
   - batched oracle `tests/support/official_v2_batch.py`;
   - name the pre-built specs;
   - add the R3 noise check (`word_rule_agreement.py`) to checkpoint 0 step 5.
9. VM:
   - the runbook is stale (2026-10-28);
   - FLORES+ must be built there (gated, HF_TOKEN);
   - Hunspell dictionaries are not fetched;
   - document the VM command with `--max-run-duration`;
   - claude CLI auth on the VM.

**Tier B — blocks checkpoint 1 or later**
- matplotlib (not a dependency) and the renderers for plots 30–34 and tables 36–42.
- `decide()` checks Yes/Reverse before No (`contrasts.py:822-823`).
- The LLaDA 25 % seed-0 subsample.
- The table 36 driver.
- `bench plan` costs ignore batch size, and never-run settings fall back to batch-1 constants.
- `--max-hours` counts process time, not VM time.
- Per-item τ = 2.0 rows.
- Arms and PARD text in `prompt-final.md` per ADR-0014 (before checkpoint 2/3).
- FLOPs null for batched cells.
- `items/0` vs `results-schema.md`.

Untested on GPU:
- `tests/gpu/test_batch_v2_gpu.py` has never run;
- the v2-7B and LLaDA parity passes (2026-10-24) predate the 2026-11-08 changes to `loop.py`, `fast_dllm_v2.py` and `count.py`;
- Qwen-7B has no loop-parity case;
- nothing measured at B = 16.

## Decisions and dead ends
- Decided (batching note):
  - global batch 16 or 8;
  - `finished_rows=keep`;
  - natural stop for the smoke ratio, logged as a deviation from Peng §4.2.2.
- Decided: arms, PARD and R3 per ADR-0014.
- Rejected:
  - SetCommit (my call, 2026-11-08);
  - forced length in the smoke ratio, because it is not neutral for a threshold dLLM.
- Juan has not answered #22. The E3b k stays a parameter.

## Speed: parallelize everything that is independent
Time is short. Run independent work at the same time, not in sequence:
- one read-only research subagent per tier-A area, all dispatched in one message;
- implementation in parallel worktrees, one per independent area:
  - (a) launcher + RUNLOG wrapper + runbook;
  - (b) experiment specs;
  - (c) smoke gaps + check (d);
  - (d) statistics;
  - (e) fertility (table 35);
  - (f) annotation sheet;
  - serialize only tasks that touch the same files;
- the VM checks (below) run in the background as soon as their code is on `main`, while CPU work continues.

Do not research tier B until tier A is merged.

## VM checks: short GPU tests before checkpoint 0
Goal: confirm on the real L4 that what we built works before launching checkpoint 0. These are not experiments, so keep each test minutes long.

- VM: `dllm-research-l4`, zone `us-central1-a`, g2-standard-8, 1 L4, SPOT, currently stopped. It has no max run duration set.
- Access: local `gcloud` (account `cvilmer@udesa.edu.ar`, project `dllm-planners`, auth renewed 2026-11-08).
  - Run commands with `gcloud compute ssh cvilmer@dllm-research-l4 --zone us-central1-a --command "..."`; the `cvilmer@` prefix is required on Windows.
  - Copy results with `gcloud compute scp`.
  - Run anything longer than a minute inside `tmux` on the VM, writing to disk as it goes.

Steps:
1. Ask me once for the whole block. Then:
   - `gcloud compute instances start`;
   - `git pull`, `uv sync`;
   - fetch the Hunspell dictionaries;
   - build FLORES+ (needs `.env`/HF token on the VM).
2. Tests, in this order, each one short (few items, small caps):
   1. `nvidia-smi`;
   2. `check_env.py --forward` for the three models (`fast-dllm-v2-7b`, `llada-8b-instruct`, `qwen2.5-7b-instruct-ar`);
   3. `uv run pytest -m gpu tests/gpu/test_batch_v2_gpu.py` (check a and planner-vs-vectorized; never run before);
   4. the v2-7B and LLaDA parity tests (stale since the 2026-11-08 changes);
   5. `speed_dllm.py --memory-check` and `speed_ar.py --memory-check` at B = 16;
   6. a tiny smoke on about 16 MGSM items: τ = 0.9, B = 1 and B = 16, then `batch_agreement.py`;
   7. a 4-item `bench.py run` of one pilot cell per benchmark through the batched engine, then `score` with `broken_words@2`.
3. Record each result: command, exit code, wall time, peak memory, pass/fail. Write it to `vault/30-experiments/2026-11-XX-vm-prelaunch-checks.md`, labelled `[medido]`.
4. Stop the VM when done, or after 3 h at most: `gcloud compute instances stop dllm-research-l4 --zone us-central1-a`.
5. Classify every failure as harness or spec, fix it on CPU, and re-test only what failed.

## Next steps
1. Research tier A in parallel read-only subagents. Write `vault/10-research/investigations/2026-11-XX-launch-readiness.md`.
2. Ask me all my decisions at once, then proceed without stopping. Known ones:
   - forwards per word: spec or ruling;
   - check (d) on the 48-item intersection;
   - whether the worker or a human runs the GPU tests and memory checks;
   - `n_full` and `n_tests` for the SDE;
   - FLORES strip-before-cut;
   - matplotlib;
   - lm-eval `until` in MGSM;
   - IFEval keys 1122/1129;
   - `broken_words@2` letters inside URL/LaTeX;
   - the pending ADR-0014 rulings;
   - the launcher allowlist.
3. Write the plan: tier A first, then tier B. Every test checks the spec's values verbatim.
4. Execute subagent-driven, with a review per task and a final review against `prompt-final.md` section by section. Fast-forward `main` only after asking me.
5. List the human L4 steps.

## Constraints
- GPU work only on the VM, and only the short checks above, after my one approval of the block. No experiment runs. Weights download on the VM only, within that approval. No edits to accepted ADRs.
- Ask me before:
  - new dependencies;
  - pushing or merging to `main`;
  - editing `prompt-final.md`;
  - any decision in step 2.
````
