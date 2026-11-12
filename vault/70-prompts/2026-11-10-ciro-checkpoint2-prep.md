---
type: prompt
status: consumed
created: 2026-11-10
updated: 2026-11-12
author: ciro
written_by: claude-code
tags: [prompt, comparison-experiment, checkpoint-1, checkpoint-2, e3b, results-review]
stage: both
log: "[[2026-11-06-ciro-final-worker-spec]]"
consumed_by: "[[2026-11-12-ciro-checkpoint2-prep]]"
related: ["[[2026-11-10-comparison-checkpoints-0-1]]", "[[2026-11-09-vm-prelaunch-checks]]", "[[H-001-co-reveal-broken-words]]"]
---

# 2026-11-10 Relevar los checkpoints 0 y 1 y preparar el checkpoint 2

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

````markdown
Project: dllm-planners. Repo `dllm-planners`, branch `main` (in sync with origin/main), anchored at the commit that adds this prompt; written 2026-11-10.
Uncommitted at handoff: `note21.md` (not ours), `specs/comparison_experiment/draft-checkpoints/`, `vault/.obsidian/graph.json`. Vault: `vault/` in the repo. Talk to me in Spanish.

## Goal
Review the results of checkpoints 0 and 1 of the comparison experiment with me, then prepare checkpoint 2 (E3b grouping arms) so it can be launched on the L4 with the worker.
Done when: I approved checkpoint 1 (`results/comparison-final/checkpoint-1/HUMAN_APPROVED` created on the VM), every checkpoint 2 open decision below is settled and written into `specs/comparison_experiment/worker/prompt-final.md`, and the checkpoint 2 launch is ready (VM repo updated, launch commands given).

## Start here, before any edit
1. Set this note to `status: consumed` and `consumed_by` = your session log.
2. Check drift: `git fetch`, `git log --oneline HEAD..origin/main`, `git status`, `git worktree list`. If main moved or a worktree holds uncommitted work on these files, tell me first.
3. Load with the Skill tool: `research-first` (before any non-trivial change), `session-wrapup` (at the end).
4. Read:
   - `vault/30-experiments/2026-11-10-comparison-checkpoints-0-1.md` (summary of both checkpoints).
   - `results/comparison-final/checkpoint-1/RESULT.md`, `COST.md`, `plots/README.md` and the plots; `results/comparison-final/checkpoint-0/RESULT.md`.
   - `specs/comparison_experiment/worker/prompt-final.md` (the plan; checkpoint 2 section, "Plots and tables").
   - `vault/40-decisions/ADR-0014-e3b-arms-and-pard.md` (arm definitions, word rule R3).
   - The session log `vault/60-logs/2026-11-06-ciro-final-worker-spec.md` (decisions of 2026-11-06 to 11-10).
   - `vault/55-runbooks/runbook-gcp-l4.md` (VM operation).
5. Run `uv run pytest -q` and `uv run ruff check .` (3080 passed, 0 failed on 2026-11-10 at c42e19c).

## State
- [VERIFIED 2026-11-10] Checkpoint 1 finished with DONE. Table 37: +7.75 word breaks per 100 words (k1→k4, es − en, pooled), 95% CI [+6.50, +9.04], label Yes, unvalidated (no human labels). The worker's number matches an independent CPU rescoring.
- [VERIFIED] Plots 30, 31, 34, the table 37 forest plot and tables 41/42 are in `results/comparison-final/checkpoint-1/plots|tables/` (rendered after the run).
- [VERIFIED] Annotation sheets drawn with detector det2 are in `results/comparison-final/checkpoint-0/annotation-det2/` (keys gitignored, on the laptop and the VM). Nobody has labelled yet. The old `../annotation/` sheets are det1: do not use them.
- [VERIFIED] The worker changed analysis code during checkpoint 1 (`b5d9364`, `d5a0576`: specs, LLaDA subsample tool, score intervals, items fix); merged to main.
- [VERIFIED] VM `dllm-research-l4` (us-central1-a, STANDARD, stopped). Its repo is on branch `cv/exp-comparison-cp1` at `d5a0576` plus untracked results; the auto-stop watcher (`~/autostop.sh`) is NOT running. Max run duration is 40 h and resets on each start. Start often fails with L4 stockout: retry in a loop.
- [VERIFIED] A draft PDF report (built before LLaDA finished) is on branch `cv/exp-cp1-draft-analysis`, `reports/2026-11-10-cp0-cp1-draft/`.
- Untested: whether word-level grouping changes word breaks (that is checkpoint 2); the metric's precision (needs human labels).

## Decisions and dead ends
- Decided: primary metric of table 37 = word breaks (non_word + splice, det2), duplicates as repetition; IFEval response-language items excluded; batch 16; API key with spend cap (USD 80 per checkpoint); push denied to the worker; VM in standard mode.
- Rejected: batch-1 replica (the pilot showed the word-break contrast barely moves with batch); SetCommit for now (overlaps no-adjacent-pair at k = 4).
- Open: the k of E3b (4 or 2). Asked to Juan in issue #22, no answer yet. At k = 4 with sub-block 8 there is one real choice per sub-block (step 1 picks 4 of 8); k = 2 gives more room but doubles cost and table 37 decides at k = 4.

## Next steps
1. Walk me through checkpoint 1 (table 37, quality cost of k, τ = 0.9, LLaDA control, plot 34 mechanism, k = 8 repetition) and ask for my approval; create `HUMAN_APPROVED` on the VM only after I say so.
2. Settle with me, for checkpoint 2: the k of E3b (check issue #22 first: `gh issue view 22 --comments`); whether the arms' broken-word outcome uses the word-break metric; budget and VM duration (checkpoint 1 measured costs are in its COST.md).
3. Check that every checkpoint 2 command in prompt-final.md exists and is allowed by `specs/comparison_experiment/worker/settings.json` / `job.sh`, and that the worker will write the specs (none exist for checkpoint 2).
4. Update the VM repo to main (no git credentials on the VM: `git bundle` + `gcloud compute scp`, as in the runbook), restart the auto-stop watcher, and give me the launch commands.
5. Optional: update the draft report with final checkpoint 1 data (LLaDA included).

## Constraints
- Follow AGENTS.md. GPU only on the VM through the worker launcher, which I start. Never run model weights on the laptop (it has CUDA).
- Ask me before: creating HUMAN_APPROVED, editing prompt-final.md, pushing or merging to main, starting the VM.
````
