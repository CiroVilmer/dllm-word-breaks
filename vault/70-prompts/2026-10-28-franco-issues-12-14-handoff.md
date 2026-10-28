---
type: prompt
status: open
created: 2026-10-28
updated: 2026-10-28
author: franco
written_by: claude-code
tags: [prompt, issues, gcp]
stage: both
log: "[[2026-10-28-franco-gcp-credits-setup]]"
consumed_by: ""
related: ["[[runbook-gcp-l4]]", "[[2026-10-17-compute-accounting]]", "[[stage-2-efficient-planners]]", "[[open-questions]]"]
---

# 2026-10-28 Issues #12-#14 de Juan y VM L4 pendiente

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Work on GitHub issues #12, #13 and #14 opened by Juan (`juanwisz`) on 2026-10-27, and, when there is something to run, create Franco's L4 VM on GCP.

### Current state

- GCP Part A of `vault/55-runbooks/runbook-gcp-l4.md` is done for Franco: project `dllms-planners-franco` (note the extra "s"), education billing account, Compute Engine API enabled, `GPUS_ALL_REGIONS` = 1 approved, L4 regional quotas at 1. gcloud is installed in WSL and logged in. No VM or disk exists, so nothing is billing. The 50 USD budget alert was not verified from the CLI.
- Issues #12-#14 are read but not started. All three say "Written by Claude Opus 5.5, not yet human verified": treat their paper citations as unverified.
  - #12: decide how Stage 2 reports speed (wall-clock vs NFE, batch sizes, hardware, AR baseline in scope or not). Update `vault/10-research/investigations/2026-10-17-compute-accounting.md` rather than writing a new note. Note: AR baselines (`speed_ar.py`) are already on `main`.
  - #13: reading-only survey of datasets used by planner papers posted since 2025-10-27, per model family and size; one CSV row per (paper, checkpoint, dataset). Write the inclusion criteria in an investigation note before searching. Start with CaRE (arXiv 2607.24763), which is NOT in `literature/papers.txt` yet. Splits well by paper across the four team members.
  - #14: one-shot experiment spec via an orchestrator launching a subagent with `claude -p --agents spec/agent.json --agent spec-writer --model claude-opus-5-5 --effort xhigh`. Deliverables listed in Juan's comments (prompt + agent config, subagent trace, spec, preregistration, empty plot/table shells, comparability constraints, optional Codex run script `spec/run-codex.sh`; `codex` is not installed on Franco's machine). A failed model run is a valid result: rule out harness/context/tools/fairness, then stop. Depends on #12 and #13.
- `results/h001-smoke/annotation_human_check.csv` has 0 of 50 labels filled; #14's spec must list human steps.

### Branch and files

- Branch: create a new one per task, e.g. `fs/docs-issue-13-dataset-survey` (run `git pull` first; `origin` is HTTPS without credentials on this machine, so pull over SSH: `git pull git@github.com:CiroVilmer/dllm-planners.git main`, or fix the remote with the human's approval).
- Read issues with `gh issue view <n>` and `gh issue view <n> --comments` (`gh` is in `~/.local/bin`, authenticated).

### Done so far

- See the origin log.

### Next steps

1. Ask Franco which issue to start with and whether to split #13 with the team (comment on the issue).
2. #13: investigation note with inclusion criteria, add CaRE to `literature/`, extract rows from paper tables with the `paper-researcher` subagent.
3. #12: verify the sourced claims against the papers in `literature/`, then propose the Stage 2 speed protocol to the team.
4. #14 after #12 and #13.
5. When a GPU run is needed: runbook Parts B and C. Confirm with Franco before creating the VM (it bills from creation; disk bills while stopped).

### Constraints

- Follow `AGENTS.md`. No AI co-author trailers. Do not edit accepted ADRs or other people's conclusions.
- Ask before GPU jobs, model downloads > 2 GB, new dependencies. #12 and #13 need no GPU.
- `sudo` and interactive logins do not work through Claude Code's `!`; the human runs them in their own terminal.

### Read first

- Vault notes: `[[runbook-gcp-l4]]`, `[[2026-10-17-compute-accounting]]`, `[[stage-2-efficient-planners]]`, `[[open-questions]]`
- Origin session log: `[[2026-10-28-franco-gcp-credits-setup]]`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
