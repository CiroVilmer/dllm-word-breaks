---
type: prompt
status: consumed
created: 2026-11-02
updated: 2026-11-02
author: ciro
written_by: claude-code
tags: [prompt, experiment-spec, issue-14, spec-final, preregistration]
stage: both
log: "[[2026-11-02-ciro-comparison-spec-one-shot]]"
consumed_by: "[[2026-11-02-ciro-comparison-spec-one-shot]]"
related: ["[[2026-11-02-ciro-comparison-spec-plan]]", "[[2026-11-02-comparison-models]]", "[[2026-11-02-harness-readiness-audit]]"]
---

# 2026-11-02 Spec del experimento de comparación: versión final

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Produce `specs/comparison_experiment/spec-final/`, the reviewed version of the comparison experiment spec of issue #14, so that Ciro can tag Juan on it. Start from the one-shot output in `spec-claude/` and apply the fixes in the consolidated review, including Ciro's decisions D1–D6. Log every change, then have the result re-reviewed.

### Current state

- **The one-shot spec exists** in `specs/comparison_experiment/spec-claude/`, as seven files.
  - It was written by `claude -p` (session `41010b09`) at frozen commit `ea75b8c`.
  - It is committed together with `run.json`, `run-env.txt`, the redacted trace in `trace-claude/`, and the failed first attempt in `attempts/01-usage-limit/`.
  - `README.md` "Runs" records both attempts.
  - **Never edit `spec-claude/`.** It is a deliverable as the run left it.
- **A consolidated review exists:** `specs/comparison_experiment/reviews/2026-11-02-spec-claude-review.md`.
  - It merges three independent reviewers: R1 coverage, R2 statistics, R3 evidence.
  - Its sections:
    - §1: D1–D6 with Ciro's decisions;
    - §2: errata, already applied to `decisions/01`;
    - §3: about 40 fixes, grouped by file area;
    - §4: what no reviewer checked.
  - No human has reviewed the review yet.
- **The decision files are current.**
  - `decisions/01` and `03` record D1: Dream keeps its batch sweep.
  - `decisions/01` carries the errata, each marked "Erratum 2026-11-02".
- **Confirmed by Ciro:**
  - The AR engine is HF `generate` with KV cache, SDPA, bf16 and greedy decoding, with our own decode loop as a check (Q2.7). vLLM, SGLang and speculative decoding are out of scope.
  - No new runs or cells are to be added now. Budget cuts are discussed after the spec is final and Juan has been tagged.
- **A parallel harness session** owns `src/`, `scripts/`, `configs/` and `tests/`, and works in the original folder.

### Branch and files

- **Worktree:** `C:\Users\cirov\OneDrive\Documentos\GitHub\dllm-planners-spec`, branch `cv/docs-comparison-spec`. No upstream yet.
  - Work there, not in the original `dllm-planners` folder, which the harness session uses.
  - Gitignored files are not in the worktree. The 84 PDFs were copied into `literature/pdfs/`.
- **To create:** `specs/comparison_experiment/spec-final/`, with the same seven files.
- **Read but do not edit:** `spec-claude/`, `trace-claude/`, `attempts/`.

### Done so far

- The decisions were settled before the run (see the origin log).
- `run.sh` was hardened, including a dry run.
- The one-shot ran, in two attempts.
- The traces were redacted and committed.
- The spec was reviewed three times, independently.
- Ciro took decisions D1–D6, and the errata were applied.

### Next steps

1. **Read** the review file in full, then `prompt.md` §3 and §5. `prompt.md` defines what each of the seven files must contain.
2. **Create `spec-final/`** as a copy of `spec-claude/`. Add a section "Revision log (spec-claude → spec-final)" at the top of `spec-final/deviation-log.md`, with the columns date, item, change, reason (review ID such as R2 M9 or D3) and approved by.
3. **Apply §1 (D1–D6), then §3 of the review**, one logged entry per change.
   - Group the work by file, because several fixes touch the same file.
   - Subagents may each take one file, but then check cross-file consistency yourself: δ, n, caps, cell lists, column names, `OD-n` ids.
   - Do not change a [decided] item. Where a fix conflicts with one, ask Ciro.
4. **Fix the content that §2 corrected in `decisions/`.** Do the same for the R3 labels and the rows missing from `paper-numbers-check.md` (review §3.5).
5. **Re-review `spec-final/`** with fresh general-purpose reviewer subagents.
   - Give them the review file and `spec-final/`, not your conclusions.
   - Check that every review item was either fixed or explicitly deferred with a reason.
6. **Report to Ciro.** Then, only when he asks:
   - open a PR, because `results-schema.md` is a shared contract;
   - draft the issue comment that tags Juan, using `gh`, since the GitHub MCP failed with a 401.

### Constraints

- **AGENTS.md:**
  - Follow it, including the claims and evidence rule (measured / sourced / hypothesis).
  - Planner names follow ADR-0001.
  - No AI co-author trailers.
  - Never create an ADR on your own; do not edit accepted ADRs.
- **No GPU work, no model downloads, no new runs or cells.** Budget cuts are not part of this task.
- **Git:** commit only when Ciro asks; no push unless asked.
- **Language:** reply to Ciro in Spanish; repo documents in English.
- **Usage limit:** the plan's 5-hour limit is real; the first one-shot attempt hit it. Keep subagents focused.

### Read first

- `specs/comparison_experiment/reviews/2026-11-02-spec-claude-review.md`
- `specs/comparison_experiment/README.md` and `prompt.md`
- `specs/comparison_experiment/decisions/01-05`
- `specs/comparison_experiment/spec-claude/` (all seven files)
- Origin session log: `[[2026-11-02-ciro-comparison-spec-one-shot]]`
- Vault notes: `[[2026-11-02-comparison-models]]` (§6, speed points), `[[2026-11-02-harness-readiness-audit]]`

### When you finish

Mark this prompt `status: consumed` and set `consumed_by` to your session log (Claude Code: skill `session-wrapup`).
