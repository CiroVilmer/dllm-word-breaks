# Change proposals for `spec-final/` (2026-11-02)

Phase 1 of the `spec-claude/` → `spec-final/` revision. Each proposal agent investigates the review findings for its files and writes one proposal file here. Ciro approves the proposals before anything is applied (phase 2). This README is the brief shared by every proposal agent.

## Repo and files

- **Worktree:** `C:\Users\cirov\OneDrive\Documentos\GitHub\dllm-planners-spec`, branch `cv/docs-comparison-spec`. All paths below are relative to `specs/comparison_experiment/` unless they start with a repo folder.
- **What to revise:** `spec-final/` is an exact copy of `spec-claude/`, the one-shot output. Line numbers in the review refer to both.
- **The findings:** `reviews/2026-11-02-spec-claude-review.md` consolidates three independent reviews (R1 coverage, R2 statistics, R3 evidence) and records **Ciro's decisions D1–D6**. They are binding.
- **The decisions:** `decisions/01-05`, as currently committed, with D1 and the errata applied. Items marked [decided] are binding.
- **What the spec must contain:** `prompt.md` §3–§5. The professor's requirements are in `inputs/issue-12.md`, `issue-13.md` and `issue-14.md`.
- **Other sources:**
  - papers in `literature/pdfs/`, at the repo root; read them with `pdftotext -layout <pdf> - | grep ...`, which prints to stdout;
  - code in `src/dllm_planners/` and `configs/`;
  - project rules in `AGENTS.md`, `vault/40-decisions/ADR-0001-planner-naming.md` and `ADR-0007-claims-and-evidence.md`.

## Rules

1. **Write only your proposal file** in this folder. Never edit `spec-claude/` or `spec-final/`, and never edit `decisions/` or any other file. Do not commit.
2. **Investigate before proposing.** For each finding assigned to you:
   - confirm it by reading the cited lines;
   - for a paper claim, read the PDF;
   - for a code claim, read the code;
   - for a decision, read `decisions/`.

   A reviewer can be wrong. If a finding does not hold, mark it **reject** and give your evidence.
3. **Follow the decisions.**
   - Do not change a [decided] item or D1–D6.
   - Do not add runs, cells, models or benchmarks; Ciro wants no new runs. D1 is the only exception, because it restores a decided sweep that the spec had dropped.
   - If a fix would need a new run or would change a decided item, do not propose it as a change. Mark it **needs Ciro** and explain the trade-off.
   - A factual error in the spec is fixed even if a decision file stated it; say so.
4. **Every claim you add** is [measured], [sourced: paper + location you read] or [hypothesis] (AGENTS.md). Planner names follow ADR-0001. No AI attribution.
5. **One source of truth per topic:**
   - decision rules live in `preregistration.md`;
   - column definitions live in `results-schema.md`;
   - `spec.md` summarizes and points to them, instead of restating rules in a second wording.
6. **Keep the one-shot's structure and IDs** (section numbers, `OD-n`, `Q…`, `T…`, `F…`) unless a fix requires a change. New IDs continue the existing series.

## Proposal file format

`<task>-<file-stem>.md`, in English:

1. A header listing the files it covers and which review IDs it handles.
2. A table with one row per change:
   - **#**: P1, P2, …
   - **review ID:** for example D3, R2 M9, R3 3.5
   - **verdict:** accept, modify or reject
   - **priority:** A means the spec is wrong or incomplete without it; B means quality or wording
   - **needs Ciro?:** yes or no
   - **one-line summary**
3. A section per change:
   - **Evidence checked:** file:line, or paper and location.
   - **Exact edit:** the old text, quoted exactly from `spec-final/` so it can be found, and the new text. For a new section, the full text and where it goes.
   - **Cross-file effects:** for example, a column name that `shells.md` must use.
4. A short list of anything you could not check.

Return to the orchestrator a summary of at most 300 words:
- counts by verdict and priority;
- every item marked "needs Ciro";
- every rejected finding, with its reason;
- the cross-file names and IDs that other tasks must use.
