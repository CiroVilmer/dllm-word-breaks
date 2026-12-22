---
name: research-first
description: Research-before-doing procedure for this repo (ADR-0004). Use before adding or changing a metric, a planner (decode loop and trace schema included), a dependency or an experiment design. Reads vault + repo, researches external sources, writes a vault/10-research/investigations note BEFORE coding. Skip for any other work.
---

# Research first

Rule (ADR-0004, scoped in `AGENTS.md`, "Research before doing"): for the changes below, do not write code until a research note exists in `vault/10-research/investigations/`.

Reply to the human in the language the human uses. The note's content is Spanish; filenames, frontmatter keys and code are English.

## When it applies

Applies: a new or changed metric or planner, the decode loop, the trace schema, a new dependency, an experiment design.

Exempt: everything else, such as scripts and web pages that measure nothing new, fixes, renames and docs that add no new claims.

## Step 1 - Internal context

- [ ] Read `vault/50-maps/project-overview.md` (project entry note).
- [ ] Read relevant notes in `vault/40-decisions/` (ADRs; accepted ones are never edited), `vault/10-research/investigations/`, `vault/30-experiments/`, `vault/10-research/papers/`.
- [ ] Read `ARCHITECTURE.md` (codemap + invariants; the harness is planned, not yet implemented).
- [ ] Grep the repo for existing code and tests (`src/dllm_planners/`, `tests/`, `scripts/`). Extend instead of duplicating.

## Step 2 - External research

Use the cheapest source that settles the question; cite every one.

- [ ] Official docs of any library/API you will use (Context7 MCP if available, otherwise vendor docs). Confirm version-specific behavior.
- [ ] Reference implementations: `ML-GSAI/LLaDA`, `NVlabs/Fast-dLLM`, `HKUNLP/Dream`, `ZHZisZZ/dllm`. Also `gh search repos` and `gh search code`. Read the actual code, note file paths and commit/revision.
- [ ] Papers: for anything about planners, fetch the original paper on arXiv (HTML/PDF of the exact version) and read the relevant section. The `paper-researcher` subagent can do this and return a draft note.
- [ ] Package registries (PyPI) before writing utilities. Prefer a maintained library over hand-rolled code.

## Step 3 - Write the note BEFORE coding

- [ ] Create `vault/10-research/investigations/YYYY-MM-DD-<slug>.md` (ascii, lowercase, kebab-case) from `vault/_meta/templates/research.md`. Search first; update an existing note instead of duplicating.
- [ ] Content in Spanish (technical terms stay in English). Frontmatter keys/values in English per `vault/_meta/frontmatter.md`; set `written_by` to your tool and `author` to the human.
- [ ] Include: question; sources with URLs; what already exists; reuse vs build; decision and why; open questions.
- [ ] Label every claim measured (by us, link the run), sourced (paper + section you read yourself) or hypothesis; inline `[medido]`, `[fuente: ...]`, `[hipótesis]`. See "Claims and evidence" in `AGENTS.md`.

## Step 4 - Lasting decisions

- [ ] Record the decision in the research note ("decision and why") and in the session log. Most decisions stop there. Only if it is team-wide, costly to reverse and will prompt "why?" later (`vault/_meta/conventions.md`, "Cuándo escribir un ADR"), propose an ADR to the human; write `vault/40-decisions/ADR-NNNN-slug.md` (`status: proposed`) only after they approve. Check existing numbers first. Never edit an accepted ADR; supersede it.

## Step 5 - PR

- [ ] Link the research note in the PR description and tick the research checkbox in the PR template. No PR (small change, see AGENTS.md "Git and concurrency")? Link it in the commit message.

## Red flags - stop and fix

- Claiming a paper says X without having read the relevant section.
- Stating an expectation or a number from a paper or old doc as fact, or leaving unreviewed conclusions unflagged (see "Claims and evidence" in `AGENTS.md`).
- Asserting which grouping family a published planner (PARD, LSP, CLAD, DC-Leap, DUS, DAWN, DAPD, CoDiLA...) belongs to. This mapping is UNVERIFIED; check the original paper or mark it unverified.
- Using A/B/C/D or C1-C3 labels from superseded docs. Use count rule x grouping rule names (ADR-0001, provisional).
- Quoting numbers (fertility, % words split) as established; they come from project docs and must be re-measured.
- Coding first and writing the note afterwards.
- Reporting NFE without saying how cache/partial forwards are counted.
- Citing anything from outside the project's allowed sources as if it were project material.
