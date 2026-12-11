---
type: prompt
status: consumed
created: 2026-12-10
updated: 2026-12-10
author: ciro
written_by: claude-code
tags: [prompt, paper, acl, writing, review, iteration]
stage: both
log: "[[2026-12-09-ciro-paper-acl-draft-and-judges]]"
consumed_by: "[[2026-12-10-ciro-paper-acl-third-iteration]]"
related: ["[[2026-12-09-ciro-paper-revision-after-judges]]", "[[ADR-0007-claims-and-evidence]]"]
---

# 2026-12-10 Paper ACL: tercera iteración con Ciro

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`. Reemplaza a [[2026-12-09-ciro-paper-revision-after-judges]].

## Prompt

```
Project: dllm-planners, the ACL paper. Repo `dllm-planners`, worktree
`.claude/worktrees/docs-paper-acl`, branch `cv/docs-paper-acl` (no upstream; 51 commits behind
`origin/main`), anchored at commit `b445842`; written 2026-12-10.
Uncommitted at handoff: `paper-acl/` (all of it), `vault/60-logs/2026-12-09-ciro-paper-acl-draft-and-judges.md`,
`vault/70-prompts/2026-12-09-ciro-paper-revision-after-judges.md`,
`vault/70-prompts/2026-12-10-ciro-paper-third-iteration.md`. Vault: `vault/` in the repo.
The main checkout is on `cv/exp-paper-gap-results` at `89eed16` and belongs to another session:
read-only. Talk to me in Spanish.

## Goal
Apply the author's third round of changes to the 8-page paper, review them and have the paper
judged. Done when: every item of `paper-acl/reviews/iteration3/REQUESTS.md` is applied or
answered; from `paper-acl/`, `python analysis/build.py --check` reports 0 problems and
`python analysis/layout_report.py` shows the Conclusion ending on page 8 with no float flagged
in the main text; the reviewers' must-fix items are applied; three whole-paper judges have
scored the result; and I get a report in Spanish.

## Start here, before any edit
1. In this note set `status: consumed`, bump `updated`; fill `consumed_by` at wrap-up.
2. Check drift: `git fetch`, `git log --oneline b445842..HEAD`, `git status`, `git worktree list`.
   If anything moved that the header does not announce, stop and tell me.
3. Load with the Skill tool: `stop-slop` (before prose goes to a reviewer or to me),
   `dataviz` (only if a figure changes), `session-wrapup` (at the end), `writing-handoffs`
   (if context runs low: I want to keep iterating in a new session).
4. Read: `paper-acl/reviews/iteration3/REQUESTS.md` (the requests, the closed decisions, the
   numbers, the mechanism); `paper-acl/README.md` (rebuild, layout, backups); `paper-acl/main.pdf`
   pages 1 to 8 as text via `paper-acl/reviews/material/paper.txt`; `paper-acl/reviews/cut8/iteration2-check.md`
   (last review); `vault/60-logs/2026-12-09-ciro-paper-acl-draft-and-judges.md`.
5. From `paper-acl/`: run `python analysis/build.py --check`, `latexmk -pdf main.tex` and
   `python analysis/layout_report.py`, and confirm the [VERIFIED] items.

## State
- [VERIFIED] 18-page PDF, content on pages 1 to 8, appendix 12 to 18; 4,023 registry entries,
  0 problems; 106 tests pass; no undefined reference or overfull box (all run on 2026-12-10).
- [VERIFIED] Backup of this state: `paper-acl/_backup/2026-12-10-v4-after-second-iteration/`.
- [SECONDARY] Gap-run results (threshold sweep H3 among them) are in the main checkout under
  `reports/paper_gaps/` and `results/paper-gaps/`: listed, not read by me.
- Untested: whether NLD-3B's training data include other languages (see REQUESTS, decision 3).
- No human has reviewed the numbers or the text. No judge has scored the 8-page version.

## Decisions and dead ends
- Decided: the seven decisions in REQUESTS.md, agreed with Ciro on 2026-12-10.
- Decided: Fast-dLLM v2's threshold 0.9 is its speed setting, never "the default"
  (`paper-acl/bib/group1-reading.md`, note 3).
- Rejected: asserting a number or a claim about a paper from memory. Numbers enter through the
  registry (`\N{key}`), claims about papers through the reading logs.
- Rejected: LaTeX through shell heredocs or inline Python (backslashes get eaten); use Write/Edit
  or a script file that builds backslashes with `chr(92)`.

## Next steps
1. Back up `paper-acl/` to `_backup/2026-12-10-v5-before-third-iteration/` (same contents as v4).
2. Research first: decision 3 (NLD-3B languages) and the H3 sweep; register any new number.
3. Apply the requests section by section, paying for every addition; rebuild and re-measure.
4. Reviewers on the changed text, fix must-fix items, then three whole-paper judges.
5. Report to me; ask before the next round.

## Constraints
- Follow `AGENTS.md`, `CLAUDE.md` and agent memory. No GPU, no new runs.
- The paper sits exactly at 8 pages: measure in the PDF, never estimate.
- Ask me before: committing, pushing, changing the title or a decided claim, adding a dependency.
```
