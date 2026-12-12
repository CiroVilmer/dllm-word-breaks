---
type: prompt
status: consumed
created: 2026-12-10
updated: 2026-12-11
author: ciro
written_by: claude-code
tags: [prompt, paper, acl, writing, iteration]
stage: both
log: "[[2026-12-10-ciro-paper-acl-third-iteration]]"
consumed_by: "[[2026-12-11-ciro-paper-acl-fourth-iteration]]"
related: ["[[2026-12-10-ciro-paper-third-iteration]]", "[[2026-12-10-paper-iteration3-nld-languages-and-tau-sweep]]", "[[ADR-0007-claims-and-evidence]]"]
---

# 2026-12-10 Paper ACL: cuarta iteración con Ciro

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`. Reemplaza a [[2026-12-10-ciro-paper-third-iteration]].

## Prompt

```
Project: dllm-planners, the ACL paper. Repo `dllm-planners`, worktree
`.claude/worktrees/docs-paper-acl`, branch `cv/docs-paper-acl` (no upstream), anchored at commit
`b445842`; written 2026-12-10. Uncommitted: `paper-acl/` (all of it) and the vault notes of
2026-12-09 and 2026-12-10 (logs, prompts, one investigation). The main checkout is on
`cv/exp-paper-gap-results` (another session, read-only) and the paper's build reads data from it.
Talk to me in Spanish.

## Goal
Apply my fourth round of changes to the 8-page paper. I will give the requests at the start of the
session; until I do, only check drift and read.

## Start here
1. Set this note `status: consumed` at wrap-up, with `consumed_by`.
2. Drift: `git log --oneline b445842..HEAD`, `git status`, `git worktree list`, and
   `git -C <main checkout> log --oneline -3`. The build needs `results/ft-es/checkpoint-3/` and
   `results/ft-es-c3-tau/items.csv` in the main checkout (branch `cv/exp-paper-gap-results`, not on
   `main`). If they are gone, stop and tell me.
3. Read: `paper-acl/reviews/iteration3/TRIAGE.md` (what reviewers asked, what was applied, what is
   left for me), `paper-acl/reviews/iteration3/judges/R1-decoding.md`, `R2-multilingual.md`,
   `R3-rigor.md`, `paper-acl/README.md`, and `vault/60-logs/2026-12-10-ciro-paper-acl-third-iteration.md`.
4. From `paper-acl/`: `python analysis/build.py --check`, `latexmk -pdf main.tex`,
   `python analysis/layout_report.py`; confirm the state below.

## State
- [VERIFIED 2026-12-10] 19-page PDF; content on pages 1 to 8, the Conclusion ends on the LAST line
  of page 8 (no slack); appendix pages 12 to 19; 4,206 registry entries, 0 problems; 109 tests pass;
  no overfull box or undefined reference. Backup: `paper-acl/_backup/2026-12-10-v6-after-third-iteration/`.
- Judges (fresh, ARR form, not reviewed by a human): decoding S3/E3/O3, multilingual S3/E3/O3,
  rigor S2.5/E3/O2.5. Shared objections: unvalidated detector with different coverage per language;
  title blames parallelism while the Spanish excess exists at one token per step; confidence-order
  cells on another machine. Two of three would cut the fine-tune first.
- Open decisions for me (TRIAGE.md): "unvalidated" in the abstract; tokenizer confound in the
  fixed-k caveat; whether gap run H4 (word breaks in five languages, `results/paper-gaps/RESULT.md`
  in the main checkout) enters the paper.

## Rules learned
- One reviewer pass at most, filtered: accept real errors and what a closed decision requires;
  reject anything that reopens a decision or adds bulk; list rejections for me. Judges only score.
- Numbers only through the registry (`\N{key}`); claims about papers only through the reading logs
  (`paper-acl/bib/*-reading.md`). LaTeX with Write/Edit, never shell heredocs.
- Every added sentence in pages 1 to 8 is paid with a cut in the same pass; measure in the PDF.

## Constraints
- Follow `AGENTS.md`, `CLAUDE.md` and agent memory. No GPU, no new runs.
- Ask me before: committing, pushing, changing the title or a decided claim, adding a dependency.
```
