---
type: prompt
status: consumed
created: 2026-12-09
updated: 2026-12-10
author: ciro
written_by: claude-code
tags: [prompt, paper, acl, writing, review, page-budget]
stage: both
log: "[[2026-12-09-ciro-paper-acl-draft-and-judges]]"
consumed_by: "[[2026-12-09-ciro-paper-acl-draft-and-judges]]"
related: ["[[2026-12-09-paper-outline]]", "[[2026-12-09-paper-contribution-plan]]", "[[ADR-0007-claims-and-evidence]]"]
---

# 2026-12-09 Paper ACL: revisión después de los jueces

> Prompt de relevo. El cuerpo (desde "Prompt") va en inglés y está listo para pegar en una sesión nueva. Quien lo consume cambia `status` a `consumed` y completa `consumed_by`.

## Prompt

### Goal

Take the complete ACL draft in `paper-acl/` from "13.8 pages, overall 2.5 from six ARR-form
reviewers" to a submittable 8-page paper, by applying Ciro's decisions on the open objections and
on the page budget. Do not start editing until Ciro has answered the decisions listed below.

### Current state

Written 2026-12-09, anchored at commit `b445842` on branch `cv/docs-paper-acl`. No human has
reviewed the text, the numbers, the analyses or the reviews.

- UPDATE 2026-12-10, supersedes the page counts and the page-budget decision below: at Ciro's
  request the paper was cut to the limit. [VERIFIED] `latexmk -pdf main.tex` now gives an 18-page
  PDF with no undefined reference and no overfull box: content on pages 1 to 8 (the Conclusion
  ends on page 8), appendix on pages 12 to 18. The paper sits exactly at 8 pages: after any edit
  run `python paper-acl/analysis/layout_report.py` and pay for every added sentence with a cut.
  The gap table (RQ3), the fine-tune table (RQ4) and the paired steps of the order-by-parallelism
  table moved to the appendix; the appendix lives in `sections/10a-appendix-ab.tex` and
  `10b-appendix-ch.tex`. Three reviewers checked the cut (`paper-acl/reviews/cut8/`); their
  must-fix items were applied, their minor items partly. Earlier versions:
  `paper-acl/_backup/2026-12-09-v1-before-cuts/` (39 pages, what the judges read) and
  `2026-12-09-v2-before-8-pages/` (38 pages). The six whole-paper reviews predate the cut, and no
  judge has scored the 8-page version. Ciro had not yet read the 8-page version when this was
  written.
- [SUPERSEDED] `paper-acl/` was complete and built: a 39-page PDF with content ending on page 14,
  about 13.8 pages against the limit of 8.
- [VERIFIED] `python paper-acl/analysis/build.py --check` rebuilds 4,023 registry entries, 8 tables
  and 4 figures and reports 0 problems; `ruff check` and `ruff format --check` pass on
  `paper-acl/analysis`; its 106 tests pass (`uv run --no-project --with pytest --with numpy python
  -m pytest analysis/tests -q`, run on the state left on disk).
- [VERIFIED] Reviews on disk: two rounds of 24 section reviews (`reviews/round1/`, `reviews/round2/`,
  each with a synthesis or guide and a response per section) and two rounds of three whole-paper
  ARR-form reviews (`reviews/paper-round1/`, `reviews/paper-round2/`). Round 2 of the whole paper
  was not followed by a revision: its objections are open.
- [VERIFIED] `paper-acl/reviews/OPEN_ISSUES.md` consolidates open objections per section, claims
  and numbers that could not be verified, decisions for Ciro, a page budget with two cut variants,
  and (Part 6) the whole-paper scores and the seven open objections.
- Nothing is committed: `paper-acl/` and the two vault notes of the session are untracked. Ciro
  asked to be consulted before any commit.
- The prompt, outline and contribution-plan notes this work followed are uncommitted in the MAIN
  checkout (`vault/70-prompts/2026-12-09-ciro-paper-full-pass.md`,
  `vault/10-research/investigations/2026-12-09-paper-outline.md`, `...-paper-contribution-plan.md`);
  the wikilinks to them resolve only once both sides are merged.

### Branch and files

- Branch: `cv/docs-paper-acl`, worktree `.claude/worktrees/docs-paper-acl` (run `git status` first;
  the main checkout is another session's: read-only).
- Start with: `paper-acl/README.md` (how to rebuild), `paper-acl/reviews/OPEN_ISSUES.md`, then
  `paper-acl/reviews/paper-round2/R1-decoding.md`, `R2-multilingual.md`, `R3-rigor.md`.
- Paper: `paper-acl/main.tex`, `sections/00-abstract.tex` to `10-appendix.tex`, `custom.bib`.
- Numbers: `paper-acl/analysis/` (`paperlib.py` registry; `numbers_*.py`; `tables.py`;
  `figures.py`; `check.py`; `literal_whitelist.txt`; `tests/`). Every number in the text is
  `\N{key}`; `generated/keys_all.md` lists key, value, status and source;
  `generated/check_report.md` lists entries that depend on a pending gap run.
- Reading logs for citations: `paper-acl/bib/group{1,2,3}-reading.md`, `round1-additions.md`.
- Per-item data (`results/*/items.csv`, `runs/`) is gitignored and lives in the main checkout
  only; the scripts find it through git.

### Done so far

- Official ACL template, 64 references with BibTeX served by the Anthology or arXiv, reading log.
- Registry, tables, figures and checker; the exploratory contrasts of the outline ported to tested
  code; the fertility of the NLD-3B tokenizer computed.
- All sections, Limitations and appendices A to H written, reviewed twice per section and revised
  twice; whole paper reviewed twice and revised once.

### Decisions Ciro has to make first (ask, do not assume)

1. Title and framing. All six whole-paper reviewers say the data place the Spanish excess under
   confidence-ordered commits, already at one token per step, not under parallelism as such
   (k = 1: 2.36 vs 0.14 breaks per 100 words; both rates multiply by about 4.5 and 4.3 at k = 4;
   under Threshold the contrast is +0.16, inside the margin). The text already says so; the title
   does not. Changing the title or a decided claim needs Ciro.
2. Page budget: Variant A (RQ1 and RQ2 central, RQ3 short, RQ4 to the appendix; about 7.7 pages)
   or Variant B (all four RQs cut to a core paragraph and one float; about 6.5 pages). Both are
   estimates in `OPEN_ISSUES.md` Part 4.
3. Whether the fine-tune stays in the main text. Its two registered checks do not pass
   (`more_tpf_quality_loss_not_ruled_out`, `forgetting_not_ruled_out`).
4. Whether to commit `paper-acl/` and the vault notes as they are.
5. The statement on AI assistance for the ARR checklist (E1 must be "Yes").

### Next steps

1. Get the five decisions. Then apply the chosen cut variant section by section; keep every moved
   block in the appendix, never delete a registered result.
2. Reword what the title decision implies in abstract, introduction and conclusion.
3. Rebuild and check after every section: `python paper-acl/analysis/build.py --check`, then
   `latexmk -pdf main.tex`; measure pages in the PDF, do not estimate.
4. One more whole-paper review round with three fresh reviewers once the paper is at 8 pages.
5. When gap runs H2 to H5 land, rebuild: the registry marks which paragraphs change.

### What wording cannot fix (needs runs or people; propose, do not launch)

- Human labels for the word-break detector (H1) and an audit of the MGSM extractors (H5): named by
  all six whole-paper reviewers as the most useful change. The detector checks about 88% of
  Spanish and 55% of English multi-token words, and on Qwen's fluent text flags 0.48 vs 3.91 per
  100 multi-token words [measured here; not human-reviewed].
- The order effect crosses two machines, and the English Threshold cell scores 73.0 where Makarov
  et al. (arXiv 2611.20693) report 84.8 at the same sub-block [their number read in the PDF]. H2
  reruns Top-k at k = 2 only; a rerun of Top-k k = 1 and Threshold on the frontier cells' machine
  and code revision is not planned yet.
- "Commit order as a second mechanism" has no intervention; it is worded as a hypothesis.
- NLD-3B on FLORES+ into Spanish: PARD minus AR is -16.0 chrF++ with the first-line scorer and
  was not rescored on the translation line.

### Constraints

- Follow `AGENTS.md`, `CLAUDE.md` and agent memory (comparisons side by side with a difference
  column; concrete questions; Spanish replies to Ciro). No GPU, no new runs without asking.
- Ask Ciro before: committing, pushing, adding a dependency, changing the title or a decided claim.
- Do not open `paper/` nor `vault/10-research/investigations/2026-11-20-acl-paper-skeleton.md`.
- Numbers enter the text only through the registry; BibTeX only as served by the Anthology or
  arXiv; say about a cited paper only what the reading logs support.
- On this laptop: shell heredocs collapse backslashes (write `.tex` and Python with the Write
  tool, not `cat <<EOF`); run pytest through `uv run --no-project --with pytest --with numpy`.

### Read first

- `vault/60-logs/2026-12-09-ciro-paper-acl-draft-and-judges.md` (this session's log).
- `vault/40-decisions/ADR-0007-claims-and-evidence.md`.
- `paper-acl/reviews/round1/REVISION_GUIDE.md` and `round2/REVISION_GUIDE_R2.md`: the wording
  decisions that keep the sections consistent with each other.
