# Simulated reviews of the paper

> **Simulated reviews written by LLM judges (Claude Code subagents), not peer review.** The
> authors used them as one input while revising the paper over its iterations. The scores in ARR
> format are the judges' own and do not predict how human reviewers would rate the paper. Each
> file is a snapshot of the draft at its date; the current paper is the one in `../sections/`.

| Path | What it holds |
|---|---|
| `REVIEWER_BRIEF.md`, `REVIEWER_BRIEF_ROUND2.md`, `PAPER_REVIEWER_BRIEF.md` | The instructions given to the judges (per section, and for the whole paper) |
| `round1/`, `round2/` | Per-section reviews from several judge roles, the synthesis, the revision guides and the responses |
| `paper-round1/`, `paper-round2/` | Whole-paper reviews from three judges, and the response |
| `iteration3/` | The third iteration: requests, judges, triage and diffs |
| `appendix-cuts/`, `cut8/` | Read-only evaluations made while cutting the paper to 8 pages |
| `OPEN_ISSUES.md` | Open objections after round 2 (2026-12-09); later iterations were not tracked here |
| `front-matter-survey.md`, `methods-factsheet.md` | A layout measurement and a fact sheet of the setup, both written by agents |
| `material/` | Plain-text renders of the draft given to the judges (`../analysis/render_for_review.py`) |
