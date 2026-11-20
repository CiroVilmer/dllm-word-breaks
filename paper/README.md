# paper/

The TP's final paper: ACL long paper, at most 8 pages of content. The plan (sections, page budget, claims, evidence, rubric) is in [`outline.md`](outline.md).

## Layout

- `main.tex`: preamble, title, authors and drafting macros; it `\input`s one file per section from `sections/`.
- `sections/`: one file per section, so several people can edit at once.
- `references.bib`: arXiv metadata only (see the header comment); swap in venue BibTeX with DOIs.
- `acl.sty`, `acl_natbib.bst`: official ACL template, vendored from [acl-org/acl-style-files](https://github.com/acl-org/acl-style-files) at commit `d5adc823ff0f80f98c80405ca0ab66c68e684409` (2026-06-29); only change: pre-commit stripped trailing whitespace in `acl_natbib.bst`.
- `figures/`, `tables/`: generated from `results/`; never draw numbers by hand.

## Drafting macros

`\drafttrue` in `main.tex` shows them; `\draftfalse` hides them for the submission.

- `\todo{...}`: text to write.
- `\evidence{path}`: the repo file that backs the number next to it.
- `\pending{...}`: depends on a result we do not have yet (checkpoint 4).
- `\hyp{...}`: an unverified expectation; it must stay worded as one.

Before submitting: `grep -rn '\\todo\|\\pending\|\\hyp' sections/` must return nothing.

## Build

Local LaTeX, no Overleaf (decided 2026-11-20: nobody on the team has an Overleaf plan with Git). On Debian/Ubuntu/WSL, TeX Live needs `sudo apt install texlive-latex-recommended texlive-latex-extra texlive-pictures texlive-fonts-recommended texlive-fonts-extra` (`texlive-fonts-extra` brings inconsolata). Then:

```
cd paper && latexmk -pdf main.tex
```

Build artifacts are gitignored; `main.pdf` is not committed.

## Rules

- `AGENTS.md`, "Claims and evidence": every number is measured (link the file), sourced (paper + section you read), or a hypothesis.
- Limitations section is mandatory (ARR); Ethical considerations is optional. Neither counts towards the 8 pages.
