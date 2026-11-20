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

We compile on **Overleaf** (decided 2026-11-20). The repo is the source of truth: what is not in git does not exist for the paper.

- **Free plan:** zip this folder and upload it to Overleaf as a new project ("New Project → Upload Project"). Edits made in Overleaf have to be copied back to the repo by hand. Keep one editor per section file at a time to avoid lost edits.
- **Premium (Git integration):** the project owner needs a paid plan; then every member can `git clone https://git.overleaf.com/<project-id>` with the username `git` and an authentication token as the password (Account Settings → Generate token; tokens expire after one year). Overleaf's git has only one branch (`main`) and no symlinks or submodules [source: docs.overleaf.com, Git integration pages, read 2026-11-20]. Sync with `git subtree` or by copying `paper/`; the procedure is not set up yet.

Locally, with TeX Live: `cd paper && latexmk -pdf main.tex`. Build artifacts are gitignored; `main.pdf` is not committed.

## Rules

- `AGENTS.md`, "Claims and evidence": every number is measured (link the file), sourced (paper + section you read), or a hypothesis.
- Limitations section is mandatory (ARR); Ethical considerations is optional. Neither counts towards the 8 pages.
