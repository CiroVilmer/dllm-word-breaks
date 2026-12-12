# paper-acl

The ACL long paper "Parallel Decoding in Diffusion Language Models Breaks More Words in Spanish
than in English: Causes and Remedies", the final write-up of the project, as a preprint. The
authors wrote it with Claude Code as a writing and analysis assistant, over four iterations from
2026-12-09 to 2026-12-11, and reviewed the text, the numbers and the analyses in each one. LLM
judges reviewed the drafts along the way; their simulated reviews are in `reviews/`. The paper has
not been peer reviewed.

## Rebuild

From this folder. No GPU. The per-item files (`results/*/items.csv`) and `runs/` are gitignored,
so the scripts read them from the main checkout, found through git (`--data-root` overrides it).

```
python analysis/build.py --check     # numbers, tables, figures, then the checker (exit 1 on any mismatch)
latexmk -pdf main.tex                # the PDF, with the official ACL style files
uv run --no-project --with pytest --with numpy python -m pytest analysis/tests -q
python analysis/render_for_review.py # review material under reviews/material/
```

`build.py` needs numpy and matplotlib (`uv run --no-project --with numpy --with matplotlib python
analysis/build.py --check` if the system Python lacks them). Figure 1 reads
`generated/fig1_example.json`; rebuild it with
`python analysis/fig1_example.py --write --item flores-es-0265 --word-conf 26 --word-frontier 28`.

## State (2026-12-11)

19-page PDF (`main.pdf`, committed) after the fourth iteration: authors and acknowledgments,
preprint mode; content on pages 1 to 8 (the ACL limit; the Conclusion ends on the last line of
page 8, so there is no slack), Limitations and references to page 11, appendix on pages 12 to 19. `python analysis/layout_report.py` (after `latexmk`) prints where each section
starts and how far each table and figure sits from its first mention; rerun it after any edit.
Versions before 2026-12-11 are local snapshots in `_backup/` on the author's machine, not in git
(`.gitignore`): `2026-12-09-v1-before-cuts/` (39 pages, the full draft the first judges reviewed),
`2026-12-09-v2-before-8-pages/` (38 pages) and `v3` to `v7` (the 8-page iterations). From the first
commit of this folder on, git history holds the versions. Content that left the main text lives in
those snapshots and, in compact form, in the appendix. The third iteration's requests, reviews and
triage are in `reviews/iteration3/`.

Data dependency: the threshold sweep (`ft.sweep.*`) reads `results/ft-es/checkpoint-3/` and
`results/ft-es-c3-tau/items.csv` from the main checkout; they reached `main` with the merge of
`cv/exp-paper-gap-results` (a113c50, 2026-12-11).

LaTeX mode: `main.tex` uses `[preprint]` (authors, no line numbers). An ARR submission needs
`[review]` (anonymous, line numbers; acl.sty hides the author block by itself).

## Layout

- `sections/10-appendix.tex` only inputs `10a-appendix-ab.tex` (A, B) and `10b-appendix-ch.tex`
  (C to H). Some floats are declared in the file of the previous section on purpose, so that
  they land on the page that first cites them (comments in the source say which).
- `main.tex`, `macros.tex`, `sections/`: the paper. `acl.sty`, `acl_natbib.bst`: from
  github.com/acl-org/acl-style-files at d5adc82, unmodified except trailing whitespace (trimmed by
  the repo's pre-commit hook).
- `custom.bib`: BibTeX as served by the ACL Anthology or arXiv (only keys changed, and trailing
  whitespace trimmed by the pre-commit hook); built from
  `bib/group{1,2,3}.bib`. `bib/group*-reading.md`, `round1-additions.md` and `iteration3-reading.md`: what was read of each
  paper, with quotes.
- `analysis/`: `paperlib.py` (the number registry), `numbers_*.py` (one module per experiment;
  `numbers_literature.py` for numbers reported by other papers, checked against the reading logs),
  `tables.py`, `figures.py`, `figstyle.py`, `check.py`, `tests/`. `exploratory/` holds the two
  draft scripts of the planning session, superseded by `numbers_exp1.py`.
- `generated/`: `numbers.tex` (every number of the paper as `\N{key}`), `registry.json` (key,
  value, source file, status), `tables/`, `check_report.md`, `keys_*.md`.
- `figures/`: vector PDFs and, beside each, a JSON listing the registry values it drew.
- `reviews/`: the reviewer brief, the review material, each round's reviews and the responses.

## Rules for the numbers

- No number is typed in `sections/*.tex`: each one is a registry entry with a source file, printed
  with `\N{key}`. `check.py` fails on a literal number that is not in
  `analysis/literal_whitelist.txt` (names and design constants).
- A number that a published CSV holds is read from that cell; a number computed here from the
  per-item files is marked `exploratory` unless a published cell confirms it.
- Entries carry `pending` when a gap run (H2 to H5) can change them; `generated/check_report.md`
  lists them, with the computed entries that have no published counterpart.
