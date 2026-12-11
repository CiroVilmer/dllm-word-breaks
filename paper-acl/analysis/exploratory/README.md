# Exploratory analysis drafts (2026-12-09)

Two scripts written in the planning session, copied here so they are not lost. They are drafts:
not preregistered, no tests, not reviewed by a human. Port them into tested code before any of
their numbers goes into the paper.

Both read `results/<experiment>/items.csv` only (gitignored: the files live in the main checkout,
not in this worktree). Usage: `python <script> <path-to-results-dir>`.

- `order_parallelism_contrasts.py`: C1 (score drop from k = 1 to k = 4, Spanish minus English) and
  C3 (the four steps of the order x parallelism square on MGSM, per language, with paired
  bootstrap intervals; 10,000 resamples, seed 0). Its last block (C2) is superseded by the other
  script and stops with a ZeroDivisionError: ignore it.
- `breaks_per_multitoken_word.py`: C2, word breaks (non_word + splice) per 100 words and per 100
  multi-token words (`bw_multi`), Spanish vs English, with the IFEval response-language exclusion;
  stratified bootstrap, 4,000 resamples, seed 0. Check: it reproduces the pooled rates of
  `results/comparison-final/checkpoint-1/tables/table42.md` (2.36 / 0.14 at k = 1, 10.57 / 0.61
  at k = 4, 2.53 / 0.15 at threshold 0.9).

The numbers they printed are recorded in
`vault/10-research/investigations/2026-12-09-paper-outline.md` (main checkout, uncommitted there).
