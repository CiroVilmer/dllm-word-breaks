# Brief: rewrite the appendix in compact form

The appendix of this ACL paper was 22 pages (about 12,500 words, 23 tables). The author wants it
concise. Two evaluations (`reviews/appendix-cuts/A-B.md` and `C-H.md`) proposed what to keep,
compress, move or cut; the author accepted them. You rewrite your sections of the appendix by
applying the proposal for your scope, within hard caps.

Paper folder: `C:\Users\cirov\OneDrive\Documentos\GitHub\dllm-planners\.claude\worktrees\docs-paper-acl\paper-acl\`
(a git worktree). The main checkout `C:\Users\cirov\OneDrive\Documentos\GitHub\dllm-planners\` is
read-only. No git commands that change state. Edit ONLY the file named in your task.

## Read first

1. The proposal for your scope in `reviews/appendix-cuts/` (it lists, unit by unit, KEEP /
   COMPRESS / MOVE / CUT, a compact outline, and "risky cuts").
2. The current appendix, `sections/10-appendix.tex`: your source material. Copy sentences, tables
   and `\N{key}` macros from it; do not invent content.
3. The main text as it is now, `sections/00-abstract.tex` to `sections/09-limitations.tex`. It was
   just cut to 8 pages, so it is NOT the text the proposals saw: several things left the main text
   and must now be findable in the appendix (list below).

## What the main text now expects from the appendix

The main text and the Limitations section point to these labels; each must exist exactly once,
on a `\section`: `app:prereg` (A), `app:metric` (B), `app:bench` (C), `app:batch` (D),
`app:grouping` (E), `app:finetune` (G). Keep also `app:langs` (F) and `app:compute` (H).

Content that the main text sends to the appendix or relies on:

- **A (`app:prereg`)**: what was registered, when, and its status; the deviations; that the main
  contrast is exploratory because the detector is not checked against human labels; that the
  extra-gap estimates of Section 6 were registered after the PARD gap was known; the fine-tune
  protocol and its two checks; the registered secondary contrast at k = 8 (the main text no
  longer mentions it) and the first registration's all-subtype metric result; which analyses of
  Sections 4 to 7 are registered and which exploratory.
- **B (`app:metric`)**: the detector as implemented (word definition, skips, dictionaries, Zipf
  threshold, "splice", "repetition loop"); the exclusion of the IFEval pairs that ask for a
  response in another language (`t37.excluded`); its coverage by language and the rate on the AR
  model's text (the Limitations section quotes these); the sensitivity of the main contrast
  WITH intervals: without repetition loops (`t37noloop.pooled.*`), without outputs at the length
  cap (`t37notrunc.pooled.*`), Zipf threshold 2.0, k = 2; the status of the human annotation.
- **C (`app:bench`)**: the per-benchmark table (`\input{generated/tables/tab-app-bench}`); the
  gap table moved out of Section 6 (`\input{generated/tables/tab-gap}`, label `tab:gap`); the
  paired steps of the order-by-parallelism table (`\input{generated/tables/tab-square-steps}`,
  label `tab:square-steps`; Section 5 says "an effect is the mean of its two steps (Appendix C)");
  the output caps in tokens (`design.maxnew.mgsm`, `.flores`, `.ifeval`); truncation; the two
  MGSM extractors and how often they disagree; the FLORES+ preambles; the registered FLORES+
  contrasts of L2R against PARD that the main text does not print (interaction, word-break test).
- **D (`app:batch`)**: the exact definitions of tokens per forward pass (ratio of sums over a
  cell in the first experiment; mean over items for NLD-3B and the fine-tune, where passes that
  commit no answer token also count for Top-k) and of forward passes per answer; the two
  machines, the replicate, batch size and identity; the check of the decoding loop against the
  official code, in two or three sentences; the wall-clock pilot.
- **E (`app:grouping`)**: how the grouping rules read word membership from the top prediction
  and how often that agrees with the final words; each rule in one sentence; the co-commit share
  and break rate per arm; the contrasts against plain Top-k across machines; the registered arms
  at k = 4.
- **F (`app:langs`)**: `\input{generated/tables/tab-app-langs}` and the Swahili and Telugu
  diagnostics in two or three sentences.
- **G (`app:finetune`)**: the fine-tune table moved out of Section 7
  (`\input{generated/tables/tab-finetune}`, label `tab:finetune`); data and filter; training
  setup and hyperparameters; the two losses; the two planned checks with their rule; the
  held-out loss; the confidence-scaling control; FLORES+; wall clock with the adapter applied
  at run time and merged.
- **H (`app:compute`)**: the compute table and the statement on AI assistance.

Where the proposal's "risky cuts" list an item (a registered test reported only in the appendix,
a number the Limitations section quotes, an interval a main-text sentence relies on), keep it in
compact form.

## Hard caps (prose words, counted by `python analysis/keys_used.py <your file>`)

| Section | Words | Tables |
|---|---|---|
| A | 900 | 2 |
| B | 550 | 1 |
| C | 500 | the three `\input` tables, plus at most 1 small table of your own |
| D | 300 | 0 |
| E | 400 | 1 |
| F | 120 | the one `\input` table |
| G | 650 | the one `\input` table |
| H | 150 | 1 |

These are caps, not targets: shorter is better. Earlier rewrites of this paper overshot their
limits by 50% to 100%; do not. If something does not fit, cut the least used item and list it
in your report. No summaries of the main text, no roadmap paragraph, no repetition between
appendix sections, no process narrative (who drafted what, session dates) beyond what a reviewer
needs to judge the registration.

## Rules

- Every number is `\N{key}` with a key that exists (`generated/keys_all.md`: grep it, do not
  read it whole). Check with `python analysis/keys_used.py sections/<your file> --values` and read
  the values against your sentences. Never type a result. Dates go in `\ex{...}` (for example
  `\ex{2 November}`). Counting words ("two", "three") are fine.
- Write the file with the Write tool (or Edit). Do NOT write LaTeX through shell heredocs,
  `printf` or inline `python -c`: on this machine they eat backslashes. A table row must end with
  two backslashes; after writing, grep your file for rows that end with a single backslash.
- Tables you write yourself: `\begin{table}[h]` or `\begin{table*}[h]`, `booktabs` rules,
  `\small`, a caption that says what the table shows, a `\label`. Place each table right after
  the paragraph that first mentions it.
- Macros for names: `\topk`, `\thr`, `\ltr`, `\pard`, `\fdv`, `\qwen`, `\nld`, `\llada`, `\opw`,
  `\nap`, `\rpaced`, `\shifted`. Citations only with keys that exist in `custom.bib`.
- Plain declarative English, one sentence per source line, no em dashes. Nothing that identifies
  the authors (names, user names, repository paths, commit hashes).
- Do not run `latexmk` in the paper folder (another agent may be compiling). To test your file,
  you may compile a scratch copy elsewhere; it is optional.
- Run `python analysis/check.py` at the end and fix what it reports for YOUR file (it also
  lints other files; ignore those).

## Report (under 200 words)

Words and tables per section against the caps; what you cut that the proposal wanted kept (and
why); any risky-cut item you dropped; any number you could not print for lack of a key.
