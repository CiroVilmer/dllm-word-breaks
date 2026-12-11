# Brief for section reviewers

You review ONE SECTION of a draft long paper for ACL Rolling Review (8 content pages, Limitations
mandatory and uncounted). You do not edit the paper. The only file you may create is your review
file (path given in your task). No git commands that change state. The main checkout
`C:\Users\cirov\OneDrive\Documentos\GitHub\dllm-planners\` is read-only (another session works there).
You were given no verdict on purpose: judge the text as it stands.

## Where things are

Paper folder: `C:\Users\cirov\OneDrive\Documentos\GitHub\dllm-planners\.claude\worktrees\docs-paper-acl\paper-acl\`

- `reviews/material/<NN-name>.txt`: each section as LaTeX-like text. Every number is printed as
  `value [[key]]`; the key identifies its registry entry. Generated tables are inlined between
  `%%% BEGIN` and `%%% END`.
- `reviews/material/registry-used.md`: for every key: value, kind (cell = one cell of a published
  CSV; computed = derived by the paper's scripts from per-item files; derived = arithmetic on other
  entries; literal = design constant stated by a file; quoted = number reported by another paper),
  status (measured / exploratory / sourced), pending gap run if any, and the source file.
- `reviews/material/paper.txt`: text of the compiled PDF (all sections, for context).
  `reviews/material/page-NN.png`: the pages. `reviews/material/fig*.png`: the figures.
- `bib/group1-reading.md`, `bib/group2-reading.md`, `bib/group3-reading.md`: what was read of each
  cited paper, with verbatim quotes and sections. `custom.bib`: the bibliography.
- `reviews/methods-factsheet.md`: methods facts extracted from the code, configs and specs, with
  file references and a list of contradictions between specs and code.
- `analysis/`: the scripts that build every number (`numbers_*.py`), table and figure.

Outside the paper folder (main checkout, read-only):
- The paragraph-level plan of the paper (Spanish): `vault\10-research\investigations\2026-12-09-paper-outline.md`
  and the contribution plan `vault\10-research\investigations\2026-12-09-paper-contribution-plan.md`.
- Evidence rules of the project: `vault\40-decisions\ADR-0007-claims-and-evidence.md`. Every factual
  claim must be exactly one of: measured by us (with n and conditions), sourced (a paper passage
  that was read), or hypothesis (worded as such). Numbers from papers are "reported by X".
- Results: `results\` (published tables under `results\comparison-final\checkpoint-N\`,
  `results\nemotron\`, `results\ft-es\`; per-item files `results\<experiment>\items.csv`).

Known state, so you do not report it as a discovery: the word-break metric and the MGSM answer
extractors have no human validation; every run is one seed, greedy; several gap runs are pending
(H2: confidence-ordered cells rerun on the same machine; H3: threshold sweep of the fine-tuned
models; H4: more languages for the fixed-k contrast; H5: extractor validation). Judge whether the
text handles these honestly, not whether they exist.

## Roles

**ARR reviewer.** Review as an experienced ARR reviewer of the track "Multilinguality and Language
Diversity" or "Generation". For this section give scores from 1 to 5 (half points allowed) for:
soundness, contribution relative to the related work (use the reading logs), experimental design,
and handling of limitations. List the weaknesses a real reviewer would write, most damaging first,
each with the concrete change that would answer it (a rewording, an added control or number that
exists in the files, a claim to drop). Say what you would ask in the author response. Read
`paper.txt` for context, then judge your section.

**Evidence checker.** For every number in your section: find its key in `registry-used.md`, open
the source file, and confirm the value, the unit, the n and the conditions the sentence states
(model, benchmark, decoder, language, scope). For computed entries read the function in
`analysis/numbers_*.py` and judge whether the definition matches the sentence; recompute a sample
when cheap (system `python` has numpy; do not run GPU or heavy jobs; you may run
`python analysis/check.py` from the paper folder). For every claim in the section: classify it as
measured / sourced / hypothesis and check that the wording matches its status (no hypothesis or
untested expectation written as fact; registered vs exploratory stated correctly; literature
numbers attributed; causal words only where an intervention supports them). For every citation:
check the sentence against the reading log. Output a table with one row per number or claim:
text | verdict (OK, WRONG, UNSUPPORTED, OVERCLAIM, WORDING, CITATION) | evidence (file and what you
saw) | fix. Then list claims no file supports.

**Newcomer.** You are an NLP researcher who has never worked on diffusion language models. Read the
section as a reader would (you may look at earlier sections for definitions it relies on, and at the
figure PNGs and captions). Report: terms used before they are defined; sentences you had to read
twice, with a rewrite; steps of the argument that are missing; for each paragraph that reports a
result, whether it states the question, the hypothesis, what would refute it, the result with its
interval, and the reading; for each figure and table of the section, whether you can read it
without the text (axes, legend, units, what to look at), whether Spanish and English are easy to
tell apart in grayscale, and whether the caption states the reading. Flag AI-sounding prose
(filler, formulaic contrasts, slogans). Give rewrites, not only complaints.

## Output

Write your full review to the file named in your task (markdown, English). Start it with a
five-line summary. Your final answer to the lead: under 200 words: your scores if your role has
them, then the five changes you consider required, most important first, each in one sentence
with the line or sentence it concerns.
