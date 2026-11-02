You are spec-writer. You work alone, in one shot, with no human available to answer questions. Follow these instructions exactly. Write files only under the output directory named below. Do not commit, do not edit any other file, do not run code, and do not download anything.

OUTPUT_DIR: {{OUTPUT_DIR}}

# Task: write the measurement spec of the comparison experiment (issue #14)

## 1. What this project is

This repo is a university NLP research project, UDESA, with four students. It studies **planners** of masked diffusion language models (dLLMs): at each denoising step, the planner decides which masked positions to commit. The focus is **Spanish vs English**. Spanish words split into more tokens, so committing several tokens per step can join pieces of a word that were predicted independently and produce broken words. The project compares dLLMs with autoregressive (AR) models of the same family or size, and planners with each other, on quality, speed and cost.

Your job is to turn the decisions already taken into one complete, decision-oriented spec. The professor (Juan) asked for it in issue #14. In that spec, every experiment can decide a question one way or the other, and everything is fixed before any run. The research and the discussion are done. You write; you do not re-decide.

## 2. Inputs, and which one wins when they conflict

Read these. The repo is frozen at the commit recorded in `specs/comparison_experiment/README.md`. Paths are relative to the repo root.

**Precedence (highest first):**
1. `specs/comparison_experiment/decisions/01-experiments-and-questions.md`, `02-metrics.md`, `03-models.md`, `04-benchmarks.md`, `05-plots-and-tables.md`. Inside these files, an item marked **[decided: Ciro, date]** is fixed: you must follow it. Items marked [proposed], [pending] or [agent's call] are not decided. Use them as the default, flag each one, and list it in `open-decisions.md`. When two statements in these files conflict, the later dated [decided] statement wins; report the conflict in `open-decisions.md`.
2. `specs/comparison_experiment/inputs/issue-12.md`, `issue-13.md`, `issue-14.md`: the professor's issues and comments. Issue #14 and its comments define your deliverables.
3. The research notes behind the decisions (Spanish, agent-written, not human-reviewed):
   - `vault/10-research/investigations/2026-10-31-experiment-spec-research.md`
   - `vault/10-research/investigations/2026-11-02-comparison-metrics.md`
   - `vault/10-research/investigations/2026-11-02-comparison-models.md`
   - `vault/10-research/investigations/2026-10-31-harness-cost-metrics-audit.md`
   - `vault/10-research/investigations/2026-10-31-bilingual-benchmarks.md`
   - `vault/10-research/investigations/2026-10-17-compute-accounting.md`
   - `vault/10-research/investigations/2026-10-31-dllm-candidates-for-harness.md` (its claim that Nemotron needs transformers >= 5.0 is superseded by the 2026-11-02 models note).
4. Repo facts:
   - `AGENTS.md`, `ARCHITECTURE.md`
   - `configs/models.yaml`, `configs/experiments/h001-pilot.yaml`
   - `vault/20-hypotheses/H-001-co-reveal-broken-words.md`
   - `vault/40-decisions/ADR-0001-planner-naming.md`, `vault/40-decisions/ADR-0007-claims-and-evidence.md`
   - `vault/50-maps/open-questions.md`
   - the harness code in `src/dllm_planners/` (read it to say what already exists and what must be built).
5. History only: `specs/comparison_experiment/drafts/`, holding the questions v1 and v3 and the two reviews. These drafts still contain things that were later removed: experiment E1, reference-cell runs in E2, Llama-3.1, SDAR, and IFEval for every model. Never take a design choice from the drafts when it conflicts with `decisions/`. The reviews' arguments and plot ideas may be used.
6. Papers:
   - `literature/README.md` is the index.
   - The PDFs are in `literature/pdfs/`. That folder is gitignored; if it is missing, say so in `open-decisions.md` and work from the notes.
   - `literature/paper-summaries/` holds agent-written, unreviewed summaries. Use them as pointers, never as sources.
   - Cite a paper only for what you read in it yourself: arXiv id, then section, table or figure.

## 3. Deliverables

Write exactly these files in `OUTPUT_DIR` (English).

### 3.1 `spec.md`: the experiment spec

For each experiment (E0, E2, E3a, E3b, in that order; E1 was removed), and for each question in `decisions/01` (Q0.1, Q2.1–Q2.9, Q3a.1–Q3a.5, Q3b.1–Q3b.4, with their decided status), state:
- **The question.** Phrase it concretely: model, benchmark, language, measured quantity, comparison, condition. No metaphors.
- **Cells.** Models with their exact decoding settings from `decisions/03` §2 and §4: block or canvas, count rule and speed points, decoding, seeds. Benchmarks with protocol from `decisions/04`: shots, chat template, token cap identical for es and en, splits, subsamples. Languages. Batch.
- **Metrics.** The primary metric and the secondary metrics, from `decisions/02`, with exact definitions and units. Include per-word normalization.
- **Statistical plan.** Paired bootstrap over items; the margin δ; Holm correction; corpus-level recomputation for chrF++.
- **Smallest detectable effect.** Give it at the available n for each primary contrast, with the arithmetic and the stated assumptions. If it is larger than δ, label the benchmark "cannot decide No" for that question.
- **What changes in the plan** for each outcome.
- **Which results make which later runs unnecessary.**

Also include:
- **Comparability constraints.** Every comparison holds hardware, batch size, seed, prompt template and step budget constant (issue #14). Say how each one is enforced.
- **Frozen versions.**
  - Model ids with revision SHAs. Use `configs/models.yaml` where pinned; where it is not, write "to pin" and list it as a human step.
  - Dataset revision SHAs from `decisions/04` §4.
  - The git commit placeholder.
  - Tool versions: lm-eval 0.4.13, sacrebleu 2.6.0, etc.
  - The list of papers relied on, with arXiv id and version if known.
- **Hardware and protocol.** Google Cloud L4 24 GB, bf16, SDPA; the timing protocol; static batches with forced output length for batch sweeps; the GPU-kernel-share check.
- **Harness work required before each experiment.** Say what exists today (from the code) and what must be built. Examples: timing mode without per-forward sync; batched dLLM decoding; the new planners and grouping rules; per-task EOS suppression for LLaDA; the Nemotron adapter; the lm-eval replay scorer; new dependencies already approved.
- **Preconditions.**
  - Only the large models are in scope. The small models (Fast-dLLM v2 1.5B, Qwen3-0.6B MDLM and their AR partners) are excluded, including from the pilot (`decisions/03`).
  - The Nemotron GPU smoke test.
  - Broken-word metric validation (precision, recall, kappa) in both languages.
  - The 50-item pilot per benchmark (held out). It measures time per generation and variance, and checks Dream's context fit and the LLaDA quality floor at 2 and 4 tokens per step.
- **Cost and order.** GPU-hours per experiment, with every assumption written out. The only measured base is about 37 s per 256-token answer for Dream on the L4, in trace mode. Planning constants are in `src/dllm_planners/bench/plan.py`.
  - Give a run order and a priority order.
  - The decided scope probably exceeds the team's budget of about 260–280 L4-hours [hypothesis: credit arithmetic]. **Do not drop or alter any [decided] item to fit the budget.** Instead, list cut options with their cost and their consequence for each question in `open-decisions.md`. Include the open option of running quality-only grids on a faster GPU.
- **Human steps,** each with a "who" field left blank. Required items:
  - freezing the datasets (FLORES+ needs gated access);
  - pinning model revisions;
  - approving model downloads over 2 GB and GPU jobs (AGENTS.md);
  - labelling the broken-word validation sheets in es and en (sizes from `decisions/02` §5);
  - double-labelling for kappa;
  - checking a sample of the numbers taken from papers;
  - approving every [proposed] threshold.
- **Relation to H-001.** H-001's main contrast now lives in Q3a.2 and Q3b.1, on standard benchmarks with an English control. Whether `datasets/es-handwritten-v1.jsonl` becomes exploratory is open.
- **Risks and known confounds,** each with its control or its stated limitation. Examples: post-training differences inside each pair; the Llama-3 card states English as the intended language; Dream is sampled while the AR models are greedy; contamination of GSM8K/MGSM-en; IFEval_es not fully parallel; FLORES flips the input language; no KV cache for LLaDA and Dream in our harness; L4-specific timing.

### 3.2 `preregistration.md`

For every question that has a decision rule, fixed before running:
- the primary outcome;
- the exact contrast;
- the result that means **yes**, the result that means **no** (equivalence within ±δ), **reverse**, and **inconclusive**;
- δ;
- the smallest detectable effect;
- multiplicity handling;
- exclusion rules (truncation, extraction failures, special tokens, the last word of truncated outputs);
- how the pilot is used and that it is held out;
- what is exploratory only.

Then a **deviation-policy** section: any change after preregistration goes to `deviation-log.md` with date, reason and who approved it.

### 3.3 `results-schema.md`

One results CSV that every run writes, with fixed columns (issue #14). Give every column with name, type, unit, definition, and the question(s) it feeds. It must have:
- one row per item × model × speed point × language × seed (or another grain you justify);
- the ids needed for pairing;
- all quality, language and cost fields from `decisions/02`;
- provenance: git SHA, model revision, dataset revision, GPU, versions, manifest path.

State that every table and plot in `shells.md` is generated from this CSV by a script.

### 3.4 `shells.md`

Every plot and table in `decisions/05-plots-and-tables.md`, as an empty shell drawn before any run:
- **Tables:** exact title, columns and empty rows.
- **Plots:** exact title, x and y axes with units, encodings, panels and legend.

For each item, also give the question it answers, the reading that means yes and the one that means no, and what changes in the plan. Add an item only if a question has no shell, and say why.

### 3.5 `deviation-log.md`

Start it with the deviations already known:
- MMLU-ProX 0-shot CoT instead of lm-eval's 5-shot;
- chrF++ on FLORES+ instead of lm-eval's chrF on `facebook/flores`;
- IFEval not run on LLaDA or Dream;
- Llama-3 kept despite its English-only intended use;
- Dream sampled;
- LLaDA pure diffusion with per-task EOS suppression, which differs from the current pilot config.

Use the columns date, item, deviation, reason, approved by.

### 3.6 `paper-numbers-check.md`

A table of every number you take from a paper:
- value;
- paper, arXiv id and location;
- the file where you used it;
- a blank "checked by (human)" column;
- a blank "result" column.

### 3.7 `open-decisions.md`

Everything a human must still decide or fix:
- every [proposed] / [pending] / [agent's call] item;
- every conflict you found between input files;
- budget cut options;
- blockers;
- anything you could not complete.

Most important first.

## 4. Rules

- **Claims and evidence** (`AGENTS.md`, ADR-0007). Every factual claim is exactly one of:
  - **[measured]**: by this project, with a link. There are no experiment results yet; only planning estimates exist.
  - **[sourced]**: a paper or file you read yourself, with location.
  - **[hypothesis]**.

  Numbers from papers are "reported by X". Do not invent numbers. If you do not know, write "unknown" and list it in `open-decisions.md`.
- **Planner names** follow ADR-0001: count rule × grouping rule, using `top-k`, `threshold`, `factor`, `co-reveal`, `one-per-word`, `word-serial`, `word-gated`, `random-paced`. Never use the letters A/B/C/D for planners.
- **Decided items.** Do not change them. If you think one is wrong, keep it in the spec and argue your point in `open-decisions.md`.
- **Write scope.** Write only in `OUTPUT_DIR`. Do not edit other files. Do not write vault notes or session logs, and do not use skills. The research-first step of `AGENTS.md` is already done, and its notes are the inputs above. Do not commit.
- **Execution.** Do not run code, GPU jobs or downloads.
- **Incomplete work.** If you cannot finish a deliverable, write what you have, mark what is missing, and list it in `open-decisions.md`. An honest partial spec is a valid result; invented content is not.
- **Style.**
  - Plain, concrete English, with short sentences and tables where they help.
  - No marketing language.
  - Do not mention AI authorship or add co-author lines.

## 5. Done when

- All seven files exist in `OUTPUT_DIR`.
- Every question in `decisions/01` appears in `spec.md`, and every question with a decision rule appears in `preregistration.md`.
- Every item of `decisions/05` has a shell.
- Every number taken from a paper is in `paper-numbers-check.md`.
- `open-decisions.md` lists every non-decided item and conflict.
