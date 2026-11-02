# Issue #13: Survey which datasets recent planner papers evaluate each model family and size on

# Written by Claude Opus 5.5, not yet human verified

## Goal

For each model family and size we use, find out which datasets the recent planner literature evaluates it on. "Planner literature" means papers on decoding policies for masked and block diffusion LLMs: unmasking and remasking policies, parallel decoding, learned planners, and dLLM inference acceleration that changes which positions get committed.

Time window: papers first posted between 2025-10-27 and today. Give priority to the last three months, from 2026-07-27 on, because the area moves fast and recent papers set the baselines reviewers will expect.

Model families and sizes, from `configs/models.yaml` and `vault/50-maps/models-comparison.md`:

- Fast-dLLM v2: 1.5B and 7B
- Qwen3-0.6B MDLM
- LLaDA-8B-Instruct, and note when a paper uses Base, LLaDA-1.5 or another LLaDA variant instead
- Dream-7B-Instruct, same note for Base and other Dream variants
- Optional models: SDAR 1.7B and 4B, LLaDA-MoE-7B-A1B
- Any other family that shows up repeatedly as a baseline. Recent papers already compare against DiffusionGemma and Nemotron-Labs-Diffusion.

## Context

- This answers an open question in `vault/50-maps/open-questions.md`: is it true that published planners were validated only in English and code? Today that claim is unverified.
- Stage 2 compares planners. If our datasets do not overlap with the literature, our numbers cannot be put next to published ones.
- Start with CaRE (arXiv 2607.24763), an evaluation-protocol paper that reports that seven recent remasking papers evaluate under incompatible settings.

Seed list. The papers exist and are in the window. Where datasets are listed, they come from the abstract or a quick read, and were not checked against the tables.

| arXiv | Paper | What I saw, not verified |
|---|---|---|
| 2610.31576 | What Makes a Good Unmasking Policy? | LLaDA-8B-Instruct, Dream-7B-Instruct; GSM8K, MATH-500, HumanEval |
| 2610.22099 | TIPS | LLaDA-8B-Instruct; GSM8K, MATH-500 |
| 2610.16516 | Intent-Triggered Anchoring | five dLLMs; GSM8K, GSM-Symbolic, chest X-ray reports |
| 2610.28559 | Large Flow Language Models (Lafa) | IFEval, GSM8K, HumanEval |
| 2609.04010 | Uno | compares against DiffusionGemma, Nemotron-Labs-Diffusion, Mercury 2 |
| 2608.23807 | Serving Masked Diffusion LLMs | LLaDA-8B-Instruct with D2F; GSM8K, HumanEval |
| 2608.13925 | CForce | LLaDA |
| 2606.00295 | Adaptive Order Policies for Masked Diffusion | |
| 2602.09501 | Where-to-Unmask | |
| 2601.23278 | FOCUS | |
| 2512.21446 | dUltra | |
| 2512.09106 | Learning Unmasking Policies for Diffusion Language Models | |
| 2510.18480 | How Efficient Are Diffusion Language Models? | LLaDA-8B-Instruct, Fast-dLLM v2 7B, LLaMA3.1-8B; GSM8K |

Recent titles from the arXiv listing, not read at all: 2610.26040, 2610.24722, 2610.22543, 2610.17375, 2610.03665, 2610.33008, 2609.16450, 2609.26249, 2609.26796, 2608.11742, 2608.27514, 2607.15655.

## Research before doing

- [ ] Research note planned at `vault/10-research/investigations/` with the inclusion criteria written before the search starts: keywords, date window, what counts as "this area", and what gets excluded.

## Acceptance criteria

- [ ] One row per (paper, model checkpoint, dataset) in a CSV. Columns: arXiv id, first-posted date, venue if any, model family, size, exact checkpoint, dataset, split or subset, metric, number of shots, generation length, block size, decoding budget (steps, threshold or NFE), evaluation language, and the table or section the row comes from.
- [ ] Every seed paper has rows or is marked excluded with a reason.
- [ ] Rows come from the experiments section and tables, not from abstracts. Use the evidence tags from ADR-0007.
- [ ] A summary table: model family and size against datasets, with paper counts for the full window and for the last three months.
- [ ] An explicit answer: does any paper evaluate in Spanish or any language other than English and Chinese?
- [ ] Flag which of our sizes have no published numbers, especially the small proxies (Qwen3-0.6B MDLM, Fast-dLLM v2 1.5B).
- [ ] A short recommendation: which datasets and settings Stage 2 should include to be comparable with the literature.

## Notes

- Reading task only. No dataset downloads and no GPU runs.
- It splits well by paper: four people can take a quarter of the list each and merge into one CSV.
- Keep the speed metrics out of scope here unless they come for free. The evaluation-protocol question for speed is in issue #12.


## Comments
--
cc @CiroVilmer @FrancoSandri @balta2205 @Lolodoor
--
