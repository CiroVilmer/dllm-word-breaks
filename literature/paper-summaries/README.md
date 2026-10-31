# Paper summaries

This folder holds long study summaries of selected papers from [`../README.md`](../README.md), written so the team can understand a paper without reading it in full first, and then read it faster.

Unlike `literature/pdfs/` (git-ignored, fetched with `scripts/fetch_literature.py`), **this folder is committed**: the summaries and their figures are in the repo for everyone to read.

## What a summary contains

- The paper's question and why it matters for this project.
- The concepts the paper takes for granted, explained from scratch with small worked examples.
- Every important table reproduced, and every important figure embedded (cropped from the PDF, with its license and source under it) and explained: axes, conditions, what it shows and why.
- The paper's conclusions, its limitations, and ours.
- What it implies for this project, a glossary and questions to discuss as a group.

## Layout

One folder per paper, named `<arxiv-id>-<short-slug>/`, with:

- `summary.md`: the summary.
- `figures/`: PNG crops of the paper's figures (each under ~400 KB), referenced from `summary.md`.

## How a summary is made

1. An agent writes it from a full read of the PDF.
2. A second agent reviews it against the PDF (numbers, quotes, figures, labels, missing content); its must-fix items are applied.
3. A human reviews it. Until then the summary says "no human review yet" and has `verified_against_pdf: false` in its frontmatter. Do not cite an unreviewed summary as a source: cite the paper.

Claims follow the repo rule (`AGENTS.md`, "Claims and evidence"): `[sourced: paper, section / figure / table]`, `[measured: link to our run]` or `[hypothesis]` (our interpretation). Values read off a plot are marked "approximate reading".

Figures carry their license and source under each one. For papers whose license does not allow redistribution (CC BY-NC-ND, the arXiv non-exclusive license), the team decided on 2026-10-31 to include the crops anyway, because the repo is private. Those captions say "for private team study only". **Before this repo or any summary is made public, remove the `figures/` folders of those papers** (Fast-dLLM 2505.22618, ParallelBench 2510.04767, and any other whose caption says "private team study only").

## Summaries

| Paper | arXiv | Status | Summary |
|---|---|---|---|
| Kim et al. 2025, *Beyond Next-Token Prediction: A Performance Characterization of Diffusion versus Autoregressive Language Models* | [2510.04146](https://arxiv.org/abs/2510.04146) | draft; agent-reviewed; no human review | [summary.md](2510.04146-performance-characterization/summary.md) |
| Peng et al. 2025, *How efficient are diffusion language models?* | [2510.18480](https://arxiv.org/abs/2510.18480) | draft; agent-reviewed; no human review | [summary.md](2510.18480-how-efficient-are-dlms/summary.md) |
| Fayyaz et al. 2026, diffusion LM speed across tasks and languages | [2610.25835](https://arxiv.org/abs/2610.25835) | draft; agent-reviewed; no human review | [summary.md](2610.25835-dlm-speed-across-tasks-and-languages/summary.md) |
| Wu et al. 2025, *Fast-dLLM* (KV cache and confidence-aware parallel decoding) | [2505.22618](https://arxiv.org/abs/2505.22618) | draft; agent-reviewed; no human review; figures private-only | [summary.md](2505.22618-fast-dllm/summary.md) |
| Luxembourg et al. 2026, *Dilated Unmasking Scheduler (DUS)* | [2506.19037](https://arxiv.org/abs/2506.19037) | draft; agent-reviewed; no human review | [summary.md](2506.19037-dus-dilated-scheduling/summary.md) |
| Kang et al. 2025, *ParallelBench* | [2510.04767](https://arxiv.org/abs/2510.04767) | draft; agent-reviewed; no human review; figures private-only | [summary.md](2510.04767-parallelbench/summary.md) |
| Sakurai et al. 2026, *What makes a good unmasking policy?* | [2610.31576](https://arxiv.org/abs/2610.31576) | draft; agent-reviewed; no human review | [summary.md](2610.31576-what-makes-a-good-unmasking-policy/summary.md) |
