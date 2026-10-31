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

Figures are reproduced only from papers whose license allows it (for example CC BY 4.0), with attribution under each figure.

## Summaries

| Paper | arXiv | Status | Summary |
|---|---|---|---|
| Kim et al. 2025, *Beyond Next-Token Prediction: A Performance Characterization of Diffusion versus Autoregressive Language Models* | [2510.04146](https://arxiv.org/abs/2510.04146) | draft; agent-reviewed; no human review | [summary.md](2510.04146-performance-characterization/summary.md) |
