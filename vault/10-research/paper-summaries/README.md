---
type: map
status: active
created: 2026-10-31
updated: 2026-10-31
author: ciro
written_by: claude-code
tags: [meta, paper-summaries]
stage: both
related: ["[[conventions]]", "[[2510.04146-performance-characterization]]"]
---

# Paper summaries

Longer study summaries of selected papers, for the research team. Each summary explains the paper's concepts from scratch, reproduces its tables and embeds its figures (cropped from the PDF, with the license stated under each one), and ends with what it means for our project.

Summaries are written in English by request of the team. This is a deliberate exception to the vault's Spanish-content rule for note bodies.

**How a summary is made**

1. An agent writes it from a full read of the PDF in `literature/pdfs/`.
2. A second agent reviews it against the paper.
3. A human reviews it. Until step 3 is done, the summary carries a "no human review yet" banner and `verified_against_pdf: false`.

Claims are labeled: `[sourced: ...]` (the paper, with section, figure or table), `[measured: ...]` (our runs, with a link), and `[hypothesis]` (our interpretation).

Summaries do not go into `10-research/papers/`, which keeps the one-short-note-per-paper convention. A short paper note, if one is wanted, should link here.

**Summaries**

| Paper | arXiv | Status | Summary |
|---|---|---|---|
| Kim et al. 2025, *Beyond Next-Token Prediction: A Performance Characterization of Diffusion versus Autoregressive Language Models* | [2510.04146](https://arxiv.org/abs/2510.04146) | draft, no human review | [summary.md](2510.04146-performance-characterization/summary.md) |
