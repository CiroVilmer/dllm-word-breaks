# Comparison experiment: plots and tables (decision point 5)

> Orchestrator phase of issue #14; follows files 01–04. Created 2026-11-02 by Claude Code, from the two reviewers' minimal sets (`../drafts/review-e0-e2-v1.md`, `../drafts/review-e3-v1.md`) and the papers' figures. Status: **[decided: Ciro, 2026-11-02]** ("sí, me parece bien").
>
> **The spec-writer must:**
> - draw each item as an empty shell before any run (title, axes or columns, the question it answers, the result that means yes or no);
> - generate every item by script from **one results CSV with fixed columns** that every run writes (issue #14, Juan's comment).

## E0

| ID | Type | Content | Answers | Style source |
|---|---|---|---|---|
| T0.1 | Table | Tokenizer × language: tokens per word, % of words with ≥ 2 tokens; on FLORES references and AR outputs | Q0.1 | Fayyaz 2610.25835 Table D.1 |

## E2: dLLM vs AR, quality, speed and cost, es vs en

| ID | Type | Content | Answers | Style source |
|---|---|---|---|---|
| T2.1 | Table | Pair × benchmark × language: dLLM score, AR score, Δ, es−en contrast with 95% CI, truncation %, words per item, language fidelity, broken words per 100 words | Q2.1 | reviewer E0/E2 |
| F2.1 | Plot | Quality vs speed at batch 1: x = seconds per item (log), y = score. LLaDA and Dream: a line through their two speed points; Fast-dLLM v2 and Nemotron: one point each (τ = 0.9 only, `03-models.md` §2); the AR is a point. Panels benchmark × language | Q2.1, Q2.3 | LLaDA 2502.09992 Fig. 5; Lafa 2610.28559 Fig. 8; TiDAR 2511.08923 Fig. 4 |
| F2.2 | Plot | Throughput vs batch: x = batch (log2) up to OOM, y = output words/s (tokens/s as a secondary panel). dLLM vs AR per pair, es and en; Fast-dLLM v2 cache on/off; crossover band and OOM marked | Q2.4 | Kim 2510.04146 Fig. 4; Peng 2510.18480 Fig. 2; Fast-dLLM v2 Fig. 5 |
| F2.3 | Plot | Latency vs output length at batch 1 (forced lengths): stacked prefill/decode for AR and block models, total for full-canvas models; per word and per token | Q2.3 | Kim Fig. 1 and Fig. 3 |
| F2.4 | Plot | Short vs long prompt interaction: x = 0-shot / 8-shot, y = dLLM/AR time ratio per problem, one line per language, panels per pair; accuracy in a second row | Q2.9 | new (Peng §5.1 and Kim Fig. 1 vary prompt length in English only) |
| F2.5 | Plot | Language cost decomposition (forest): es/en ratios with CI of tokens per word, forward passes per token, forward passes per item, per dLLM | Q2.2 | Fayyaz Fig. D.1 |
| F2.6 | Plot | Roofline on the L4: x = arithmetic intensity, y = achieved FLOP/s; points per model × phase (AR prefill, AR decode, dLLM forward), L4 memory and compute roofs | full story (kept by Ciro) | Kim Fig. 2; Peng §5.2 |
| T2.2 | Table | Cost at B = 1 and B = max: s per item p50/p95, words/s, tokens/s, FLOPs per word, peak memory (allocated, reserved), GPU-kernel share, OOM batch | Q2.3, Q2.4, Q2.6 | reviewer E0/E2 |
| F2.7 | Plot | Estimated straggler waste: x = batch, y = wasted forward fraction; dLLM vs AR, es and en (from batch-1 traces) | Q2.5 (descriptive) | BlockServe 2607.08930 Fig. 4 |

## E3a: parallelism and published planners

| ID | Type | Content | Answers | Style source |
|---|---|---|---|---|
| F3a.1 | Plot | Score relative to each language's k = 1 vs tokens per step (k = 1, 2, 4, 8); es and en lines with bootstrap bands; panels model × benchmark | Q3a.1 | ParallelBench 2510.04767 Figs. 3, 7 |
| F3a.2 | Plot | Broken words per 100 words vs k, es vs en, stacked by type (non-word, splice, duplicate) | Q3a.2 | new |
| T3a.1 | Table | Per model × benchmark: DiD at k = 4, CI, Holm-adjusted p, smallest detectable effect, decision label (yes / no / reverse / inconclusive) | Q3a.1, Q3a.2 | reviewer E3 |
| T3a.2 | Table | Validity per language × cell: TPF (content and raw), truncation, parse failures, exposure (% of multi-token words co-committed), % crossing a block or sub-block edge | Q3a.3, validity | reviewer E3 |
| F3a.3 | Plot | Planner frontier: x = forward passes per output word (and seconds per item once timing exists), y = score; one curve per planner; panels model × language | Q3a.4 | Sakurai 2610.31576; Fast-dLLM v2 Fig. 4 |
| T3a.3 | Table | Forward passes needed to reach 90/95/98% of each language's k = 1 score, per planner × language; Spanish regret of the English-chosen planner with CI | Q3a.4, Q3a.5 | Sakurai Table 27 |

## E3b: what gets committed together

| ID | Type | Content | Answers | Style source |
|---|---|---|---|---|
| F3b.1 | Plot | Forest plot, k = 4: each arm's paired difference vs `co-reveal`, on broken words per 100 words and on score; es and en; one panel per model family | Q3b.1–Q3b.3 | reviewer E3 |
| T3b.1 | Table | Arm validity: realized TPF, shortfall rate, extra forward passes from the shortfall | validity | reviewer E3 |
| T3b.2 | Table | Qualitative examples: broken words per arm with the commit step of each piece (for the paper; no decision value) | illustration | ITA 2610.16516 |
