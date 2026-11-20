# Paper outline

Plan of the TP's final paper: ACL long paper, **at most 8 pages of content**. References, Limitations, Ethical considerations and appendices do not count towards that limit. Research note: `vault/10-research/investigations/2026-11-20-acl-paper-skeleton.md`.

Status of every claim follows `AGENTS.md` ("Claims and evidence"). Nothing below has been reviewed by a human beyond the checkpoint approvals (checkpoints 1, 2 and 3 approved by Ciro). The word-break metric has no human validation (table 36 pending).

## Deliverables and rubric

The course rubric is adapted from ARR. Where each criterion is covered:

| Criterion | Where it is answered |
|---|---|
| Soundness: claims backed by evidence | §5 Results (each number with `\evidence{file}` while drafting), App. C statistics |
| Contribution: novelty vs the state of the art | §1 contributions, §2 related work (condensed survey) |
| Experimental design: baselines, ablations, analysis | §4 setup (AR anchor, top-k, threshold, PARD), §5.2 grouping ablation with placebo, §6 analysis |
| Limitations (mandatory) | `Limitations` section (unnumbered, before references) |
| Presentation: clear writing, ACL format | official template `acl.sty` @ `d5adc82`; figures regenerated from `results/` |
| Reproducibility: repo with code and data | App. E (repo, commits, HF dataset with per-item rows, commands) |

The **survey** was already delivered (separate, earlier deliverable); §2 can draw on it but is written for this paper.

## Sections, page budget, evidence

| § | File | Pages | Main claim (draft) | Evidence | Status |
|---|---|---|---|---|---|
| Abstract | `00-abstract.tex` | — | — | — | write last |
| 1 Introduction | `01-introduction.tex` | 1.5 (with teaser; raised from 1.0 after review 3) | Planners were tested in English only; 33.4% vs 5.9% multi-token words (Qwen2.5); at k = 1 Fast-dLLM v2 already trails in Spanish (MGSM 61.5 vs 76.5; 2.4 vs 0.1 breaks/100), so planner vs model is the central question; RQ1-RQ3 | `checkpoint-0/tables/35.md`, `checkpoint-3/tables/table39.md`, `checkpoint-1/plots/data/word_breaks_per_cell.csv` | draft 4 (teaser Fig. 1, prior-work gap: Fayyaz, ParallelBench, PARD; structure from Luciano: LLMs good -> AR slow -> dLLMs -> worse in Spanish (MGSM gap 21 vs 3.5 AR) -> what we test -> findings), not reviewed |
| 2 Related work | `02-background.tex` | 0.75–1.0 | Positioning | `literature/README.md`; read each paper | to research |
| 3 Planners and word breaks | `03-framework.tex` | 0.75 | Planner = count rule × grouping rule; word-break metric; L2R reference | ADR-0001, ADR-0014, spec-final §2.6; checkpoint 4 preregistration §2 | draft 1 written 2026-11-20 (§3.1–3.2), not reviewed; §3.3 pending |
| 4 Setup | `04-setup.tex` | 1.0 | Fast-dLLM v2 7B, L4, batch 16; MGSM / FLORES+ / IFEval es-en; paired bootstrap; preregistered | `specs/comparison_experiment/worker/prompt-final.md`, `spec-final/preregistration.md` | sourced from our specs |
| 5.1 Breaks vs parallelism (RQ1) | `05-results.tex` | 0.75 | k = 1 → 4: +7.75 [6.50, 9.04] more breaks/100 words in es than in en (label Yes); confound: repetition-loop samples at k = 4 are 28.3% es / 16.7% en (0.2% / 0% at k = 1) | `checkpoint-1/tables/table37.md`, `plot30-*` | measured, metric unvalidated |
| 5.2 Grouping ablation (RQ2) | `05-results.tex` | 0.75 | At k = 2, es breaks/100 (MGSM + IFEval, IFEval exclusion): co-reveal 8.83, one-per-word 3.91, random-paced 7.49, no-adjacent-pair 5.33, shifted-boundary (placebo) 8.65; scores barely move. RESULT.md headlines (9.07 / 4.70 / 8.05 / 5.76 / 9.18) are without the exclusion | `tables/grouping-arms.tex` from `checkpoint-3/plots/data/cells.csv` | measured, descriptive |
| 5.3 Frontier, PARD, AR anchor | `05-results.tex` | 0.75 | At similar forwards/token (MGSM es 0.57 PARD vs 0.59 threshold), PARD − threshold τ 0.9: es +11.5 pp [3.5, 19.5], en +10.5; en − es gap 21.0 (threshold) → 20.0 (PARD) vs 3.5 (Qwen); PARD en 83.5 > Qwen 79.0 | `checkpoint-3/tables/pard_vs_threshold.md`, `table39.md`, `plot33-frontier.png` | measured, descriptive; cross-VM |
| 5.4 Planner vs model | `05-results.tex` | 0.75 | Q1 / Q2 on FLORES+, decomposition G(PARD) = interaction + G(L2R) | checkpoint 4 (not run) | **pending** |
| 6 Analysis | `06-analysis.tex` | 0.5–0.75 | Breaks by co-revealed pieces; first divergence (if CP4 shows an effect) | `checkpoint-3/plots/plot34-breaks-by-bin.png`; CP4 §8 | measured / pending |
| 7 Conclusion | `07-conclusion.tex` | 0.25 | — | — | write last |
| Limitations | `08-limitations.tex` | (free) | list in the file | RESULT.md files, CP4 prereg §11 | to write |
| Ethical considerations | `09-ethics.tex` | (free) | compute, licenses, AI use | `COST.md` files | to write |
| Appendices | `appendix.tex` | (free) | metric, PARD, stats, full tables, reproducibility, AI use | `reports/experiment_1/` | to write |

Total budget for the main text: about 7.5–8 pages. Two or three figures in the main text at most; the rest go to the appendix.

## Figures and tables (candidates)

Rendered for the paper at column width (3.03 in) or text width (6.3 in) by `figures/make_figures.py` from committed CSVs, and Fig. 2 in TikZ (`figures/planners.tex`); see `figures/README.md`.

| Paper | Candidate | Source data |
|---|---|---|
| Fig. 1 (§1, teaser) | Dumbbell: MGSM and IFEval score es vs en for Qwen2.5 AR, k = 1, threshold, PARD; gap in points | `figures/fig-teaser.pdf` (done) from `checkpoint-3/plots/data/cells.csv` |
| Fig. 2 (§3) | Diagram: one block, which positions each rule reveals (illustrative) | `figures/planners.tex` (done) |
| Fig. 3 (§5.1) | Word breaks vs k, es vs en, pooled | `figures/fig-breaks-vs-k.pdf` (done) from `checkpoint-1/plots/data/word_breaks_per_cell.csv` |
| Fig. 4 (§5.3) | Score vs forwards per token (frontier) | `figures/fig-frontier.pdf` (done) from `checkpoint-3/plots/data/cells.csv` |
| Fig. 5 (§5.4) | Q1 / Q2 forest plot, or model vs planner bars | checkpoint 4 (pending) |
| Tab. 1 (§5.2) | Grouping arms at k = 2 and 4: breaks and scores | `tables/grouping-arms.tex` (done) from `checkpoint-3/plots/data/cells.csv`; checked against both RESULT.md |
| Tab. 2 (§5.3) | AR anchor vs Fast-dLLM v2 cells | `checkpoint-3/tables/table39.md` |

## Audience

NLP researchers who know masked diffusion LMs only in outline: no tutorial on transformers or tokenization, but define planners, block decoding and the word-break metric (Franco, 2026-11-20).

## Open questions for the team

1. Working title (in `main.tex`).
2. Does checkpoint 4 go in as §5.4, or does it become the paper's central result? It depends on tonight's run.
3. Author order.

## Intro review (2026-11-20) and what draft 5 did

Review pasted by Franco (soundness 3/5, excitement 3.5/5). Not reviewed by a human after the changes.

| Point | Change in draft 5 | Still open |
|---|---|---|
| W1 RQ3 unanswered, most of the gap at k = 1 | New paragraph: 15.0 of 21.0 points already at k = 1; threshold adds +6.0 [-1.5, +13.5] (`tables/gap-contrast.md`, paired bootstrap over 200 MGSM pairs, both cells checkpoint 1) | CP4 (L2R) for the planner/model split; title still about planners (team to decide) |
| W2 examples from k = 4 degenerate text | Replaced by *desay* for *desayuno* at k = 2 co-reveal, pieces `des` + `ay` in forward 20 (mgsm-es-0000, `results/cp1-main-mgsm/metrics/broken_words@2/*-k2-b16-s0.jsonl`; prompt says "desayuno") | Same answer has *magar* for *magdalenas*, missed by the detector (Zipf 1.64): candidate for the metric appendix |
| W3 no CI for 20 vs 3.5; cross-VM | Kept as point estimates with `\pending` for the paired CI; cross-VM and check d (4/48 es, 14/48 en identical B = 16 vs 1) noted in §4 and Limitations comments | PARD vs AR paired CI needs checkpoint 3 `items.csv` (HF dataset, gated: this machine's HF account has no access) |
| W4 detector unvalidated | RQ1 finding cites the AR's Spanish rates (0.05 MGSM, 0.14 IFEval, table39) | Table 36 |
| W5 RQs vs findings | RQ3 reworded ("how much of the gap can a planner remove, and how much belongs to the model?"); the PARD finding answers it | |
| W6 PARD beats k = 1 | In RQ3: point estimates above k = 1 in both languages with about half the forwards; "suggests" order matters | Paired CI PARD vs k = 1 (needs checkpoint 3 items) |
| Q1 adaptation data | "its block-diffusion objective or its adaptation data" | |
| Q2 why k = 1 and not L2R | Caption says k = 1 commits the most confident position; L2R is CP4 | |
| Q3 similar compute within or across languages | "within each language" | |
| Q4 one pair, one model | Limitations comment: no claim about higher-fertility languages in general | |
| Minor | "needs its own forward pass"; "chosen independently from their marginals"; caption "for all three decoding rules we test"; MGSM-only numbers in the k = 1 paragraph; 33.4% marked as tokenizer on human text; system named next to each Wu et al. citation; "will be released"; (1)+(2) cut to one sentence, controls moved to §3 | Length: still ~1.5 columns + teaser; final page budget to agree |

### Review 2 of the intro (2026-11-20) and what draft 6 did

| Point | Change in draft 6 | Still open |
|---|---|---|
| W1 "most of the gap" not supported at 95% | "A 15-point gap is already present at one token per step"; threshold's +6.0 [-1.5, +13.5] called an exploratory contrast; "our data cannot say how much parallel commits add" | |
| W2 detector misses single-token truncations | Intro and §3.2: the detector is conservative, *Cl* for *Claro* not counted (Qwen2.5: Claro = Cl + aro); `\todo` to count single-token truncations per cell and by grouping rule | Measurement (question 1) |
| W3 *cuánt* not co-revealed (forwards 33, 35) | Said in the intro | |
| W4 RQ3 asked more than answered | RQ3 = "Can a better planner close the Spanish gap?"; the planner/model split is a draft-only pending pointing to §5.4 | CP4 |
| W5 causal wording in RQ2 | Numbers instead: 8.83 to 3.91, below pace-matched 7.49 and adjacency 5.33, placebo 8.65 | |
| W6 "order matters" across VMs, no CI | Only "point estimates above k = 1 at half its forward passes" | Paired CI (HF access) |
| Q2 k = 1 order | "Since k = 1 commits in confidence order, not from left to right, the rest may come from the order of the commits or from the model" | |
| Minor | Plain citation for one-pass-per-token; "as noted"; caption "the three decoding rules shown"; H-001 in prose ("if, as we hypothesize"); percentages only; desayuno = des + ay + uno, `uno` never written; "first MGSM item"; prior-work paragraph moved to §2 (one sentence left), method details moved to §4 | Length: ends at ~85% of page 2 left column (about 1.5 columns + teaser) |

### Review 3 of the intro (2026-11-20) and what draft 7 did

| Point | Change in draft 7 | Still open |
|---|---|---|
| W1 order hypothesis vs PARD's 20-point gap | RQ3: "PARD still commits several tokens per step; a one-token left-to-right reference isolates the order (§5.4)" | CP4 |
| W2 "Not with the planners we test" | "Not PARD, the best planner we test on MGSM"; plus "in point estimates, no planner we test brings the MGSM gap below the 15 points of k = 1, except at k = 8, where both languages fall below 8%" (cells.csv: gaps 17.5-22.5 at k = 2, 25.5-29.5 at k = 4, 4.5-7.0 at k = 8); Table 1 gets an MGSM gap column (question 1) | Paired CIs (HF access) |
| W3 "barely move" | "change little and without a consistent direction (MGSM +4.5, IFEval -0.4)" | |
| W4 "conservative" | Intro: "Our detector misses truncations to one token" (false negatives only); §3.2 keeps the definition-level statement | |
| Q2 same item under threshold | Not checkable here: only the k = 2 per-word rows of checkpoint 1 are local; the threshold rows are in the HF dataset | Look for a threshold example once the rows are available |
| Minor | "determines what the speed-up costs in quality"; *cuánt* sentence moved to a comment (n = 1); contribution sentence before the RQs (factorization, controls, preregistered compute-counted comparison); budget raised to 1.5 pages | Truncation `\todo`: if not measured, the detector sentence already stands alone |

### Review 4 of the intro (2026-11-20) and what draft 8 did

- W1: the order sentence moved to the k = 1 paragraph and now holds with or without checkpoint 4 ("isolating the order requires a reference that commits one token per step from left to right"); its pointer to §5.4 is draft-only (`\ifdraft`).
- W2 (floor/ceiling effects on absolute gaps): `\todo` in §5.3; the intro already excludes k = 8.
- RQ3 bullet compacted to the proposed wording, with "in point estimates" on the 20 vs 3.5 gap; PARD vs k = 1 moved to a §5.3 comment.
- Contribution sentence: "We contribute this factorization with its controls, and a preregistered comparison across two languages with forward passes counted in the decoding loop."

### Intro checklist before switching to `\draftfalse`

1. `\todo` single-token truncations: measure, or delete the marker (the detector sentence stands alone).
2. `\pending` table 36: delete when validated or at submission (the prose already says "not human-validated").
3. `\pending` paired CIs PARD vs AR and PARD vs k = 1: compute (needs checkpoint 3 `items.csv` from the HF dataset) or keep "in point estimates".
4. Checkpoint 4: if it lands, add the RQ3 split and drop the `\ifdraft` around the §5.4 pointer; if not, make sure `sec:res-cp4` is not referenced in the final build (`grep -rn res-cp4 sections/`).
