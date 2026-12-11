# R3: whole-paper review, experimental rigor and reporting (ARR form)

The content runs to about 14 pages against the 8-page limit. I review it as written; my cuts are in §4.

## 1. Paper Summary

The paper asks how the decoding rule ("planner") of diffusion LMs affects word form and accuracy in Spanish compared with English. It uses Fast-dLLM v2 7B with its AR source Qwen2.5-7B-Instruct as control, on paired MGSM, FLORES+ and IFEval items; NLD-3B and LLaDA-8B are secondary. A new, unvalidated detector counts "word breaks". Claims: (i) under confidence order, Fast-dLLM v2 breaks 2.36 Spanish words per 100 at one token per step (0.14 English; AR 0.17/0.24). Four tokens per step multiply both rates by a similar factor, so the Spanish-minus-English rise is +7.75 [+6.50, +9.04] (registered, labelled exploratory); under Threshold it is +0.16. (ii) Frontier planners (L2R, PARD) bring Spanish breaks near the AR level. A word-aware grouping rule lowers breaks against a placebo, and out-of-order commits are a hypothesized second mechanism. (iii) The Spanish MGSM gap is mostly present under L2R and is 10 to 15 points wider than Qwen2.5-7B's; NLD-3B's gap does not detectably change between modes. (iv) An eleven-language study and a LoRA pilot are inconclusive.

## 2. Summary of Strengths

1. A new, useful question (dLLM word form outside English), measured directly with paired items in two languages.
2. Good controls: the AR source as anchor, the same weights in both modes, a placebo and a count-matched control, and Makarov et al.'s order × parallelism square in Spanish.
3. Unusually transparent reporting: deviations (App. A), the machine of each cell (Table 4), the false-alarm floor, an exposure decomposition, sensitivities (Table 15). The number checker passes on 4,021 entries.
4. Mostly careful null wording (Sec. 7: "intervals that cannot exclude a loss count against reading 'no loss' as equivalence").
5. The k = 1 confidence cell is the setting of Fast-dLLM v2's own quality tables (threshold 1, their Sec. 4.1).

## 3. Summary of Weaknesses

**W1. The title, abstract and conclusion claim more than the results show, including comparisons the paper says cannot be read.**
- The title says parallel decoding breaks more Spanish words. The results put the excess at one token per step. The Threshold contrast is +0.16 [−0.20, +0.49], and the two multiplicative factors have a ratio of 1.05 [0.64, 1.67]: "the larger Spanish rise is what its higher rate at k = 1 gives" (Sec. 4). The title holds only because "parallel decoding" is redefined as confidence-ordered decoding (l. 49–51), one token per step included. Readers will take "parallel" to mean several tokens per step.
- Section 3 (l. 369–372) and Limitation 1 say "the frontier planners against Qwen2.5-7B, PARD against L2R on FLORES+, Threshold against one token per step" cannot be read without human labels. The abstract states two of them as findings ("+0.16"; L2R "at the level of the autoregressive source model … PARD … above it"). The conclusion repeats them, and Section 5 has the heading "L2R reaches the AR level".
- The abstract tags +7.75 "(fixed before the main runs)" without "exploratory".
- "Causes": only the same-word cause is tested by intervention, post hoc at k = 2 (Deviation 5); order is a hypothesis confounded with confidence and machine. "Remedies": ONE-PER-WORD shows no detected accuracy change. On the same machine, PARD commits 1.76 (MGSM) and 1.47 (IFEval) tokens per pass at 0.21 and 0.38 breaks, against 1.81 and 3.91 for ONE-PER-WORD.
- In the conclusion, "on two machines" reads as a replication.
- *Fix:* retitle around confidence-ordered commits, take the near-floor comparisons out of the abstract and conclusion, and add "exploratory" next to +7.75.

**W2. The instrument is unvalidated, and the sheets drawn to validate it were never labelled.** The registered precondition (precision and recall of 0.80) is unmet: "No sheet is labelled" (App. B), a month after the sheets were drawn. The detector differs by language. It checks 88.0% against 55.5% of multi-token words, and on fluent Qwen2.5-7B text it flags 0.48 Spanish against 3.91 English words per 100 multi-token words. On FLORES+, breaks are counted on the first line, and the preamble share differs within the main contrast (Spanish 7.8% at k = 1, 31.2% at k = 4; Table 19).
- *Fix:* label the sheets, adding flagged words from the L2R, PARD and Qwen2.5-7B cells. Print 20 random flagged words per cell. Recompute the FLORES+ breaks on the translation line.

**W3. The order claim compares cells across machines, and an unexplained 12-point discrepancy sits in the confidence cells.** Confidence cells ran on VM1, frontier and AR cells on VM2. So the order effects of Table 4 (−2.13 breaks; +7.25 and +8.50 points) cross machines. The only replicate is within VM2, and the planned rerun "does not rerun Threshold" (Table 7). Outputs are very sensitive to numerics. Only 4 of 48 Spanish Threshold outputs match between batch sizes 1 and 16 (Table 22), and the runs keep finished rows, unlike the official decoder. English Threshold scores 73.0 against Makarov et al.'s 84.8 at the same window, while the frontier cells are only 3 to 4 points below their numbers. An artifact of the confidence-order path, from the implementation or the machine, therefore remains a live explanation for part of the order effect.
- *Fix:* rerun Top-k at k = 1 and Threshold on VM2 at the same code revision (a few L4 hours by Table 29), and run Threshold at batch size 1 on English MGSM.

**W4. The registration protects little, and selective reporting is not ruled out.** The decision rule, metric, detector version, grouping dose and L2R/PARD plan were changed or written after data existed (Deviations 1, 3, 5, 16). The plans sit in a private repository, four of six are headed "draft", and an AI assistant drafted them. For registered questions that go unreported, "We did not run or did not report them" (Deviation 15). No word-form claim is confirmatory, yet the main text is full of "registered" and "approved on 2 November" asides that signal otherwise.
- *Fix:* say once, at the start, that the study is exploratory; move the bookkeeping to App. A; list which registered analyses ran but go unreported.

**W5. The scale and dose of the headline contrast.** The registered contrast is additive, so a shared multiplicative factor plus a higher Spanish baseline is enough to make it positive. At k = 4, a sub-block of 8 forces low-confidence commits. At k = 8 the sign flips because repetition loops fill the denominator (Tables 9, 15). That explanation is never tested, although dividing by the non-repeated words would test it.
- *Fix:* report breaks per 100 non-repeated words and per 100 checked multi-token words, and give the additive and multiplicative contrasts side by side.

**W6. The accuracy claims depend on unvalidated extractors and n = 200, and "parallel" shifts meaning.**
- The extra gap is +15.0 or +10.0 depending on the extractor, driven by Qwen2.5-7B English (79.0 against 89.5; Tables 5, 20). Spanish number formats ("1.200", "3,5") are unchecked.
- Section 6 says the gap "is not mainly a cost of parallel commits", using PARD − L2R. Yet under the paper's own definition, Threshold − Top-k at k = 1 costs Spanish −9.5 [−16.0, −3.0] against −3.5 in English (Table 4).
- Section 5 reads the interaction as "−8.5 … in Spanish, and smaller in English with an interval that reaches zero", which contrasts significance rather than testing a difference.
- The NLD-3B null allows +5.5, a third to a half of Fast-dLLM v2's extra gap.
- *Fix:* hand-label the roughly 80 outputs where the extractors disagree, and test differences between languages directly.

**W7. The paper does too much, and its main result is hard to find.** RQ4 is inconclusive by its own account: "eight of the nine" counts point estimates, the ten-language Pearson interval includes zero, tokens per pass correlate +0.96 with AR accuracy, both fine-tune checks fail, and the lower-τ control is missing. The abstract lists numbers with no takeaway, and almost every paragraph mixes the result, its interval, the machine and the registration status.

## 4. Comments, Suggestions and Typos

**Cuts to reach eight pages, in priority order:**
1. Remove Section 7 (fine-tune as a separate paper; eleven languages as one appendix paragraph), with the "Training for parallelism" paragraph of Section 2.
2. Move the registration narrative to App. A: Sec. 3 "Registration", Sec. 4 "Test and registration", the inline asides, and the caption sentences of Tables 3 and 5.
3. Cut Section 6 down to Table 5 and two paragraphs; move the conversion hypotheses and the preamble rescoring to the appendix.
4. In Sections 4 and 5, move to the appendix: exposure and coverage, the loop and cap sensitivities, the out-of-order counts, and "Tokens per pass under PARD". Merge "Relation to earlier work" into Section 2.
5. Shorten the intro findings to three bullets without intervals, and turn Table 2 into two sentences.

**Figures and tables.**
- Add a figure for RQ2: all planners and the AR anchor, both languages, marked by machine. Figure 2 shows confidence order only.
- Fig. 2a lacks intervals at k = 2.
- Fig. 1 uses NLD-3B. Name its "search rule".
- Table 4: tokens per pass are for MGSM only; say so in the header.
- Table 5: the standard-extractor gaps lack "+" signs.
- Table 6: the time of 0.86 belongs to the merged copy, which differs from the evaluated M2 on 77 of 200 outputs; the evaluated M2 takes 1.24.
- Sec. 4: "(998 of 1,625)" reads as 998 removed, but Table 15 shows that 998 were kept.

**Wording and references.**
- "One token per step" means Top-k at k = 1 in one place and L2R in another (abstract).
- Fix "Team et al." (NLLB Team), Biderman et al. dated 2026, and "rest:200".
- Threshold at 0.9 is Fast-dLLM v2's speed setting, not its quality default.
- Missing references: CoDiLA (Hersche et al., 2026), which names multi-token words as where independence breaks; LSP (Li et al., 2026), which aligns commits to delimiters to avoid committing mid-word; Mask-Predict (Ghazvininejad et al., 2019), on repetitions; and Xu and Cai's sub-block result for Fast-dLLM v2 (6.13% to 13.65%), which bears on Limitation 2. The positioning is otherwise fair.
- The released check report names team members. Anonymize it.

## 5. Scores

- **Soundness: 2.5.** +1 with labelled sheets (precision ≥ 0.8 in both languages), the confidence cells rerun on VM2, and an abstract limited to comparisons the paper can read.
- **Excitement: 3.** +1 with one story (commit order, not parallelism), backed by the k = 1 within-word order arms that App. E proposes.
- **Overall Assessment: 2.5.** +1 with the above and the cuts.
- **Reproducibility: 3.5.** The paper specifies settings in detail, but it has no release statement, and outputs depend on machine and batch.
- **Reviewer Confidence: 4.**

## 6. Limitations and Societal Impact

The section is thorough and candid. Missing items:
- the gap between the title and the definition of parallel decoding;
- the cross-machine confound and the Makarov discrepancy, taken together as a threat to RQ2;
- the first-line cut in the FLORES+ break rates;
- greedy decoding only;
- one main model behind RQ1 and RQ2.

There is no statement on societal impact. Speedups evaluated in English that hide worse output in languages needing more tokens per word are a fairness issue worth a paragraph.

## 7. Ethical Concerns

There are no serious concerns. The PDF gives no licences for the benchmarks (Bactrian-X is non-commercial), the translated GSM8K or the models, and no plan for releasing code or data. AI assistance is disclosed for drafting the plans and running jobs, but not for writing or the analysis code. For the planned labelling, say who the labellers are and how they are paid.

## 8. Questions for the Authors

Questions marked * could change my scores.

1. \* Are the sheets labelled? What are precision and agreement per language?
2. \* What differs between VM1 and VM2 (driver, libraries, code revision)? Can you rerun Top-k at k = 1 and Threshold on VM2?
3. \* Why does English Threshold score 73.0 against 84.8? What does the official decoder give at batch size 1 on these items?
4. \* Which registered analyses in Deviation 15 ran but go unreported?
5. What are the FLORES+ break rates on the translation line at k = 1 and k = 4, and the break rates per 100 non-repeated words at k = 4 and k = 8?
6. What do human labels say about the extractor disagreements, and how many Spanish outputs use "1.200" or "3,5" formats?
7. At k = 1, how many Spanish breaks fall on words whose right neighbour was committed before their last piece (Fig. 1)?
8. How do ONE-PER-WORD and PARD compare on VM2 at matched tokens per pass?
