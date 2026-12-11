# ARR re-review, round 2: Section 3 with Appendices A and B

**Summary.**
1. Most of round 1 is fixed. Section 3 tells the registration story, and Appendix A itemizes the documents, each contrast's status, 19 deviations and the registered results left out of the main text.
2. Closure: 6 closed, 4 partly closed, 0 not closed.
3. Two new self-contradictions. "Frozen preregistration" conflicts with Appendix A, and the `tab:k28` caption gets the sign wrong for two of its three benchmarks.
4. The k = 8 fall is called a hypothesis, but the per-item files settle it. The metric change has no result beside it, and IFEval_es is wrongly described as parallel.
5. The section is honest and readable. Only the Statistics paragraph is too dense.

Lines: `03-setup.txt` (S3) and `10-appendix.txt` (App). "My check" means a point estimate from `results/cp1-main-*/items.csv`; no human has reviewed it.

## Closure

| Item | Status | Evidence |
|---|---|---|
| W1 Unvalidated detector | Partly | S3 l.82: "the registration makes that label exploratory"; RQ2 l.53 hedges the frontier ratio. The tipping-point precision bound is still missing. |
| W2 Registration account | Closed | `tab:prereg`, `tab:status`, deviation 4 ("The FLORES+ part is there too"), `tab:k28`, `tab:arm4`, `tab:cp4`. But see N1. |
| W3 Repeats in denominator | Partly | S3 l.60: "repeats included"; the k = 8 explanation is still a hypothesis (N3). |
| W4 Protocol | Partly | Caps, truncation, newline cut and bf16 are in S3 l.41–46, the rest in App C "Protocol". S3 l.48 is still wrong (N5), and the chrF++ signature is stored in `items.csv` but not printed. |
| W5 Machines | Closed | S3 "Machines and determinism"; deviation 7 lists the comparisons that cross machines. |
| W6 Cost | Partly | Both tokens-per-pass definitions are given (l.68–70). "Passes per answer" is defined only in an App F caption, and for FLORES+ S3 does not say which passes and which words passes per word counts. |
| W7 Statistics | Closed | l.78–79; l.82: "the No outcome was out of reach". |
| W8 Metric wording | Closed | l.61. |
| W9 Model confounds | Closed | Table 2 now has the NLD shares; l.39: "an equal k is not an equal dose". |
| W10 Exploratory list | Closed | App A, "Exploratory analyses". |

## New problems

**N1 BLOCKER: "frozen".** S3 l.80, RQ1 l.24 and l.68, and the `tab:contrast` caption all say "frozen preregistration". Appendix A says the header reads "draft", the approval line is "left blank", and "We cannot show a frozen version of the first experiment's file" (deviation 19). *Fix:* write "the preregistration (2 November 2026; header still 'draft', Appendix A)".

**N2 BLOCKER: the `tab:k28` caption.** "Spanish rises less than English at k = 8" is false for MGSM (+2.93) and FLORES+ (+2.37). It holds only for IFEval (−1.51) and the pooled row (−0.53). *Fix:* "The pooled and IFEval contrasts are negative at k = 8; MGSM and FLORES+ stay positive."

**N3 MAJOR: the k = 8 fall is written as a hypothesis (App l.256, l.412).** Dividing by non-repeated words (`bw_words − bw_duplicate`), my check gives a pooled contrast of +6.52, +12.15 and +9.01 at k = 2, 4 and 8. At k = 8 every benchmark is positive: +8.63, +9.90 and +8.88. *Fix:* add this row to `tab:sens`, and say that the registered rate is not monotone in word damage.

**N4 MAJOR: the metric change appears without its result.** S3 l.81 says the metric changed after the pilot. The registered metric gives +13.92 [+9.24, +18.53], but only Appendix A reports it. *Fix:* add that clause to l.81 (see the rewrite below).

**N5 MAJOR: IFEval is not parallel.** S3 l.48 says "Every item has a Spanish and an English version". App C l.657–658 says that 64 of 541 instruction lists differ, that the checkers differ, and that the scores are "not comparable". IFEval supplies most of the pooled words. *Fix:* qualify l.47 and point to Appendix C. Deviation 14 says the registered IFEval sensitivity without language and length instructions is unreported, yet it can be computed from `ifeval_core_prompt_strict`. My check gives a score difference of differences of +3.2 on 434 pairs, against +2.4 on all 491.

**N6 MAJOR: the paper gives the recall bias two opposite directions.** RQ1 l.28 says recall may be lower in English, which would inflate the contrast. App l.473 says inflection would lower recall in Spanish. *Fix:* use one sentence in S3 and RQ1: "real-word errors are invisible; recall may be lower in either language (unmeasured)."

**MINOR.**
- l.80–82 is too dense, and "family of five" reads as if it covered the two contrasts; the five are model × benchmark cells. The citation sits on "grouping-rule contrasts". Rewrite: *"Two plans governed the first experiment (Appendix A). A preregistration of 2 November set Holm-corrected tests of the rise from k = 1 to k = 4, Spanish minus English, in scores and word breaks for five model–benchmark cells, conditional on human validation of the detector, plus grouping contrasts at k = 4 \citep{vanmiltenburg2021prereg}. Before the pilot, a checkpoint plan replaced the word-break tests by one pooled contrast: Yes if its 95% interval lies above zero, No if its 90% interval lies within ±1. After the pilot we changed the metric to non-words plus splices; the registered metric gives +13.92 [+9.24, +18.53]. The contrast meets the Yes rule, No was out of reach (standard error 0.653), and without validation the label is exploratory."*
- l.62: the "so" does not follow. Write "a ratio of sums, so IFEval (the longest outputs) supplies most pooled words".
- l.59: the stated rationale conflicts with RQ2, where 98.8% of the remaining breaks are on words with no joint commit. Write "because a malformed word needs two pieces".
- l.55: add the Spanish counts (6 and 17). With them, Qwen's gap goes from 3.5 to 8.5 points, the quantity RQ3 uses.
- l.9: "not specific to one model" conflicts with RQ1's "not replications".
- App A lists the truncation sensitivity both as registered (deviation 14) and as exploratory (l.356–357).
- App l.280: "not relevant against its threshold", but word breaks have no relevance threshold.

## Consistency

- These agree across the abstract, introduction, S3, RQ1, conclusion and limitations: +7.75 [+6.50, +9.04], "fixed before the main runs … exploratory", Qwen 0.17/0.24, 27/200, 45.8/30.0, and the machines.
- **BLOCKER outside my scope:** App C l.564 says "We computed no interval for LLaDA", but `tab:contrast` prints LLaDA intervals.
- Limitations 1 says the Zipf 2.0 threshold "bound[s] false alarms". It does not: that threshold flags more words.
- Limitations 5 calls the 85.5 vs 83.5 runs "one configuration", and App D blames batch composition. The registry note says the runs also differ in code revision.

## Scores

| | R1 | R2 |
|---|---|---|
| Soundness | 2.5 | 3.5 |
| Contribution | 3.5 | 3.5 |
| Experimental design | 3.0 | 3.5 |
| Limitations | 3.0 | 4.0 |

**Would move:** the batch-identity counts (l.75) to Appendix D, leaving one clause in S3.
