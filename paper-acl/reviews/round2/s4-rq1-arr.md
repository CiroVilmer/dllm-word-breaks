# Section 4 (RQ1), ARR reviewer, round 2

**Summary.**
1. The framing is fixed: a descriptive question (L5), the rule with its unreachable No (L9, L23), the exploratory label in place (L24), and the relative scale beside the additive one (L25–27).
2. Round 1: six weaknesses closed, two partly closed, none open.
3. New MAJOR: the English rates at k = 1 and under Threshold sit at the AR false-alarm level, yet four ratios (L25, L81, L83–85) use them as denominators.
4. New MAJOR: the registered k = 8 reversal is only pointed to, and Figure 2(b), which shows Threshold costing Spanish accuracy, is never cited.
5. Honest and mostly readable, but the registration bookkeeping repeats Section 3.

Lines are those of `material/04-rq1.txt`. Reviewer arithmetic uses registry values only and no human has reviewed it.

## Closure of round-1 items

| Item | Status | Evidence |
|---|---|---|
| W1: the contrast is not a mechanism test | Closed | L5 "Section 5 asks why"; L9, L23, L24; L25–27 relative scale; L29 non-co-committed breaks |
| W2: fragility denominator and shares | Partly | L80 k = 4 shares; "upper bound" removed; L83 per-checked; L86 confound. No intervals; see N1, N4 |
| W3: "pays in passes instead" | Partly | Deleted, but the Threshold accuracy cost is now unstated (N3) |
| W4: other models | Closed | L73–75; Table 3 columns and caption; NLD FLORES+ row dropped |
| W5: detector bias | Closed | L19 AR level, L28 recall, new title |
| W6: robustness of the probe | Closed | L63–64 |
| W7: registration documents | Closed | L8, L24, Table 3 caption, Appendix A |
| W8: task scores | Closed | L67–71 |

## New problems

**N1 (MAJOR). Ratios against an English false-alarm level.**

The English rates at k = 1 do not rise above the AR level:

- Per 100 words: 0.14 for FDv2, against 0.24 for the AR model (L19).
- Per 100 multi-token words: 3.58 [2.30, 5.17] at k = 1 and 3.61 under Threshold, against 3.91 for the AR model (`c2.pooled.qwen.en.permulti`, Appendix B). Spanish is at 8.13, against 0.48.

So four readings divide by a level the detector reaches on fluent English:

- the English ×4.28 (L25);
- the per-multi ratio of 2.3 at k = 1 (L81);
- the per-checked ratios 1.33 and 1.32 (L83);
- the "below one" ratios of L2R and PARD (L85).

Net of the AR levels, English has no excess at k = 1, and the per-multi ratio at k = 4 is about 2.7 [(45.79 − 0.48) / (20.42 − 3.91)], not 2.2. This assumes the AR level carries over to FDv2's outputs. L84 ("an excess of similar size … at one token per step") does not follow, and "similar" has no interval.

*Fix.*
- After L19, add: "FDv2's English rate at k = 1 does not exceed the AR level (0.14 against 0.24 per 100 words; 3.58 against 3.91 per 100 multi-token words), so English ratios with k = 1 in the denominator start from the false-alarm level; the additive contrast cancels a floor that does not change with k, a ratio does not."
- Replace L84 with: "Most of the factor is exposure; we read fragility only at k = 4, since the English rates at k = 1 and under Threshold do not exceed the AR level."
- Say the same at L85.

**N2 (MAJOR). The registered k = 8 secondary.**
L64 says only "the k = 8 results are in Appendix B". In that appendix the contrast is −0.53 [−1.00, −0.03], the Spanish rate (1.91) falls below its k = 1 value, and 80.3% / 77.5% of samples are loops.

*Fix.* Replace the clause with: "at k = 8, where 80.3% and 77.5% of samples are loops whose repeats enter the denominator, the registered secondary contrast is −0.53 [−1.00, −0.03]; we do not read it as a result about word form (Appendix B)."

**N3 (MAJOR; residual of W3). Figure 2(b) is never cited.**
The Introduction, the Conclusion and Limitation 2 use +0.16 to scope +7.75 to forced parallelism. But from k = 1 to Threshold, MGSM accuracy changes by −9.5 [−16.0, −3.0] in Spanish and −3.5 [−7.5, +0.0] in English, a difference of −6.0 [−13.5, +1.5] (`sq.parconf.*`, exploratory, H2 pending).

*Fix.* Add to the scores paragraph: "Under Threshold, Spanish MGSM accuracy falls 9.5 points from k = 1 and English 3.5 (difference −6.0 [−13.5, +1.5]; Figure 2b, Section 5): Threshold keeps word form near k = 1, and we cannot say it keeps the accuracy gap."

**N4 (MINOR). The decomposition is implicit.**
L80 defines exposure, and its two shares give a ratio of 7.7. L84's "therefore" uses 17.4 / 1.42 = 12.3, which also contains detector coverage: 88.0% against 55.5% of multi-token words are checked, a factor of 1.59.

*Fix.* Write "17.4 ≈ 7.7 (multi-token share) × 1.59 (share checked) × 1.42 (per checked word)" and call the middle factor detector coverage.

**N5 (MINOR). Threshold runs at a smaller dose.**
L65 compares Threshold only with k = 1. In Figure 2(a), top-k with k = 2 has 8.66 Spanish breaks at 1.87 tokens per pass, against 2.53 for Threshold at 1.59. On MGSM, Threshold also gives the two languages different tokens per pass (1.71 vs 2.44).

*Fix.* Add both facts in one descriptive sentence.

**N6 (MINOR). Consistency with the neighbours.**
- +0.16 is "the contrast with k = 1" (L65), "the same contrast" (Introduction l.24) and "the rise" (Conclusion l.5, Limitations l.11). Use "the difference of the two rises from k = 1 to Threshold" everywhere.
- Section 5 l.117 cites a "language gap in forward passes (Section 4)" that Section 4 no longer reports.
- Section 5 l.103 drops "in absolute terms".
- Section 3 l.9 says that LLaDA "checks that the effect … is not specific to one model", against L75 "Neither is a replication".
- These values agree across the abstract, the Introduction, Sections 3–4, the Conclusion and the Limitations: 2.36 / 0.14, +7.75 [+6.50, +9.04], 0.17 / 0.24, SE 0.653, 12.0%.

**N7 (MINOR). Readability.**
"Two facts" has eleven sentences. L22–24 put registration bookkeeping between the contrast and its reading, and Section 3 already says the same.

*Fix.* Keep one sentence: "It meets the registered Yes rule, which at a standard error of 0.653 could not have returned No; the label is exploratory because the detector is unvalidated (Appendix A)."

**N8 (MINOR). Small additions.**
- Give the pair counts of the sensitivities (998 and 670 of 1,625).
- Give the English rate at k = 2 (0.43).
- In the Figure 2 caption, say that the Spanish Threshold interval [2.27, 2.82] is also hidden by its marker.

**Move or cut:**
- L81 → Appendix B.
- The pooling clause of L24 → Appendix A.
- "Two other models" → its first and last sentences.

## Scores (this section)

| Criterion | R1 | R2 | Reason |
|---|---|---|---|
| Soundness | 2.5 | 3.5 | Framing, denominator and "passes" fixed; N1–N3 remain |
| Contribution | 3.0 | 3.0 | Paired Spanish–English extension of Xu and Cai |
| Experimental design | 3.0 | 3.0 | Collapsed probe, unvalidated detector, no matched-confidence control |
| Limitations | 3.0 | 4.0 | Label, unreachable No, recall, sensitivities now in place |
